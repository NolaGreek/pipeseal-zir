use crate::checker::CheckedProgram;
use crate::codegen::{classify_sink_output, classify_video_input, emit_rust, OutputKind};
use crate::ir::Program;
use crate::manifest::{CapSpec, HostManifest};
use crate::types::{Diagnostic, Dim, ValueType};
use std::collections::BTreeMap;

/// Emitted 4-target workspace (`core` `#![no_std]` Burn 0.22 + `bindings/{python,wasm,c}`)
/// generated from a single verified `pipeseal-zir` IR and runtime.
#[derive(Debug, Clone)]
pub struct Workspace {
    pub files: BTreeMap<String, String>,
}

const UNIFIED_RT_RS: &str = include_str!("../integration/burn-parity/src/rt.rs");

pub fn to_pascal(s: &str) -> String {
    s.split('_')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let mut c = p.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                None => String::new(),
            }
        })
        .collect()
}

fn emit_workspace_cargo() -> String {
    r#"[workspace]
resolver = "2"
members = ["core", "bindings/python", "bindings/wasm", "bindings/c"]
"#
    .to_string()
}

fn emit_core_cargo() -> String {
    r#"[package]
name = "pipeline-core"
version = "0.6.0"
edition = "2021"

[dependencies]
burn = { version = "~0.22", default-features = false, features = ["flex", "simd", "store"] }
burn-store = { version = "~0.22", default-features = false }
libm = "0.2"
"#
    .to_string()
}

fn emit_core_model(
    prog: &Program,
    manifest: &HostManifest,
    model_stem: Option<&str>,
) -> Result<String, Diagnostic> {
    if let Some(stem) = model_stem {
        return Ok(format!("pub use crate::models::{}::Model;\n", stem));
    }

    let mut onnx_spec = None;
    for u in &prog.uses {
        if let Some(spec @ CapSpec::Onnx { .. }) = manifest.caps.get(&u.manifest_name) {
            onnx_spec = Some(spec);
            break;
        }
    }
    let (in_rank, out_rank, out_dims) = match onnx_spec {
        Some(CapSpec::Onnx {
            in_ty: ValueType::Tensor(in_t),
            out_ty: ValueType::Tensor(out_t),
            ..
        }) => {
            let mut dims = Vec::with_capacity(out_t.shape.len());
            for d in &out_t.shape {
                match d {
                    Dim::Fixed(n) => dims.push(n.to_string()),
                    Dim::Sym(sym) => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            0,
                            format!(
                                "mock workspace model requires static output shape, found '{}'",
                                sym
                            ),
                        ))
                    }
                }
            }
            (in_t.shape.len(), out_t.shape.len(), dims.join(", "))
        }
        _ => {
            return Err(Diagnostic::new(
                "E_CODEGEN_UNSUPPORTED",
                0,
                "emit-workspace requires an ONNX tensor capability",
            ))
        }
    };

    Ok(format!(
        r#"use burn::tensor::{{Bytes, Device, Tensor}};

pub struct Model;

impl Model {{
    pub fn from_bytes(_bytes: Bytes, _device: &Device) -> Self {{
        Self
    }}

    pub fn forward(&self, x: Tensor<{in_rank}>) -> Tensor<{out_rank}> {{
        Tensor::zeros([{out_dims}], &x.device())
    }}
}}
"#
    ))
}

fn emit_core_lib(
    pipeline_name: &str,
    model_stem: Option<&str>,
    out_kind: OutputKind,
    is_video: bool,
) -> String {
    let pascal = to_pascal(pipeline_name);
    let session = format!("{}Session", pascal);
    let stream_session = format!("{}StreamSession", pascal);
    let models_decl = if model_stem.is_some() {
        "#[allow(warnings)]\npub mod models;\n"
    } else {
        ""
    };
    let ret_elem = if out_kind.is_embedding() {
        "f32"
    } else {
        "Prediction"
    };
    let generated_exports = if is_video {
        format!(
            "pub use generated::{{ZirPipeline, ZirVideoStream}};\npub use rt::{{PipelineError, Prediction}};\n\npub type {session} = ZirPipeline;\npub type {stream_session} = ZirVideoStream;"
        )
    } else {
        format!(
            "pub use generated::ZirPipeline;\npub use rt::{{PipelineError, Prediction}};\n\npub type {session} = ZirPipeline;"
        )
    };
    format!(
        r#"#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;

{models_decl}pub mod generated;
pub mod model;
pub mod rt;

use alloc::vec::Vec;
{generated_exports}

pub fn {pipeline_name}(
    rgb_u8: &[u8],
    height: usize,
    width: usize,
    weight_bytes: &[u8],
) -> Result<Vec<{ret_elem}>, PipelineError> {{
    ZirPipeline::from_weights(weight_bytes)?.run(rgb_u8, height, width)
}}
"#
    )
}

fn emit_python_cargo() -> String {
    r#"[package]
name = "pipeline-python"
version = "0.6.0"
edition = "2021"

[lib]
name = "pipeline"
crate-type = ["cdylib"]

[dependencies]
pipeline-core = { path = "../../core" }
pyo3 = { version = "0.30", features = ["extension-module"] }
"#
    .to_string()
}

fn emit_python_binding(pipeline_name: &str, out_kind: OutputKind, is_video: bool) -> String {
    let pascal = to_pascal(pipeline_name);
    let session = format!("{}Session", pascal);
    let stream_session = format!("{}StreamSession", pascal);
    let is_embed = out_kind.is_embedding();
    let is_batch = out_kind.is_static_batch();

    let py_ret = if is_embed {
        "Vec<f32>"
    } else {
        "Vec<(u32, f32)>"
    };
    let map_out = if is_embed {
        "Ok(out)"
    } else {
        "Ok(out.into_iter().map(|p| (p.class_id, p.score)).collect())"
    };

    let emit_het_batch = !is_batch && !is_video;
    let pybytes_use = if emit_het_batch {
        "    use pyo3::types::PyBytes;\n"
    } else {
        ""
    };

    let run_batch_method = if emit_het_batch {
        let map_batch = if is_embed {
            "Ok(batch_out)"
        } else {
            "Ok(batch_out.into_iter().map(|row| row.into_iter().map(|p| (p.class_id, p.score)).collect()).collect())"
        };
        format!(
            r#"
        fn run_batch(
            &self,
            items: Vec<(Bound<'_, PyBytes>, usize, usize)>,
        ) -> PyResult<Vec<{py_ret}>> {{
            let views: Vec<(&[u8], usize, usize)> = items
                .iter()
                .map(|(b, h, w)| (b.as_bytes(), *h, *w))
                .collect();
            let batch_out = self
                .inner
                .run_batch(&views)
                .map_err(|e| PyValueError::new_err(format!("pipeline error: {{}}", e)))?;
            {map_batch}
        }}
"#
        )
    } else {
        String::new()
    };

    let stream_class = if is_video {
        let map_opt = if is_embed {
            "Ok(opt)"
        } else {
            "Ok(opt.map(|out| out.into_iter().map(|p| (p.class_id, p.score)).collect()))"
        };
        format!(
            r#"
    #[pyclass(unsendable)]
    struct {stream_session} {{
        inner: pipeline_core::{stream_session},
    }}

    #[pymethods]
    impl {stream_session} {{
        #[new]
        #[pyo3(signature = (model_bytes, frame_stride = 1))]
        fn new(model_bytes: &[u8], frame_stride: usize) -> PyResult<Self> {{
            let inner = pipeline_core::{stream_session}::from_weights(model_bytes, frame_stride)
                .map_err(|e| PyValueError::new_err(format!("pipeline error: {{}}", e)))?;
            Ok(Self {{ inner }})
        }}

        fn push_frame(
            &mut self,
            pixels: &[u8],
            height: usize,
            width: usize,
        ) -> PyResult<Option<{py_ret}>> {{
            let opt = self
                .inner
                .push_frame(pixels, height, width)
                .map_err(|e| PyValueError::new_err(format!("pipeline error: {{}}", e)))?;
            {map_opt}
        }}

        fn reset(&mut self) {{
            self.inner.reset();
        }}

        fn buffered_frames(&self) -> usize {{
            self.inner.buffered_frames()
        }}

        fn is_ready(&self) -> bool {{
            self.inner.is_ready()
        }}
    }}
"#
        )
    } else {
        String::new()
    };

    format!(
        r#"use pyo3::prelude::*;

#[pymodule]
mod pipeline {{
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
{pybytes_use}
    #[pyclass(unsendable)]
    struct {session} {{
        inner: pipeline_core::{session},
    }}

    #[pymethods]
    impl {session} {{
        #[new]
        fn new(model_bytes: &[u8]) -> PyResult<Self> {{
            let inner = pipeline_core::{session}::from_weights(model_bytes)
                .map_err(|e| PyValueError::new_err(format!("pipeline error: {{}}", e)))?;
            Ok(Self {{ inner }})
        }}

        fn run(&self, pixels: &[u8], height: usize, width: usize) -> PyResult<{py_ret}> {{
            let out = self
                .inner
                .run(pixels, height, width)
                .map_err(|e| PyValueError::new_err(format!("pipeline error: {{}}", e)))?;
            {map_out}
        }}
{run_batch_method}    }}
{stream_class}
    #[pyfunction]
    fn {pipeline_name}(
        pixels: &[u8],
        height: usize,
        width: usize,
        model_bytes: &[u8],
    ) -> PyResult<{py_ret}> {{
        let out = pipeline_core::{pipeline_name}(pixels, height, width, model_bytes)
            .map_err(|e| PyValueError::new_err(format!("pipeline error: {{}}", e)))?;
        {map_out}
    }}
}}
"#
    )
}

fn emit_wasm_cargo() -> String {
    r#"[package]
name = "pipeline-wasm"
version = "0.6.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
pipeline-core = { path = "../../core" }
wasm-bindgen = "0.2"

[package.metadata.wasm-pack.profile.release]
wasm-opt = [
    "-O",
    "--enable-simd",
    "--enable-bulk-memory",
    "--enable-nontrapping-float-to-int",
    "--enable-sign-ext",
    "--enable-reference-types",
    "--enable-multivalue",
]
"#
    .to_string()
}

fn emit_wasm_binding(pipeline_name: &str, out_kind: OutputKind, is_video: bool) -> String {
    let pascal = to_pascal(pipeline_name);
    let session = format!("{}Session", pascal);
    let stream_session = format!("{}StreamSession", pascal);
    let is_embed = out_kind.is_embedding();
    let is_batch = out_kind.is_static_batch();

    let js_pred_decl = if is_embed {
        ""
    } else {
        r#"
#[wasm_bindgen]
pub struct JsPrediction {
    pub class_id: u32,
    pub score: f32,
}
"#
    };

    let js_ret = if is_embed {
        "Vec<f32>"
    } else {
        "Vec<JsPrediction>"
    };
    let map_out = if is_embed {
        "Ok(out)"
    } else {
        "Ok(out.into_iter().map(|p| JsPrediction { class_id: p.class_id, score: p.score }).collect())"
    };

    let run_batch_method = if !is_batch && !is_video {
        let map_flat = if is_embed {
            "Ok(batch_out.into_iter().flatten().collect())"
        } else {
            "Ok(batch_out.into_iter().flatten().map(|p| JsPrediction { class_id: p.class_id, score: p.score }).collect())"
        };
        format!(
            r#"
    pub fn run_batch(
        &self,
        pixels_concat: &[u8],
        byte_lens: &[u32],
        heights: &[u32],
        widths: &[u32],
    ) -> Result<{js_ret}, JsValue> {{
        if byte_lens.len() != heights.len() || byte_lens.len() != widths.len() {{
            return Err(JsValue::from_str("batch metadata arrays must have equal length"));
        }}
        let mut views = Vec::with_capacity(byte_lens.len());
        let mut offset = 0usize;
        for i in 0..byte_lens.len() {{
            let len = byte_lens[i] as usize;
            let end = offset
                .checked_add(len)
                .ok_or_else(|| JsValue::from_str("batch byte offset overflow"))?;
            if end > pixels_concat.len() {{
                return Err(JsValue::from_str("batch pixel slice exceeds concatenated buffer"));
            }}
            views.push((&pixels_concat[offset..end], heights[i] as usize, widths[i] as usize));
            offset = end;
        }}
        if offset != pixels_concat.len() {{
            return Err(JsValue::from_str("trailing bytes in concatenated batch buffer"));
        }}
        let batch_out = self
            .inner
            .run_batch(&views)
            .map_err(|e| JsValue::from_str(&format!("pipeline error: {{}}", e)))?;
        {map_flat}
    }}
"#
        )
    } else {
        String::new()
    };

    let stream_struct = if is_video {
        let map_some = if is_embed {
            "Ok(out)"
        } else {
            "Ok(out.into_iter().map(|p| JsPrediction { class_id: p.class_id, score: p.score }).collect())"
        };
        format!(
            r#"
#[wasm_bindgen]
pub struct Wasm{stream_session} {{
    inner: pipeline_core::{stream_session},
}}

#[wasm_bindgen]
impl Wasm{stream_session} {{
    #[wasm_bindgen(constructor)]
    pub fn new(model_bytes: &[u8], frame_stride: usize) -> Result<Wasm{stream_session}, JsValue> {{
        let inner = pipeline_core::{stream_session}::from_weights(model_bytes, frame_stride)
            .map_err(|e| JsValue::from_str(&format!("pipeline error: {{}}", e)))?;
        Ok(Self {{ inner }})
    }}

    /// Pushes one decoded frame. Returns an empty array when warming up or skipped by stride;
    /// inspect `is_ready()` and `buffered_frames()` to track ring-buffer fill state.
    pub fn push_frame(
        &mut self,
        pixels: &[u8],
        height: usize,
        width: usize,
    ) -> Result<{js_ret}, JsValue> {{
        match self
            .inner
            .push_frame(pixels, height, width)
            .map_err(|e| JsValue::from_str(&format!("pipeline error: {{}}", e)))?
        {{
            Some(out) => {map_some},
            None => Ok(Vec::new()),
        }}
    }}

    pub fn reset(&mut self) {{
        self.inner.reset();
    }}

    pub fn buffered_frames(&self) -> usize {{
        self.inner.buffered_frames()
    }}

    pub fn is_ready(&self) -> bool {{
        self.inner.is_ready()
    }}
}}
"#
        )
    } else {
        String::new()
    };

    format!(
        r#"use wasm_bindgen::prelude::*;
{js_pred_decl}
#[wasm_bindgen]
pub struct Wasm{session} {{
    inner: pipeline_core::{session},
}}

#[wasm_bindgen]
impl Wasm{session} {{
    #[wasm_bindgen(constructor)]
    pub fn new(model_bytes: &[u8]) -> Result<Wasm{session}, JsValue> {{
        let inner = pipeline_core::{session}::from_weights(model_bytes)
            .map_err(|e| JsValue::from_str(&format!("pipeline error: {{}}", e)))?;
        Ok(Self {{ inner }})
    }}

    pub fn run(&self, pixels: &[u8], height: usize, width: usize) -> Result<{js_ret}, JsValue> {{
        let out = self
            .inner
            .run(pixels, height, width)
            .map_err(|e| JsValue::from_str(&format!("pipeline error: {{}}", e)))?;
        {map_out}
    }}
{run_batch_method}}}
{stream_struct}
#[wasm_bindgen]
pub fn {pipeline_name}(
    pixels: &[u8],
    height: usize,
    width: usize,
    model_bytes: &[u8],
) -> Result<{js_ret}, JsValue> {{
    let out = pipeline_core::{pipeline_name}(pixels, height, width, model_bytes)
        .map_err(|e| JsValue::from_str(&format!("pipeline error: {{}}", e)))?;
    {map_out}
}}
"#
    )
}

fn emit_c_cargo() -> String {
    r#"[package]
name = "pipeline-c"
version = "0.6.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "staticlib"]

[dependencies]
pipeline-core = { path = "../../core" }
"#
    .to_string()
}

fn emit_c_binding(pipeline_name: &str, out_kind: OutputKind, is_video: bool) -> String {
    let pascal = to_pascal(pipeline_name);
    let session = format!("{}Session", pascal);
    let stream_session = format!("{}StreamSession", pascal);
    let is_embed = out_kind.is_embedding();
    let is_batch = out_kind.is_static_batch();
    let out_ty = if is_embed { "f32" } else { "Prediction" };
    let core_use = match (is_embed, is_video) {
        (true, true) => format!("use pipeline_core::{{{session}, {stream_session}}};"),
        (true, false) => format!("use pipeline_core::{session};"),
        (false, true) => format!("use pipeline_core::{{Prediction, {session}, {stream_session}}};"),
        (false, false) => format!("use pipeline_core::{{Prediction, {session}}};"),
    };

    let run_batch_fn = if !is_batch && !is_video {
        format!(
            r#"
#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_session_run_batch(
    session: *const {session},
    pixels_ptrs: *const *const u8,
    pixels_lens: *const usize,
    heights: *const usize,
    widths: *const usize,
    count: usize,
    out_buf: *mut {out_ty},
    out_cap: usize,
) -> isize {{
    if session.is_null() || out_buf.is_null() {{
        return -1;
    }}
    if count == 0 {{
        return 0;
    }}
    if pixels_ptrs.is_null() || pixels_lens.is_null() || heights.is_null() || widths.is_null() {{
        return -1;
    }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let sess = &*session;
        let ptrs = slice::from_raw_parts(pixels_ptrs, count);
        let lens = slice::from_raw_parts(pixels_lens, count);
        let hs = slice::from_raw_parts(heights, count);
        let ws = slice::from_raw_parts(widths, count);
        let mut views = Vec::with_capacity(count);
        for i in 0..count {{
            if ptrs[i].is_null() {{
                return -1;
            }}
            views.push((slice::from_raw_parts(ptrs[i], lens[i]), hs[i], ws[i]));
        }}
        match sess.run_batch(&views) {{
            Ok(batch) => {{
                let mut written = 0usize;
                for row in batch {{
                    for item in row {{
                        if written >= out_cap {{
                            return written as isize;
                        }}
                        *out_buf.add(written) = item;
                        written += 1;
                    }}
                }}
                written as isize
            }}
            Err(_) => -2,
        }}
    }}));
    res.unwrap_or(-3)
}}
"#
        )
    } else {
        String::new()
    };

    let stream_fns = if is_video {
        format!(
            r#"
#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_stream_create(
    model_bytes: *const u8,
    model_len: usize,
    frame_stride: usize,
) -> *mut {stream_session} {{
    if model_bytes.is_null() || frame_stride == 0 {{
        return core::ptr::null_mut();
    }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let mb = slice::from_raw_parts(model_bytes, model_len);
        match {stream_session}::from_weights(mb, frame_stride) {{
            Ok(stream) => Box::into_raw(Box::new(stream)),
            Err(_) => core::ptr::null_mut(),
        }}
    }}));
    res.unwrap_or(core::ptr::null_mut())
}}

/// Returns `0` when warming up or skipped by stride, `> 0` (items written) when inference
/// fires, and `< 0` on error (`-1` invalid pointer, `-2` pipeline error, `-3` caught panic).
#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_stream_push_frame(
    stream: *mut {stream_session},
    pixels: *const u8,
    pixels_len: usize,
    height: usize,
    width: usize,
    out_buf: *mut {out_ty},
    out_cap: usize,
) -> isize {{
    if stream.is_null() || pixels.is_null() || out_buf.is_null() {{
        return -1;
    }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let st = &mut *stream;
        let px = slice::from_raw_parts(pixels, pixels_len);
        match st.push_frame(px, height, width) {{
            Ok(Some(items)) => {{
                let n = items.len().min(out_cap);
                for (i, item) in items.into_iter().take(n).enumerate() {{
                    *out_buf.add(i) = item;
                }}
                n as isize
            }}
            Ok(None) => 0,
            Err(_) => -2,
        }}
    }}));
    res.unwrap_or(-3)
}}

#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_stream_reset(stream: *mut {stream_session}) {{
    if !stream.is_null() {{
        let _ = catch_unwind(AssertUnwindSafe(|| {{
            (*stream).reset();
        }}));
    }}
}}

#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_stream_buffered_frames(
    stream: *const {stream_session},
) -> usize {{
    if stream.is_null() {{
        return 0;
    }}
    catch_unwind(AssertUnwindSafe(|| (*stream).buffered_frames())).unwrap_or(0)
}}

#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_stream_free(stream: *mut {stream_session}) {{
    if !stream.is_null() {{
        let _ = catch_unwind(AssertUnwindSafe(|| {{
            drop(Box::from_raw(stream));
        }}));
    }}
}}
"#
        )
    } else {
        String::new()
    };

    format!(
        r#"use core::slice;
{core_use}
use std::panic::{{catch_unwind, AssertUnwindSafe}};

#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_session_create(
    model_bytes: *const u8,
    model_len: usize,
) -> *mut {session} {{
    if model_bytes.is_null() {{
        return core::ptr::null_mut();
    }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let mb = slice::from_raw_parts(model_bytes, model_len);
        match {session}::from_weights(mb) {{
            Ok(sess) => Box::into_raw(Box::new(sess)),
            Err(_) => core::ptr::null_mut(),
        }}
    }}));
    res.unwrap_or(core::ptr::null_mut())
}}

#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_session_run(
    session: *const {session},
    pixels: *const u8,
    pixels_len: usize,
    height: usize,
    width: usize,
    out_buf: *mut {out_ty},
    out_cap: usize,
) -> isize {{
    if session.is_null() || pixels.is_null() || out_buf.is_null() {{
        return -1;
    }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let sess = &*session;
        let px = slice::from_raw_parts(pixels, pixels_len);
        match sess.run(px, height, width) {{
            Ok(items) => {{
                let n = items.len().min(out_cap);
                for (i, item) in items.into_iter().take(n).enumerate() {{
                    *out_buf.add(i) = item;
                }}
                n as isize
            }}
            Err(_) => -2,
        }}
    }}));
    res.unwrap_or(-3)
}}
{run_batch_fn}{stream_fns}
#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_session_free(session: *mut {session}) {{
    if !session.is_null() {{
        let _ = catch_unwind(AssertUnwindSafe(|| {{
            drop(Box::from_raw(session));
        }}));
    }}
}}

#[no_mangle]
pub unsafe extern "C" fn {pipeline_name}_c(
    pixels: *const u8,
    pixels_len: usize,
    height: usize,
    width: usize,
    model_bytes: *const u8,
    model_len: usize,
    out_buf: *mut {out_ty},
    out_cap: usize,
) -> isize {{
    if pixels.is_null() || model_bytes.is_null() || out_buf.is_null() {{
        return -1;
    }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let px = slice::from_raw_parts(pixels, pixels_len);
        let mb = slice::from_raw_parts(model_bytes, model_len);
        match pipeline_core::{pipeline_name}(px, height, width, mb) {{
            Ok(items) => {{
                let n = items.len().min(out_cap);
                for (i, item) in items.into_iter().take(n).enumerate() {{
                    *out_buf.add(i) = item;
                }}
                n as isize
            }}
            Err(_) => -2,
        }}
    }}));
    res.unwrap_or(-3)
}}
"#
    )
}

/// Emits a deterministic 4-target workspace (`core` `#![no_std]` Burn 0.22 + `bindings/{python,wasm,c}`)
/// from a statically verified `pipeseal-zir` IR program. Reuses `emit_rust` and the single
/// verified `rt.rs` runtime across all targets.
pub fn emit_workspace(
    prog: &Program,
    manifest: &HostManifest,
    checked: &CheckedProgram,
    pipeline_name: &str,
    model_stem: Option<&str>,
) -> Result<Workspace, Diagnostic> {
    if pipeline_name.is_empty()
        || !pipeline_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        || pipeline_name.chars().next().unwrap().is_ascii_digit()
    {
        return Err(Diagnostic::new(
            "E_BAD_ARG",
            0,
            format!("invalid pipeline identifier '{}'", pipeline_name),
        ));
    }

    let out_kind = classify_sink_output(prog, manifest)?;
    let is_video = classify_video_input(prog, manifest).is_some();
    let generated_rs = emit_rust(prog, manifest, checked)?;
    let model_rs = emit_core_model(prog, manifest, model_stem)?;

    let mut files = BTreeMap::new();
    files.insert("Cargo.toml".to_string(), emit_workspace_cargo());
    files.insert("core/Cargo.toml".to_string(), emit_core_cargo());
    files.insert(
        "core/src/lib.rs".to_string(),
        emit_core_lib(pipeline_name, model_stem, out_kind, is_video),
    );
    files.insert("core/src/model.rs".to_string(), model_rs);
    files.insert("core/src/rt.rs".to_string(), UNIFIED_RT_RS.to_string());
    files.insert("core/src/generated.rs".to_string(), generated_rs);

    files.insert(
        "bindings/python/Cargo.toml".to_string(),
        emit_python_cargo(),
    );
    files.insert(
        "bindings/python/src/lib.rs".to_string(),
        emit_python_binding(pipeline_name, out_kind, is_video),
    );

    files.insert("bindings/wasm/Cargo.toml".to_string(), emit_wasm_cargo());
    files.insert(
        "bindings/wasm/src/lib.rs".to_string(),
        emit_wasm_binding(pipeline_name, out_kind, is_video),
    );

    files.insert("bindings/c/Cargo.toml".to_string(), emit_c_cargo());
    files.insert(
        "bindings/c/src/lib.rs".to_string(),
        emit_c_binding(pipeline_name, out_kind, is_video),
    );

    Ok(Workspace { files })
}
