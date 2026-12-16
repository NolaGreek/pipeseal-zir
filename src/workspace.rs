use crate::checker::CheckedProgram;
use crate::codegen::emit_rust;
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
version = "0.4.1"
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

fn emit_core_lib(pipeline_name: &str, model_stem: Option<&str>) -> String {
    let session = format!("{}Session", to_pascal(pipeline_name));
    let models_decl = if model_stem.is_some() {
        "#[allow(warnings)]\npub mod models;\n"
    } else {
        ""
    };
    format!(
        r#"#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;

{models_decl}pub mod generated;
pub mod model;
pub mod rt;

use alloc::vec::Vec;
pub use generated::ZirPipeline;
pub use rt::{{PipelineError, Prediction}};

pub type {session} = ZirPipeline;

pub fn {pipeline_name}(
    rgb_u8: &[u8],
    height: usize,
    width: usize,
    weight_bytes: &[u8],
) -> Result<Vec<Prediction>, PipelineError> {{
    ZirPipeline::from_weights(weight_bytes)?.run(rgb_u8, height, width)
}}
"#
    )
}

fn emit_python_cargo() -> String {
    r#"[package]
name = "pipeline-python"
version = "0.4.1"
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

fn emit_python_binding(pipeline_name: &str) -> String {
    let session = format!("{}Session", to_pascal(pipeline_name));
    format!(
        r#"use pyo3::prelude::*;

#[pymodule]
mod pipeline {{
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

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

        fn run(&self, pixels: &[u8], height: usize, width: usize) -> PyResult<Vec<(u32, f32)>> {{
            let preds = self
                .inner
                .run(pixels, height, width)
                .map_err(|e| PyValueError::new_err(format!("pipeline error: {{}}", e)))?;
            Ok(preds.into_iter().map(|p| (p.class_id, p.score)).collect())
        }}
    }}

    #[pyfunction]
    fn {pipeline_name}(
        pixels: &[u8],
        height: usize,
        width: usize,
        model_bytes: &[u8],
    ) -> PyResult<Vec<(u32, f32)>> {{
        let preds = pipeline_core::{pipeline_name}(pixels, height, width, model_bytes)
            .map_err(|e| PyValueError::new_err(format!("pipeline error: {{}}", e)))?;
        Ok(preds.into_iter().map(|p| (p.class_id, p.score)).collect())
    }}
}}
"#
    )
}

fn emit_wasm_cargo() -> String {
    r#"[package]
name = "pipeline-wasm"
version = "0.4.1"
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

fn emit_wasm_binding(pipeline_name: &str) -> String {
    let session = format!("{}Session", to_pascal(pipeline_name));
    format!(
        r#"use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct JsPrediction {{
    pub class_id: u32,
    pub score: f32,
}}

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

    pub fn run(&self, pixels: &[u8], height: usize, width: usize) -> Result<Vec<JsPrediction>, JsValue> {{
        let preds = self
            .inner
            .run(pixels, height, width)
            .map_err(|e| JsValue::from_str(&format!("pipeline error: {{}}", e)))?;
        Ok(preds
            .into_iter()
            .map(|p| JsPrediction {{
                class_id: p.class_id,
                score: p.score,
            }})
            .collect())
    }}
}}

#[wasm_bindgen]
pub fn {pipeline_name}(
    pixels: &[u8],
    height: usize,
    width: usize,
    model_bytes: &[u8],
) -> Result<Vec<JsPrediction>, JsValue> {{
    let preds = pipeline_core::{pipeline_name}(pixels, height, width, model_bytes)
        .map_err(|e| JsValue::from_str(&format!("pipeline error: {{}}", e)))?;
    Ok(preds
        .into_iter()
        .map(|p| JsPrediction {{
            class_id: p.class_id,
            score: p.score,
        }})
        .collect())
}}
"#
    )
}

fn emit_c_cargo() -> String {
    r#"[package]
name = "pipeline-c"
version = "0.4.1"
edition = "2021"

[lib]
crate-type = ["cdylib", "staticlib"]

[dependencies]
pipeline-core = { path = "../../core" }
"#
    .to_string()
}

fn emit_c_binding(pipeline_name: &str) -> String {
    let session = format!("{}Session", to_pascal(pipeline_name));
    format!(
        r#"use core::slice;
use pipeline_core::{{Prediction, {session}}};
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
    out_buf: *mut Prediction,
    out_cap: usize,
) -> isize {{
    if session.is_null() || pixels.is_null() || out_buf.is_null() {{
        return -1;
    }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let sess = &*session;
        let px = slice::from_raw_parts(pixels, pixels_len);
        match sess.run(px, height, width) {{
            Ok(preds) => {{
                let n = preds.len().min(out_cap);
                for (i, p) in preds.into_iter().take(n).enumerate() {{
                    *out_buf.add(i) = p;
                }}
                n as isize
            }}
            Err(_) => -2,
        }}
    }}));
    res.unwrap_or(-3)
}}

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
    out_buf: *mut Prediction,
    out_cap: usize,
) -> isize {{
    if pixels.is_null() || model_bytes.is_null() || out_buf.is_null() {{
        return -1;
    }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let px = slice::from_raw_parts(pixels, pixels_len);
        let mb = slice::from_raw_parts(model_bytes, model_len);
        match pipeline_core::{pipeline_name}(px, height, width, mb) {{
            Ok(preds) => {{
                let n = preds.len().min(out_cap);
                for (i, p) in preds.into_iter().take(n).enumerate() {{
                    *out_buf.add(i) = p;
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

    let generated_rs = emit_rust(prog, manifest, checked)?;
    let model_rs = emit_core_model(prog, manifest, model_stem)?;

    let mut files = BTreeMap::new();
    files.insert("Cargo.toml".to_string(), emit_workspace_cargo());
    files.insert("core/Cargo.toml".to_string(), emit_core_cargo());
    files.insert(
        "core/src/lib.rs".to_string(),
        emit_core_lib(pipeline_name, model_stem),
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
        emit_python_binding(pipeline_name),
    );

    files.insert("bindings/wasm/Cargo.toml".to_string(), emit_wasm_cargo());
    files.insert(
        "bindings/wasm/src/lib.rs".to_string(),
        emit_wasm_binding(pipeline_name),
    );

    files.insert("bindings/c/Cargo.toml".to_string(), emit_c_cargo());
    files.insert(
        "bindings/c/src/lib.rs".to_string(),
        emit_c_binding(pipeline_name),
    );

    Ok(Workspace { files })
}
