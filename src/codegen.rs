use crate::checker::CheckedProgram;
use crate::ir::{Op, Program};
use crate::kernels::{
    validate_finite_vec_batch_policy_params, validate_finite_vec_policy_params,
    validate_topk_batch_policy_params, validate_topk_policy_params,
};
use crate::manifest::{CapKind, CapSpec, HostManifest};
use crate::types::{Color, DType, Diagnostic, Dim, Domain, Layout, TensorType, ValueType};
use std::collections::{BTreeMap, BTreeSet};

/// Output kind inferred from the verified host sink capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputKind {
    /// Single-image `List[Prediction, K]`.
    PredictionsSingle { k: usize },
    /// Static fixed-batch `BatchList[Prediction, N, K]` (flat row-major `N * K`).
    PredictionsBatch { batch: usize, k: usize },
    /// Single-image `f32[D]:C:Embed`.
    EmbeddingSingle { dim: usize },
    /// Static fixed-batch `f32[N,D]:NC:Embed` (flat row-major `N * D`).
    EmbeddingBatch { batch: usize, dim: usize },
}

impl OutputKind {
    pub fn is_embedding(self) -> bool {
        matches!(
            self,
            OutputKind::EmbeddingSingle { .. } | OutputKind::EmbeddingBatch { .. }
        )
    }

    pub fn is_static_batch(self) -> bool {
        matches!(
            self,
            OutputKind::PredictionsBatch { .. } | OutputKind::EmbeddingBatch { .. }
        )
    }

    pub fn static_batch_size(self) -> Option<usize> {
        match self {
            OutputKind::PredictionsBatch { batch, .. }
            | OutputKind::EmbeddingBatch { batch, .. } => Some(batch),
            _ => None,
        }
    }
}

/// Infers `OutputKind` from the single sink capability bound by `prog` in `manifest`.
pub fn classify_sink_output(
    prog: &Program,
    manifest: &HostManifest,
) -> Result<OutputKind, Diagnostic> {
    let mut sink_ty: Option<&ValueType> = None;
    for u in &prog.uses {
        if let Some(CapSpec::Sink { in_ty, .. }) = manifest.caps.get(&u.manifest_name) {
            if sink_ty.is_some() {
                return Err(Diagnostic::new(
                    "E_CODEGEN_UNSUPPORTED",
                    0,
                    "v0.5.0 codegen supports single-sink pipelines",
                ));
            }
            sink_ty = Some(in_ty);
        }
    }
    let ty = sink_ty.ok_or_else(|| {
        Diagnostic::new(
            "E_CODEGEN_UNSUPPORTED",
            0,
            "v0.5.0 codegen requires a declared sink capability",
        )
    })?;
    match ty {
        ValueType::List { elem, len } if elem == "Prediction" && *len > 0 => {
            Ok(OutputKind::PredictionsSingle { k: *len })
        }
        ValueType::BatchList { elem, batch, len }
            if elem == "Prediction" && *batch > 0 && *len > 0 =>
        {
            Ok(OutputKind::PredictionsBatch {
                batch: *batch,
                k: *len,
            })
        }
        ValueType::Tensor(t)
            if t.dtype == DType::F32
                && t.domain == Domain::Embed
                && t.layout == Layout::C
                && t.shape.len() == 1 =>
        {
            match t.shape[0] {
                Dim::Fixed(dim) if dim > 0 => Ok(OutputKind::EmbeddingSingle { dim }),
                _ => Err(Diagnostic::new(
                    "E_CODEGEN_UNSUPPORTED",
                    0,
                    "embedding sink requires static positive dimension D",
                )),
            }
        }
        ValueType::Tensor(t)
            if t.dtype == DType::F32
                && t.domain == Domain::Embed
                && t.layout == Layout::Nc
                && t.shape.len() == 2 =>
        {
            match (&t.shape[0], &t.shape[1]) {
                (Dim::Fixed(batch), Dim::Fixed(dim)) if *batch > 0 && *dim > 0 => {
                    Ok(OutputKind::EmbeddingBatch {
                        batch: *batch,
                        dim: *dim,
                    })
                }
                _ => Err(Diagnostic::new(
                    "E_CODEGEN_UNSUPPORTED",
                    0,
                    "batched embedding sink requires static positive [N, D]",
                )),
            }
        }
        other => Err(Diagnostic::new(
            "E_CODEGEN_UNSUPPORTED",
            0,
            format!("v0.5.0 codegen does not support sink type {}", other),
        )),
    }
}


/// Video clip input metadata inferred from a `u8[T,H,W,C]:THWC` host input capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoInputSpec {
    pub frames: usize,
    pub channels: usize,
}

/// Returns `Some(VideoInputSpec)` iff `prog` binds a single `u8[T,H,W,C]:THWC` input with
/// static `T > 0` and static `C > 0`.
pub fn classify_video_input(prog: &Program, manifest: &HostManifest) -> Option<VideoInputSpec> {
    for u in &prog.uses {
        if let Some(CapSpec::Input {
            out_ty: ValueType::Tensor(t),
            ..
        }) = manifest.caps.get(&u.manifest_name)
        {
            if t.layout == Layout::Thwc && t.dtype == DType::U8 && t.shape.len() == 4 {
                if let (Dim::Fixed(frames), Dim::Fixed(channels)) = (&t.shape[0], &t.shape[3]) {
                    if *frames > 0 && *channels > 0 {
                        return Some(VideoInputSpec {
                            frames: *frames,
                            channels: *channels,
                        });
                    }
                }
            }
        }
    }
    None
}

fn count_reg_uses(prog: &Program) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for inst in &prog.instructions {
        let src = match &inst.op {
            Op::Read { .. } => None,
            Op::Resize { src, .. }
            | Op::CenterCrop { src, .. }
            | Op::Pad { src, .. }
            | Op::Grayscale { src }
            | Op::SwapChannels { src, .. }
            | Op::SampleFrames { src, .. }
            | Op::ScaleU8 { src }
            | Op::Norm { src, .. }
            | Op::Perm { src, .. }
            | Op::Unsq { src, .. }
            | Op::Infer { src, .. }
            | Op::Sq { src, .. }
            | Op::Softmax { src, .. }
            | Op::L2Norm { src, .. }
            | Op::TopK { src, .. }
            | Op::Sanitize { src, .. }
            | Op::Emit { src, .. } => Some(src),
        };
        if let Some(r) = src {
            *counts.entry(r.clone()).or_insert(0) += 1;
        }
    }
    counts
}

fn use_owned(reg: &str, rem_uses: &mut BTreeMap<String, usize>) -> String {
    let rem = rem_uses
        .get_mut(reg)
        .map(|c| {
            *c = c.saturating_sub(1);
            *c
        })
        .unwrap_or(0);
    if rem > 0 {
        format!("{}.clone()", rust_reg(reg))
    } else {
        rust_reg(reg)
    }
}

fn use_borrowed(reg: &str, rem_uses: &mut BTreeMap<String, usize>) -> String {
    if let Some(c) = rem_uses.get_mut(reg) {
        *c = c.saturating_sub(1);
    }
    format!("&{}", rust_reg(reg))
}

fn binding_name(dst: &str, total_uses: &BTreeMap<String, usize>) -> String {
    if total_uses.get(dst).copied().unwrap_or(0) == 0 {
        format!("_{}", rust_reg(dst))
    } else {
        rust_reg(dst)
    }
}

fn rust_reg(reg: &str) -> String {
    let tail = reg.strip_prefix('%').unwrap_or(reg);
    format!("r_{}", tail)
}

fn format_f32_lit(v: f32) -> String {
    let s = format!("{}", v);
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{}_f32", s)
    } else {
        format!("{}.0_f32", s)
    }
}

fn format_f32_array(vals: &[f32]) -> String {
    let items: Vec<String> = vals.iter().map(|&v| format_f32_lit(v)).collect();
    format!("[{}]", items.join(", "))
}

pub fn parse_topk_bounds_policy(policy: &str) -> Option<(usize, usize)> {
    let inner = policy
        .strip_prefix("topk_bounds(")
        .and_then(|s| s.strip_suffix(')'))?;
    let mut k_val: Option<usize> = None;
    let mut classes_val: Option<usize> = None;
    for part in inner.split(',') {
        let (key, raw) = part.trim().split_once('=')?;
        let num: usize = raw.trim().parse().ok()?;
        match key.trim() {
            "k" => k_val = Some(num),
            "classes" => classes_val = Some(num),
            _ => return None,
        }
    }
    let k = k_val?;
    let classes = classes_val?;
    if !validate_topk_policy_params(k, classes) {
        return None;
    }
    Some((k, classes))
}

pub fn parse_topk_bounds_batch_policy(policy: &str) -> Option<(usize, usize, usize)> {
    let inner = policy
        .strip_prefix("topk_bounds_batch(")
        .and_then(|s| s.strip_suffix(')'))?;
    let mut n_val: Option<usize> = None;
    let mut k_val: Option<usize> = None;
    let mut classes_val: Option<usize> = None;
    for part in inner.split(',') {
        let (key, raw) = part.trim().split_once('=')?;
        let num: usize = raw.trim().parse().ok()?;
        match key.trim() {
            "n" => n_val = Some(num),
            "k" => k_val = Some(num),
            "classes" => classes_val = Some(num),
            _ => return None,
        }
    }
    let n = n_val?;
    let k = k_val?;
    let classes = classes_val?;
    if !validate_topk_batch_policy_params(n, k, classes) {
        return None;
    }
    Some((n, k, classes))
}

pub fn parse_finite_vec_policy(policy: &str) -> Option<usize> {
    let inner = policy
        .strip_prefix("finite_vec(")
        .and_then(|s| s.strip_suffix(')'))?;
    let (key, raw) = inner.trim().split_once('=')?;
    if key.trim() != "dim" {
        return None;
    }
    let dim: usize = raw.trim().parse().ok()?;
    if !validate_finite_vec_policy_params(dim) {
        return None;
    }
    Some(dim)
}

pub fn parse_finite_vec_batch_policy(policy: &str) -> Option<(usize, usize)> {
    let inner = policy
        .strip_prefix("finite_vec_batch(")
        .and_then(|s| s.strip_suffix(')'))?;
    let mut n_val: Option<usize> = None;
    let mut dim_val: Option<usize> = None;
    for part in inner.split(',') {
        let (key, raw) = part.trim().split_once('=')?;
        let num: usize = raw.trim().parse().ok()?;
        match key.trim() {
            "n" => n_val = Some(num),
            "dim" => dim_val = Some(num),
            _ => return None,
        }
    }
    let n = n_val?;
    let dim = dim_val?;
    if !validate_finite_vec_batch_policy_params(n, dim) {
        return None;
    }
    Some((n, dim))
}

fn expect_tensor_ty<'a>(
    ty: &'a ValueType,
    op_name: &str,
    line: usize,
) -> Result<&'a TensorType, Diagnostic> {
    match ty {
        ValueType::Tensor(t) => Ok(t),
        other => Err(Diagnostic::new(
            "E_CODEGEN_UNSUPPORTED",
            line,
            format!("codegen expected tensor type for {}, got {}", op_name, other),
        )),
    }
}

fn dim_expr(dim: &Dim, fallback: &str) -> String {
    match dim {
        Dim::Fixed(n) => n.to_string(),
        Dim::Sym(_) => fallback.to_string(),
    }
}

fn fixed_batch(t: &TensorType, op_name: &str, line: usize) -> Result<usize, Diagnostic> {
    match t.shape.first() {
        Some(Dim::Fixed(n)) if *n > 0 => Ok(*n),
        _ => Err(Diagnostic::new(
            "E_CODEGEN_UNSUPPORTED",
            line,
            format!("{} on batched layout requires static batch N > 0, got {}", op_name, t),
        )),
    }
}

/// Emits deterministic, `#![no_std]` + `alloc` Rust targeting Burn 0.22 (`Device::flex()`,
/// `Model::from_bytes`, `Tensor::<4>::from_data`) plus non-panicking runtime `@sanitize` guards.
///
/// Single-image pipelines also emit a reusable-session `run_batch` helper that reuses the
/// already-loaded model weights across variable-sized raw pixel buffers (no image codecs in core).
pub fn emit_rust(
    prog: &Program,
    manifest: &HostManifest,
    checked: &CheckedProgram,
) -> Result<String, Diagnostic> {
    if prog.instructions.len() != checked.steps.len() {
        return Err(Diagnostic::new(
            "E_CODEGEN_INTERNAL",
            0,
            "verified step trace length does not match instruction count",
        ));
    }

    let mut input_caps = Vec::new();
    let mut onnx_caps = Vec::new();
    let mut sink_caps = Vec::new();

    for u in &prog.uses {
        if let Some(spec) = manifest.caps.get(&u.manifest_name) {
            match spec.kind() {
                CapKind::Input => input_caps.push((u.cap_id.clone(), u.manifest_name.clone(), spec)),
                CapKind::Onnx => onnx_caps.push((u.cap_id.clone(), u.manifest_name.clone(), spec)),
                CapKind::Sink => sink_caps.push((u.cap_id.clone(), u.manifest_name.clone(), spec)),
            }
        }
    }

    if input_caps.len() != 1 || onnx_caps.len() != 1 || sink_caps.len() != 1 {
        return Err(Diagnostic::new(
            "E_CODEGEN_UNSUPPORTED",
            0,
            format!(
                "v0.5.0 emit-rs supports single-input, single-onnx, single-sink pipelines (got {} input, {} onnx, {} sink)",
                input_caps.len(),
                onnx_caps.len(),
                sink_caps.len()
            ),
        ));
    }

    let out_kind = classify_sink_output(prog, manifest)?;
    let video_in = classify_video_input(prog, manifest);
    let ret_elem = if out_kind.is_embedding() {
        "f32"
    } else {
        "Prediction"
    };

    let mut out = String::new();
    out.push_str("// AUTO-GENERATED BY pipeseal-zir v0.6.0 (`zir emit-rs`)\n");
    out.push_str("// DO NOT EDIT BY HAND.\n");
    out.push_str("// Verified Capabilities:\n");
    for u in &prog.uses {
        if let Some(spec) = manifest.caps.get(&u.manifest_name) {
            match spec {
                CapSpec::Input { .. } => {
                    out.push_str(&format!(
                        "//   {} -> {} (input)\n",
                        u.cap_id, u.manifest_name
                    ));
                }
                CapSpec::Onnx { path, .. } => {
                    out.push_str(&format!(
                        "//   {} -> {} (onnx: {})\n",
                        u.cap_id, u.manifest_name, path
                    ));
                }
                CapSpec::Sink { .. } => {
                    out.push_str(&format!(
                        "//   {} -> {} (sink)\n",
                        u.cap_id, u.manifest_name
                    ));
                }
            }
        }
    }
    out.push('\n');
    out.push_str("use alloc::vec::Vec;\n");
    out.push_str("use burn::tensor::{Bytes, Device, Tensor, TensorData};\n");
    out.push_str("use crate::model::Model;\n");
    if out_kind.is_embedding() {
        out.push_str("use crate::rt::{self, PipelineError};\n\n");
    } else {
        out.push_str("use crate::rt::{self, PipelineError, Prediction};\n\n");
    }

    out.push_str("pub struct ZirPipeline {\n");
    out.push_str("    device: Device,\n");
    out.push_str("    model: Model,\n");
    out.push_str("}\n\n");

    out.push_str("impl ZirPipeline {\n");
    if let Some(batch) = out_kind.static_batch_size() {
        out.push_str(&format!("    pub const BATCH_SIZE: usize = {};\n\n", batch));
    }
    if let Some(vspec) = video_in {
        out.push_str(&format!("    pub const CLIP_FRAMES: usize = {};\n", vspec.frames));
        out.push_str(&format!("    pub const INPUT_CHANNELS: usize = {};\n\n", vspec.channels));
    }
    out.push_str("    pub fn from_weights(weight_bytes: &[u8]) -> Result<Self, PipelineError> {\n");
    out.push_str("        if weight_bytes.is_empty() {\n");
    out.push_str("            return Err(PipelineError::EmptyWeights);\n");
    out.push_str("        }\n");
    out.push_str("        let device = Device::flex();\n");
    out.push_str("        let bytes = Bytes::from_bytes_vec(weight_bytes.to_vec());\n");
    out.push_str("        let model = Model::from_bytes(bytes, &device);\n");
    out.push_str("        Ok(Self { device, model })\n");
    out.push_str("    }\n\n");

    out.push_str("    pub fn run(\n");
    out.push_str("        &self,\n");
    out.push_str("        rgb_u8: &[u8],\n");
    out.push_str("        height: usize,\n");
    out.push_str("        width: usize,\n");
    out.push_str(&format!(
        "    ) -> Result<Vec<{}>, PipelineError> {{\n",
        ret_elem
    ));

    let total_uses = count_reg_uses(prog);
    let mut rem_uses = total_uses.clone();
    let mut reg_types: BTreeMap<String, ValueType> = BTreeMap::new();
    let mut reg_dims: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut burn_tensor_regs: BTreeSet<String> = BTreeSet::new();
    let mut emitted_return = false;

    for (inst, step) in prog.instructions.iter().zip(checked.steps.iter()) {
        let line = inst.line;
        match &inst.op {
            Op::Read { .. } => {
                let dst = inst.dst.as_ref().unwrap();
                let out_t = expect_tensor_ty(&step.ty, "@read", line)?;
                match out_t.layout {
                    Layout::Hwc if out_t.shape.len() == 3 => {
                        let h_e = dim_expr(&out_t.shape[0], "height");
                        let w_e = dim_expr(&out_t.shape[1], "width");
                        let ch_opt = match out_t.shape[2] {
                            Dim::Fixed(c) => Some(c),
                            Dim::Sym(_) => None,
                        };
                        if out_t.color == Color::Rgb && ch_opt == Some(3) {
                            out.push_str(&format!(
                                "        let {} = rt::read_rgb_u8(rgb_u8, height, width)?;\n",
                                binding_name(dst, &total_uses)
                            ));
                        } else {
                            let ch = ch_opt.unwrap_or(3);
                            out.push_str(&format!(
                                "        let {} = rt::read_image_u8(rgb_u8, height, width, {})?;\n",
                                binding_name(dst, &total_uses),
                                ch
                            ));
                        }
                        reg_dims.insert(dst.clone(), (h_e, w_e));
                    }
                    Layout::Chw if out_t.shape.len() == 3 => {
                        let h_e = dim_expr(&out_t.shape[1], "height");
                        let w_e = dim_expr(&out_t.shape[2], "width");
                        let ch = match out_t.shape[0] {
                            Dim::Fixed(c) => c,
                            Dim::Sym(_) => 3,
                        };
                        out.push_str(&format!(
                            "        let {} = rt::read_image_u8(rgb_u8, height, width, {})?;\n",
                            binding_name(dst, &total_uses),
                            ch
                        ));
                        reg_dims.insert(dst.clone(), (h_e, w_e));
                    }
                    Layout::Nhwc | Layout::Thwc if out_t.shape.len() == 4 => {
                        let batch = fixed_batch(out_t, "@read", line)?;
                        let h_e = dim_expr(&out_t.shape[1], "height");
                        let w_e = dim_expr(&out_t.shape[2], "width");
                        let ch = match out_t.shape[3] {
                            Dim::Fixed(c) => c,
                            Dim::Sym(_) => 3,
                        };
                        out.push_str(&format!(
                            "        let {} = rt::read_batch_image_u8(rgb_u8, {}, height, width, {})?;\n",
                            binding_name(dst, &total_uses),
                            batch,
                            ch
                        ));
                        reg_dims.insert(dst.clone(), (h_e, w_e));
                    }
                    Layout::Nchw | Layout::Tchw if out_t.shape.len() == 4 => {
                        let batch = fixed_batch(out_t, "@read", line)?;
                        let ch = match out_t.shape[1] {
                            Dim::Fixed(c) => c,
                            Dim::Sym(_) => 3,
                        };
                        let h_e = dim_expr(&out_t.shape[2], "height");
                        let w_e = dim_expr(&out_t.shape[3], "width");
                        out.push_str(&format!(
                            "        let {} = rt::read_batch_image_u8(rgb_u8, {}, height, width, {})?;\n",
                            binding_name(dst, &total_uses),
                            batch,
                            ch
                        ));
                        reg_dims.insert(dst.clone(), (h_e, w_e));
                    }
                    other => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!("v0.5.0 emit-rs does not lower @read on layout {}", other),
                        ));
                    }
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Resize {
                src,
                height,
                width,
                ..
            } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@resize", line)?;
                let src_arg = use_borrowed(src, &mut rem_uses);
                match src_ty.layout {
                    Layout::Hwc => {
                        let (in_h, in_w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[0], "height"),
                                dim_expr(&src_ty.shape[1], "width"),
                            )
                        });
                        let resize_fn = if src_ty.color == Color::Gray {
                            "rt::resize_pil12_gray"
                        } else {
                            "rt::resize_pil12_rgb"
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            resize_fn,
                            src_arg,
                            in_h,
                            in_w,
                            height,
                            width
                        ));
                    }
                    Layout::Nhwc | Layout::Thwc => {
                        let batch = fixed_batch(src_ty, "@resize", line)?;
                        let (in_h, in_w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[1], "height"),
                                dim_expr(&src_ty.shape[2], "width"),
                            )
                        });
                        let resize_fn = if src_ty.color == Color::Gray {
                            "rt::resize_pil12_gray_batch"
                        } else {
                            "rt::resize_pil12_rgb_batch"
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            resize_fn,
                            src_arg,
                            batch,
                            in_h,
                            in_w,
                            height,
                            width
                        ));
                    }
                    other => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!("v0.5.0 emit-rs does not lower @resize on layout {}", other),
                        ));
                    }
                }
                reg_dims.insert(dst.clone(), (height.to_string(), width.to_string()));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::CenterCrop { src, height, width } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@center_crop", line)?;
                let src_arg = use_borrowed(src, &mut rem_uses);
                match src_ty.layout {
                    Layout::Hwc => {
                        let (in_h, in_w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[0], "height"),
                                dim_expr(&src_ty.shape[1], "width"),
                            )
                        });
                        let ch = dim_expr(&src_ty.shape[2], "3");
                        let crop_fn = match src_ty.dtype {
                            DType::U8 => "rt::center_crop_hwc_u8",
                            DType::F32 => "rt::center_crop_hwc_f32",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            crop_fn,
                            src_arg,
                            in_h,
                            in_w,
                            ch,
                            height,
                            width
                        ));
                    }
                    Layout::Nhwc | Layout::Thwc => {
                        let batch = fixed_batch(src_ty, "@center_crop", line)?;
                        let (in_h, in_w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[1], "height"),
                                dim_expr(&src_ty.shape[2], "width"),
                            )
                        });
                        let ch = dim_expr(&src_ty.shape[3], "3");
                        let crop_fn = match src_ty.dtype {
                            DType::U8 => "rt::center_crop_nhwc_u8",
                            DType::F32 => "rt::center_crop_nhwc_f32",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            crop_fn,
                            src_arg,
                            batch,
                            in_h,
                            in_w,
                            ch,
                            height,
                            width
                        ));
                    }
                    other => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!(
                                "v0.5.0 emit-rs does not lower @center_crop on layout {}",
                                other
                            ),
                        ));
                    }
                }
                reg_dims.insert(dst.clone(), (height.to_string(), width.to_string()));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Pad {
                src,
                top,
                bottom,
                left,
                right,
                value,
            } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@pad", line)?;
                let src_arg = use_borrowed(src, &mut rem_uses);
                let (in_h, in_w, h_ax, w_ax) = match src_ty.layout {
                    Layout::Hwc => {
                        let (ih, iw) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[0], "height"),
                                dim_expr(&src_ty.shape[1], "width"),
                            )
                        });
                        let ch = dim_expr(&src_ty.shape[2], "3");
                        out.push_str(&format!(
                            "        let {} = rt::pad_hwc_u8({}, {}, {}, {}, {}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            ih,
                            iw,
                            ch,
                            top,
                            bottom,
                            left,
                            right,
                            value
                        ));
                        (ih, iw, 0, 1)
                    }
                    Layout::Nhwc | Layout::Thwc => {
                        let batch = fixed_batch(src_ty, "@pad", line)?;
                        let (ih, iw) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[1], "height"),
                                dim_expr(&src_ty.shape[2], "width"),
                            )
                        });
                        let ch = dim_expr(&src_ty.shape[3], "3");
                        out.push_str(&format!(
                            "        let {} = rt::pad_nhwc_u8({}, {}, {}, {}, {}, {}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            ih,
                            iw,
                            ch,
                            top,
                            bottom,
                            left,
                            right,
                            value
                        ));
                        (ih, iw, 1, 2)
                    }
                    other => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!("v0.5.0 emit-rs does not lower @pad on layout {}", other),
                        ));
                    }
                };
                let out_ty = expect_tensor_ty(&step.ty, "@pad", line)?;
                let out_h = match &out_ty.shape[h_ax] {
                    Dim::Fixed(n) => n.to_string(),
                    Dim::Sym(_) => {
                        let delta = top + bottom;
                        if delta == 0 {
                            in_h
                        } else {
                            format!("rt::checked_add_dim({}, {})?", in_h, delta)
                        }
                    }
                };
                let out_w = match &out_ty.shape[w_ax] {
                    Dim::Fixed(n) => n.to_string(),
                    Dim::Sym(_) => {
                        let delta = left + right;
                        if delta == 0 {
                            in_w
                        } else {
                            format!("rt::checked_add_dim({}, {})?", in_w, delta)
                        }
                    }
                };
                reg_dims.insert(dst.clone(), (out_h, out_w));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Grayscale { src } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@grayscale", line)?;
                let (h_e, w_e) = reg_dims.get(src).cloned().unwrap_or_else(|| match src_ty.layout {
                    Layout::Chw => (
                        dim_expr(&src_ty.shape[1], "height"),
                        dim_expr(&src_ty.shape[2], "width"),
                    ),
                    Layout::Nhwc | Layout::Thwc => (
                        dim_expr(&src_ty.shape[1], "height"),
                        dim_expr(&src_ty.shape[2], "width"),
                    ),
                    Layout::Nchw | Layout::Tchw => (
                        dim_expr(&src_ty.shape[2], "height"),
                        dim_expr(&src_ty.shape[3], "width"),
                    ),
                    _ => (
                        dim_expr(&src_ty.shape[0], "height"),
                        dim_expr(&src_ty.shape[1], "width"),
                    ),
                });
                let src_arg = use_borrowed(src, &mut rem_uses);
                match (src_ty.layout, src_ty.color) {
                    (Layout::Hwc, Color::Rgb) => {
                        out.push_str(&format!(
                            "        let {} = rt::grayscale_hwc_rgb_u8({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Hwc, Color::Bgr) => {
                        out.push_str(&format!(
                            "        let {} = rt::grayscale_hwc_bgr_u8({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Chw, Color::Rgb) => {
                        out.push_str(&format!(
                            "        let {} = rt::grayscale_chw_rgb_u8({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Chw, Color::Bgr) => {
                        out.push_str(&format!(
                            "        let {} = rt::grayscale_chw_bgr_u8({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Nhwc | Layout::Thwc, Color::Rgb) => {
                        let batch = fixed_batch(src_ty, "@grayscale", line)?;
                        out.push_str(&format!(
                            "        let {} = rt::grayscale_nhwc_rgb_u8({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Nhwc | Layout::Thwc, Color::Bgr) => {
                        let batch = fixed_batch(src_ty, "@grayscale", line)?;
                        out.push_str(&format!(
                            "        let {} = rt::grayscale_nhwc_bgr_u8({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Nchw | Layout::Tchw, Color::Rgb) => {
                        let batch = fixed_batch(src_ty, "@grayscale", line)?;
                        out.push_str(&format!(
                            "        let {} = rt::grayscale_nchw_rgb_u8({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Nchw | Layout::Tchw, Color::Bgr) => {
                        let batch = fixed_batch(src_ty, "@grayscale", line)?;
                        out.push_str(&format!(
                            "        let {} = rt::grayscale_nchw_bgr_u8({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            h_e,
                            w_e
                        ));
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!(
                                "v0.5.0 emit-rs does not lower @grayscale on {}:{}",
                                src_ty.layout, src_ty.color
                            ),
                        ));
                    }
                }
                reg_dims.insert(dst.clone(), (h_e, w_e));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::SwapChannels { src, .. } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@swap_channels", line)?;
                let (h_e, w_e) = reg_dims.get(src).cloned().unwrap_or_else(|| match src_ty.layout {
                    Layout::Chw => (
                        dim_expr(&src_ty.shape[1], "height"),
                        dim_expr(&src_ty.shape[2], "width"),
                    ),
                    Layout::Nhwc | Layout::Thwc => (
                        dim_expr(&src_ty.shape[1], "height"),
                        dim_expr(&src_ty.shape[2], "width"),
                    ),
                    Layout::Nchw | Layout::Tchw => (
                        dim_expr(&src_ty.shape[2], "height"),
                        dim_expr(&src_ty.shape[3], "width"),
                    ),
                    _ => (
                        dim_expr(&src_ty.shape[0], "height"),
                        dim_expr(&src_ty.shape[1], "width"),
                    ),
                });
                let src_arg = use_borrowed(src, &mut rem_uses);
                match (src_ty.layout, src_ty.dtype) {
                    (Layout::Hwc, DType::U8) => {
                        out.push_str(&format!(
                            "        let {} = rt::swap_channels_hwc_u8({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Hwc, DType::F32) => {
                        out.push_str(&format!(
                            "        let {} = rt::swap_channels_hwc_f32({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Chw, DType::U8) => {
                        out.push_str(&format!(
                            "        let {} = rt::swap_channels_chw_u8({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Chw, DType::F32) => {
                        out.push_str(&format!(
                            "        let {} = rt::swap_channels_chw_f32({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Nhwc | Layout::Thwc, DType::U8) => {
                        let batch = fixed_batch(src_ty, "@swap_channels", line)?;
                        out.push_str(&format!(
                            "        let {} = rt::swap_channels_nhwc_u8({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Nhwc | Layout::Thwc, DType::F32) => {
                        let batch = fixed_batch(src_ty, "@swap_channels", line)?;
                        out.push_str(&format!(
                            "        let {} = rt::swap_channels_nhwc_f32({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Nchw | Layout::Tchw, DType::U8) => {
                        let batch = fixed_batch(src_ty, "@swap_channels", line)?;
                        out.push_str(&format!(
                            "        let {} = rt::swap_channels_nchw_u8({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            h_e,
                            w_e
                        ));
                    }
                    (Layout::Nchw | Layout::Tchw, DType::F32) => {
                        let batch = fixed_batch(src_ty, "@swap_channels", line)?;
                        out.push_str(&format!(
                            "        let {} = rt::swap_channels_nchw_f32({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            src_arg,
                            batch,
                            h_e,
                            w_e
                        ));
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!(
                                "v0.6.0 emit-rs does not lower @swap_channels on {}:{}",
                                src_ty.layout, src_ty.dtype
                            ),
                        ));
                    }
                }
                reg_dims.insert(dst.clone(), (h_e, w_e));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::SampleFrames { src, count } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@sample_frames", line)?;
                let t_in = fixed_batch(src_ty, "@sample_frames", line)?;
                let (h_e, w_e) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                    (
                        dim_expr(&src_ty.shape[1], "height"),
                        dim_expr(&src_ty.shape[2], "width"),
                    )
                });
                let ch = dim_expr(&src_ty.shape[3], "3");
                let src_arg = use_borrowed(src, &mut rem_uses);
                let sample_fn = match src_ty.dtype {
                    DType::U8 => "rt::sample_frames_thwc_u8",
                    DType::F32 => "rt::sample_frames_thwc_f32",
                };
                out.push_str(&format!(
                    "        let {} = {}({}, {}, {}, {}, {}, {})?;\n",
                    binding_name(dst, &total_uses),
                    sample_fn,
                    src_arg,
                    t_in,
                    count,
                    h_e,
                    w_e,
                    ch
                ));
                reg_dims.insert(dst.clone(), (h_e, w_e));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::ScaleU8 { src } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_arg = use_borrowed(src, &mut rem_uses);
                out.push_str(&format!(
                    "        let {} = rt::scale_u8({});\n",
                    binding_name(dst, &total_uses),
                    src_arg
                ));
                if let Some(dims) = reg_dims.get(src).cloned() {
                    reg_dims.insert(dst.clone(), dims);
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Norm { src, mean, std } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@norm", line)?;
                if !matches!(mean.len(), 1 | 3) || mean.len() != std.len() {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        "v0.5.0 emit-rs supports 1-channel (Gray) and 3-channel (RGB/BGR) @norm",
                    ));
                }
                let m_arr = format_f32_array(mean);
                let s_arr = format_f32_array(std);
                let is_c1 = mean.len() == 1;
                match src_ty.layout {
                    Layout::Hwc => {
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let norm_fn = if is_c1 { "rt::norm_hwc_c1" } else { "rt::norm_hwc" };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            norm_fn,
                            src_arg,
                            m_arr,
                            s_arr
                        ));
                    }
                    Layout::Chw => {
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[1], "height"),
                                dim_expr(&src_ty.shape[2], "width"),
                            )
                        });
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let norm_fn = if is_c1 { "rt::norm_chw_c1" } else { "rt::norm_chw" };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            norm_fn,
                            src_arg,
                            h,
                            w,
                            m_arr,
                            s_arr
                        ));
                    }
                    Layout::Nhwc | Layout::Thwc => {
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let norm_fn = if is_c1 {
                            "rt::norm_nhwc_c1"
                        } else {
                            "rt::norm_nhwc"
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            norm_fn,
                            src_arg,
                            m_arr,
                            s_arr
                        ));
                    }
                    Layout::Nchw | Layout::Tchw => {
                        let batch = fixed_batch(src_ty, "@norm", line)?;
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[2], "height"),
                                dim_expr(&src_ty.shape[3], "width"),
                            )
                        });
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let norm_fn = if is_c1 {
                            "rt::norm_nchw_c1"
                        } else {
                            "rt::norm_nchw"
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            norm_fn,
                            src_arg,
                            batch,
                            h,
                            w,
                            m_arr,
                            s_arr
                        ));
                    }
                    Layout::Cthw => {
                        let frames = match src_ty.shape[1] {
                            Dim::Fixed(t) if t > 0 => t,
                            _ => {
                                return Err(Diagnostic::new(
                                    "E_CODEGEN_UNSUPPORTED",
                                    line,
                                    "@norm on CTHW requires static T > 0",
                                ))
                            }
                        };
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[2], "height"),
                                dim_expr(&src_ty.shape[3], "width"),
                            )
                        });
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let norm_fn = if is_c1 {
                            "rt::norm_cthw_c1"
                        } else {
                            "rt::norm_cthw"
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            norm_fn,
                            src_arg,
                            frames,
                            h,
                            w,
                            m_arr,
                            s_arr
                        ));
                    }
                    other => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!("v0.5.0 emit-rs does not lower @norm on layout {}", other),
                        ));
                    }
                }
                if let Some(dims) = reg_dims.get(src).cloned() {
                    reg_dims.insert(dst.clone(), dims);
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Perm { src, from, to } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@perm", line)?;
                match (from, to) {
                    (Layout::Hwc, Layout::Chw) => {
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[0], "height"),
                                dim_expr(&src_ty.shape[1], "width"),
                            )
                        });
                        let c = dim_expr(&src_ty.shape[2], "3");
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let perm_fn = match src_ty.dtype {
                            DType::U8 => "rt::perm_hwc_to_chw_u8",
                            DType::F32 => "rt::perm_hwc_to_chw",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            perm_fn,
                            src_arg,
                            h,
                            w,
                            c
                        ));
                        reg_dims.insert(dst.clone(), (h, w));
                    }
                    (Layout::Chw, Layout::Hwc) => {
                        let c = dim_expr(&src_ty.shape[0], "3");
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[1], "height"),
                                dim_expr(&src_ty.shape[2], "width"),
                            )
                        });
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let perm_fn = match src_ty.dtype {
                            DType::U8 => "rt::perm_chw_to_hwc_u8",
                            DType::F32 => "rt::perm_chw_to_hwc",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            perm_fn,
                            src_arg,
                            c,
                            h,
                            w
                        ));
                        reg_dims.insert(dst.clone(), (h, w));
                    }
                    (Layout::Nhwc, Layout::Nchw) => {
                        let batch = fixed_batch(src_ty, "@perm", line)?;
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[1], "height"),
                                dim_expr(&src_ty.shape[2], "width"),
                            )
                        });
                        let c = dim_expr(&src_ty.shape[3], "3");
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let perm_fn = match src_ty.dtype {
                            DType::U8 => "rt::perm_nhwc_to_nchw_u8",
                            DType::F32 => "rt::perm_nhwc_to_nchw",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            perm_fn,
                            src_arg,
                            batch,
                            h,
                            w,
                            c
                        ));
                        reg_dims.insert(dst.clone(), (h, w));
                    }
                    (Layout::Nchw, Layout::Nhwc) => {
                        let batch = fixed_batch(src_ty, "@perm", line)?;
                        let c = dim_expr(&src_ty.shape[1], "3");
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[2], "height"),
                                dim_expr(&src_ty.shape[3], "width"),
                            )
                        });
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let perm_fn = match src_ty.dtype {
                            DType::U8 => "rt::perm_nchw_to_nhwc_u8",
                            DType::F32 => "rt::perm_nchw_to_nhwc",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            perm_fn,
                            src_arg,
                            batch,
                            c,
                            h,
                            w
                        ));
                        reg_dims.insert(dst.clone(), (h, w));
                    }
                    (Layout::Thwc, Layout::Cthw) => {
                        let frames = fixed_batch(src_ty, "@perm", line)?;
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[1], "height"),
                                dim_expr(&src_ty.shape[2], "width"),
                            )
                        });
                        let c = dim_expr(&src_ty.shape[3], "3");
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let perm_fn = match src_ty.dtype {
                            DType::U8 => "rt::perm_thwc_to_cthw_u8",
                            DType::F32 => "rt::perm_thwc_to_cthw",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            perm_fn,
                            src_arg,
                            frames,
                            h,
                            w,
                            c
                        ));
                        reg_dims.insert(dst.clone(), (h, w));
                    }
                    (Layout::Cthw, Layout::Thwc) => {
                        let c = dim_expr(&src_ty.shape[0], "3");
                        let frames = match src_ty.shape[1] {
                            Dim::Fixed(t) if t > 0 => t,
                            _ => {
                                return Err(Diagnostic::new(
                                    "E_CODEGEN_UNSUPPORTED",
                                    line,
                                    "@perm CTHW->THWC requires static T > 0",
                                ))
                            }
                        };
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[2], "height"),
                                dim_expr(&src_ty.shape[3], "width"),
                            )
                        });
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let perm_fn = match src_ty.dtype {
                            DType::U8 => "rt::perm_cthw_to_thwc_u8",
                            DType::F32 => "rt::perm_cthw_to_thwc",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            perm_fn,
                            src_arg,
                            c,
                            frames,
                            h,
                            w
                        ));
                        reg_dims.insert(dst.clone(), (h, w));
                    }
                    (Layout::Thwc, Layout::Tchw) => {
                        let frames = fixed_batch(src_ty, "@perm", line)?;
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[1], "height"),
                                dim_expr(&src_ty.shape[2], "width"),
                            )
                        });
                        let c = dim_expr(&src_ty.shape[3], "3");
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let perm_fn = match src_ty.dtype {
                            DType::U8 => "rt::perm_thwc_to_tchw_u8",
                            DType::F32 => "rt::perm_thwc_to_tchw",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            perm_fn,
                            src_arg,
                            frames,
                            h,
                            w,
                            c
                        ));
                        reg_dims.insert(dst.clone(), (h, w));
                    }
                    (Layout::Tchw, Layout::Thwc) => {
                        let frames = fixed_batch(src_ty, "@perm", line)?;
                        let c = dim_expr(&src_ty.shape[1], "3");
                        let (h, w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                            (
                                dim_expr(&src_ty.shape[2], "height"),
                                dim_expr(&src_ty.shape[3], "width"),
                            )
                        });
                        let src_arg = use_borrowed(src, &mut rem_uses);
                        let perm_fn = match src_ty.dtype {
                            DType::U8 => "rt::perm_tchw_to_thwc_u8",
                            DType::F32 => "rt::perm_tchw_to_thwc",
                        };
                        out.push_str(&format!(
                            "        let {} = {}({}, {}, {}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            perm_fn,
                            src_arg,
                            frames,
                            c,
                            h,
                            w
                        ));
                        reg_dims.insert(dst.clone(), (h, w));
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!("v0.5.0 emit-rs does not lower @perm {}->{}", from, to),
                        ));
                    }
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Unsq { src, axis } => {
                let dst = inst.dst.as_ref().unwrap();
                let out_ty = expect_tensor_ty(&step.ty, "@unsq", line)?;
                let rank = out_ty.shape.len();
                if *axis != 0 || !matches!(rank, 4 | 5) || out_ty.dtype != DType::F32 {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        format!(
                            "v0.6.0 emit-rs expects @unsq axis 0 producing rank-4 or rank-5 f32 tensor, got {}",
                            out_ty
                        ),
                    ));
                }
                let mut dims = Vec::with_capacity(rank);
                for d in &out_ty.shape {
                    match d {
                        Dim::Fixed(n) => dims.push(n.to_string()),
                        Dim::Sym(sym) => {
                            return Err(Diagnostic::new(
                                "E_CODEGEN_UNSUPPORTED",
                                line,
                                format!(
                                    "@unsq requires statically fixed dimensions before @infer; found symbolic '{}'",
                                    sym
                                ),
                            ));
                        }
                    }
                }
                let src_arg = use_owned(src, &mut rem_uses);
                out.push_str(&format!(
                    "        let {} = Tensor::<{}>::from_data(TensorData::new({}, [{}]), &self.device);\n",
                    binding_name(dst, &total_uses),
                    rank,
                    src_arg,
                    dims.join(", ")
                ));
                burn_tensor_regs.insert(dst.clone());
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Infer { src, .. } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@infer", line)?;
                let src_arg = use_owned(src, &mut rem_uses);
                if burn_tensor_regs.contains(src) {
                    out.push_str(&format!(
                        "        let {} = self.model.forward({});\n",
                        binding_name(dst, &total_uses),
                        src_arg
                    ));
                } else {
                    let rank = src_ty.shape.len();
                    if !matches!(rank, 4 | 5) || src_ty.dtype != DType::F32 {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!(
                                "v0.6.0 emit-rs expects rank-4 or rank-5 f32 tensor into @infer, got {}",
                                src_ty
                            ),
                        ));
                    }
                    let mut dims = Vec::with_capacity(rank);
                    for d in &src_ty.shape {
                        match d {
                            Dim::Fixed(n) => dims.push(n.to_string()),
                            Dim::Sym(sym) => {
                                return Err(Diagnostic::new(
                                    "E_CODEGEN_UNSUPPORTED",
                                    line,
                                    format!(
                                        "@infer requires static dimensions, found symbolic '{}'",
                                        sym
                                    ),
                                ));
                            }
                        }
                    }
                    out.push_str(&format!(
                        "        let {} = self.model.forward(Tensor::<{}>::from_data(TensorData::new({}, [{}]), &self.device));\n",
                        binding_name(dst, &total_uses),
                        rank,
                        src_arg,
                        dims.join(", ")
                    ));
                }
                burn_tensor_regs.insert(dst.clone());
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Sq { src, axis } => {
                let dst = inst.dst.as_ref().unwrap();
                if *axis != 0 {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        "v0.5.0 emit-rs only lowers @sq on axis 0",
                    ));
                }
                let src_arg = use_owned(src, &mut rem_uses);
                out.push_str(&format!(
                    "        let {} = rt::squeeze_nc_to_c({})?;\n",
                    binding_name(dst, &total_uses),
                    src_arg
                ));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Softmax { src, axis } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@softmax", line)?;
                if src_ty.shape.len() == 1 && *axis == 0 {
                    let src_arg = use_borrowed(src, &mut rem_uses);
                    out.push_str(&format!(
                        "        let {} = rt::softmax_1d({})?;\n",
                        binding_name(dst, &total_uses),
                        src_arg
                    ));
                } else if src_ty.shape.len() == 2 && *axis == 1 {
                    let batch = fixed_batch(src_ty, "@softmax", line)?;
                    let classes = match src_ty.shape[1] {
                        Dim::Fixed(c) if c > 0 => c,
                        _ => {
                            return Err(Diagnostic::new(
                                "E_CODEGEN_UNSUPPORTED",
                                line,
                                "batched @softmax requires static class dimension",
                            ))
                        }
                    };
                    if burn_tensor_regs.contains(src) {
                        let owned = use_owned(src, &mut rem_uses);
                        out.push_str(&format!(
                            "        let {} = rt::softmax_nc(&rt::tensor_nc_to_flat({}, {})?, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            owned,
                            batch,
                            batch,
                            classes
                        ));
                    } else {
                        let borrowed = use_borrowed(src, &mut rem_uses);
                        out.push_str(&format!(
                            "        let {} = rt::softmax_nc({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            borrowed,
                            batch,
                            classes
                        ));
                    }
                } else {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        format!("v0.5.0 emit-rs does not lower @softmax axis {} on {}", axis, src_ty),
                    ));
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::L2Norm { src, axis } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@l2_norm", line)?;
                if src_ty.shape.len() == 1 && *axis == 0 {
                    let src_arg = use_borrowed(src, &mut rem_uses);
                    out.push_str(&format!(
                        "        let {} = rt::l2_norm_1d({})?;\n",
                        binding_name(dst, &total_uses),
                        src_arg
                    ));
                } else if src_ty.shape.len() == 2 && *axis == 1 {
                    let batch = fixed_batch(src_ty, "@l2_norm", line)?;
                    let dim = match src_ty.shape[1] {
                        Dim::Fixed(d) if d > 0 => d,
                        _ => {
                            return Err(Diagnostic::new(
                                "E_CODEGEN_UNSUPPORTED",
                                line,
                                "batched @l2_norm requires static embedding dimension",
                            ))
                        }
                    };
                    if burn_tensor_regs.contains(src) {
                        let owned = use_owned(src, &mut rem_uses);
                        out.push_str(&format!(
                            "        let {} = rt::l2_norm_nc(&rt::tensor_nc_to_flat({}, {})?, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            owned,
                            batch,
                            batch,
                            dim
                        ));
                    } else {
                        let borrowed = use_borrowed(src, &mut rem_uses);
                        out.push_str(&format!(
                            "        let {} = rt::l2_norm_nc({}, {}, {})?;\n",
                            binding_name(dst, &total_uses),
                            borrowed,
                            batch,
                            dim
                        ));
                    }
                } else {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        format!("v0.5.0 emit-rs does not lower @l2_norm axis {} on {}", axis, src_ty),
                    ));
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::TopK { src, k } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@topk", line)?;
                let src_arg = use_borrowed(src, &mut rem_uses);
                if src_ty.shape.len() == 1 {
                    out.push_str(&format!(
                        "        let {} = rt::topk({}, {})?;\n",
                        binding_name(dst, &total_uses),
                        src_arg,
                        k
                    ));
                } else if src_ty.shape.len() == 2 {
                    let batch = fixed_batch(src_ty, "@topk", line)?;
                    let classes = match src_ty.shape[1] {
                        Dim::Fixed(c) if c > 0 => c,
                        _ => {
                            return Err(Diagnostic::new(
                                "E_CODEGEN_UNSUPPORTED",
                                line,
                                "batched @topk requires static class dimension",
                            ))
                        }
                    };
                    out.push_str(&format!(
                        "        let {} = rt::topk_nc({}, {}, {}, {})?;\n",
                        binding_name(dst, &total_uses),
                        src_arg,
                        batch,
                        classes,
                        k
                    ));
                } else {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        format!("v0.5.0 emit-rs does not lower @topk on {}", src_ty),
                    ));
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Sanitize { src, policy_id } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = &reg_types[src];
                let src_arg = use_owned(src, &mut rem_uses);
                if let Some((k, classes)) = parse_topk_bounds_policy(policy_id) {
                    if !matches!(src_ty, ValueType::List { elem, len } if elem == "Prediction" && *len == k)
                    {
                        return Err(Diagnostic::new(
                            "E_BAD_SANITIZER",
                            line,
                            format!(
                                "sanitizer '{}' expects List[Prediction,{}], got {}",
                                policy_id, k, src_ty
                            ),
                        ));
                    }
                    out.push_str(&format!(
                        "        let {} = rt::sanitize_topk_bounds({}, {}, {})?;\n",
                        binding_name(dst, &total_uses),
                        src_arg,
                        k,
                        classes
                    ));
                } else if let Some((n, k, classes)) = parse_topk_bounds_batch_policy(policy_id) {
                    if !matches!(src_ty, ValueType::BatchList { elem, batch, len } if elem == "Prediction" && *batch == n && *len == k)
                    {
                        return Err(Diagnostic::new(
                            "E_BAD_SANITIZER",
                            line,
                            format!(
                                "sanitizer '{}' expects BatchList[Prediction,{},{}], got {}",
                                policy_id, n, k, src_ty
                            ),
                        ));
                    }
                    out.push_str(&format!(
                        "        let {} = rt::sanitize_topk_bounds_batch({}, {}, {}, {})?;\n",
                        binding_name(dst, &total_uses),
                        src_arg,
                        n,
                        k,
                        classes
                    ));
                } else if let Some(dim) = parse_finite_vec_policy(policy_id) {
                    let valid = matches!(
                        src_ty,
                        ValueType::Tensor(t)
                            if t.dtype == DType::F32
                                && t.domain == Domain::Embed
                                && t.shape.len() == 1
                                && t.shape[0] == Dim::Fixed(dim)
                    );
                    if !valid {
                        return Err(Diagnostic::new(
                            "E_BAD_SANITIZER",
                            line,
                            format!(
                                "sanitizer '{}' expects f32[{}]:C:Embed, got {}",
                                policy_id, dim, src_ty
                            ),
                        ));
                    }
                    out.push_str(&format!(
                        "        let {} = rt::sanitize_finite_vec({}, {})?;\n",
                        binding_name(dst, &total_uses),
                        src_arg,
                        dim
                    ));
                } else if let Some((n, dim)) = parse_finite_vec_batch_policy(policy_id) {
                    let valid = matches!(
                        src_ty,
                        ValueType::Tensor(t)
                            if t.dtype == DType::F32
                                && t.domain == Domain::Embed
                                && t.shape.len() == 2
                                && t.shape[0] == Dim::Fixed(n)
                                && t.shape[1] == Dim::Fixed(dim)
                    );
                    if !valid {
                        return Err(Diagnostic::new(
                            "E_BAD_SANITIZER",
                            line,
                            format!(
                                "sanitizer '{}' expects f32[{},{}]:NC:Embed, got {}",
                                policy_id, n, dim, src_ty
                            ),
                        ));
                    }
                    let total_len = n.checked_mul(dim).ok_or_else(|| {
                        Diagnostic::new("E_BAD_SANITIZER", line, "finite_vec_batch size overflow")
                    })?;
                    out.push_str(&format!(
                        "        let {} = rt::sanitize_finite_vec({}, {})?;\n",
                        binding_name(dst, &total_uses),
                        src_arg,
                        total_len
                    ));
                } else {
                    return Err(Diagnostic::new(
                        "E_BAD_SANITIZER",
                        line,
                        format!(
                            "codegen cannot lower sanitizer policy '{}'; expected topk_bounds, topk_bounds_batch, finite_vec, or finite_vec_batch",
                            policy_id
                        ),
                    ));
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Emit { src, .. } => {
                if emitted_return {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        "v0.5.0 emit-rs supports exactly one @emit terminator",
                    ));
                }
                emitted_return = true;
                let src_arg = use_owned(src, &mut rem_uses);
                out.push_str(&format!("        Ok({})\n", src_arg));
            }
        }
    }

    if !emitted_return {
        return Err(Diagnostic::new(
            "E_NO_EMIT",
            0,
            "program never emits a value to any host sink capability",
        ));
    }

    out.push_str("    }\n");

    // Complementary reusable-session heterogeneous `run_batch` on single-image pipelines:
    // reuses already-loaded model weights across variable-(H_i, W_i) raw pixel buffers
    // supplied by the host (no image codecs in core).
    if !out_kind.is_static_batch() && video_in.is_none() {
        out.push_str(&format!(
            r#"
    /// Runs heterogeneous variable-size raw pixel buffers through this reusable session
    /// without reloading model weights. Host supplies decoded raw pixel buffers (no codecs in core).
    pub fn run_batch(
        &self,
        items: &[(&[u8], usize, usize)],
    ) -> Result<Vec<Vec<{ret_elem}>>, PipelineError> {{
        let mut results = Vec::with_capacity(items.len());
        for &(pixels, height, width) in items {{
            results.push(self.run(pixels, height, width)?);
        }}
        Ok(results)
    }}
"#
        ));
    }

    out.push_str("}\n");

    if let Some(vspec) = video_in {
        let cap_frames = vspec.frames;
        let cap_ch = vspec.channels;
        out.push_str(&format!(
            r#"
/// Stateful bounded `{cap_frames}`-frame ring-buffer stream session for this video pipeline.
/// Host supplies decoded raw pixel frames (no video codecs in core). Validates incoming frame
/// byte length and locked `(height, width)` before mutating state; delegates each assembled
/// chronological `T`-frame window directly to `ZirPipeline::run` for bit-exact clip parity.
pub struct ZirVideoStream {{
    pipeline: ZirPipeline,
    ring: rt::FrameRingBuffer,
}}

impl ZirVideoStream {{
    pub fn from_weights(weight_bytes: &[u8], frame_stride: usize) -> Result<Self, PipelineError> {{
        let pipeline = ZirPipeline::from_weights(weight_bytes)?;
        let ring = rt::FrameRingBuffer::new({cap_frames}, {cap_ch}, frame_stride)?;
        Ok(Self {{ pipeline, ring }})
    }}

    pub fn push_frame(
        &mut self,
        frame_u8: &[u8],
        height: usize,
        width: usize,
    ) -> Result<Option<Vec<{ret_elem}>>, PipelineError> {{
        if let Some(clip_u8) = self.ring.push_frame(frame_u8, height, width)? {{
            let out = self.pipeline.run(&clip_u8, height, width)?;
            Ok(Some(out))
        }} else {{
            Ok(None)
        }}
    }}

    pub fn reset(&mut self) {{
        self.ring.reset();
    }}

    pub fn buffered_frames(&self) -> usize {{
        self.ring.buffered_frames()
    }}

    pub fn is_ready(&self) -> bool {{
        self.ring.is_ready()
    }}

    pub fn frame_stride(&self) -> usize {{
        self.ring.frame_stride()
    }}

    pub fn capacity(&self) -> usize {{
        self.ring.capacity()
    }}
}}
"#
        ));
    }

    Ok(out)
}
