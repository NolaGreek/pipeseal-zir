use crate::checker::CheckedProgram;
use crate::ir::{Op, Program};
use crate::kernels::validate_topk_policy_params;
use crate::manifest::{CapKind, CapSpec, HostManifest};
use crate::types::{Color, DType, Diagnostic, Dim, Layout, TensorType, ValueType};
use std::collections::BTreeMap;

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
            | Op::ScaleU8 { src }
            | Op::Norm { src, .. }
            | Op::Perm { src, .. }
            | Op::Unsq { src, .. }
            | Op::Infer { src, .. }
            | Op::Sq { src, .. }
            | Op::Softmax { src, .. }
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
    let rem = rem_uses.get_mut(reg).map(|c| {
        *c = c.saturating_sub(1);
        *c
    }).unwrap_or(0);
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

fn expect_tensor_ty<'a>(ty: &'a ValueType, op_name: &str, line: usize) -> Result<&'a TensorType, Diagnostic> {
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

/// Emits deterministic, `#![no_std]` + `alloc` Rust targeting Burn 0.22 (`Device::flex()`,
/// `Model::from_bytes`, `Tensor::<4>::from_data`) plus a real non-panicking runtime
/// `@sanitize` bounds guard (`rt::sanitize_topk_bounds`).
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
                "v0.4.1 emit-rs supports single-input, single-onnx, single-sink pipelines (got {} input, {} onnx, {} sink)",
                input_caps.len(),
                onnx_caps.len(),
                sink_caps.len()
            ),
        ));
    }

    let mut out = String::new();
    out.push_str("// AUTO-GENERATED BY pipeseal-zir v0.4.1 (`zir emit-rs`)\n");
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
    out.push_str("use crate::rt::{self, PipelineError, Prediction};\n\n");

    out.push_str("pub struct ZirPipeline {\n");
    out.push_str("    device: Device,\n");
    out.push_str("    model: Model,\n");
    out.push_str("}\n\n");

    out.push_str("impl ZirPipeline {\n");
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
    out.push_str("    ) -> Result<Vec<Prediction>, PipelineError> {\n");

    let total_uses = count_reg_uses(prog);
    let mut rem_uses = total_uses.clone();
    let mut reg_types: BTreeMap<String, ValueType> = BTreeMap::new();
    let mut reg_dims: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut emitted_return = false;

    for (inst, step) in prog.instructions.iter().zip(checked.steps.iter()) {
        let line = inst.line;
        match &inst.op {
            Op::Read { .. } => {
                let dst = inst.dst.as_ref().unwrap();
                let out_t = expect_tensor_ty(&step.ty, "@read", line)?;
                let (h_e, w_e, ch_opt) = match out_t.layout {
                    Layout::Hwc if out_t.shape.len() == 3 => (
                        dim_expr(&out_t.shape[0], "height"),
                        dim_expr(&out_t.shape[1], "width"),
                        match out_t.shape[2] {
                            Dim::Fixed(c) => Some(c),
                            Dim::Sym(_) => None,
                        },
                    ),
                    Layout::Chw if out_t.shape.len() == 3 => (
                        dim_expr(&out_t.shape[1], "height"),
                        dim_expr(&out_t.shape[2], "width"),
                        match out_t.shape[0] {
                            Dim::Fixed(c) => Some(c),
                            Dim::Sym(_) => None,
                        },
                    ),
                    _ => ("height".to_string(), "width".to_string(), Some(3)),
                };
                if out_t.color == Color::Rgb && out_t.layout == Layout::Hwc && ch_opt == Some(3) {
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
                let (in_h, in_w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                    (
                        dim_expr(&src_ty.shape[0], "height"),
                        dim_expr(&src_ty.shape[1], "width"),
                    )
                });
                let src_arg = use_borrowed(src, &mut rem_uses);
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
                reg_dims.insert(dst.clone(), (height.to_string(), width.to_string()));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::CenterCrop { src, height, width } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_ty = expect_tensor_ty(&reg_types[src], "@center_crop", line)?;
                let (in_h, in_w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                    (
                        dim_expr(&src_ty.shape[0], "height"),
                        dim_expr(&src_ty.shape[1], "width"),
                    )
                });
                let ch = dim_expr(&src_ty.shape[2], "3");
                let src_arg = use_borrowed(src, &mut rem_uses);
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
                let (in_h, in_w) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                    (
                        dim_expr(&src_ty.shape[0], "height"),
                        dim_expr(&src_ty.shape[1], "width"),
                    )
                });
                let ch = dim_expr(&src_ty.shape[2], "3");
                let src_arg = use_borrowed(src, &mut rem_uses);
                out.push_str(&format!(
                    "        let {} = rt::pad_hwc_u8({}, {}, {}, {}, {}, {}, {}, {}, {})?;\n",
                    binding_name(dst, &total_uses),
                    src_arg,
                    in_h,
                    in_w,
                    ch,
                    top,
                    bottom,
                    left,
                    right,
                    value
                ));
                let out_ty = expect_tensor_ty(&step.ty, "@pad", line)?;
                let out_h = match &out_ty.shape[0] {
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
                let out_w = match &out_ty.shape[1] {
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
                let (h_e, w_e) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                    match src_ty.layout {
                        Layout::Chw => (
                            dim_expr(&src_ty.shape[1], "height"),
                            dim_expr(&src_ty.shape[2], "width"),
                        ),
                        _ => (
                            dim_expr(&src_ty.shape[0], "height"),
                            dim_expr(&src_ty.shape[1], "width"),
                        ),
                    }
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
                    _ => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!(
                                "v0.4.1 emit-rs does not lower @grayscale on {}:{}",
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
                let (h_e, w_e) = reg_dims.get(src).cloned().unwrap_or_else(|| {
                    match src_ty.layout {
                        Layout::Chw => (
                            dim_expr(&src_ty.shape[1], "height"),
                            dim_expr(&src_ty.shape[2], "width"),
                        ),
                        _ => (
                            dim_expr(&src_ty.shape[0], "height"),
                            dim_expr(&src_ty.shape[1], "width"),
                        ),
                    }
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
                    _ => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!(
                                "v0.4.1 emit-rs does not lower @swap_channels on {}:{}",
                                src_ty.layout, src_ty.dtype
                            ),
                        ));
                    }
                }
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
                        "v0.4.1 emit-rs supports 1-channel (Gray) and 3-channel (RGB/BGR) @norm",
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
                    other => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!("v0.4.1 emit-rs does not lower @norm on layout {}", other),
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
                    _ => {
                        return Err(Diagnostic::new(
                            "E_CODEGEN_UNSUPPORTED",
                            line,
                            format!("v0.4.1 emit-rs does not lower @perm {}->{}", from, to),
                        ));
                    }
                }
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Unsq { src, axis } => {
                let dst = inst.dst.as_ref().unwrap();
                let out_ty = expect_tensor_ty(&step.ty, "@unsq", line)?;
                if *axis != 0 || out_ty.shape.len() != 4 || out_ty.dtype != DType::F32 {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        format!(
                            "v0.4.1 emit-rs expects @unsq axis 0 producing rank-4 f32 tensor, got {}",
                            out_ty
                        ),
                    ));
                }
                let mut dims = Vec::with_capacity(4);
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
                    "        let {} = Tensor::<4>::from_data(TensorData::new({}, [{}]), &self.device);\n",
                    binding_name(dst, &total_uses),
                    src_arg,
                    dims.join(", ")
                ));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Infer { src, .. } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_arg = use_owned(src, &mut rem_uses);
                out.push_str(&format!(
                    "        let {} = self.model.forward({});\n",
                    binding_name(dst, &total_uses),
                    src_arg
                ));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Sq { src, axis } => {
                let dst = inst.dst.as_ref().unwrap();
                if *axis != 0 {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        "v0.4.1 emit-rs only lowers @sq on axis 0",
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
            Op::Softmax { src, .. } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_arg = use_borrowed(src, &mut rem_uses);
                out.push_str(&format!(
                    "        let {} = rt::softmax_1d({})?;\n",
                    binding_name(dst, &total_uses),
                    src_arg
                ));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::TopK { src, k } => {
                let dst = inst.dst.as_ref().unwrap();
                let src_arg = use_borrowed(src, &mut rem_uses);
                out.push_str(&format!(
                    "        let {} = rt::topk({}, {})?;\n",
                    binding_name(dst, &total_uses),
                    src_arg,
                    k
                ));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Sanitize { src, policy_id } => {
                let dst = inst.dst.as_ref().unwrap();
                let (k, classes) = parse_topk_bounds_policy(policy_id).ok_or_else(|| {
                    Diagnostic::new(
                        "E_BAD_SANITIZER",
                        line,
                        format!(
                            "codegen cannot lower sanitizer policy '{}'; expected 'topk_bounds(k=K,classes=C)' with 0 < K <= C",
                            policy_id
                        ),
                    )
                })?;
                let src_arg = use_owned(src, &mut rem_uses);
                out.push_str(&format!(
                    "        let {} = rt::sanitize_topk_bounds({}, {}, {})?;\n",
                    binding_name(dst, &total_uses),
                    src_arg,
                    k,
                    classes
                ));
                reg_types.insert(dst.clone(), step.ty.clone());
            }
            Op::Emit { src, .. } => {
                if emitted_return {
                    return Err(Diagnostic::new(
                        "E_CODEGEN_UNSUPPORTED",
                        line,
                        "v0.4.1 emit-rs supports exactly one @emit terminator",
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
    out.push_str("}\n");

    Ok(out)
}
