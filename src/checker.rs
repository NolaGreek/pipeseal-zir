use crate::ir::{Op, Program};
use crate::kernels::{transition_batch_softmax, transition_grayscale, transition_l2_norm, transition_swap_channels, transition_unsq_axis0, DomainTag};
use crate::manifest::{CapKind, CapSpec, HostManifest, RequireTaint};
use crate::types::{Color, DType, Diagnostic, Dim, Domain, Layout, Taint, TensorType, ValueType};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct CapUsage {
    pub cap_id: String,
    pub manifest_name: String,
    pub kind: CapKind,
    pub used: usize,
    pub max_uses: usize,
}

#[derive(Debug, Clone)]
pub struct RegState {
    pub ty: ValueType,
    pub taint: Taint,
    pub sanitized_by: Option<String>,
    pub defined_line: usize,
}

#[derive(Debug, Clone)]
pub struct CheckedStep {
    pub line: usize,
    pub label: String,
    pub ty: ValueType,
    pub taint: Taint,
}

#[derive(Debug, Clone)]
pub struct CheckedProgram {
    pub cap_usage: Vec<CapUsage>,
    pub steps: Vec<CheckedStep>,
}

struct LiveCap {
    manifest_name: String,
    spec: CapSpec,
    used: usize,
}

fn consume_cap<'a>(
    caps: &'a mut BTreeMap<String, LiveCap>,
    cap_id: &str,
    expected: CapKind,
    line: usize,
) -> Result<&'a CapSpec, Diagnostic> {
    let entry = caps.get_mut(cap_id).ok_or_else(|| {
        Diagnostic::new(
            "E_CAP_MISSING",
            line,
            format!("undeclared capability identifier '{}'", cap_id),
        )
        .with_help("bind a host-granted capability in the header via 'use $id: cap.name'")
    })?;

    if entry.spec.kind() != expected {
        return Err(Diagnostic::new(
            "E_CAP_KIND",
            line,
            format!(
                "capability '{}' ({}) has kind '{}', expected '{}'",
                cap_id,
                entry.manifest_name,
                entry.spec.kind().as_str(),
                expected.as_str()
            ),
        ));
    }

    let max_uses = entry.spec.max_uses();
    if entry.used >= max_uses {
        return Err(Diagnostic::new(
            "E_CAP_EXHAUSTED",
            line,
            format!(
                "capability '{}' ({}) exceeded host budget (max_uses = {})",
                cap_id, entry.manifest_name, max_uses
            ),
        ));
    }

    entry.used += 1;
    Ok(&entry.spec)
}

fn get_reg<'a>(
    regs: &'a BTreeMap<String, RegState>,
    reg_id: &str,
    line: usize,
) -> Result<&'a RegState, Diagnostic> {
    regs.get(reg_id).ok_or_else(|| {
        Diagnostic::new(
            "E_REG_UNDEF",
            line,
            format!("SSA register '{}' used before definition", reg_id),
        )
    })
}

fn expect_tensor<'a>(
    reg_id: &str,
    state: &'a RegState,
    op_name: &str,
    line: usize,
) -> Result<&'a TensorType, Diagnostic> {
    match &state.ty {
        ValueType::Tensor(t) => Ok(t),
        other => Err(Diagnostic::new(
            "E_TYPE_MISMATCH",
            line,
            format!(
                "{} expects a tensor input, but '{}' has type {}",
                op_name, reg_id, other
            ),
        )),
    }
}

pub fn check_program(
    prog: &Program,
    manifest: &HostManifest,
) -> Result<CheckedProgram, Diagnostic> {
    let mut caps: BTreeMap<String, LiveCap> = BTreeMap::new();
    let mut cap_order: Vec<String> = Vec::new();

    for u in &prog.uses {
        if caps.contains_key(&u.cap_id) {
            return Err(Diagnostic::new(
                "E_CAP_DUP",
                u.line,
                format!("capability identifier '{}' is already bound", u.cap_id),
            ));
        }
        let spec = manifest.caps.get(&u.manifest_name).ok_or_else(|| {
            Diagnostic::new(
                "E_CAP_DENIED",
                u.line,
                format!(
                    "capability '{}' is not granted by the host manifest",
                    u.manifest_name
                ),
            )
            .with_help("only capabilities declared in the host policy manifest may be referenced")
        })?;
        caps.insert(
            u.cap_id.clone(),
            LiveCap {
                manifest_name: u.manifest_name.clone(),
                spec: spec.clone(),
                used: 0,
            },
        );
        cap_order.push(u.cap_id.clone());
    }

    let mut regs: BTreeMap<String, RegState> = BTreeMap::new();
    let mut steps: Vec<CheckedStep> = Vec::new();
    let mut emit_count: usize = 0;

    for inst in &prog.instructions {
        let line = inst.line;

        if let Some(dst) = &inst.dst {
            if let Some(prev) = regs.get(dst) {
                return Err(Diagnostic::new(
                    "E_SSA_REDEF",
                    line,
                    format!(
                        "SSA register '{}' is already defined on line {}",
                        dst, prev.defined_line
                    ),
                ));
            }
        }

        match &inst.op {
            Op::Read { cap_id } => {
                let spec = consume_cap(&mut caps, cap_id, CapKind::Input, line)?;
                let (out_ty, taint) = match spec {
                    CapSpec::Input {
                        out_ty, taint_out, ..
                    } => (out_ty.clone(), *taint_out),
                    _ => unreachable!(),
                };
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @read {}", dst, cap_id),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Resize {
                src,
                height,
                width,
                profile,
            } => {
                if profile != "pil12" {
                    return Err(Diagnostic::new(
                        "E_BAD_ARG",
                        line,
                        format!("unsupported resize profile '{}'; expected 'pil12'", profile),
                    ));
                }
                if *height == 0 || *width == 0 {
                    return Err(Diagnostic::new(
                        "E_BAD_ARG",
                        line,
                        "resize height and width must be greater than 0",
                    ));
                }
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@resize", line)?;
                let out_shape = match t.layout {
                    Layout::Hwc if t.shape.len() == 3 => {
                        vec![Dim::Fixed(*height), Dim::Fixed(*width), t.shape[2].clone()]
                    }
                    Layout::Nhwc | Layout::Thwc if t.shape.len() == 4 => {
                        match t.shape[0] {
                            Dim::Fixed(n) if n > 0 => vec![
                                Dim::Fixed(n),
                                Dim::Fixed(*height),
                                Dim::Fixed(*width),
                                t.shape[3].clone(),
                            ],
                            _ => {
                                return Err(Diagnostic::new(
                                    "E_BAD_ARG",
                                    line,
                                    "@resize on NHWC/THWC requires a static leading dimension > 0",
                                ))
                            }
                        }
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            "E_TYPE_MISMATCH",
                            line,
                            format!(
                                "@resize(pil12) requires u8 HWC, NHWC, or THWC (RGB|BGR|Gray):U255, got {}",
                                t
                            ),
                        ))
                    }
                };
                if t.dtype != DType::U8
                    || !matches!(t.color, Color::Rgb | Color::Bgr | Color::Gray)
                    || t.domain != Domain::U255
                {
                    return Err(Diagnostic::new(
                        "E_TYPE_MISMATCH",
                        line,
                        format!(
                            "@resize(pil12) requires u8 HWC or NHWC (RGB|BGR|Gray):U255, got {}",
                            t
                        ),
                    ));
                }
                let out_ty = ValueType::Tensor(TensorType {
                    dtype: DType::U8,
                    shape: out_shape,
                    layout: t.layout,
                    color: t.color,
                    domain: Domain::U255,
                });
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @resize {} {} {} {}", dst, src, height, width, profile),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::CenterCrop { src, height, width } => {
                if *height == 0 || *width == 0 {
                    return Err(Diagnostic::new(
                        "E_BAD_ARG",
                        line,
                        "@center_crop height and width must be greater than 0",
                    ));
                }
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@center_crop", line)?;
                let valid_dtype_domain = matches!(
                    (t.dtype, &t.domain),
                    (DType::U8, Domain::U255)
                        | (DType::F32, Domain::Unit)
                        | (DType::F32, Domain::Norm { .. })
                );
                let (h_ax, w_ax) = match t.layout {
                    Layout::Hwc if t.shape.len() == 3 => (0, 1),
                    Layout::Nhwc | Layout::Thwc if t.shape.len() == 4 => {
                        if !matches!(t.shape[0], Dim::Fixed(n) if n > 0) {
                            return Err(Diagnostic::new(
                                "E_BAD_ARG",
                                line,
                                "@center_crop on NHWC/THWC requires a static leading dimension > 0",
                            ));
                        }
                        (1, 2)
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            "E_TYPE_MISMATCH",
                            line,
                            format!(
                                "@center_crop requires HWC or NHWC (RGB|BGR|Gray) tensor in u8:U255 or f32:(Unit|Norm), got {}",
                                t
                            ),
                        ))
                    }
                };
                if !matches!(t.color, Color::Rgb | Color::Bgr | Color::Gray) || !valid_dtype_domain
                {
                    return Err(Diagnostic::new(
                        "E_TYPE_MISMATCH",
                        line,
                        format!(
                            "@center_crop requires HWC or NHWC (RGB|BGR|Gray) tensor in u8:U255 or f32:(Unit|Norm), got {}",
                            t
                        ),
                    ));
                }
                if let Dim::Fixed(in_h) = t.shape[h_ax] {
                    if *height > in_h {
                        return Err(Diagnostic::new(
                            "E_BAD_ARG",
                            line,
                            format!(
                                "@center_crop height {} exceeds static input height {}",
                                height, in_h
                            ),
                        ));
                    }
                }
                if let Dim::Fixed(in_w) = t.shape[w_ax] {
                    if *width > in_w {
                        return Err(Diagnostic::new(
                            "E_BAD_ARG",
                            line,
                            format!(
                                "@center_crop width {} exceeds static input width {}",
                                width, in_w
                            ),
                        ));
                    }
                }
                let mut next = t.clone();
                next.shape[h_ax] = Dim::Fixed(*height);
                next.shape[w_ax] = Dim::Fixed(*width);
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @center_crop {} {} {}", dst, src, height, width),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Pad {
                src,
                top,
                bottom,
                left,
                right,
                value,
            } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@pad", line)?;
                if t.dtype != DType::U8 || t.domain != Domain::U255 {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_MISMATCH",
                        line,
                        format!("@pad requires u8 tensor in U255 domain, got {}", t),
                    ));
                }
                let (h_ax, w_ax) = match t.layout {
                    Layout::Hwc if t.shape.len() == 3 => (0, 1),
                    Layout::Nhwc | Layout::Thwc if t.shape.len() == 4 => {
                        if !matches!(t.shape[0], Dim::Fixed(n) if n > 0) {
                            return Err(Diagnostic::new(
                                "E_BAD_ARG",
                                line,
                                "@pad on NHWC/THWC requires a static leading dimension > 0",
                            ));
                        }
                        (1, 2)
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            "E_TYPE_MISMATCH",
                            line,
                            format!("@pad requires u8 HWC or NHWC (RGB|BGR|Gray):U255, got {}", t),
                        ))
                    }
                };
                if !matches!(t.color, Color::Rgb | Color::Bgr | Color::Gray) {
                    return Err(Diagnostic::new(
                        "E_TYPE_MISMATCH",
                        line,
                        format!("@pad requires u8 HWC or NHWC (RGB|BGR|Gray):U255, got {}", t),
                    ));
                }
                let pad_h = top.checked_add(*bottom).ok_or_else(|| {
                    Diagnostic::new("E_BAD_ARG", line, "@pad top + bottom overflows usize")
                })?;
                let pad_w = left.checked_add(*right).ok_or_else(|| {
                    Diagnostic::new("E_BAD_ARG", line, "@pad left + right overflows usize")
                })?;
                let new_h = match &t.shape[h_ax] {
                    Dim::Fixed(h) => {
                        let sum = h.checked_add(pad_h).ok_or_else(|| {
                            Diagnostic::new(
                                "E_BAD_ARG",
                                line,
                                "@pad output height overflows usize",
                            )
                        })?;
                        Dim::Fixed(sum)
                    }
                    Dim::Sym(s) => Dim::Sym(s.clone()),
                };
                let new_w = match &t.shape[w_ax] {
                    Dim::Fixed(w) => {
                        let sum = w.checked_add(pad_w).ok_or_else(|| {
                            Diagnostic::new(
                                "E_BAD_ARG",
                                line,
                                "@pad output width overflows usize",
                            )
                        })?;
                        Dim::Fixed(sum)
                    }
                    Dim::Sym(s) => Dim::Sym(s.clone()),
                };
                let mut next = t.clone();
                next.shape[h_ax] = new_h;
                next.shape[w_ax] = new_w;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!(
                        "{} = @pad {} {} {} {} {} {}",
                        dst, src, top, bottom, left, right, value
                    ),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Grayscale { src } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@grayscale", line)?;
                if t.dtype != DType::U8 || t.domain != Domain::U255 {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_MISMATCH",
                        line,
                        format!("@grayscale requires u8 tensor in U255 domain, got {}", t),
                    ));
                }
                let valid_layout = match t.layout {
                    Layout::Hwc | Layout::Chw => t.shape.len() == 3,
                    Layout::Nhwc | Layout::Nchw | Layout::Thwc | Layout::Tchw => {
                        t.shape.len() == 4 && matches!(t.shape[0], Dim::Fixed(n) if n > 0)
                    }
                    _ => false,
                };
                if !valid_layout {
                    return Err(Diagnostic::new(
                        "E_LAYOUT_MISMATCH",
                        line,
                        format!(
                            "@grayscale requires HWC/CHW or static-batch NHWC/NCHW tensor, got {}",
                            t
                        ),
                    ));
                }
                let out_color =
                    transition_grayscale(t.color, DomainTag::of(&t.domain)).ok_or_else(|| {
                        Diagnostic::new(
                            "E_COLOR_MISMATCH",
                            line,
                            format!("@grayscale requires RGB or BGR input, got color {}", t.color),
                        )
                    })?;
                let ch_ax = t.layout.channel_axis().unwrap();
                if t.shape[ch_ax] != Dim::Fixed(3) {
                    return Err(Diagnostic::new(
                        "E_TYPE_MISMATCH",
                        line,
                        format!("@grayscale requires 3 channels on axis {}, got {}", ch_ax, t),
                    ));
                }
                let mut next = t.clone();
                next.shape[ch_ax] = Dim::Fixed(1);
                next.color = out_color;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @grayscale {}", dst, src),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::SwapChannels { src, from, to } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@swap_channels", line)?;
                let valid_layout = match t.layout {
                    Layout::Hwc | Layout::Chw => t.shape.len() == 3,
                    Layout::Nhwc | Layout::Nchw | Layout::Thwc | Layout::Tchw => {
                        t.shape.len() == 4 && matches!(t.shape[0], Dim::Fixed(n) if n > 0)
                    }
                    _ => false,
                };
                if !valid_layout {
                    return Err(Diagnostic::new(
                        "E_LAYOUT_MISMATCH",
                        line,
                        format!(
                            "@swap_channels requires HWC/CHW or static-batch NHWC/NCHW tensor, got {}",
                            t
                        ),
                    ));
                }
                let valid_dtype_domain = matches!(
                    (t.dtype, &t.domain),
                    (DType::U8, Domain::U255) | (DType::F32, Domain::Unit)
                );
                if !valid_dtype_domain {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_MISMATCH",
                        line,
                        format!(
                            "@swap_channels requires u8:U255 or f32:Unit (Norm is not supported), got {}",
                            t
                        ),
                    ));
                }
                let out_color =
                    transition_swap_channels(t.color, *from, *to, DomainTag::of(&t.domain))
                        .ok_or_else(|| {
                            Diagnostic::new(
                                "E_COLOR_MISMATCH",
                                line,
                                format!(
                                    "@swap_channels {}->{} invalid for input color {} (only RGB<->BGR supported)",
                                    from, to, t.color
                                ),
                            )
                        })?;
                let ch_ax = t.layout.channel_axis().unwrap();
                if t.shape[ch_ax] != Dim::Fixed(3) {
                    return Err(Diagnostic::new(
                        "E_TYPE_MISMATCH",
                        line,
                        format!(
                            "@swap_channels requires 3 channels on axis {}, got {}",
                            ch_ax, t
                        ),
                    ));
                }
                let mut next = t.clone();
                next.color = out_color;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @swap_channels {} {}->{}", dst, src, from, to),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::SampleFrames { src, count } => {
                if *count == 0 {
                    return Err(Diagnostic::new(
                        "E_BAD_ARG",
                        line,
                        "@sample_frames count must be greater than 0",
                    ));
                }
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@sample_frames", line)?;
                let valid_dtype_domain = matches!(
                    (t.dtype, &t.domain),
                    (DType::U8, Domain::U255)
                        | (DType::F32, Domain::Unit)
                        | (DType::F32, Domain::Norm { .. })
                );
                if t.layout != Layout::Thwc
                    || t.shape.len() != 4
                    || !matches!(t.color, Color::Rgb | Color::Bgr | Color::Gray)
                    || !valid_dtype_domain
                {
                    return Err(Diagnostic::new(
                        "E_TYPE_MISMATCH",
                        line,
                        format!(
                            "@sample_frames requires THWC (RGB|BGR|Gray) tensor in u8:U255 or f32:(Unit|Norm), got {}",
                            t
                        ),
                    ));
                }
                if !matches!(t.shape[0], Dim::Fixed(t_in) if t_in > 0) {
                    return Err(Diagnostic::new(
                        "E_BAD_ARG",
                        line,
                        "@sample_frames requires static input frame count T_in > 0",
                    ));
                }
                let mut next = t.clone();
                next.shape[0] = Dim::Fixed(*count);
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @sample_frames {} {}", dst, src, count),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::ScaleU8 { src } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@scale_u8", line)?;
                if t.dtype != DType::U8 || t.domain != Domain::U255 {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_MISMATCH",
                        line,
                        format!("@scale_u8 requires u8 tensor in U255 domain, got {}", t),
                    ));
                }
                let mut next = t.clone();
                next.dtype = DType::F32;
                next.domain = Domain::Unit;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @scale_u8 {}", dst, src),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Norm { src, mean, std } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@norm", line)?;
                if t.dtype != DType::F32 || t.domain != Domain::Unit {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_MISMATCH",
                        line,
                        format!(
                            "@norm requires f32 tensor in Unit domain, got {}",
                            t
                        ),
                    )
                    .with_help("insert @scale_u8 before @norm to scale u8[0..255] into f32 Unit"));
                }
                if mean.len() != std.len() || mean.is_empty() {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_BAD_STD",
                        line,
                        "@norm mean and std tuples must be non-empty and have equal length",
                    ));
                }
                if std.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_BAD_STD",
                        line,
                        "@norm std values must be strictly greater than 0.0",
                    ));
                }
                if let Some(ch_ax) = t.layout.channel_axis() {
                    if let Some(Dim::Fixed(ch)) = t.shape.get(ch_ax) {
                        if *ch != mean.len() {
                            return Err(Diagnostic::new(
                                "E_TYPE_MISMATCH",
                                line,
                                format!(
                                    "@norm expected {} channel parameters to match shape {}, got {}",
                                    ch,
                                    t,
                                    mean.len()
                                ),
                            ));
                        }
                    }
                }
                let mut next = t.clone();
                next.domain = Domain::Norm {
                    mean: mean.clone(),
                    std: std.clone(),
                };
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @norm {}", dst, src),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Perm { src, from, to } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@perm", line)?;
                if t.layout != *from {
                    return Err(Diagnostic::new(
                        "E_LAYOUT_MISMATCH",
                        line,
                        format!(
                            "@perm expected source layout {}, but '{}' has layout {}",
                            from, src, t.layout
                        ),
                    ));
                }
                let new_shape = match (from, to) {
                    (Layout::Hwc, Layout::Chw) if t.shape.len() == 3 => {
                        vec![t.shape[2].clone(), t.shape[0].clone(), t.shape[1].clone()]
                    }
                    (Layout::Chw, Layout::Hwc) if t.shape.len() == 3 => {
                        vec![t.shape[1].clone(), t.shape[2].clone(), t.shape[0].clone()]
                    }
                    (Layout::Nhwc, Layout::Nchw) if t.shape.len() == 4 => vec![
                        t.shape[0].clone(),
                        t.shape[3].clone(),
                        t.shape[1].clone(),
                        t.shape[2].clone(),
                    ],
                    (Layout::Nchw, Layout::Nhwc) if t.shape.len() == 4 => vec![
                        t.shape[0].clone(),
                        t.shape[2].clone(),
                        t.shape[3].clone(),
                        t.shape[1].clone(),
                    ],
                    (Layout::Thwc, Layout::Cthw) if t.shape.len() == 4 => vec![
                        t.shape[3].clone(),
                        t.shape[0].clone(),
                        t.shape[1].clone(),
                        t.shape[2].clone(),
                    ],
                    (Layout::Cthw, Layout::Thwc) if t.shape.len() == 4 => vec![
                        t.shape[1].clone(),
                        t.shape[2].clone(),
                        t.shape[3].clone(),
                        t.shape[0].clone(),
                    ],
                    (Layout::Thwc, Layout::Tchw) if t.shape.len() == 4 => vec![
                        t.shape[0].clone(),
                        t.shape[3].clone(),
                        t.shape[1].clone(),
                        t.shape[2].clone(),
                    ],
                    (Layout::Tchw, Layout::Thwc) if t.shape.len() == 4 => vec![
                        t.shape[0].clone(),
                        t.shape[2].clone(),
                        t.shape[3].clone(),
                        t.shape[1].clone(),
                    ],
                    _ => {
                        return Err(Diagnostic::new(
                            "E_LAYOUT_MISMATCH",
                            line,
                            format!("unsupported layout permutation {}->{}", from, to),
                        ))
                    }
                };
                let mut next = t.clone();
                next.shape = new_shape;
                next.layout = *to;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @perm {} {}->{}", dst, src, from, to),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Unsq { src, axis } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@unsq", line)?;
                if *axis > t.shape.len() {
                    return Err(Diagnostic::new(
                        "E_BAD_ARG",
                        line,
                        format!("@unsq axis {} out of bounds for rank {}", axis, t.shape.len()),
                    ));
                }
                let new_layout = if *axis == 0 {
                    transition_unsq_axis0(t.layout).ok_or_else(|| {
                        Diagnostic::new(
                            "E_LAYOUT_MISMATCH",
                            line,
                            format!("unsupported @unsq on layout {} at axis {}", t.layout, axis),
                        )
                    })?
                } else {
                    return Err(Diagnostic::new(
                        "E_LAYOUT_MISMATCH",
                        line,
                        format!("unsupported @unsq on layout {} at axis {}", t.layout, axis),
                    ));
                };
                let mut next = t.clone();
                next.shape.insert(*axis, Dim::Fixed(1));
                next.layout = new_layout;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @unsq {} {}", dst, src, axis),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Infer { cap_id, src } => {
                let prev = get_reg(&regs, src, line)?.clone();
                let spec = consume_cap(&mut caps, cap_id, CapKind::Onnx, line)?;
                let (in_ty, out_ty, path) = match spec {
                    CapSpec::Onnx {
                        in_ty,
                        out_ty,
                        path,
                        ..
                    } => (in_ty.clone(), out_ty.clone(), path.clone()),
                    _ => unreachable!(),
                };
                if prev.ty != in_ty {
                    return Err(Diagnostic::new(
                        "E_MODEL_CONTRACT",
                        line,
                        format!(
                            "model contract mismatch on '{}' ({}): expected {}, got {}",
                            cap_id, path, in_ty, prev.ty
                        ),
                    )
                    .with_help("align layout, shape, and normalization domain (e.g. @perm HWC->CHW + @unsq 0) before @infer"));
                }
                // Conservative information-flow control: model output inherits input taint.
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @infer {} {}", dst, cap_id, src),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Sq { src, axis } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@sq", line)?;
                if *axis >= t.shape.len() || t.shape[*axis] != Dim::Fixed(1) {
                    return Err(Diagnostic::new(
                        "E_BAD_ARG",
                        line,
                        format!("@sq axis {} is not a singleton dimension in {}", axis, t),
                    ));
                }
                let new_layout = match (t.layout, *axis) {
                    (Layout::Nc, 0) => Layout::C,
                    (Layout::Nchw, 0) => Layout::Chw,
                    (Layout::Nhwc, 0) => Layout::Hwc,
                    _ => {
                        return Err(Diagnostic::new(
                            "E_LAYOUT_MISMATCH",
                            line,
                            format!("unsupported @sq on layout {} at axis {}", t.layout, axis),
                        ))
                    }
                };
                let mut next = t.clone();
                next.shape.remove(*axis);
                next.layout = new_layout;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @sq {} {}", dst, src, axis),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Softmax { src, axis } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@softmax", line)?;
                let batch_size = match t.shape.first() {
                    Some(Dim::Fixed(n)) => *n,
                    _ => 0,
                };
                if transition_batch_softmax(
                    t.dtype,
                    DomainTag::of(&t.domain),
                    t.shape.len(),
                    *axis,
                    batch_size,
                )
                .is_none()
                {
                    let help = if t.shape.len() > 1 && t.shape.first() == Some(&Dim::Fixed(1)) {
                        format!(
                            "insert '<reg> = @sq {} 0' before @softmax to remove the batch dimension, then run '@softmax <reg> 0'",
                            src
                        )
                    } else if t.shape.len() == 1 && *axis != 0 {
                        format!(
                            "use axis 0 for rank-1 tensors (e.g. '@softmax {} 0')",
                            src
                        )
                    } else if t.shape.len() == 2 && batch_size > 1 && *axis != 1 {
                        format!(
                            "use axis 1 for batched NC tensors (e.g. '@softmax {} 1')",
                            src
                        )
                    } else {
                        "ensure input is rank-1 f32 Logits (axis 0) or static-batch N>1 rank-2 NC f32 Logits (axis 1)".to_string()
                    };
                    return Err(Diagnostic::new(
                        "E_DOMAIN_MISMATCH",
                        line,
                        format!(
                            "@softmax(axis={}) requires rank-1 f32 Logits (axis=0) or static-batch N>1 NC f32 Logits (axis=1), got {}",
                            axis, t
                        ),
                    )
                    .with_help(help));
                }
                let mut next = t.clone();
                next.domain = Domain::Probs;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @softmax {} {}", dst, src, axis),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::L2Norm { src, axis } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@l2_norm", line)?;
                if transition_l2_norm(t.dtype, DomainTag::of(&t.domain)).is_none() {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_MISMATCH",
                        line,
                        format!(
                            "@l2_norm requires f32 tensor in Logits or Embed domain, got {}",
                            t
                        ),
                    ));
                }
                let valid_shape_axis = match (t.layout, t.shape.len(), *axis) {
                    (Layout::C, 1, 0) => matches!(t.shape[0], Dim::Fixed(d) if d > 0),
                    (Layout::Nc, 2, 1) => {
                        matches!(t.shape[0], Dim::Fixed(n) if n > 0)
                            && matches!(t.shape[1], Dim::Fixed(d) if d > 0)
                    }
                    _ => false,
                };
                if !valid_shape_axis {
                    return Err(Diagnostic::new(
                        "E_LAYOUT_MISMATCH",
                        line,
                        format!(
                            "@l2_norm(axis={}) requires static f32[D]:C (axis=0) or f32[N,D]:NC (axis=1), got {}",
                            axis, t
                        ),
                    ));
                }
                let mut next = t.clone();
                next.domain = Domain::Embed;
                let out_ty = ValueType::Tensor(next);
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @l2_norm {} {}", dst, src, axis),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::TopK { src, k } => {
                let prev = get_reg(&regs, src, line)?;
                let t = expect_tensor(src, prev, "@topk", line)?;
                if *k == 0 {
                    return Err(Diagnostic::new(
                        "E_BAD_ARG",
                        line,
                        "@topk k must be greater than 0",
                    ));
                }
                let out_ty = if t.shape.len() == 1 && t.domain == Domain::Probs {
                    if let Dim::Fixed(n) = t.shape[0] {
                        if *k > n {
                            return Err(Diagnostic::new(
                                "E_BAD_ARG",
                                line,
                                format!("@topk k={} exceeds vector length {}", k, n),
                            ));
                        }
                    }
                    ValueType::List {
                        elem: "Prediction".to_string(),
                        len: *k,
                    }
                } else if t.shape.len() == 2 && t.layout == Layout::Nc && t.domain == Domain::Probs
                {
                    let batch = match t.shape[0] {
                        Dim::Fixed(n) if n > 1 => n,
                        _ => {
                            return Err(Diagnostic::new(
                                "E_DOMAIN_MISMATCH",
                                line,
                                format!(
                                    "@topk on NC requires static batch N > 1 (use @sq 0 for N=1), got {}",
                                    t
                                ),
                            ))
                        }
                    };
                    if let Dim::Fixed(classes) = t.shape[1] {
                        if *k > classes {
                            return Err(Diagnostic::new(
                                "E_BAD_ARG",
                                line,
                                format!("@topk k={} exceeds class count {}", k, classes),
                            ));
                        }
                    }
                    ValueType::BatchList {
                        elem: "Prediction".to_string(),
                        batch,
                        len: *k,
                    }
                } else {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_MISMATCH",
                        line,
                        format!(
                            "@topk requires rank-1 C Probs or static-batch N>1 NC Probs tensor, got {}",
                            t
                        ),
                    ));
                };
                let taint = prev.taint;
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @topk {} {}", dst, src, k),
                    ty: out_ty.clone(),
                    taint,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: out_ty,
                        taint,
                        sanitized_by: None,
                        defined_line: line,
                    },
                );
            }
            Op::Sanitize { src, policy_id } => {
                let prev = get_reg(&regs, src, line)?.clone();
                if !manifest.is_sanitizer_known(policy_id) {
                    return Err(Diagnostic::new(
                        "E_BAD_SANITIZER",
                        line,
                        format!(
                            "sanitizer policy '{}' is not approved by the host manifest",
                            policy_id
                        ),
                    )
                    .with_help(
                        "use only a sanitizer listed in the target sink's allowed_sanitizers policy",
                    ));
                }
                let dst = inst.dst.clone().unwrap();
                steps.push(CheckedStep {
                    line,
                    label: format!("{} = @sanitize {} {}", dst, src, policy_id),
                    ty: prev.ty.clone(),
                    taint: Taint::Clean,
                });
                regs.insert(
                    dst,
                    RegState {
                        ty: prev.ty,
                        taint: Taint::Clean,
                        sanitized_by: Some(policy_id.clone()),
                        defined_line: line,
                    },
                );
            }
            Op::Emit { cap_id, src } => {
                let prev = get_reg(&regs, src, line)?.clone();
                let spec = consume_cap(&mut caps, cap_id, CapKind::Sink, line)?;
                let (in_ty, require_taint, allowed_sanitizers) = match spec {
                    CapSpec::Sink {
                        in_ty,
                        require_taint,
                        allowed_sanitizers,
                        ..
                    } => (in_ty.clone(), *require_taint, allowed_sanitizers.clone()),
                    _ => unreachable!(),
                };
                if prev.ty != in_ty {
                    return Err(Diagnostic::new(
                        "E_TYPE_MISMATCH",
                        line,
                        format!(
                            "sink '{}' expects {}, got {} from '{}'",
                            cap_id, in_ty, prev.ty, src
                        ),
                    ));
                }
                match require_taint {
                    RequireTaint::Clean => {
                        if prev.taint != Taint::Clean {
                            let help = if allowed_sanitizers.is_empty() {
                                format!(
                                    "sink '{}' has no allowed_sanitizers in the host manifest; tainted register '{}' cannot be emitted",
                                    cap_id, src
                                )
                            } else {
                                format!(
                                    "insert '<reg> = @sanitize {} <policy>' before '@emit {} <reg>' (allowed policies: {})",
                                    src,
                                    cap_id,
                                    allowed_sanitizers.join(", ")
                                )
                            };
                            return Err(Diagnostic::new(
                                "E_TAINT_LEAK",
                                line,
                                format!(
                                    "register '{}' is {}; sink '{}' requires Clean",
                                    src, prev.taint, cap_id
                                ),
                            )
                            .with_help(help));
                        }
                        if let Some(pol) = &prev.sanitized_by {
                            if !allowed_sanitizers.iter().any(|p| p == pol) {
                                let help = if allowed_sanitizers.is_empty() {
                                    format!(
                                        "sink '{}' has no allowed_sanitizers in the host manifest",
                                        cap_id
                                    )
                                } else {
                                    format!(
                                        "allowed policies for {}: {}",
                                        cap_id,
                                        allowed_sanitizers.join(", ")
                                    )
                                };
                                return Err(Diagnostic::new(
                                    "E_BAD_SANITIZER",
                                    line,
                                    format!(
                                        "sink '{}' does not allow sanitizer policy '{}'",
                                        cap_id, pol
                                    ),
                                )
                                .with_help(help));
                            }
                        }
                    }
                    RequireTaint::Any => {}
                }
                emit_count += 1;
                steps.push(CheckedStep {
                    line,
                    label: format!("@emit {} {}", cap_id, src),
                    ty: prev.ty,
                    taint: prev.taint,
                });
            }
        }
    }

    if emit_count == 0 {
        return Err(Diagnostic::new(
            "E_NO_EMIT",
            0,
            "program never emits a value to any host sink capability",
        ));
    }

    let cap_usage = cap_order
        .into_iter()
        .map(|cid| {
            let live = caps.remove(&cid).unwrap();
            CapUsage {
                cap_id: cid,
                manifest_name: live.manifest_name,
                kind: live.spec.kind(),
                used: live.used,
                max_uses: live.spec.max_uses(),
            }
        })
        .collect();

    Ok(CheckedProgram { cap_usage, steps })
}
