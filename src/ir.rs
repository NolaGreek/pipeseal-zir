use crate::types::{parse_f32_list, Color, Diagnostic, Layout};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapUse {
    pub cap_id: String,
    pub manifest_name: String,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Read {
        cap_id: String,
    },
    Resize {
        src: String,
        height: usize,
        width: usize,
        profile: String,
    },
    CenterCrop {
        src: String,
        height: usize,
        width: usize,
    },
    Pad {
        src: String,
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
        value: u8,
    },
    Grayscale {
        src: String,
    },
    SwapChannels {
        src: String,
        from: Color,
        to: Color,
    },
    SampleFrames {
        src: String,
        count: usize,
    },
    ScaleU8 {
        src: String,
    },
    Norm {
        src: String,
        mean: Vec<f32>,
        std: Vec<f32>,
    },
    Perm {
        src: String,
        from: Layout,
        to: Layout,
    },
    Unsq {
        src: String,
        axis: usize,
    },
    Infer {
        cap_id: String,
        src: String,
    },
    Sq {
        src: String,
        axis: usize,
    },
    Softmax {
        src: String,
        axis: usize,
    },
    L2Norm {
        src: String,
        axis: usize,
    },
    TopK {
        src: String,
        k: usize,
    },
    Sanitize {
        src: String,
        policy_id: String,
    },
    Emit {
        cap_id: String,
        src: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Instruction {
    pub dst: Option<String>,
    pub op: Op,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub uses: Vec<CapUse>,
    pub instructions: Vec<Instruction>,
}

fn strip_comment(line: &str) -> &str {
    match line.find('#') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

fn valid_ident_tail(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn validate_cap_id(s: &str, line: usize) -> Result<String, Diagnostic> {
    match s.strip_prefix('$') {
        Some(tail) if valid_ident_tail(tail) => Ok(s.to_string()),
        _ => Err(Diagnostic::new(
            "E_SYNTAX",
            line,
            format!("invalid capability identifier '{}'; expected '$name'", s),
        )),
    }
}

fn validate_reg_id(s: &str, line: usize) -> Result<String, Diagnostic> {
    match s.strip_prefix('%') {
        Some(tail) if valid_ident_tail(tail) => Ok(s.to_string()),
        _ => Err(Diagnostic::new(
            "E_SYNTAX",
            line,
            format!("invalid SSA register '{}'; expected '%id'", s),
        )),
    }
}

fn split_args(s: &str, line: usize) -> Result<Vec<String>, Diagnostic> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth: usize = 0;

    for ch in s.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                if depth == 0 {
                    return Err(Diagnostic::new(
                        "E_SYNTAX",
                        line,
                        "unmatched ')' in instruction arguments",
                    ));
                }
                depth -= 1;
                cur.push(ch);
            }
            c if c.is_ascii_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if depth != 0 {
        return Err(Diagnostic::new(
            "E_SYNTAX",
            line,
            "unclosed '(' in instruction arguments",
        ));
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

fn parse_tuple_f32(raw: &str, line: usize) -> Result<Vec<f32>, Diagnostic> {
    let inner = raw
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .ok_or_else(|| {
            Diagnostic::new(
                "E_SYNTAX",
                line,
                format!("expected parenthesized float tuple, got '{}'", raw),
            )
        })?;
    parse_f32_list(inner).map_err(|e| Diagnostic::new("E_SYNTAX", line, e))
}

fn expect_arity(op_name: &str, args: &[String], expected: usize, line: usize) -> Result<(), Diagnostic> {
    if args.len() != expected {
        return Err(Diagnostic::new(
            "E_SYNTAX",
            line,
            format!(
                "{} expects {} argument(s), got {}",
                op_name,
                expected,
                args.len()
            ),
        ));
    }
    Ok(())
}

fn parse_u8(raw: &str, label: &str, line: usize) -> Result<u8, Diagnostic> {
    raw.parse::<u8>().map_err(|_| {
        Diagnostic::new(
            "E_BAD_ARG",
            line,
            format!("invalid {} byte '{}'; expected integer in 0..=255", label, raw),
        )
    })
}

fn parse_usize(raw: &str, label: &str, line: usize) -> Result<usize, Diagnostic> {
    raw.parse::<usize>().map_err(|_| {
        Diagnostic::new(
            "E_SYNTAX",
            line,
            format!("invalid {} integer '{}'", label, raw),
        )
    })
}

fn parse_op(op_name: &str, args: &[String], line: usize) -> Result<Op, Diagnostic> {
    match op_name {
        "@read" => {
            expect_arity(op_name, args, 1, line)?;
            Ok(Op::Read {
                cap_id: validate_cap_id(&args[0], line)?,
            })
        }
        "@resize" => {
            expect_arity(op_name, args, 4, line)?;
            Ok(Op::Resize {
                src: validate_reg_id(&args[0], line)?,
                height: parse_usize(&args[1], "height", line)?,
                width: parse_usize(&args[2], "width", line)?,
                profile: args[3].clone(),
            })
        }
        "@center_crop" => {
            expect_arity(op_name, args, 3, line)?;
            Ok(Op::CenterCrop {
                src: validate_reg_id(&args[0], line)?,
                height: parse_usize(&args[1], "height", line)?,
                width: parse_usize(&args[2], "width", line)?,
            })
        }
        "@pad" => {
            expect_arity(op_name, args, 6, line)?;
            Ok(Op::Pad {
                src: validate_reg_id(&args[0], line)?,
                top: parse_usize(&args[1], "top", line)?,
                bottom: parse_usize(&args[2], "bottom", line)?,
                left: parse_usize(&args[3], "left", line)?,
                right: parse_usize(&args[4], "right", line)?,
                value: parse_u8(&args[5], "value", line)?,
            })
        }
        "@grayscale" => {
            expect_arity(op_name, args, 1, line)?;
            Ok(Op::Grayscale {
                src: validate_reg_id(&args[0], line)?,
            })
        }
        "@swap_channels" => {
            expect_arity(op_name, args, 2, line)?;
            let (from_s, to_s) = args[1].split_once("->").ok_or_else(|| {
                Diagnostic::new(
                    "E_SYNTAX",
                    line,
                    format!("expected color transition 'FROM->TO', got '{}'", args[1]),
                )
            })?;
            let from = Color::parse(from_s.trim())
                .map_err(|e| Diagnostic::new("E_COLOR_MISMATCH", line, e))?;
            let to = Color::parse(to_s.trim())
                .map_err(|e| Diagnostic::new("E_COLOR_MISMATCH", line, e))?;
            Ok(Op::SwapChannels {
                src: validate_reg_id(&args[0], line)?,
                from,
                to,
            })
        }
        "@scale_u8" => {
            expect_arity(op_name, args, 1, line)?;
            Ok(Op::ScaleU8 {
                src: validate_reg_id(&args[0], line)?,
            })
        }
        "@norm" => {
            expect_arity(op_name, args, 3, line)?;
            Ok(Op::Norm {
                src: validate_reg_id(&args[0], line)?,
                mean: parse_tuple_f32(&args[1], line)?,
                std: parse_tuple_f32(&args[2], line)?,
            })
        }
        "@perm" => {
            expect_arity(op_name, args, 2, line)?;
            let (from_s, to_s) = args[1].split_once("->").ok_or_else(|| {
                Diagnostic::new(
                    "E_SYNTAX",
                    line,
                    format!("expected layout transition 'FROM->TO', got '{}'", args[1]),
                )
            })?;
            let from = Layout::parse(from_s.trim())
                .map_err(|e| Diagnostic::new("E_SYNTAX", line, e))?;
            let to =
                Layout::parse(to_s.trim()).map_err(|e| Diagnostic::new("E_SYNTAX", line, e))?;
            Ok(Op::Perm {
                src: validate_reg_id(&args[0], line)?,
                from,
                to,
            })
        }
        "@unsq" => {
            expect_arity(op_name, args, 2, line)?;
            Ok(Op::Unsq {
                src: validate_reg_id(&args[0], line)?,
                axis: parse_usize(&args[1], "axis", line)?,
            })
        }
        "@infer" => {
            expect_arity(op_name, args, 2, line)?;
            Ok(Op::Infer {
                cap_id: validate_cap_id(&args[0], line)?,
                src: validate_reg_id(&args[1], line)?,
            })
        }
        "@sq" => {
            expect_arity(op_name, args, 2, line)?;
            Ok(Op::Sq {
                src: validate_reg_id(&args[0], line)?,
                axis: parse_usize(&args[1], "axis", line)?,
            })
        }
        "@softmax" => {
            expect_arity(op_name, args, 2, line)?;
            Ok(Op::Softmax {
                src: validate_reg_id(&args[0], line)?,
                axis: parse_usize(&args[1], "axis", line)?,
            })
        }
        "@l2_norm" => {
            expect_arity(op_name, args, 2, line)?;
            Ok(Op::L2Norm {
                src: validate_reg_id(&args[0], line)?,
                axis: parse_usize(&args[1], "axis", line)?,
            })
        }
        "@topk" => {
            expect_arity(op_name, args, 2, line)?;
            Ok(Op::TopK {
                src: validate_reg_id(&args[0], line)?,
                k: parse_usize(&args[1], "k", line)?,
            })
        }
        "@sanitize" => {
            expect_arity(op_name, args, 2, line)?;
            Ok(Op::Sanitize {
                src: validate_reg_id(&args[0], line)?,
                policy_id: args[1].clone(),
            })
        }
        "@emit" => {
            expect_arity(op_name, args, 2, line)?;
            Ok(Op::Emit {
                cap_id: validate_cap_id(&args[0], line)?,
                src: validate_reg_id(&args[1], line)?,
            })
        }
        other => Err(Diagnostic::new(
            "E_UNKNOWN_OP",
            line,
            format!("unknown opcode '{}'", other),
        )
        .with_help(
            "allowed v0.6 opcodes: @read, @resize, @center_crop, @pad, @grayscale, @swap_channels, @sample_frames, @scale_u8, @norm, @perm, @unsq, @infer, @sq, @softmax, @l2_norm, @topk, @sanitize, @emit",
        )),
    }
}

pub fn parse_ir(src: &str) -> Result<Program, Diagnostic> {
    let mut uses = Vec::new();
    let mut instructions = Vec::new();

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let clean = strip_comment(raw_line).trim();
        if clean.is_empty() {
            continue;
        }

        if let Some(rest) = clean.strip_prefix("use ") {
            if !instructions.is_empty() {
                return Err(Diagnostic::new(
                    "E_SYNTAX",
                    line_no,
                    "capability 'use' declarations must appear before instructions",
                ));
            }
            let (lhs, rhs) = rest.split_once(':').ok_or_else(|| {
                Diagnostic::new(
                    "E_SYNTAX",
                    line_no,
                    "malformed capability binding; expected 'use $id: capability.name'",
                )
            })?;
            let cap_id = validate_cap_id(lhs.trim(), line_no)?;
            let manifest_name = rhs.trim();
            if manifest_name.is_empty() || manifest_name.contains(char::is_whitespace) {
                return Err(Diagnostic::new(
                    "E_SYNTAX",
                    line_no,
                    format!("invalid capability name '{}'", manifest_name),
                ));
            }
            uses.push(CapUse {
                cap_id,
                manifest_name: manifest_name.to_string(),
                line: line_no,
            });
            continue;
        }

        if clean.starts_with('@') {
            let parts = split_args(clean, line_no)?;
            let op_name = &parts[0];
            let op = parse_op(op_name, &parts[1..], line_no)?;
            if !matches!(op, Op::Emit { .. }) {
                return Err(Diagnostic::new(
                    "E_SYNTAX",
                    line_no,
                    format!("opcode '{}' produces a value and must assign to a '%reg'", op_name),
                ));
            }
            instructions.push(Instruction {
                dst: None,
                op,
                line: line_no,
            });
            continue;
        }

        if clean.starts_with('%') {
            let (lhs, rhs) = clean.split_once('=').ok_or_else(|| {
                Diagnostic::new(
                    "E_SYNTAX",
                    line_no,
                    "malformed SSA instruction; expected '%dst = @op args...'",
                )
            })?;
            let dst = validate_reg_id(lhs.trim(), line_no)?;
            let parts = split_args(rhs.trim(), line_no)?;
            if parts.is_empty() || !parts[0].starts_with('@') {
                return Err(Diagnostic::new(
                    "E_SYNTAX",
                    line_no,
                    "expected '@opcode' on right-hand side of SSA assignment",
                ));
            }
            let op = parse_op(&parts[0], &parts[1..], line_no)?;
            if matches!(op, Op::Emit { .. }) {
                return Err(Diagnostic::new(
                    "E_SYNTAX",
                    line_no,
                    "@emit is a sink effect and cannot assign to a destination register",
                ));
            }
            instructions.push(Instruction {
                dst: Some(dst),
                op,
                line: line_no,
            });
            continue;
        }

        return Err(Diagnostic::new(
            "E_SYNTAX",
            line_no,
            format!("unexpected statement '{}'", clean),
        )
        .with_help("expected 'use $cap: name', '%dst = @op ...', or '@emit $sink %src'"));
    }

    Ok(Program { uses, instructions })
}


fn format_f32_tuple(vals: &[f32]) -> String {
    let items: Vec<String> = vals.iter().map(|v| format!("{}", v)).collect();
    format!("({})", items.join(","))
}

/// Formats an `ir::Program` into canonical `.zir` SSA text that round-trips cleanly
/// through `parse_ir`.
pub fn format_ir_program(prog: &Program) -> String {
    let mut out = String::new();
    for u in &prog.uses {
        out.push_str(&format!("use {}: {}\n", u.cap_id, u.manifest_name));
    }
    if !prog.uses.is_empty() && !prog.instructions.is_empty() {
        out.push('\n');
    }
    for inst in &prog.instructions {
        if let Some(dst) = &inst.dst {
            out.push_str(dst);
            out.push_str(" = ");
        }
        match &inst.op {
            Op::Read { cap_id } => out.push_str(&format!("@read {}\n", cap_id)),
            Op::Resize {
                src,
                height,
                width,
                profile,
            } => out.push_str(&format!("@resize {} {} {} {}\n", src, height, width, profile)),
            Op::CenterCrop { src, height, width } => {
                out.push_str(&format!("@center_crop {} {} {}\n", src, height, width))
            }
            Op::Pad {
                src,
                top,
                bottom,
                left,
                right,
                value,
            } => out.push_str(&format!(
                "@pad {} {} {} {} {} {}\n",
                src, top, bottom, left, right, value
            )),
            Op::Grayscale { src } => out.push_str(&format!("@grayscale {}\n", src)),
            Op::SwapChannels { src, from, to } => {
                out.push_str(&format!("@swap_channels {} {}->{}\n", src, from, to))
            }
            Op::SampleFrames { src, count } => {
                out.push_str(&format!("@sample_frames {} {}\n", src, count))
            }
            Op::ScaleU8 { src } => out.push_str(&format!("@scale_u8 {}\n", src)),
            Op::Norm { src, mean, std } => out.push_str(&format!(
                "@norm {} {} {}\n",
                src,
                format_f32_tuple(mean),
                format_f32_tuple(std)
            )),
            Op::Perm { src, from, to } => out.push_str(&format!("@perm {} {}->{}\n", src, from, to)),
            Op::Unsq { src, axis } => out.push_str(&format!("@unsq {} {}\n", src, axis)),
            Op::Infer { cap_id, src } => out.push_str(&format!("@infer {} {}\n", cap_id, src)),
            Op::Sq { src, axis } => out.push_str(&format!("@sq {} {}\n", src, axis)),
            Op::Softmax { src, axis } => out.push_str(&format!("@softmax {} {}\n", src, axis)),
            Op::L2Norm { src, axis } => out.push_str(&format!("@l2_norm {} {}\n", src, axis)),
            Op::TopK { src, k } => out.push_str(&format!("@topk {} {}\n", src, k)),
            Op::Sanitize { src, policy_id } => {
                out.push_str(&format!("@sanitize {} {}\n", src, policy_id))
            }
            Op::Emit { cap_id, src } => out.push_str(&format!("@emit {} {}\n", cap_id, src)),
        }
    }
    out
}
