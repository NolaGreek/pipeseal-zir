use crate::types::{parse_value_type, Diagnostic, Taint, ValueType};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapKind {
    Input,
    Onnx,
    Sink,
}

impl CapKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            CapKind::Input => "input",
            CapKind::Onnx => "onnx",
            CapKind::Sink => "sink",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequireTaint {
    Clean,
    Any,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CapSpec {
    Input {
        out_ty: ValueType,
        taint_out: Taint,
        max_uses: usize,
    },
    Onnx {
        path: String,
        in_ty: ValueType,
        out_ty: ValueType,
        max_uses: usize,
    },
    Sink {
        in_ty: ValueType,
        require_taint: RequireTaint,
        allowed_sanitizers: Vec<String>,
        max_uses: usize,
    },
}

impl CapSpec {
    pub fn kind(&self) -> CapKind {
        match self {
            CapSpec::Input { .. } => CapKind::Input,
            CapSpec::Onnx { .. } => CapKind::Onnx,
            CapSpec::Sink { .. } => CapKind::Sink,
        }
    }

    pub fn max_uses(&self) -> usize {
        match self {
            CapSpec::Input { max_uses, .. }
            | CapSpec::Onnx { max_uses, .. }
            | CapSpec::Sink { max_uses, .. } => *max_uses,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HostManifest {
    pub caps: BTreeMap<String, CapSpec>,
}

impl HostManifest {
    pub fn is_sanitizer_known(&self, policy: &str) -> bool {
        self.caps.values().any(|spec| match spec {
            CapSpec::Sink {
                allowed_sanitizers, ..
            } => allowed_sanitizers.iter().any(|p| p == policy),
            _ => false,
        })
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..idx];
        }
    }
    line
}

fn parse_quoted_string(raw: &str, line: usize) -> Result<String, Diagnostic> {
    let s = raw.trim();
    let inner = s
        .strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .ok_or_else(|| {
            Diagnostic::new(
                "E_MANIFEST_PARSE",
                line,
                format!("expected quoted string, got '{}'", s),
            )
        })?;
    Ok(inner.to_string())
}

fn parse_string_array(raw: &str, line: usize) -> Result<Vec<String>, Diagnostic> {
    let s = raw.trim();
    let inner = s
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| {
            Diagnostic::new(
                "E_MANIFEST_PARSE",
                line,
                format!("expected string array '[...]', got '{}'", s),
            )
        })?;
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in trimmed.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
            cur.push(ch);
        } else if ch == ',' && !in_quotes {
            out.push(parse_quoted_string(&cur, line)?);
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if !cur.trim().is_empty() {
        out.push(parse_quoted_string(&cur, line)?);
    }
    Ok(out)
}

fn parse_section_header(line: &str, line_no: usize) -> Result<String, Diagnostic> {
    let inner = line
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| Diagnostic::new("E_MANIFEST_PARSE", line_no, "malformed TOML section"))?
        .trim();
    let rest = inner.strip_prefix("caps.").ok_or_else(|| {
        Diagnostic::new(
            "E_MANIFEST_PARSE",
            line_no,
            format!("expected [caps.\"<name>\"] section, got '[{}]'", inner),
        )
    })?;
    let name = if rest.starts_with('"') {
        parse_quoted_string(rest, line_no)?
    } else {
        rest.trim().to_string()
    };
    if name.is_empty() {
        return Err(Diagnostic::new(
            "E_MANIFEST_PARSE",
            line_no,
            "capability name in manifest section cannot be empty",
        ));
    }
    Ok(name)
}

fn build_cap_spec(
    name: &str,
    fields: &BTreeMap<String, (String, usize)>,
    section_line: usize,
) -> Result<CapSpec, Diagnostic> {
    let get_req = |key: &str| -> Result<(&str, usize), Diagnostic> {
        fields.get(key).map(|(v, l)| (v.as_str(), *l)).ok_or_else(|| {
            Diagnostic::new(
                "E_MANIFEST_PARSE",
                section_line,
                format!("capability '{}' is missing required field '{}'", name, key),
            )
        })
    };

    let (kind_raw, kind_line) = get_req("kind")?;
    let kind_str = parse_quoted_string(kind_raw, kind_line)?;

    let (uses_raw, uses_line) = get_req("max_uses")?;
    let max_uses: usize = uses_raw.trim().parse().map_err(|_| {
        Diagnostic::new(
            "E_MANIFEST_PARSE",
            uses_line,
            format!("invalid max_uses integer '{}'", uses_raw.trim()),
        )
    })?;

    match kind_str.as_str() {
        "input" => {
            let (ty_raw, ty_line) = get_req("type")?;
            let ty_str = parse_quoted_string(ty_raw, ty_line)?;
            let out_ty = parse_value_type(&ty_str)
                .map_err(|e| Diagnostic::new("E_MANIFEST_PARSE", ty_line, e))?;
            let taint_out = match fields.get("taint") {
                Some((t_raw, t_line)) => match parse_quoted_string(t_raw, *t_line)?.as_str() {
                    "Clean" => Taint::Clean,
                    "Tainted" => Taint::Tainted,
                    other => {
                        return Err(Diagnostic::new(
                            "E_MANIFEST_PARSE",
                            *t_line,
                            format!("invalid taint '{}'; expected 'Clean' or 'Tainted'", other),
                        ))
                    }
                },
                None => Taint::Tainted,
            };
            Ok(CapSpec::Input {
                out_ty,
                taint_out,
                max_uses,
            })
        }
        "onnx" => {
            let (path_raw, path_line) = get_req("path")?;
            let path = parse_quoted_string(path_raw, path_line)?;
            let (in_raw, in_line) = get_req("input")?;
            let in_str = parse_quoted_string(in_raw, in_line)?;
            let in_ty = parse_value_type(&in_str)
                .map_err(|e| Diagnostic::new("E_MANIFEST_PARSE", in_line, e))?;
            let (out_raw, out_line) = get_req("output")?;
            let out_str = parse_quoted_string(out_raw, out_line)?;
            let out_ty = parse_value_type(&out_str)
                .map_err(|e| Diagnostic::new("E_MANIFEST_PARSE", out_line, e))?;
            Ok(CapSpec::Onnx {
                path,
                in_ty,
                out_ty,
                max_uses,
            })
        }
        "sink" => {
            let (ty_raw, ty_line) = get_req("type")?;
            let ty_str = parse_quoted_string(ty_raw, ty_line)?;
            let in_ty = parse_value_type(&ty_str)
                .map_err(|e| Diagnostic::new("E_MANIFEST_PARSE", ty_line, e))?;
            let require_taint = match fields.get("require_taint") {
                Some((r_raw, r_line)) => match parse_quoted_string(r_raw, *r_line)?.as_str() {
                    "Clean" => RequireTaint::Clean,
                    "Any" => RequireTaint::Any,
                    other => {
                        return Err(Diagnostic::new(
                            "E_MANIFEST_PARSE",
                            *r_line,
                            format!(
                                "invalid require_taint '{}'; expected 'Clean' or 'Any'",
                                other
                            ),
                        ))
                    }
                },
                None => RequireTaint::Clean,
            };
            let allowed_sanitizers = match fields.get("allowed_sanitizers") {
                Some((a_raw, a_line)) => parse_string_array(a_raw, *a_line)?,
                None => Vec::new(),
            };
            Ok(CapSpec::Sink {
                in_ty,
                require_taint,
                allowed_sanitizers,
                max_uses,
            })
        }
        other => Err(Diagnostic::new(
            "E_MANIFEST_PARSE",
            kind_line,
            format!("unsupported capability kind '{}'", other),
        )),
    }
}

pub fn parse_manifest(src: &str) -> Result<HostManifest, Diagnostic> {
    let mut caps = BTreeMap::new();
    let mut current: Option<(String, usize, BTreeMap<String, (String, usize)>)> = None;

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let clean = strip_comment(raw_line).trim();
        if clean.is_empty() {
            continue;
        }
        if clean.starts_with('[') && clean.ends_with(']') {
            if let Some((name, sec_line, fields)) = current.take() {
                if caps.contains_key(&name) {
                    return Err(Diagnostic::new(
                        "E_MANIFEST_DUP",
                        sec_line,
                        format!("duplicate capability '{}' in manifest", name),
                    ));
                }
                let spec = build_cap_spec(&name, &fields, sec_line)?;
                caps.insert(name, spec);
            }
            let name = parse_section_header(clean, line_no)?;
            current = Some((name, line_no, BTreeMap::new()));
            continue;
        }

        let (k, v) = clean.split_once('=').ok_or_else(|| {
            Diagnostic::new(
                "E_MANIFEST_PARSE",
                line_no,
                format!("expected 'key = value' assignment, got '{}'", clean),
            )
        })?;
        let key = k.trim().to_string();
        let val = v.trim().to_string();
        match &mut current {
            Some((_, _, fields)) => {
                fields.insert(key, (val, line_no));
            }
            None => {
                return Err(Diagnostic::new(
                    "E_MANIFEST_PARSE",
                    line_no,
                    "field appears outside any [caps.\"<name>\"] section",
                ));
            }
        }
    }

    if let Some((name, sec_line, fields)) = current.take() {
        if caps.contains_key(&name) {
            return Err(Diagnostic::new(
                "E_MANIFEST_DUP",
                sec_line,
                format!("duplicate capability '{}' in manifest", name),
            ));
        }
        let spec = build_cap_spec(&name, &fields, sec_line)?;
        caps.insert(name, spec);
    }

    Ok(HostManifest { caps })
}
