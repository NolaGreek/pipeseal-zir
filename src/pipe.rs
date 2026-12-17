use crate::ir::{CapUse, Instruction, Op, Program};
use crate::manifest::{CapSpec, HostManifest};
use crate::types::{Color, DType, Diagnostic, Dim, Domain, Layout, TensorType, ValueType};
use std::collections::BTreeMap;

/// Metadata preserved when lowering a `.pipe` source file into `.zir` IR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeMeta {
    pub pipeline_name: String,
    pub struct_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    KwStruct,
    KwModel,
    KwPipeline,
    KwReturn,
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Colon,
    Eq,
    Arrow,
    Minus,
    Comma,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Newline,
    Indent,
    Dedent,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
struct Token {
    kind: TokenKind,
    line: usize,
}

fn lex_pipe(src: &str) -> Result<Vec<Token>, Diagnostic> {
    let b = src.as_bytes();
    let (mut i, mut line) = (0usize, 1usize);
    let (mut at_line_start, mut paren_depth) = (true, 0usize);
    let mut indents: Vec<usize> = vec![0];
    let mut out: Vec<Token> = Vec::new();

    while i < b.len() {
        if at_line_start && paren_depth == 0 {
            let mut spaces = 0usize;
            while i < b.len() && b[i] == b' ' {
                spaces += 1;
                i += 1;
            }
            if i < b.len() && b[i] == b'\t' {
                return Err(Diagnostic::new(
                    "E_PIPE_SYNTAX",
                    line,
                    "tabs are not allowed for indentation; use spaces",
                ));
            }
            if i >= b.len() || matches!(b[i], b'\n' | b'\r' | b'#') {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                if i < b.len() && b[i] == b'\n' {
                    i += 1;
                    line += 1;
                }
                continue;
            }
            let top = *indents.last().unwrap();
            if spaces > top {
                indents.push(spaces);
                out.push(Token {
                    kind: TokenKind::Indent,
                    line,
                });
            } else if spaces < top {
                while indents.last().copied().unwrap_or(0) > spaces {
                    indents.pop();
                    out.push(Token {
                        kind: TokenKind::Dedent,
                        line,
                    });
                }
                if *indents.last().unwrap() != spaces {
                    return Err(Diagnostic::new(
                        "E_PIPE_SYNTAX",
                        line,
                        "inconsistent dedent level",
                    ));
                }
            }
            at_line_start = false;
        }
        if i >= b.len() {
            break;
        }

        match b[i] {
            b' ' | b'\r' => {
                i += 1;
            }
            b'\t' => {
                return Err(Diagnostic::new(
                    "E_PIPE_SYNTAX",
                    line,
                    "tabs are not allowed; use spaces",
                ));
            }
            b'#' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'\n' => {
                if paren_depth == 0 {
                    if !matches!(
                        out.last().map(|t| &t.kind),
                        None | Some(TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent)
                    ) {
                        out.push(Token {
                            kind: TokenKind::Newline,
                            line,
                        });
                    }
                    at_line_start = true;
                }
                i += 1;
                line += 1;
            }
            b':' => {
                out.push(Token {
                    kind: TokenKind::Colon,
                    line,
                });
                i += 1;
            }
            b'=' => {
                out.push(Token {
                    kind: TokenKind::Eq,
                    line,
                });
                i += 1;
            }
            b',' => {
                out.push(Token {
                    kind: TokenKind::Comma,
                    line,
                });
                i += 1;
            }
            b'(' => {
                paren_depth += 1;
                out.push(Token {
                    kind: TokenKind::LParen,
                    line,
                });
                i += 1;
            }
            b')' => {
                paren_depth = paren_depth.saturating_sub(1);
                out.push(Token {
                    kind: TokenKind::RParen,
                    line,
                });
                i += 1;
            }
            b'[' => {
                paren_depth += 1;
                out.push(Token {
                    kind: TokenKind::LBracket,
                    line,
                });
                i += 1;
            }
            b']' => {
                paren_depth = paren_depth.saturating_sub(1);
                out.push(Token {
                    kind: TokenKind::RBracket,
                    line,
                });
                i += 1;
            }
            b'-' => {
                if i + 1 < b.len() && b[i + 1] == b'>' {
                    out.push(Token {
                        kind: TokenKind::Arrow,
                        line,
                    });
                    i += 2;
                } else {
                    out.push(Token {
                        kind: TokenKind::Minus,
                        line,
                    });
                    i += 1;
                }
            }
            b'"' => {
                i += 1;
                let mut val = String::new();
                let mut closed = false;
                while i < b.len() && b[i] != b'\n' {
                    if b[i] == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    if b[i] == b'\\' && i + 1 < b.len() {
                        val.push(b[i + 1] as char);
                        i += 2;
                    } else {
                        val.push(b[i] as char);
                        i += 1;
                    }
                }
                if !closed {
                    return Err(Diagnostic::new(
                        "E_PIPE_SYNTAX",
                        line,
                        "unterminated string literal",
                    ));
                }
                out.push(Token {
                    kind: TokenKind::Str(val),
                    line,
                });
            }
            b'0'..=b'9' => {
                let start_i = i;
                let mut is_float = false;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
                if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                    is_float = true;
                    i += 1;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let text = &src[start_i..i];
                let kind = if is_float {
                    let v: f64 = text.parse().map_err(|_| {
                        Diagnostic::new("E_PIPE_SYNTAX", line, "invalid float literal")
                    })?;
                    TokenKind::Float(v)
                } else {
                    let v: i64 = text.parse().map_err(|_| {
                        Diagnostic::new("E_PIPE_SYNTAX", line, "invalid integer literal")
                    })?;
                    TokenKind::Int(v)
                };
                out.push(Token { kind, line });
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start_i = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                let text = &src[start_i..i];
                let kind = match text {
                    "struct" => TokenKind::KwStruct,
                    "model" => TokenKind::KwModel,
                    "pipeline" => TokenKind::KwPipeline,
                    "return" => TokenKind::KwReturn,
                    _ => TokenKind::Ident(text.to_string()),
                };
                out.push(Token { kind, line });
            }
            other => {
                return Err(Diagnostic::new(
                    "E_PIPE_SYNTAX",
                    line,
                    format!("unexpected character '{}'", other as char),
                ));
            }
        }
    }

    if !matches!(
        out.last().map(|t| &t.kind),
        None | Some(TokenKind::Newline | TokenKind::Dedent)
    ) {
        out.push(Token {
            kind: TokenKind::Newline,
            line,
        });
    }
    while indents.len() > 1 {
        indents.pop();
        out.push(Token {
            kind: TokenKind::Dedent,
            line,
        });
    }
    out.push(Token {
        kind: TokenKind::Eof,
        line,
    });
    Ok(out)
}

#[derive(Debug, Clone)]
struct PipeModelDef {
    name: String,
    path: String,
    input: ValueType,
    output: ValueType,
    line: usize,
}

#[derive(Debug, Clone)]
struct PipeArg {
    name: Option<String>,
    value: PipeExpr,
    line: usize,
}

#[derive(Debug, Clone)]
enum PipeExprKind {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<PipeExpr>),
    Transition { from: String, to: String },
    Call { callee: String, args: Vec<PipeArg> },
}

#[derive(Debug, Clone)]
struct PipeExpr {
    kind: PipeExprKind,
    line: usize,
}

#[derive(Debug, Clone)]
struct PipeBinding {
    name: String,
    expr: PipeExpr,
    line: usize,
}

#[derive(Debug, Clone)]
struct PipePipelineDef {
    name: String,
    params: Vec<(String, ValueType, usize)>,
    ret_type: ValueType,
    ret_line: usize,
    bindings: Vec<PipeBinding>,
    ret_expr: PipeExpr,
    line: usize,
}

#[derive(Debug, Clone)]
struct PipeProgram {
    struct_names: Vec<String>,
    models: Vec<PipeModelDef>,
    pipelines: Vec<PipePipelineDef>,
}

struct PipeParser {
    tokens: Vec<Token>,
    pos: usize,
}

impl PipeParser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }
    fn peek_at(&self, off: usize) -> Option<&Token> {
        self.tokens.get(self.pos + off)
    }
    fn advance(&mut self) -> Token {
        let t = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, exp: &TokenKind, label: &str) -> Result<Token, Diagnostic> {
        if &self.peek().kind == exp {
            Ok(self.advance())
        } else {
            Err(Diagnostic::new(
                "E_PIPE_SYNTAX",
                self.peek().line,
                format!("expected {}, found {:?}", label, self.peek().kind),
            ))
        }
    }
    fn expect_ident(&mut self, label: &str) -> Result<(String, usize), Diagnostic> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(s) = tok.kind {
            self.advance();
            Ok((s, tok.line))
        } else {
            Err(Diagnostic::new(
                "E_PIPE_SYNTAX",
                tok.line,
                format!("expected {}, found {:?}", label, tok.kind),
            ))
        }
    }

    fn parse_program(&mut self) -> Result<PipeProgram, Diagnostic> {
        let mut struct_names = Vec::new();
        let mut models = Vec::new();
        let mut pipelines = Vec::new();
        while self.peek().kind != TokenKind::Eof {
            match self.peek().kind {
                TokenKind::Newline => {
                    self.advance();
                }
                TokenKind::KwStruct => struct_names.push(self.parse_struct()?),
                TokenKind::KwModel => models.push(self.parse_model()?),
                TokenKind::KwPipeline => pipelines.push(self.parse_pipeline()?),
                _ => {
                    return Err(Diagnostic::new(
                        "E_PIPE_SYNTAX",
                        self.peek().line,
                        format!("expected top-level definition, found {:?}", self.peek().kind),
                    ));
                }
            }
        }
        Ok(PipeProgram {
            struct_names,
            models,
            pipelines,
        })
    }

    fn parse_struct(&mut self) -> Result<String, Diagnostic> {
        self.expect(&TokenKind::KwStruct, "'struct'")?;
        let (name, _) = self.expect_ident("struct name")?;
        self.expect(&TokenKind::Colon, "':'")?;
        self.expect(&TokenKind::Newline, "newline")?;
        self.expect(&TokenKind::Indent, "indented struct body")?;
        while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
            let (_fname, _) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "':'")?;
            let (_ftype, _) = self.expect_ident("field scalar type")?;
            self.expect(&TokenKind::Newline, "newline")?;
        }
        self.expect(&TokenKind::Dedent, "dedent")?;
        Ok(name)
    }

    fn parse_model(&mut self) -> Result<PipeModelDef, Diagnostic> {
        let kw = self.expect(&TokenKind::KwModel, "'model'")?;
        let (name, _) = self.expect_ident("model name")?;
        self.expect(&TokenKind::Eq, "'='")?;
        let (okw, oline) = self.expect_ident("'onnx'")?;
        if okw != "onnx" {
            return Err(Diagnostic::new(
                "E_PIPE_SYNTAX",
                oline,
                format!("expected 'onnx', found '{}'", okw),
            ));
        }
        self.expect(&TokenKind::LParen, "'('")?;
        let ptok = self.advance();
        let path = match ptok.kind {
            TokenKind::Str(s) => s,
            _ => {
                return Err(Diagnostic::new(
                    "E_PIPE_SYNTAX",
                    ptok.line,
                    "expected ONNX path string",
                ))
            }
        };
        self.expect(&TokenKind::RParen, "')'")?;
        self.expect(&TokenKind::Colon, "':'")?;
        self.expect(&TokenKind::Newline, "newline")?;
        self.expect(&TokenKind::Indent, "indented model contract")?;

        let (mut input, mut output) = (None, None);
        while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
            let (key, kline) = self.expect_ident("'input' or 'output'")?;
            self.expect(&TokenKind::Colon, "':'")?;
            let ty = self.parse_value_type()?;
            self.expect(&TokenKind::Newline, "newline")?;
            match key.as_str() {
                "input" => input = Some(ty),
                "output" => output = Some(ty),
                _ => {
                    return Err(Diagnostic::new(
                        "E_PIPE_SYNTAX",
                        kline,
                        format!("unknown model field '{}'", key),
                    ))
                }
            }
        }
        self.expect(&TokenKind::Dedent, "dedent")?;
        let input = input.ok_or_else(|| {
            Diagnostic::new(
                "E_PIPE_SYNTAX",
                kw.line,
                format!("model '{}' missing 'input'", name),
            )
        })?;
        let output = output.ok_or_else(|| {
            Diagnostic::new(
                "E_PIPE_SYNTAX",
                kw.line,
                format!("model '{}' missing 'output'", name),
            )
        })?;
        Ok(PipeModelDef {
            name,
            path,
            input,
            output,
            line: kw.line,
        })
    }

    fn parse_pipeline(&mut self) -> Result<PipePipelineDef, Diagnostic> {
        let kw = self.expect(&TokenKind::KwPipeline, "'pipeline'")?;
        let (name, _) = self.expect_ident("pipeline name")?;
        self.expect(&TokenKind::LParen, "'('")?;
        let mut params = Vec::new();
        while self.peek().kind != TokenKind::RParen {
            let (pname, pline) = self.expect_ident("parameter name")?;
            self.expect(&TokenKind::Colon, "':'")?;
            let pty = self.parse_value_type()?;
            params.push((pname, pty, pline));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "')'")?;
        self.expect(&TokenKind::Arrow, "'->'")?;
        let ret_line = self.peek().line;
        let ret_type = self.parse_value_type()?;
        self.expect(&TokenKind::Colon, "':'")?;
        self.expect(&TokenKind::Newline, "newline")?;
        self.expect(&TokenKind::Indent, "indented pipeline body")?;

        let mut bindings = Vec::new();
        let mut ret_expr = None;
        while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
            if ret_expr.is_some() {
                return Err(Diagnostic::new(
                    "E_PIPE_SYNTAX",
                    self.peek().line,
                    "statements after 'return' are not allowed",
                ));
            }
            if self.peek().kind == TokenKind::KwReturn {
                self.advance();
                let ex = self.parse_expr()?;
                self.expect(&TokenKind::Newline, "newline")?;
                ret_expr = Some(ex);
            } else {
                let (bname, bline) = self.expect_ident("binding name")?;
                if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    let _ann = self.parse_value_type()?;
                }
                self.expect(&TokenKind::Eq, "'='")?;
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::Newline, "newline")?;
                bindings.push(PipeBinding {
                    name: bname,
                    expr,
                    line: bline,
                });
            }
        }
        self.expect(&TokenKind::Dedent, "dedent")?;
        let ret_expr = ret_expr.ok_or_else(|| {
            Diagnostic::new(
                "E_PIPE_SYNTAX",
                kw.line,
                format!("pipeline '{}' must end with 'return'", name),
            )
        })?;
        Ok(PipePipelineDef {
            name,
            params,
            ret_type,
            ret_line,
            bindings,
            ret_expr,
            line: kw.line,
        })
    }

    fn parse_f32(&mut self) -> Result<f32, Diagnostic> {
        let line = self.peek().line;
        let neg = if self.peek().kind == TokenKind::Minus {
            self.advance();
            true
        } else {
            false
        };
        let tok = self.advance();
        let raw = match tok.kind {
            TokenKind::Int(v) => v as f32,
            TokenKind::Float(v) => v as f32,
            _ => {
                return Err(Diagnostic::new(
                    "E_PIPE_SYNTAX",
                    tok.line,
                    format!("expected number, found {:?}", tok.kind),
                ))
            }
        };
        let v = if neg { -raw } else { raw };
        if !v.is_finite() {
            return Err(Diagnostic::new("E_PIPE_SYNTAX", line, "non-finite float"));
        }
        Ok(v)
    }

    fn parse_f32_tuple(&mut self) -> Result<Vec<f32>, Diagnostic> {
        self.expect(&TokenKind::LParen, "'('")?;
        let mut vals = Vec::new();
        while self.peek().kind != TokenKind::RParen {
            vals.push(self.parse_f32()?);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "')'")?;
        Ok(vals)
    }

    fn parse_domain(&mut self) -> Result<Domain, Diagnostic> {
        let (name, line) = self.expect_ident("domain")?;
        match name.as_str() {
            "Range" => {
                self.expect(&TokenKind::LParen, "'('")?;
                let lo = self.parse_f32()?;
                self.expect(&TokenKind::Comma, "','")?;
                let hi = self.parse_f32()?;
                self.expect(&TokenKind::RParen, "')'")?;
                if lo == 0.0 && hi == 255.0 {
                    Ok(Domain::U255)
                } else {
                    Err(Diagnostic::new(
                        "E_PIPE_UNSUPPORTED",
                        line,
                        format!(
                            "unsupported Range({}, {}); v0.3.0 .zir lowering supports Range(0, 255)",
                            lo, hi
                        ),
                    ))
                }
            }
            "Unit" => {
                self.expect(&TokenKind::LParen, "'('")?;
                let lo = self.parse_f32()?;
                self.expect(&TokenKind::Comma, "','")?;
                let hi = self.parse_f32()?;
                self.expect(&TokenKind::RParen, "')'")?;
                if lo != 0.0 || hi != 1.0 {
                    return Err(Diagnostic::new(
                        "E_PIPE_SYNTAX",
                        line,
                        "Unit domain must be Unit(0, 1)",
                    ));
                }
                Ok(Domain::Unit)
            }
            "Normalized" => {
                self.expect(&TokenKind::LParen, "'('")?;
                let mean = self.parse_f32_tuple()?;
                self.expect(&TokenKind::Comma, "','")?;
                let std = self.parse_f32_tuple()?;
                self.expect(&TokenKind::RParen, "')'")?;
                if mean.is_empty() || mean.len() != std.len() {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_BAD_STD",
                        line,
                        "Normalized mean and std must be non-empty and have equal length",
                    ));
                }
                if std.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
                    return Err(Diagnostic::new(
                        "E_DOMAIN_BAD_STD",
                        line,
                        "Normalized std values must be strictly greater than 0.0",
                    ));
                }
                Ok(Domain::Norm { mean, std })
            }
            "Logits" => Ok(Domain::Logits),
            "Probs" => Ok(Domain::Probs),
            "Embed" => Ok(Domain::Embed),
            _ => Err(Diagnostic::new(
                "E_PIPE_SYNTAX",
                line,
                format!("unknown domain '{}'", name),
            )),
        }
    }

    fn parse_value_type(&mut self) -> Result<ValueType, Diagnostic> {
        let (name, line) = self.expect_ident("type")?;
        match name.as_str() {
            "BatchList" => {
                self.expect(&TokenKind::LBracket, "'['")?;
                let (elem, _) = self.expect_ident("batch list element struct name")?;
                self.expect(&TokenKind::Comma, "','")?;
                let bt = self.advance();
                let batch = match bt.kind {
                    TokenKind::Int(n) if n > 0 => n as usize,
                    _ => {
                        return Err(Diagnostic::new(
                            "E_PIPE_SYNTAX",
                            bt.line,
                            "BatchList batch size must be > 0",
                        ))
                    }
                };
                self.expect(&TokenKind::Comma, "','")?;
                let lt = self.advance();
                let len = match lt.kind {
                    TokenKind::Int(n) if n > 0 => n as usize,
                    _ => {
                        return Err(Diagnostic::new(
                            "E_PIPE_SYNTAX",
                            lt.line,
                            "BatchList per-item length must be > 0",
                        ))
                    }
                };
                self.expect(&TokenKind::RBracket, "']'")?;
                Ok(ValueType::BatchList { elem, batch, len })
            }
            "List" => {
                self.expect(&TokenKind::LBracket, "'['")?;
                let (elem, _) = self.expect_ident("list element struct name")?;
                self.expect(&TokenKind::Comma, "','")?;
                let lt = self.advance();
                let len = match lt.kind {
                    TokenKind::Int(n) if n > 0 => n as usize,
                    _ => {
                        return Err(Diagnostic::new(
                            "E_PIPE_SYNTAX",
                            lt.line,
                            "List length must be > 0",
                        ))
                    }
                };
                self.expect(&TokenKind::RBracket, "']'")?;
                Ok(ValueType::List { elem, len })
            }
            "Tensor" | "Image" => {
                self.expect(&TokenKind::LBracket, "'['")?;
                let (dt, dt_line) = self.expect_ident("dtype")?;
                let dtype = match dt.as_str() {
                    "u8" => DType::U8,
                    "f32" => DType::F32,
                    other => {
                        return Err(Diagnostic::new(
                            "E_PIPE_UNSUPPORTED",
                            dt_line,
                            format!("unsupported dtype '{}' in .zir lowering", other),
                        ))
                    }
                };
                self.expect(&TokenKind::Comma, "','")?;
                self.expect(&TokenKind::LBracket, "'['")?;
                let mut shape = Vec::new();
                while self.peek().kind != TokenKind::RBracket {
                    let t = self.advance();
                    match t.kind {
                        TokenKind::Int(n) if n > 0 => shape.push(Dim::Fixed(n as usize)),
                        TokenKind::Ident(s) => shape.push(Dim::Sym(s)),
                        _ => {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                t.line,
                                "invalid shape dimension",
                            ))
                        }
                    }
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket, "']'")?;
                let mut layout: Option<Layout> = None;
                let mut color = Color::None;
                let mut domain: Option<Domain> = None;
                while self.peek().kind == TokenKind::Comma {
                    self.advance();
                    if self.peek().kind == TokenKind::RBracket {
                        break;
                    }
                    let (k, kline) = self.expect_ident("tensor param")?;
                    self.expect(&TokenKind::Eq, "'='")?;
                    match k.as_str() {
                        "layout" => {
                            let (v, vline) = self.expect_ident("layout")?;
                            layout = Some(Layout::parse(&v).map_err(|e| {
                                Diagnostic::new("E_PIPE_SYNTAX", vline, e)
                            })?);
                        }
                        "color" => {
                            let (v, vline) = self.expect_ident("color")?;
                            color = Color::parse(&v)
                                .map_err(|e| Diagnostic::new("E_COLOR_MISMATCH", vline, e))?;
                        }
                        "domain" => domain = Some(self.parse_domain()?),
                        _ => {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                kline,
                                format!("unknown tensor param '{}'", k),
                            ))
                        }
                    }
                }
                self.expect(&TokenKind::RBracket, "']'")?;
                let layout = layout.ok_or_else(|| {
                    Diagnostic::new("E_PIPE_SYNTAX", line, "Tensor/Image requires layout=...")
                })?;
                let domain = domain.ok_or_else(|| {
                    Diagnostic::new("E_PIPE_SYNTAX", line, "Tensor/Image requires domain=...")
                })?;
                if let (Some(exp_c), Some(ch_ax)) =
                    (color.expected_channels(), layout.channel_axis())
                {
                    if let Some(Dim::Fixed(actual_c)) = shape.get(ch_ax) {
                        if *actual_c != exp_c {
                            return Err(Diagnostic::new(
                                "E_COLOR_MISMATCH",
                                line,
                                format!(
                                    "color {} requires {} channel(s) on axis {}, found {}",
                                    color, exp_c, ch_ax, actual_c
                                ),
                            ));
                        }
                    }
                }
                Ok(ValueType::Tensor(TensorType {
                    dtype,
                    shape,
                    layout,
                    color,
                    domain,
                }))
            }
            other => Err(Diagnostic::new(
                "E_PIPE_UNSUPPORTED",
                line,
                format!("unsupported type '{}' in pipeline signature", other),
            )),
        }
    }

    fn parse_expr(&mut self) -> Result<PipeExpr, Diagnostic> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.advance();
                let n = self.advance();
                match n.kind {
                    TokenKind::Int(v) => Ok(PipeExpr {
                        kind: PipeExprKind::Int(-v),
                        line: tok.line,
                    }),
                    TokenKind::Float(v) => Ok(PipeExpr {
                        kind: PipeExprKind::Float(-v),
                        line: tok.line,
                    }),
                    _ => Err(Diagnostic::new(
                        "E_PIPE_SYNTAX",
                        n.line,
                        "expected number after '-'",
                    )),
                }
            }
            TokenKind::Int(v) => {
                self.advance();
                Ok(PipeExpr {
                    kind: PipeExprKind::Int(v),
                    line: tok.line,
                })
            }
            TokenKind::Float(v) => {
                self.advance();
                Ok(PipeExpr {
                    kind: PipeExprKind::Float(v),
                    line: tok.line,
                })
            }
            TokenKind::Str(s) => {
                self.advance();
                Ok(PipeExpr {
                    kind: PipeExprKind::Str(s),
                    line: tok.line,
                })
            }
            TokenKind::LParen => {
                self.advance();
                let mut items = Vec::new();
                while self.peek().kind != TokenKind::RParen {
                    items.push(self.parse_expr()?);
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "')'")?;
                Ok(PipeExpr {
                    kind: PipeExprKind::Tuple(items),
                    line: tok.line,
                })
            }
            TokenKind::Ident(name) => {
                self.advance();
                if self.peek().kind == TokenKind::LParen {
                    self.advance();
                    let mut args = Vec::new();
                    while self.peek().kind != TokenKind::RParen {
                        let aline = self.peek().line;
                        let named = matches!(self.peek().kind, TokenKind::Ident(_))
                            && matches!(self.peek_at(1).map(|t| &t.kind), Some(TokenKind::Eq));
                        if named {
                            let (aname, _) = self.expect_ident("arg name")?;
                            self.expect(&TokenKind::Eq, "'='")?;
                            args.push(PipeArg {
                                name: Some(aname),
                                value: self.parse_expr()?,
                                line: aline,
                            });
                        } else {
                            args.push(PipeArg {
                                name: None,
                                value: self.parse_expr()?,
                                line: aline,
                            });
                        }
                        if self.peek().kind == TokenKind::Comma {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "')'")?;
                    Ok(PipeExpr {
                        kind: PipeExprKind::Call { callee: name, args },
                        line: tok.line,
                    })
                } else if self.peek().kind == TokenKind::Arrow {
                    self.advance();
                    let (to_s, _to_line) = self.expect_ident("transition target")?;
                    Ok(PipeExpr {
                        kind: PipeExprKind::Transition {
                            from: name,
                            to: to_s,
                        },
                        line: tok.line,
                    })
                } else {
                    Ok(PipeExpr {
                        kind: PipeExprKind::Ident(name),
                        line: tok.line,
                    })
                }
            }
            _ => Err(Diagnostic::new(
                "E_PIPE_SYNTAX",
                tok.line,
                format!("unexpected token {:?} in expression", tok.kind),
            )),
        }
    }
}

fn find_arg<'a>(
    args: &'a [PipeArg],
    pos_idx: usize,
    key: &str,
    callee: &str,
    line: usize,
) -> Result<&'a PipeExpr, Diagnostic> {
    if let Some(a) = args.iter().find(|a| a.name.as_deref() == Some(key)) {
        return Ok(&a.value);
    }
    if let Some(a) = args.get(pos_idx) {
        if a.name.is_none() {
            return Ok(&a.value);
        }
    }
    Err(Diagnostic::new(
        "E_PIPE_SYNTAX",
        line,
        format!("{}() missing required argument '{}'", callee, key),
    ))
}

fn expr_to_u8(expr: &PipeExpr, label: &str) -> Result<u8, Diagnostic> {
    match expr.kind {
        PipeExprKind::Int(v) if (0..=255).contains(&v) => Ok(v as u8),
        _ => Err(Diagnostic::new(
            "E_BAD_ARG",
            expr.line,
            format!("'{}' must be an integer in 0..=255", label),
        )),
    }
}

fn expr_to_usize(expr: &PipeExpr, label: &str) -> Result<usize, Diagnostic> {
    match expr.kind {
        PipeExprKind::Int(v) if v >= 0 => Ok(v as usize),
        _ => Err(Diagnostic::new(
            "E_BAD_ARG",
            expr.line,
            format!("'{}' must be a non-negative integer", label),
        )),
    }
}

fn expr_to_f32_vec(expr: &PipeExpr, label: &str) -> Result<Vec<f32>, Diagnostic> {
    let items = match &expr.kind {
        PipeExprKind::Tuple(v) => v,
        _ => {
            return Err(Diagnostic::new(
                "E_BAD_ARG",
                expr.line,
                format!("'{}' must be a numeric tuple", label),
            ))
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        let v = match it.kind {
            PipeExprKind::Int(n) => n as f32,
            PipeExprKind::Float(f) => f as f32,
            _ => {
                return Err(Diagnostic::new(
                    "E_BAD_ARG",
                    it.line,
                    format!("'{}' tuple elements must be numbers", label),
                ))
            }
        };
        if !v.is_finite() {
            return Err(Diagnostic::new(
                "E_BAD_ARG",
                it.line,
                format!("non-finite float in '{}'", label),
            ));
        }
        out.push(v);
    }
    Ok(out)
}

struct LowerCtx {
    next_reg: usize,
    env: BTreeMap<String, String>,
    model_caps: BTreeMap<String, String>,
    instructions: Vec<Instruction>,
}

impl LowerCtx {
    fn alloc_reg(&mut self) -> String {
        let r = format!("%{}", self.next_reg);
        self.next_reg += 1;
        r
    }

    fn lower_expr(&mut self, expr: &PipeExpr) -> Result<String, Diagnostic> {
        match &expr.kind {
            PipeExprKind::Ident(name) => self.env.get(name).cloned().ok_or_else(|| {
                Diagnostic::new(
                    "E_REG_UNDEF",
                    expr.line,
                    format!("undefined variable '{}' in .pipe pipeline", name),
                )
            }),
            PipeExprKind::Call { callee, args } => {
                if let Some(cap_id) = self.model_caps.get(callee).cloned() {
                    if args.len() != 1 {
                        return Err(Diagnostic::new(
                            "E_PIPE_SYNTAX",
                            expr.line,
                            format!("model '{}' expects 1 tensor argument, got {}", callee, args.len()),
                        ));
                    }
                    let src = self.lower_expr(&args[0].value)?;
                    let dst = self.alloc_reg();
                    self.instructions.push(Instruction {
                        dst: Some(dst.clone()),
                        op: Op::Infer { cap_id, src },
                        line: expr.line,
                    });
                    return Ok(dst);
                }

                match callee.as_str() {
                    "resize" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "resize() expects an input image argument",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let height =
                            expr_to_usize(find_arg(args, 1, "height", "resize", expr.line)?, "height")?;
                        let width =
                            expr_to_usize(find_arg(args, 2, "width", "resize", expr.line)?, "width")?;
                        let prof_expr = find_arg(args, 3, "profile", "resize", expr.line)?;
                        let profile = match &prof_expr.kind {
                            PipeExprKind::Ident(s) | PipeExprKind::Str(s) => match s.as_str() {
                                "Pillow12Bilinear" | "pil12" => "pil12".to_string(),
                                other => other.to_string(),
                            },
                            _ => {
                                return Err(Diagnostic::new(
                                    "E_BAD_ARG",
                                    prof_expr.line,
                                    "resize() profile must be an identifier or string",
                                ))
                            }
                        };
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Resize {
                                src,
                                height,
                                width,
                                profile,
                            },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "scale_unit" => {
                        if args.len() != 1 {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "scale_unit() expects exactly 1 argument",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::ScaleU8 { src },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "normalize" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "normalize() expects a tensor input",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let mean =
                            expr_to_f32_vec(find_arg(args, 1, "mean", "normalize", expr.line)?, "mean")?;
                        let std =
                            expr_to_f32_vec(find_arg(args, 2, "std", "normalize", expr.line)?, "std")?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Norm { src, mean, std },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "center_crop" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "center_crop() expects (img, height=H, width=W)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let height = expr_to_usize(
                            find_arg(args, 1, "height", "center_crop", expr.line)?,
                            "height",
                        )?;
                        let width = expr_to_usize(
                            find_arg(args, 2, "width", "center_crop", expr.line)?,
                            "width",
                        )?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::CenterCrop { src, height, width },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "pad" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "pad() expects (img, top=T, bottom=B, left=L, right=R, value=V)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let top =
                            expr_to_usize(find_arg(args, 1, "top", "pad", expr.line)?, "top")?;
                        let bottom = expr_to_usize(
                            find_arg(args, 2, "bottom", "pad", expr.line)?,
                            "bottom",
                        )?;
                        let left =
                            expr_to_usize(find_arg(args, 3, "left", "pad", expr.line)?, "left")?;
                        let right = expr_to_usize(
                            find_arg(args, 4, "right", "pad", expr.line)?,
                            "right",
                        )?;
                        let value =
                            expr_to_u8(find_arg(args, 5, "value", "pad", expr.line)?, "value")?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Pad {
                                src,
                                top,
                                bottom,
                                left,
                                right,
                                value,
                            },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "grayscale" => {
                        if args.len() != 1 {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "grayscale() expects exactly 1 argument",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Grayscale { src },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "sample_frames" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "sample_frames() expects (clip, count=N)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let count = expr_to_usize(
                            find_arg(args, 1, "count", "sample_frames", expr.line)?,
                            "count",
                        )?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::SampleFrames { src, count },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "swap_channels" => {
                        if args.len() != 2 {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "swap_channels() expects (img, RGB -> BGR)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let (from, to) = match &args[1].value.kind {
                            PipeExprKind::Transition { from, to } => (
                                Color::parse(from)
                                    .map_err(|e| Diagnostic::new("E_COLOR_MISMATCH", args[1].line, e))?,
                                Color::parse(to)
                                    .map_err(|e| Diagnostic::new("E_COLOR_MISMATCH", args[1].line, e))?,
                            ),
                            _ => {
                                return Err(Diagnostic::new(
                                    "E_PIPE_SYNTAX",
                                    args[1].line,
                                    "swap_channels() second argument must be a color transition like RGB -> BGR",
                                ))
                            }
                        };
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::SwapChannels { src, from, to },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "permute" => {
                        if args.len() != 2 {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "permute() expects (tensor, FROM -> TO)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let (from, to) = match &args[1].value.kind {
                            PipeExprKind::Transition { from, to } => (
                                Layout::parse(from)
                                    .map_err(|e| Diagnostic::new("E_PIPE_SYNTAX", args[1].line, e))?,
                                Layout::parse(to)
                                    .map_err(|e| Diagnostic::new("E_PIPE_SYNTAX", args[1].line, e))?,
                            ),
                            _ => {
                                return Err(Diagnostic::new(
                                    "E_PIPE_SYNTAX",
                                    args[1].line,
                                    "permute() second argument must be a layout transition like HWC -> CHW",
                                ))
                            }
                        };
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Perm { src, from, to },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "unsqueeze" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "unsqueeze() expects (tensor, axis=N)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let axis =
                            expr_to_usize(find_arg(args, 1, "axis", "unsqueeze", expr.line)?, "axis")?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Unsq { src, axis },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "squeeze" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "squeeze() expects (tensor, axis=N)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let axis =
                            expr_to_usize(find_arg(args, 1, "axis", "squeeze", expr.line)?, "axis")?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Sq { src, axis },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "softmax" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "softmax() expects (tensor, axis=N)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let axis =
                            expr_to_usize(find_arg(args, 1, "axis", "softmax", expr.line)?, "axis")?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Softmax { src, axis },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "l2_norm" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "l2_norm() expects (tensor, axis=N)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let axis =
                            expr_to_usize(find_arg(args, 1, "axis", "l2_norm", expr.line)?, "axis")?;
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::L2Norm { src, axis },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "topk" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "topk() expects (probs, k=K, into=Prediction)",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let k = expr_to_usize(find_arg(args, 1, "k", "topk", expr.line)?, "k")?;
                        if let Some(into_arg) = args.iter().find(|a| a.name.as_deref() == Some("into")) {
                            match &into_arg.value.kind {
                                PipeExprKind::Ident(s) if s == "Prediction" => {}
                                PipeExprKind::Ident(other) => {
                                    return Err(Diagnostic::new(
                                        "E_PIPE_UNSUPPORTED",
                                        into_arg.line,
                                        format!("topk() into='{}' unsupported; v0.3.0 lowers into=Prediction", other),
                                    ))
                                }
                                _ => {
                                    return Err(Diagnostic::new(
                                        "E_PIPE_SYNTAX",
                                        into_arg.line,
                                        "topk() into= must be a struct identifier",
                                    ))
                                }
                            }
                        }
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::TopK { src, k },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    "sanitize" => {
                        if args.is_empty() {
                            return Err(Diagnostic::new(
                                "E_PIPE_SYNTAX",
                                expr.line,
                                "sanitize() expects (expr, policy=\"...\")",
                            ));
                        }
                        let src = self.lower_expr(&args[0].value)?;
                        let pol_expr = find_arg(args, 1, "policy", "sanitize", expr.line)?;
                        let policy_id = match &pol_expr.kind {
                            PipeExprKind::Str(s) => s.clone(),
                            _ => {
                                return Err(Diagnostic::new(
                                    "E_PIPE_SYNTAX",
                                    pol_expr.line,
                                    "sanitize() policy must be a string literal",
                                ))
                            }
                        };
                        let dst = self.alloc_reg();
                        self.instructions.push(Instruction {
                            dst: Some(dst.clone()),
                            op: Op::Sanitize { src, policy_id },
                            line: expr.line,
                        });
                        Ok(dst)
                    }
                    other => Err(Diagnostic::new(
                        "E_UNKNOWN_OP",
                        expr.line,
                        format!("unknown primitive or undeclared model '{}'", other),
                    )),
                }
            }
            _ => Err(Diagnostic::new(
                "E_PIPE_SYNTAX",
                expr.line,
                "expected variable reference or stage call in pipeline expression",
            )),
        }
    }
}

/// Lowers a `.pipe` source file directly into `ir::Program` bound against the host-owned
/// capability manifest (default-deny).
///
/// Security contract:
/// - Never forges capabilities: input, model, and return sink must match entries declared in `manifest`.
/// - Never synthesizes `@sanitize`: if `.pipe` omits explicit `sanitize(expr, policy="...")`, the
///   lowered `.zir` emits the tainted value directly so `checker::check_program` rejects it with
///   `E_TAINT_LEAK` whenever the host sink has `require_taint = "Clean"`.
pub fn lower_pipe_to_ir(
    pipe_src: &str,
    manifest: &HostManifest,
) -> Result<(Program, PipeMeta), Diagnostic> {
    let tokens = lex_pipe(pipe_src)?;
    let parsed = PipeParser { tokens, pos: 0 }.parse_program()?;

    if parsed.pipelines.len() != 1 {
        return Err(Diagnostic::new(
            "E_PIPE_UNSUPPORTED",
            0,
            format!(
                "v0.3.0 .pipe lowering expects exactly 1 pipeline definition, found {}",
                parsed.pipelines.len()
            ),
        ));
    }
    let pipe = &parsed.pipelines[0];
    if pipe.params.len() != 1 {
        return Err(Diagnostic::new(
            "E_PIPE_UNSUPPORTED",
            pipe.line,
            format!(
                "v0.3.0 .pipe lowering expects exactly 1 input parameter, found {}",
                pipe.params.len()
            ),
        ));
    }

    let mut uses = Vec::new();
    let mut ctx = LowerCtx {
        next_reg: 0,
        env: BTreeMap::new(),
        model_caps: BTreeMap::new(),
        instructions: Vec::new(),
    };

    // 1. Bind input parameter to matching host input capability (default-deny).
    let (param_name, param_ty, param_line) = &pipe.params[0];
    let matching_inputs: Vec<&String> = manifest
        .caps
        .iter()
        .filter_map(|(cap_name, spec)| match spec {
            CapSpec::Input { out_ty, .. } if out_ty == param_ty => Some(cap_name),
            _ => None,
        })
        .collect();
    let input_manifest_name = match matching_inputs.as_slice() {
        [only] => (*only).clone(),
        [] => {
            return Err(Diagnostic::new(
                "E_CAP_DENIED",
                *param_line,
                format!(
                    "no host manifest input capability matches parameter '{}' of type {}",
                    param_name, param_ty
                ),
            )
            .with_help("declare a matching kind = \"input\" capability in --manifest <host.toml>"))
        }
        _ => {
            return Err(Diagnostic::new(
                "E_CAP_AMBIGUOUS",
                *param_line,
                format!(
                    "multiple host manifest input capabilities match type {}",
                    param_ty
                ),
            ))
        }
    };
    uses.push(CapUse {
        cap_id: "$in0".to_string(),
        manifest_name: input_manifest_name,
        line: *param_line,
    });

    // 2. Bind each declared ONNX model to a matching host ONNX capability (default-deny).
    for (idx, m) in parsed.models.iter().enumerate() {
        let matching_models: Vec<&String> = manifest
            .caps
            .iter()
            .filter_map(|(cap_name, spec)| match spec {
                CapSpec::Onnx {
                    path,
                    in_ty,
                    out_ty,
                    ..
                } if path == &m.path && in_ty == &m.input && out_ty == &m.output => Some(cap_name),
                _ => None,
            })
            .collect();
        let model_manifest_name = match matching_models.as_slice() {
            [only] => (*only).clone(),
            [] => {
                // Distinguish missing path vs contract mismatch for helpful diagnostics.
                let path_exists = manifest.caps.values().any(|spec| {
                    matches!(spec, CapSpec::Onnx { path, .. } if path == &m.path)
                });
                if path_exists {
                    return Err(Diagnostic::new(
                        "E_MODEL_CONTRACT",
                        m.line,
                        format!(
                            "model '{}' ({}) input/output contract does not match the host manifest",
                            m.name, m.path
                        ),
                    ));
                }
                return Err(Diagnostic::new(
                    "E_CAP_DENIED",
                    m.line,
                    format!(
                        "model '{}' ({}) is not granted by the host manifest",
                        m.name, m.path
                    ),
                )
                .with_help("declare a matching kind = \"onnx\" capability in --manifest <host.toml>"));
            }
            _ => {
                return Err(Diagnostic::new(
                    "E_CAP_AMBIGUOUS",
                    m.line,
                    format!("multiple host manifest onnx capabilities match '{}'", m.path),
                ))
            }
        };
        let cap_id = format!("$m{}", idx);
        uses.push(CapUse {
            cap_id: cap_id.clone(),
            manifest_name: model_manifest_name,
            line: m.line,
        });
        ctx.model_caps.insert(m.name.clone(), cap_id);
    }

    // 3. Bind pipeline return type to matching host sink capability (default-deny).
    let matching_sinks: Vec<&String> = manifest
        .caps
        .iter()
        .filter_map(|(cap_name, spec)| match spec {
            CapSpec::Sink { in_ty, .. } if in_ty == &pipe.ret_type => Some(cap_name),
            _ => None,
        })
        .collect();
    let sink_manifest_name = match matching_sinks.as_slice() {
        [only] => (*only).clone(),
        [] => {
            return Err(Diagnostic::new(
                "E_CAP_DENIED",
                pipe.ret_line,
                format!(
                    "no host manifest sink capability matches pipeline return type {}",
                    pipe.ret_type
                ),
            )
            .with_help("declare a matching kind = \"sink\" capability in --manifest <host.toml>"))
        }
        _ => {
            return Err(Diagnostic::new(
                "E_CAP_AMBIGUOUS",
                pipe.ret_line,
                format!(
                    "multiple host manifest sink capabilities match return type {}",
                    pipe.ret_type
                ),
            ))
        }
    };
    uses.push(CapUse {
        cap_id: "$s0".to_string(),
        manifest_name: sink_manifest_name,
        line: pipe.ret_line,
    });

    // 4. Emit @read $in0 for the input parameter.
    let in_reg = ctx.alloc_reg();
    ctx.instructions.push(Instruction {
        dst: Some(in_reg.clone()),
        op: Op::Read {
            cap_id: "$in0".to_string(),
        },
        line: *param_line,
    });
    ctx.env.insert(param_name.clone(), in_reg);

    // 5. Lower every sequential binding into SSA instructions (no type/taint checks duplicated here;
    //    checker::check_program remains the sole static verifier).
    for b in &pipe.bindings {
        if ctx.env.contains_key(&b.name) {
            return Err(Diagnostic::new(
                "E_SSA_REDEF",
                b.line,
                format!("duplicate binding '{}' in .pipe pipeline", b.name),
            ));
        }
        let reg = ctx.lower_expr(&b.expr)?;
        ctx.env.insert(b.name.clone(), reg);
    }

    // 6. Lower return expression and emit @emit $s0 <reg> (NEVER injects @sanitize).
    let ret_reg = ctx.lower_expr(&pipe.ret_expr)?;
    ctx.instructions.push(Instruction {
        dst: None,
        op: Op::Emit {
            cap_id: "$s0".to_string(),
            src: ret_reg,
        },
        line: pipe.ret_expr.line,
    });

    Ok((
        Program {
            uses,
            instructions: ctx.instructions,
        },
        PipeMeta {
            pipeline_name: pipe.name.clone(),
            struct_names: parsed.struct_names,
        },
    ))
}
