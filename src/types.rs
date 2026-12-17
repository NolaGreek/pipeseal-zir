use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    U8,
    F32,
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::U8 => write!(f, "u8"),
            DType::F32 => write!(f, "f32"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Fixed(usize),
    Sym(String),
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Fixed(n) => write!(f, "{}", n),
            Dim::Sym(s) => write!(f, "{}", s),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Hwc,
    Chw,
    Nhwc,
    Nchw,
    Thwc,
    Cthw,
    Tchw,
    Ncthw,
    Ntchw,
    Nc,
    C,
}

impl Layout {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "HWC" => Ok(Layout::Hwc),
            "CHW" => Ok(Layout::Chw),
            "NHWC" => Ok(Layout::Nhwc),
            "NCHW" => Ok(Layout::Nchw),
            "THWC" => Ok(Layout::Thwc),
            "CTHW" => Ok(Layout::Cthw),
            "TCHW" => Ok(Layout::Tchw),
            "NCTHW" => Ok(Layout::Ncthw),
            "NTCHW" => Ok(Layout::Ntchw),
            "NC" => Ok(Layout::Nc),
            "C" => Ok(Layout::C),
            _ => Err(format!("unknown layout '{}'", s)),
        }
    }

    pub fn channel_axis(&self) -> Option<usize> {
        match self {
            Layout::Hwc => Some(2),
            Layout::Chw => Some(0),
            Layout::Nhwc => Some(3),
            Layout::Nchw => Some(1),
            Layout::Thwc => Some(3),
            Layout::Cthw => Some(0),
            Layout::Tchw => Some(1),
            Layout::Ncthw => Some(1),
            Layout::Ntchw => Some(2),
            Layout::Nc => Some(1),
            Layout::C => Some(0),
        }
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Layout::Hwc => write!(f, "HWC"),
            Layout::Chw => write!(f, "CHW"),
            Layout::Nhwc => write!(f, "NHWC"),
            Layout::Nchw => write!(f, "NCHW"),
            Layout::Thwc => write!(f, "THWC"),
            Layout::Cthw => write!(f, "CTHW"),
            Layout::Tchw => write!(f, "TCHW"),
            Layout::Ncthw => write!(f, "NCTHW"),
            Layout::Ntchw => write!(f, "NTCHW"),
            Layout::Nc => write!(f, "NC"),
            Layout::C => write!(f, "C"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    Rgb,
    Bgr,
    Gray,
    None,
}

impl Color {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "RGB" => Ok(Color::Rgb),
            "BGR" => Ok(Color::Bgr),
            "Gray" => Ok(Color::Gray),
            "None" => Ok(Color::None),
            _ => Err(format!("unsupported color space '{}'", s)),
        }
    }

    pub fn expected_channels(&self) -> Option<usize> {
        match self {
            Color::Rgb | Color::Bgr => Some(3),
            Color::Gray => Some(1),
            Color::None => None,
        }
    }
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Color::Rgb => write!(f, "RGB"),
            Color::Bgr => write!(f, "BGR"),
            Color::Gray => write!(f, "Gray"),
            Color::None => write!(f, "None"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Domain {
    U255,
    Unit,
    Norm { mean: Vec<f32>, std: Vec<f32> },
    Logits,
    Probs,
    Embed,
}

impl fmt::Display for Domain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Domain::U255 => write!(f, "U255"),
            Domain::Unit => write!(f, "Unit"),
            Domain::Norm { mean, std } => {
                let ms: Vec<String> = mean.iter().map(|v| format!("{}", v)).collect();
                let ss: Vec<String> = std.iter().map(|v| format!("{}", v)).collect();
                write!(f, "Norm({}|{})", ms.join(","), ss.join(","))
            }
            Domain::Logits => write!(f, "Logits"),
            Domain::Probs => write!(f, "Probs"),
            Domain::Embed => write!(f, "Embed"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TensorType {
    pub dtype: DType,
    pub shape: Vec<Dim>,
    pub layout: Layout,
    pub color: Color,
    pub domain: Domain,
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dims: Vec<String> = self.shape.iter().map(|d| d.to_string()).collect();
        match self.color {
            Color::None => write!(
                f,
                "{}[{}]:{}:{}",
                self.dtype,
                dims.join(","),
                self.layout,
                self.domain
            ),
            _ => write!(
                f,
                "{}[{}]:{}:{}:{}",
                self.dtype,
                dims.join(","),
                self.layout,
                self.color,
                self.domain
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ValueType {
    Tensor(TensorType),
    List { elem: String, len: usize },
    BatchList { elem: String, batch: usize, len: usize },
}

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValueType::Tensor(t) => write!(f, "{}", t),
            ValueType::List { elem, len } => write!(f, "List[{},{}]", elem, len),
            ValueType::BatchList { elem, batch, len } => {
                write!(f, "BatchList[{},{},{}]", elem, batch, len)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Taint {
    Clean,
    Tainted,
}

impl fmt::Display for Taint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Taint::Clean => write!(f, "Clean"),
            Taint::Tainted => write!(f, "Tainted"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub line: usize,
    pub message: String,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn new(code: &'static str, line: usize, message: impl Into<String>) -> Self {
        Self {
            code,
            line,
            message: message.into(),
            help: None,
        }
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "error[{}] (line {}): {}", self.code, self.line, self.message)?;
        } else {
            write!(f, "error[{}]: {}", self.code, self.message)?;
        }
        if let Some(help) = &self.help {
            write!(f, "\n  help: {}", help)?;
        }
        Ok(())
    }
}

pub fn parse_f32_list(s: &str) -> Result<Vec<f32>, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty numeric list".to_string());
    }
    let mut out = Vec::new();
    for item in trimmed.split(',') {
        let v: f32 = item
            .trim()
            .parse()
            .map_err(|_| format!("invalid f32 literal '{}'", item.trim()))?;
        if !v.is_finite() {
            return Err(format!("non-finite f32 literal '{}'", item.trim()));
        }
        out.push(v);
    }
    Ok(out)
}

pub fn parse_value_type(raw: &str) -> Result<ValueType, String> {
    let s = raw.trim();
    if let Some(inner) = s
        .strip_prefix("BatchList[")
        .and_then(|x| x.strip_suffix(']'))
    {
        let parts: Vec<&str> = inner.split(',').collect();
        if parts.len() != 3 {
            return Err(format!("malformed BatchList type '{}'; expected BatchList[Elem,N,K]", s));
        }
        let elem_name = parts[0].trim();
        if elem_name.is_empty() {
            return Err(format!("empty element type in '{}'", s));
        }
        let batch: usize = parts[1]
            .trim()
            .parse()
            .map_err(|_| format!("invalid batch size in '{}'", s))?;
        let len: usize = parts[2]
            .trim()
            .parse()
            .map_err(|_| format!("invalid per-item length in '{}'", s))?;
        if batch == 0 || len == 0 {
            return Err(format!("BatchList batch and per-item length must be > 0 in '{}'", s));
        }
        return Ok(ValueType::BatchList {
            elem: elem_name.to_string(),
            batch,
            len,
        });
    }

    if let Some(inner) = s.strip_prefix("List[").and_then(|x| x.strip_suffix(']')) {
        let (elem, len_str) = inner
            .split_once(',')
            .ok_or_else(|| format!("malformed List type '{}'", s))?;
        let elem_name = elem.trim();
        if elem_name.is_empty() {
            return Err(format!("empty element type in '{}'", s));
        }
        let len: usize = len_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid list length in '{}'", s))?;
        return Ok(ValueType::List {
            elem: elem_name.to_string(),
            len,
        });
    }

    let parts: Vec<&str> = s.split(':').collect();
    let (head, layout_str, color_str, domain_str) = match parts.len() {
        3 => (parts[0], parts[1], None, parts[2]),
        4 => (parts[0], parts[1], Some(parts[2]), parts[3]),
        _ => return Err(format!("malformed tensor type '{}'", s)),
    };

    let open = head
        .find('[')
        .ok_or_else(|| format!("missing '[' in tensor type '{}'", s))?;
    if !head.ends_with(']') {
        return Err(format!("missing ']' in tensor type '{}'", s));
    }
    let dtype = match &head[..open] {
        "u8" => DType::U8,
        "f32" => DType::F32,
        other => return Err(format!("unsupported dtype '{}'", other)),
    };

    let dims_str = &head[open + 1..head.len() - 1];
    let mut shape = Vec::new();
    for d in dims_str.split(',') {
        let dt = d.trim();
        if dt.is_empty() {
            return Err(format!("empty dimension in '{}'", s));
        }
        if let Ok(n) = dt.parse::<usize>() {
            shape.push(Dim::Fixed(n));
        } else {
            shape.push(Dim::Sym(dt.to_string()));
        }
    }

    let layout = Layout::parse(layout_str)?;
    let color = match color_str {
        None => Color::None,
        Some(s) => Color::parse(s)?,
    };

    let domain = match domain_str {
        "U255" => Domain::U255,
        "Unit" => Domain::Unit,
        "Logits" => Domain::Logits,
        "Probs" => Domain::Probs,
        "Embed" => Domain::Embed,
        other => {
            if let Some(inner) = other.strip_prefix("Norm(").and_then(|x| x.strip_suffix(')')) {
                let (mean_s, std_s) = inner
                    .split_once('|')
                    .ok_or_else(|| format!("Norm domain must use 'mean|std' separator in '{}'", s))?;
                let mean = parse_f32_list(mean_s)?;
                let std = parse_f32_list(std_s)?;
                if mean.len() != std.len() {
                    return Err("Norm mean and std channel counts do not match".to_string());
                }
                if std.iter().any(|&v| v <= 0.0) {
                    return Err("Norm std values must be strictly greater than 0.0".to_string());
                }
                Domain::Norm { mean, std }
            } else {
                return Err(format!("unsupported domain '{}'", other));
            }
        }
    };

    if let (Some(exp_c), Some(ch_ax)) = (color.expected_channels(), layout.channel_axis()) {
        if let Some(Dim::Fixed(actual_c)) = shape.get(ch_ax) {
            if *actual_c != exp_c {
                return Err(format!(
                    "color {} requires {} channel(s) on axis {}, found {}",
                    color, exp_c, ch_ax, actual_c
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
