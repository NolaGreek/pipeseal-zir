use alloc::vec;
use alloc::vec::Vec;
use burn::tensor::Tensor;
use core::fmt;

const PRECISION_BITS: i32 = 22;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    pub class_id: u32,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineError {
    InputLength { expected: usize, actual: usize },
    EmptyWeights,
    InvalidDimensions,
    ShapeMismatch,
    NonFiniteValues,
    TensorRead,
    SanitizerViolation(&'static str),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PipelineError::InputLength { expected, actual } => {
                write!(f, "input buffer length mismatch: expected {}, got {}", expected, actual)
            }
            PipelineError::EmptyWeights => write!(f, "model weight buffer is empty"),
            PipelineError::InvalidDimensions => write!(f, "invalid image or tensor dimensions"),
            PipelineError::ShapeMismatch => write!(f, "runtime tensor shape mismatch"),
            PipelineError::NonFiniteValues => write!(f, "non-finite floating-point value encountered"),
            PipelineError::TensorRead => write!(f, "failed to read Burn tensor data"),
            PipelineError::SanitizerViolation(reason) => {
                write!(f, "runtime sanitizer violation: {}", reason)
            }
        }
    }
}

pub fn read_rgb_u8(rgb_u8: &[u8], height: usize, width: usize) -> Result<Vec<u8>, PipelineError> {
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = height
        .checked_mul(width)
        .and_then(|px| px.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    if rgb_u8.len() != expected {
        return Err(PipelineError::InputLength {
            expected,
            actual: rgb_u8.len(),
        });
    }
    Ok(rgb_u8.to_vec())
}

#[inline]
fn bilinear_filter(x: f64) -> f64 {
    let ax = if x < 0.0 { -x } else { x };
    if ax < 1.0 {
        1.0 - ax
    } else {
        0.0
    }
}

fn precompute_coeffs(in_size: usize, out_size: usize) -> (Vec<(usize, usize)>, Vec<Vec<i32>>) {
    let scale = (in_size as f64) / (out_size as f64);
    let filterscale = if scale >= 1.0 { scale } else { 1.0 };
    let support = filterscale;
    let ss_scale = 1.0 / filterscale;
    let scale_fp = (1_i64 << PRECISION_BITS) as f64;

    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = Vec::with_capacity(out_size);

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as isize;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as isize;
        if xmax > in_size as isize {
            xmax = in_size as isize;
        }
        let xmin_u = xmin as usize;
        let count = if xmax > xmin { (xmax - xmin) as usize } else { 0 };
        bounds.push((xmin_u, count));

        let mut row = Vec::with_capacity(count);
        let mut ww = 0.0_f64;
        for x in 0..count {
            let w = bilinear_filter(((x + xmin_u) as f64 - center + 0.5) * ss_scale);
            row.push(w);
            ww += w;
        }

        let mut qrow = Vec::with_capacity(count);
        for w in row {
            let wf = if ww != 0.0 { w / ww } else { 0.0 };
            let q = if wf < 0.0 {
                (-0.5 + wf * scale_fp) as i32
            } else {
                (0.5 + wf * scale_fp) as i32
            };
            qrow.push(q);
        }
        kk.push(qrow);
    }

    (bounds, kk)
}

#[inline]
fn clip8(v: i64) -> u8 {
    let shifted = v >> PRECISION_BITS;
    if shifted <= 0 {
        0
    } else if shifted >= 255 {
        255
    } else {
        shifted as u8
    }
}

/// Bit-exact `#![no_std]` port of Pillow's 2-pass separable BILINEAR resampler
/// (f64 filter weights quantized to 22-bit signed fixed point).
pub fn resize_pil12_rgb(
    rgb: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>, PipelineError> {
    if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = in_h
        .checked_mul(in_w)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    if rgb.len() != expected {
        return Err(PipelineError::InputLength {
            expected,
            actual: rgb.len(),
        });
    }
    if in_h == out_h && in_w == out_w {
        return Ok(rgb.to_vec());
    }

    let init = 1_i64 << (PRECISION_BITS - 1);

    // Horizontal pass: (in_h, in_w, 3) -> (in_h, out_w, 3)
    let temp: Vec<u8> = if in_w == out_w {
        rgb.to_vec()
    } else {
        let (h_bounds, h_kk) = precompute_coeffs(in_w, out_w);
        let mut buf = vec![0_u8; in_h * out_w * 3];
        for y in 0..in_h {
            let row_in = y * in_w * 3;
            let row_out = y * out_w * 3;
            for x in 0..out_w {
                let (xmin, count) = h_bounds[x];
                let coeffs = &h_kk[x];
                let mut ss0 = init;
                let mut ss1 = init;
                let mut ss2 = init;
                for i in 0..count {
                    let idx = row_in + (xmin + i) * 3;
                    let c = coeffs[i] as i64;
                    ss0 += (rgb[idx] as i64) * c;
                    ss1 += (rgb[idx + 1] as i64) * c;
                    ss2 += (rgb[idx + 2] as i64) * c;
                }
                let oidx = row_out + x * 3;
                buf[oidx] = clip8(ss0);
                buf[oidx + 1] = clip8(ss1);
                buf[oidx + 2] = clip8(ss2);
            }
        }
        buf
    };

    // Vertical pass: (in_h, out_w, 3) -> (out_h, out_w, 3)
    if in_h == out_h {
        return Ok(temp);
    }

    let (v_bounds, v_kk) = precompute_coeffs(in_h, out_h);
    let mut out = vec![0_u8; out_h * out_w * 3];
    for y in 0..out_h {
        let (ymin, count) = v_bounds[y];
        let coeffs = &v_kk[y];
        let row_out = y * out_w * 3;
        for x in 0..out_w {
            let mut ss0 = init;
            let mut ss1 = init;
            let mut ss2 = init;
            for i in 0..count {
                let idx = ((ymin + i) * out_w + x) * 3;
                let c = coeffs[i] as i64;
                ss0 += (temp[idx] as i64) * c;
                ss1 += (temp[idx + 1] as i64) * c;
                ss2 += (temp[idx + 2] as i64) * c;
            }
            let oidx = row_out + x * 3;
            out[oidx] = clip8(ss0);
            out[oidx + 1] = clip8(ss1);
            out[oidx + 2] = clip8(ss2);
        }
    }

    Ok(out)
}

pub fn scale_u8(src: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len());
    for &b in src {
        out.push((b as f32) / 255.0_f32);
    }
    out
}

pub fn norm_hwc(src: &[f32], mean: [f32; 3], std: [f32; 3]) -> Result<Vec<f32>, PipelineError> {
    if src.len() % 3 != 0 {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(src.len());
    for chunk in src.chunks_exact(3) {
        out.push((chunk[0] - mean[0]) / std[0]);
        out.push((chunk[1] - mean[1]) / std[1]);
        out.push((chunk[2] - mean[2]) / std[2]);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn norm_chw(
    src: &[f32],
    height: usize,
    width: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != plane * 3 {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(src.len());
    for c in 0..3 {
        let base = c * plane;
        for i in 0..plane {
            out.push((src[base + i] - mean[c]) / std[c]);
        }
    }
    Ok(out)
}

pub fn perm_hwc_to_chw(
    src: &[f32],
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<f32>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = vec![0.0_f32; expected];
    for y in 0..height {
        for x in 0..width {
            let p = y * width + x;
            let in_base = p * channels;
            for c in 0..channels {
                out[c * plane + p] = src[in_base + c];
            }
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_chw_to_hwc(
    src: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = vec![0.0_f32; expected];
    for y in 0..height {
        for x in 0..width {
            let p = y * width + x;
            let out_base = p * channels;
            for c in 0..channels {
                out[out_base + c] = src[c * plane + p];
            }
        }
    }
    Ok(out)
}

pub fn squeeze_nc_to_c(tensor: Tensor<2>) -> Result<Vec<f32>, PipelineError> {
    let [batch, classes] = tensor.dims();
    if batch != 1 || classes == 0 {
        return Err(PipelineError::ShapeMismatch);
    }
    let values = tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|_| PipelineError::TensorRead)?;
    if values.len() != classes {
        return Err(PipelineError::ShapeMismatch);
    }
    Ok(values)
}

pub fn softmax_1d(logits: &[f32]) -> Result<Vec<f32>, PipelineError> {
    if logits.is_empty() {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if !x.is_finite() {
            return Err(PipelineError::NonFiniteValues);
        }
        if x > max_v {
            max_v = x;
        }
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f32;
    for &x in logits {
        let e = libm::expf(x - max_v);
        exps.push(e);
        sum += e;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(PipelineError::NonFiniteValues);
    }
    for v in &mut exps {
        *v /= sum;
    }
    Ok(exps)
}

pub fn topk(probs: &[f32], k: usize) -> Result<Vec<Prediction>, PipelineError> {
    if k == 0 || k > probs.len() {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut indexed: Vec<Prediction> = Vec::with_capacity(probs.len());
    for (idx, &score) in probs.iter().enumerate() {
        let class_id = u32::try_from(idx).map_err(|_| PipelineError::InvalidDimensions)?;
        indexed.push(Prediction { class_id, score });
    }
    indexed.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.class_id.cmp(&b.class_id))
    });
    indexed.truncate(k);
    Ok(indexed)
}

/// Non-panicking runtime sanitizer corresponding to `@sanitize %reg topk_bounds(k=K,classes=C)`.
pub fn sanitize_topk_bounds(
    preds: Vec<Prediction>,
    k: usize,
    classes: usize,
) -> Result<Vec<Prediction>, PipelineError> {
    if preds.len() != k {
        return Err(PipelineError::SanitizerViolation(
            "prediction count does not match k",
        ));
    }
    let mut prev_score: Option<f32> = None;
    for p in &preds {
        if (p.class_id as usize) >= classes {
            return Err(PipelineError::SanitizerViolation(
                "class_id out of allowed bounds",
            ));
        }
        if !p.score.is_finite() {
            return Err(PipelineError::SanitizerViolation(
                "non-finite prediction score",
            ));
        }
        if p.score < 0.0 || p.score > 1.0 {
            return Err(PipelineError::SanitizerViolation(
                "prediction score outside [0.0, 1.0]",
            ));
        }
        if let Some(prev) = prev_score {
            if p.score > prev {
                return Err(PipelineError::SanitizerViolation(
                    "predictions are not sorted in descending score order",
                ));
            }
        }
        prev_score = Some(p.score);
    }
    Ok(preds)
}
