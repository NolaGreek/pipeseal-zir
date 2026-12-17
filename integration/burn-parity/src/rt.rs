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

#[allow(dead_code)]
#[inline]
pub fn checked_add_dim(dim: usize, delta: usize) -> Result<usize, PipelineError> {
    dim.checked_add(delta).ok_or(PipelineError::InvalidDimensions)
}

#[allow(dead_code)]
pub fn read_image_u8(
    bytes: &[u8],
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<u8>, PipelineError> {
    if height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = height
        .checked_mul(width)
        .and_then(|px| px.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    if bytes.len() != expected {
        return Err(PipelineError::InputLength {
            expected,
            actual: bytes.len(),
        });
    }
    Ok(bytes.to_vec())
}

/// Bit-exact `#![no_std]` 1-channel Grayscale port of Pillow's 2-pass separable BILINEAR resampler.
#[allow(dead_code)]
pub fn resize_pil12_gray(
    gray: &[u8],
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
        .ok_or(PipelineError::InvalidDimensions)?;
    if gray.len() != expected {
        return Err(PipelineError::InputLength {
            expected,
            actual: gray.len(),
        });
    }
    if in_h == out_h && in_w == out_w {
        return Ok(gray.to_vec());
    }

    let init = 1_i64 << (PRECISION_BITS - 1);

    let temp: Vec<u8> = if in_w == out_w {
        gray.to_vec()
    } else {
        let (h_bounds, h_kk) = precompute_coeffs(in_w, out_w);
        let temp_len = in_h
            .checked_mul(out_w)
            .ok_or(PipelineError::InvalidDimensions)?;
        let mut buf = vec![0_u8; temp_len];
        for y in 0..in_h {
            let row_in = y * in_w;
            let row_out = y * out_w;
            for x in 0..out_w {
                let (xmin, count) = h_bounds[x];
                let coeffs = &h_kk[x];
                let mut ss = init;
                for i in 0..count {
                    ss += (gray[row_in + xmin + i] as i64) * (coeffs[i] as i64);
                }
                buf[row_out + x] = clip8(ss);
            }
        }
        buf
    };

    if in_h == out_h {
        return Ok(temp);
    }

    let (v_bounds, v_kk) = precompute_coeffs(in_h, out_h);
    let out_len = out_h
        .checked_mul(out_w)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = vec![0_u8; out_len];
    for y in 0..out_h {
        let (ymin, count) = v_bounds[y];
        let coeffs = &v_kk[y];
        let row_out = y * out_w;
        for x in 0..out_w {
            let mut ss = init;
            for i in 0..count {
                ss += (temp[(ymin + i) * out_w + x] as i64) * (coeffs[i] as i64);
            }
            out[row_out + x] = clip8(ss);
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn center_crop_hwc_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    channels: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>, PipelineError> {
    if in_h == 0
        || in_w == 0
        || channels == 0
        || out_h == 0
        || out_w == 0
        || out_h > in_h
        || out_w > in_w
    {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = in_h
        .checked_mul(in_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let top = (in_h - out_h) / 2;
    let left = (in_w - out_w) / 2;
    let row_bytes = out_w
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    let out_len = out_h
        .checked_mul(row_bytes)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_len);
    for y in 0..out_h {
        let start = ((top + y) * in_w + left) * channels;
        out.extend_from_slice(&src[start..start + row_bytes]);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn center_crop_hwc_f32(
    src: &[f32],
    in_h: usize,
    in_w: usize,
    channels: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>, PipelineError> {
    if in_h == 0
        || in_w == 0
        || channels == 0
        || out_h == 0
        || out_w == 0
        || out_h > in_h
        || out_w > in_w
    {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = in_h
        .checked_mul(in_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let top = (in_h - out_h) / 2;
    let left = (in_w - out_w) / 2;
    let row_elems = out_w
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    let out_len = out_h
        .checked_mul(row_elems)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_len);
    for y in 0..out_h {
        let start = ((top + y) * in_w + left) * channels;
        out.extend_from_slice(&src[start..start + row_elems]);
    }
    Ok(out)
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn pad_hwc_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    channels: usize,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    value: u8,
) -> Result<Vec<u8>, PipelineError> {
    if in_h == 0 || in_w == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = in_h
        .checked_mul(in_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let out_h = in_h
        .checked_add(top)
        .and_then(|v| v.checked_add(bottom))
        .ok_or(PipelineError::InvalidDimensions)?;
    let out_w = in_w
        .checked_add(left)
        .and_then(|v| v.checked_add(right))
        .ok_or(PipelineError::InvalidDimensions)?;
    let out_len = out_h
        .checked_mul(out_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    if top == 0 && bottom == 0 && left == 0 && right == 0 {
        return Ok(src.to_vec());
    }
    let mut out = vec![value; out_len];
    let in_row = in_w * channels;
    for y in 0..in_h {
        let src_start = y * in_row;
        let dst_start = ((y + top) * out_w + left) * channels;
        out[dst_start..dst_start + in_row].copy_from_slice(&src[src_start..src_start + in_row]);
    }
    Ok(out)
}

#[allow(dead_code)]
#[inline]
fn bt601_rgb_to_l(r: u8, g: u8, b: u8) -> u8 {
    (((r as u32) * 19595 + (g as u32) * 38470 + (b as u32) * 7471 + 32768) >> 16) as u8
}

#[allow(dead_code)]
pub fn grayscale_hwc_rgb_u8(src: &[u8], height: usize, width: usize) -> Result<Vec<u8>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(3)
        .ok_or(PipelineError::InvalidDimensions)?;
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(plane);
    for px in src.chunks_exact(3) {
        out.push(bt601_rgb_to_l(px[0], px[1], px[2]));
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn grayscale_hwc_bgr_u8(src: &[u8], height: usize, width: usize) -> Result<Vec<u8>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(3)
        .ok_or(PipelineError::InvalidDimensions)?;
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(plane);
    for px in src.chunks_exact(3) {
        out.push(bt601_rgb_to_l(px[2], px[1], px[0]));
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn grayscale_chw_rgb_u8(src: &[u8], height: usize, width: usize) -> Result<Vec<u8>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(3)
        .ok_or(PipelineError::InvalidDimensions)?;
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(plane);
    for i in 0..plane {
        out.push(bt601_rgb_to_l(src[i], src[plane + i], src[2 * plane + i]));
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn grayscale_chw_bgr_u8(src: &[u8], height: usize, width: usize) -> Result<Vec<u8>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(3)
        .ok_or(PipelineError::InvalidDimensions)?;
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(plane);
    for i in 0..plane {
        out.push(bt601_rgb_to_l(src[2 * plane + i], src[plane + i], src[i]));
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn swap_channels_hwc_u8(src: &[u8], height: usize, width: usize) -> Result<Vec<u8>, PipelineError> {
    let expected = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for px in src.chunks_exact(3) {
        out.push(px[2]);
        out.push(px[1]);
        out.push(px[0]);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn swap_channels_hwc_f32(src: &[f32], height: usize, width: usize) -> Result<Vec<f32>, PipelineError> {
    let expected = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for px in src.chunks_exact(3) {
        out.push(px[2]);
        out.push(px[1]);
        out.push(px[0]);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn swap_channels_chw_u8(src: &[u8], height: usize, width: usize) -> Result<Vec<u8>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(3)
        .ok_or(PipelineError::InvalidDimensions)?;
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    out.extend_from_slice(&src[2 * plane..3 * plane]);
    out.extend_from_slice(&src[plane..2 * plane]);
    out.extend_from_slice(&src[..plane]);
    Ok(out)
}

#[allow(dead_code)]
pub fn swap_channels_chw_f32(src: &[f32], height: usize, width: usize) -> Result<Vec<f32>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(3)
        .ok_or(PipelineError::InvalidDimensions)?;
    if height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    out.extend_from_slice(&src[2 * plane..3 * plane]);
    out.extend_from_slice(&src[plane..2 * plane]);
    out.extend_from_slice(&src[..plane]);
    Ok(out)
}

#[allow(dead_code)]
pub fn norm_hwc_c1(src: &[f32], mean: [f32; 1], std: [f32; 1]) -> Result<Vec<f32>, PipelineError> {
    let mut out = Vec::with_capacity(src.len());
    for &v in src {
        out.push((v - mean[0]) / std[0]);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn norm_chw_c1(
    src: &[f32],
    height: usize,
    width: usize,
    mean: [f32; 1],
    std: [f32; 1],
) -> Result<Vec<f32>, PipelineError> {
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != plane {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(plane);
    for &v in src {
        out.push((v - mean[0]) / std[0]);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_hwc_to_chw_u8(
    src: &[u8],
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<u8>, PipelineError> {
    if height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = vec![0_u8; expected];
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
pub fn perm_chw_to_hwc_u8(
    src: &[u8],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let plane = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = vec![0_u8; expected];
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

// ============================================================================
// v0.5.0 Additive Static-Batch (NHWC/NCHW/NC) and L2-Embedding Runtime Helpers
// All single-image helpers above remain unmodified for bit-exact parity.
// ============================================================================

#[allow(dead_code)]
pub fn read_batch_image_u8(
    bytes: &[u8],
    batch: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 || height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = batch
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .and_then(|v| v.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    if bytes.len() != expected {
        return Err(PipelineError::InputLength {
            expected,
            actual: bytes.len(),
        });
    }
    Ok(bytes.to_vec())
}

#[allow(dead_code)]
pub fn resize_pil12_rgb_batch(
    rgb: &[u8],
    batch: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = in_h
        .checked_mul(in_w)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if rgb.len() != expected {
        return Err(PipelineError::InputLength {
            expected,
            actual: rgb.len(),
        });
    }
    let out_frame = out_h
        .checked_mul(out_w)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let out_total = batch
        .checked_mul(out_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_total);
    for b in 0..batch {
        let start = b * in_frame;
        let resized = resize_pil12_rgb(&rgb[start..start + in_frame], in_h, in_w, out_h, out_w)?;
        out.extend_from_slice(&resized);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn resize_pil12_gray_batch(
    gray: &[u8],
    batch: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = in_h
        .checked_mul(in_w)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if gray.len() != expected {
        return Err(PipelineError::InputLength {
            expected,
            actual: gray.len(),
        });
    }
    let out_frame = out_h
        .checked_mul(out_w)
        .ok_or(PipelineError::InvalidDimensions)?;
    let out_total = batch
        .checked_mul(out_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_total);
    for b in 0..batch {
        let start = b * in_frame;
        let resized = resize_pil12_gray(&gray[start..start + in_frame], in_h, in_w, out_h, out_w)?;
        out.extend_from_slice(&resized);
    }
    Ok(out)
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn center_crop_nhwc_u8(
    src: &[u8],
    batch: usize,
    in_h: usize,
    in_w: usize,
    channels: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = in_h
        .checked_mul(in_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let out_frame = out_h
        .checked_mul(out_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let out_total = batch
        .checked_mul(out_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_total);
    for b in 0..batch {
        let start = b * in_frame;
        let cropped = center_crop_hwc_u8(
            &src[start..start + in_frame],
            in_h,
            in_w,
            channels,
            out_h,
            out_w,
        )?;
        out.extend_from_slice(&cropped);
    }
    Ok(out)
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn center_crop_nhwc_f32(
    src: &[f32],
    batch: usize,
    in_h: usize,
    in_w: usize,
    channels: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = in_h
        .checked_mul(in_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let out_frame = out_h
        .checked_mul(out_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let out_total = batch
        .checked_mul(out_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_total);
    for b in 0..batch {
        let start = b * in_frame;
        let cropped = center_crop_hwc_f32(
            &src[start..start + in_frame],
            in_h,
            in_w,
            channels,
            out_h,
            out_w,
        )?;
        out.extend_from_slice(&cropped);
    }
    Ok(out)
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn pad_nhwc_u8(
    src: &[u8],
    batch: usize,
    in_h: usize,
    in_w: usize,
    channels: usize,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    value: u8,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = in_h
        .checked_mul(in_w)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::new();
    for b in 0..batch {
        let start = b * in_frame;
        let padded = pad_hwc_u8(
            &src[start..start + in_frame],
            in_h,
            in_w,
            channels,
            top,
            bottom,
            left,
            right,
            value,
        )?;
        out.extend_from_slice(&padded);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn grayscale_nhwc_rgb_u8(
    src: &[u8],
    batch: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(batch * height * width);
    for b in 0..batch {
        let start = b * in_frame;
        out.extend_from_slice(&grayscale_hwc_rgb_u8(&src[start..start + in_frame], height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn grayscale_nhwc_bgr_u8(
    src: &[u8],
    batch: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(batch * height * width);
    for b in 0..batch {
        let start = b * in_frame;
        out.extend_from_slice(&grayscale_hwc_bgr_u8(&src[start..start + in_frame], height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn grayscale_nchw_rgb_u8(
    src: &[u8],
    batch: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(batch * height * width);
    for b in 0..batch {
        let start = b * in_frame;
        out.extend_from_slice(&grayscale_chw_rgb_u8(&src[start..start + in_frame], height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn grayscale_nchw_bgr_u8(
    src: &[u8],
    batch: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(batch * height * width);
    for b in 0..batch {
        let start = b * in_frame;
        out.extend_from_slice(&grayscale_chw_bgr_u8(&src[start..start + in_frame], height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn swap_channels_nhwc_u8(
    src: &[u8],
    batch: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * in_frame;
        out.extend_from_slice(&swap_channels_hwc_u8(&src[start..start + in_frame], height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn swap_channels_nhwc_f32(
    src: &[f32],
    batch: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * in_frame;
        out.extend_from_slice(&swap_channels_hwc_f32(&src[start..start + in_frame], height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn swap_channels_nchw_u8(
    src: &[u8],
    batch: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * in_frame;
        out.extend_from_slice(&swap_channels_chw_u8(&src[start..start + in_frame], height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn swap_channels_nchw_f32(
    src: &[f32],
    batch: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let in_frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(in_frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * in_frame;
        out.extend_from_slice(&swap_channels_chw_f32(&src[start..start + in_frame], height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn norm_nhwc(src: &[f32], mean: [f32; 3], std: [f32; 3]) -> Result<Vec<f32>, PipelineError> {
    norm_hwc(src, mean, std)
}

#[allow(dead_code)]
pub fn norm_nhwc_c1(src: &[f32], mean: [f32; 1], std: [f32; 1]) -> Result<Vec<f32>, PipelineError> {
    norm_hwc_c1(src, mean, std)
}

#[allow(dead_code)]
pub fn norm_nchw(
    src: &[f32],
    batch: usize,
    height: usize,
    width: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * frame;
        out.extend_from_slice(&norm_chw(&src[start..start + frame], height, width, mean, std)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn norm_nchw_c1(
    src: &[f32],
    batch: usize,
    height: usize,
    width: usize,
    mean: [f32; 1],
    std: [f32; 1],
) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let frame = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * frame;
        out.extend_from_slice(&norm_chw_c1(&src[start..start + frame], height, width, mean, std)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_nhwc_to_nchw(
    src: &[f32],
    batch: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * frame;
        out.extend_from_slice(&perm_hwc_to_chw(&src[start..start + frame], height, width, channels)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_nhwc_to_nchw_u8(
    src: &[u8],
    batch: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * frame;
        out.extend_from_slice(&perm_hwc_to_chw_u8(
            &src[start..start + frame],
            height,
            width,
            channels,
        )?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_nchw_to_nhwc(
    src: &[f32],
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * frame;
        out.extend_from_slice(&perm_chw_to_hwc(&src[start..start + frame], channels, height, width)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_nchw_to_nhwc_u8(
    src: &[u8],
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if batch == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let frame = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = batch
        .checked_mul(frame)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * frame;
        out.extend_from_slice(&perm_chw_to_hwc_u8(
            &src[start..start + frame],
            channels,
            height,
            width,
        )?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn tensor_nc_to_flat(
    tensor: Tensor<2>,
    expected_batch: usize,
) -> Result<Vec<f32>, PipelineError> {
    let [batch, cols] = tensor.dims();
    if batch != expected_batch || batch == 0 || cols == 0 {
        return Err(PipelineError::ShapeMismatch);
    }
    let expected = batch
        .checked_mul(cols)
        .ok_or(PipelineError::InvalidDimensions)?;
    let values = tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|_| PipelineError::TensorRead)?;
    if values.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    Ok(values)
}

#[allow(dead_code)]
pub fn softmax_nc(
    logits: &[f32],
    batch: usize,
    classes: usize,
) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 || classes == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = batch
        .checked_mul(classes)
        .ok_or(PipelineError::InvalidDimensions)?;
    if logits.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * classes;
        out.extend_from_slice(&softmax_1d(&logits[start..start + classes])?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn topk_nc(
    probs: &[f32],
    batch: usize,
    classes: usize,
    k: usize,
) -> Result<Vec<Prediction>, PipelineError> {
    if batch == 0 || classes == 0 || k == 0 || k > classes {
        return Err(PipelineError::ShapeMismatch);
    }
    let expected = batch
        .checked_mul(classes)
        .ok_or(PipelineError::InvalidDimensions)?;
    if probs.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let out_len = batch
        .checked_mul(k)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_len);
    for b in 0..batch {
        let start = b * classes;
        out.extend_from_slice(&topk(&probs[start..start + classes], k)?);
    }
    Ok(out)
}

/// Non-panicking runtime sanitizer corresponding to
/// `@sanitize %reg topk_bounds_batch(n=N,k=K,classes=C)`.
#[allow(dead_code)]
pub fn sanitize_topk_bounds_batch(
    preds: Vec<Prediction>,
    batch: usize,
    k: usize,
    classes: usize,
) -> Result<Vec<Prediction>, PipelineError> {
    if batch == 0 || k == 0 || classes == 0 || k > classes {
        return Err(PipelineError::SanitizerViolation(
            "invalid batch topk sanitizer bounds",
        ));
    }
    let expected = batch.checked_mul(k).ok_or(PipelineError::SanitizerViolation(
        "batch topk size overflow",
    ))?;
    if preds.len() != expected {
        return Err(PipelineError::SanitizerViolation(
            "batched prediction count does not match n * k",
        ));
    }
    for row in 0..batch {
        let slice = &preds[row * k..(row + 1) * k];
        let mut prev_score: Option<f32> = None;
        for p in slice {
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
    }
    Ok(preds)
}

/// L2 normalization matching `torch.nn.functional.normalize(x, p=2, eps=1e-12)`:
/// accumulates squared norm in `f64` (preventing intermediate `f32` overflow on large finite
/// values) and returns exact zeros on an all-zero input vector.
#[allow(dead_code)]
pub fn l2_norm_1d(vals: &[f32]) -> Result<Vec<f32>, PipelineError> {
    if vals.is_empty() {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut sum_sq: f64 = 0.0;
    for &x in vals {
        if !x.is_finite() {
            return Err(PipelineError::NonFiniteValues);
        }
        let xd = x as f64;
        sum_sq += xd * xd;
    }
    if sum_sq == 0.0 {
        return Ok(vec![0.0_f32; vals.len()]);
    }
    const EPS_SQ: f64 = 1e-24; // (1e-12_f64)^2
    let denom = libm::sqrt(if sum_sq > EPS_SQ { sum_sq } else { EPS_SQ });
    let mut out = Vec::with_capacity(vals.len());
    for &x in vals {
        let normed = ((x as f64) / denom) as f32;
        if !normed.is_finite() {
            return Err(PipelineError::NonFiniteValues);
        }
        out.push(normed);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn l2_norm_nc(vals: &[f32], batch: usize, dim: usize) -> Result<Vec<f32>, PipelineError> {
    if batch == 0 || dim == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = batch
        .checked_mul(dim)
        .ok_or(PipelineError::InvalidDimensions)?;
    if vals.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for b in 0..batch {
        let start = b * dim;
        out.extend_from_slice(&l2_norm_1d(&vals[start..start + dim])?);
    }
    Ok(out)
}

/// Non-panicking runtime sanitizer corresponding to `finite_vec(dim=D)` and
/// `finite_vec_batch(n=N,dim=D)`.
#[allow(dead_code)]
pub fn sanitize_finite_vec(
    vals: Vec<f32>,
    expected_len: usize,
) -> Result<Vec<f32>, PipelineError> {
    if expected_len == 0 || vals.len() != expected_len {
        return Err(PipelineError::SanitizerViolation(
            "embedding vector length does not match expected dimension",
        ));
    }
    for &v in &vals {
        if !v.is_finite() {
            return Err(PipelineError::SanitizerViolation(
                "non-finite value in embedding vector",
            ));
        }
    }
    Ok(vals)
}

// ============================================================================
// v0.6.0 Additive Video Clip (THWC/CTHW/TCHW), @sample_frames, and Ring Buffer
// All single-image, batch, and L2-norm helpers above remain unmodified.
// ============================================================================

#[allow(dead_code)]
pub fn sample_frames_thwc_u8(
    src: &[u8],
    t_in: usize,
    t_out: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<u8>, PipelineError> {
    if t_in == 0 || t_out == 0 || height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let frame_len = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = t_in
        .checked_mul(frame_len)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let out_total = t_out
        .checked_mul(frame_len)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_total);
    for i in 0..t_out {
        let src_t = if t_out == 1 {
            0
        } else {
            i.checked_mul(t_in - 1)
                .ok_or(PipelineError::InvalidDimensions)?
                / (t_out - 1)
        };
        let start = src_t * frame_len;
        out.extend_from_slice(&src[start..start + frame_len]);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn sample_frames_thwc_f32(
    src: &[f32],
    t_in: usize,
    t_out: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<f32>, PipelineError> {
    if t_in == 0 || t_out == 0 || height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let frame_len = height
        .checked_mul(width)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = t_in
        .checked_mul(frame_len)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let out_total = t_out
        .checked_mul(frame_len)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = Vec::with_capacity(out_total);
    for i in 0..t_out {
        let src_t = if t_out == 1 {
            0
        } else {
            i.checked_mul(t_in - 1)
                .ok_or(PipelineError::InvalidDimensions)?
                / (t_out - 1)
        };
        let start = src_t * frame_len;
        out.extend_from_slice(&src[start..start + frame_len]);
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_thwc_to_cthw(
    src: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<f32>, PipelineError> {
    if frames == 0 || height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let hw = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let frame_len = hw
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    let total = frames
        .checked_mul(frame_len)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != total {
        return Err(PipelineError::ShapeMismatch);
    }
    let thw = frames
        .checked_mul(hw)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = vec![0.0_f32; total];
    for t in 0..frames {
        let t_src_base = t * frame_len;
        let t_dst_off = t * hw;
        for p in 0..hw {
            let src_px = t_src_base + p * channels;
            for c in 0..channels {
                out[c * thw + t_dst_off + p] = src[src_px + c];
            }
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_thwc_to_cthw_u8(
    src: &[u8],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<u8>, PipelineError> {
    if frames == 0 || height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let hw = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let frame_len = hw
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    let total = frames
        .checked_mul(frame_len)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != total {
        return Err(PipelineError::ShapeMismatch);
    }
    let thw = frames
        .checked_mul(hw)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = vec![0_u8; total];
    for t in 0..frames {
        let t_src_base = t * frame_len;
        let t_dst_off = t * hw;
        for p in 0..hw {
            let src_px = t_src_base + p * channels;
            for c in 0..channels {
                out[c * thw + t_dst_off + p] = src[src_px + c];
            }
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_cthw_to_thwc(
    src: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PipelineError> {
    if frames == 0 || height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let hw = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let frame_len = hw
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    let total = frames
        .checked_mul(frame_len)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != total {
        return Err(PipelineError::ShapeMismatch);
    }
    let thw = frames
        .checked_mul(hw)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = vec![0.0_f32; total];
    for t in 0..frames {
        let t_dst_base = t * frame_len;
        let t_src_off = t * hw;
        for p in 0..hw {
            let dst_px = t_dst_base + p * channels;
            for c in 0..channels {
                out[dst_px + c] = src[c * thw + t_src_off + p];
            }
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_cthw_to_thwc_u8(
    src: &[u8],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    if frames == 0 || height == 0 || width == 0 || channels == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let hw = height
        .checked_mul(width)
        .ok_or(PipelineError::InvalidDimensions)?;
    let frame_len = hw
        .checked_mul(channels)
        .ok_or(PipelineError::InvalidDimensions)?;
    let total = frames
        .checked_mul(frame_len)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != total {
        return Err(PipelineError::ShapeMismatch);
    }
    let thw = frames
        .checked_mul(hw)
        .ok_or(PipelineError::InvalidDimensions)?;
    let mut out = vec![0_u8; total];
    for t in 0..frames {
        let t_dst_base = t * frame_len;
        let t_src_off = t * hw;
        for p in 0..hw {
            let dst_px = t_dst_base + p * channels;
            for c in 0..channels {
                out[dst_px + c] = src[c * thw + t_src_off + p];
            }
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn perm_thwc_to_tchw(
    src: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<f32>, PipelineError> {
    perm_nhwc_to_nchw(src, frames, height, width, channels)
}

#[allow(dead_code)]
pub fn perm_thwc_to_tchw_u8(
    src: &[u8],
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Result<Vec<u8>, PipelineError> {
    perm_nhwc_to_nchw_u8(src, frames, height, width, channels)
}

#[allow(dead_code)]
pub fn perm_tchw_to_thwc(
    src: &[f32],
    frames: usize,
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PipelineError> {
    perm_nchw_to_nhwc(src, frames, channels, height, width)
}

#[allow(dead_code)]
pub fn perm_tchw_to_thwc_u8(
    src: &[u8],
    frames: usize,
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, PipelineError> {
    perm_nchw_to_nhwc_u8(src, frames, channels, height, width)
}

#[allow(dead_code)]
pub fn norm_cthw(
    src: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>, PipelineError> {
    if frames == 0 || height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let plane = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or(PipelineError::InvalidDimensions)?;
    let expected = plane
        .checked_mul(3)
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(expected);
    for c in 0..3 {
        let m = mean[c];
        let s = std[c];
        let start = c * plane;
        for &v in &src[start..start + plane] {
            out.push((v - m) / s);
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn norm_cthw_c1(
    src: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    mean: [f32; 1],
    std: [f32; 1],
) -> Result<Vec<f32>, PipelineError> {
    if frames == 0 || height == 0 || width == 0 {
        return Err(PipelineError::InvalidDimensions);
    }
    let expected = frames
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or(PipelineError::InvalidDimensions)?;
    if src.len() != expected {
        return Err(PipelineError::ShapeMismatch);
    }
    let m = mean[0];
    let s = std[0];
    let mut out = Vec::with_capacity(expected);
    for &v in src {
        out.push((v - m) / s);
    }
    Ok(out)
}

/// Bounded `T`-frame ring buffer for streaming video inference (`#![no_std]` + `alloc`).
///
/// Uses a bounded modular `stride_phase` in `0..frame_stride` (zero overflow on 24/7 streams),
/// validates frame length and locked `(height, width)` *before* mutating internal state, and
/// emits chronological `[T, H, W, C]` clips bit-identical to direct clip execution.
#[allow(dead_code)]
pub struct FrameRingBuffer {
    capacity: usize,
    channels: usize,
    frame_stride: usize,
    slots: Vec<Vec<u8>>,
    write_pos: usize,
    stored: usize,
    stride_phase: usize,
    locked_dims: Option<(usize, usize)>,
}

#[allow(dead_code)]
impl FrameRingBuffer {
    pub fn new(capacity: usize, channels: usize, frame_stride: usize) -> Result<Self, PipelineError> {
        if capacity == 0 || channels == 0 || frame_stride == 0 {
            return Err(PipelineError::InvalidDimensions);
        }
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(Vec::new());
        }
        Ok(Self {
            capacity,
            channels,
            frame_stride,
            slots,
            write_pos: 0,
            stored: 0,
            stride_phase: 0,
            locked_dims: None,
        })
    }

    /// Validates `frame_u8` length and locked `(height, width)` before mutating state.
    /// Returns `Ok(Some(clip_u8))` in chronological order when accepted and the buffer is full,
    /// or `Ok(None)` when warming up or skipped by `frame_stride`.
    pub fn push_frame(
        &mut self,
        frame_u8: &[u8],
        height: usize,
        width: usize,
    ) -> Result<Option<Vec<u8>>, PipelineError> {
        if height == 0 || width == 0 {
            return Err(PipelineError::InvalidDimensions);
        }
        let frame_len = height
            .checked_mul(width)
            .and_then(|p| p.checked_mul(self.channels))
            .ok_or(PipelineError::InvalidDimensions)?;
        if frame_u8.len() != frame_len {
            return Err(PipelineError::InputLength {
                expected: frame_len,
                actual: frame_u8.len(),
            });
        }
        if let Some((lh, lw)) = self.locked_dims {
            if lh != height || lw != width {
                return Err(PipelineError::ShapeMismatch);
            }
        }
        let total = self
            .capacity
            .checked_mul(frame_len)
            .ok_or(PipelineError::InvalidDimensions)?;

        // State mutation begins only after every guard succeeds.
        if self.locked_dims.is_none() {
            self.locked_dims = Some((height, width));
        }
        let accept = self.stride_phase == 0;
        self.stride_phase = if self.stride_phase + 1 == self.frame_stride {
            0
        } else {
            self.stride_phase + 1
        };
        if !accept {
            return Ok(None);
        }

        self.slots[self.write_pos] = frame_u8.to_vec();
        self.write_pos = if self.write_pos + 1 == self.capacity {
            0
        } else {
            self.write_pos + 1
        };
        if self.stored < self.capacity {
            self.stored += 1;
        }
        if self.stored < self.capacity {
            return Ok(None);
        }

        let mut clip = Vec::with_capacity(total);
        for i in 0..self.capacity {
            let sum = self.write_pos + i;
            let slot_idx = if sum >= self.capacity {
                sum - self.capacity
            } else {
                sum
            };
            clip.extend_from_slice(&self.slots[slot_idx]);
        }
        Ok(Some(clip))
    }

    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.clear();
        }
        self.write_pos = 0;
        self.stored = 0;
        self.stride_phase = 0;
        self.locked_dims = None;
    }

    pub fn buffered_frames(&self) -> usize {
        self.stored
    }

    pub fn is_ready(&self) -> bool {
        self.stored == self.capacity
    }

    pub fn frame_stride(&self) -> usize {
        self.frame_stride
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}
