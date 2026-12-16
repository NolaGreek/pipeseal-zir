use crate::manifest::RequireTaint;
use crate::types::{DType, Domain, Taint};

/// Fixed-point fractional precision matching Pillow < 13.0 bilinear resampling (`32 - 8 - 2`).
pub const PRECISION_BITS: i32 = 22;

/// Saturating fixed-point `i64 -> u8` clamp matching `integration/burn-parity/src/rt.rs`.
#[inline]
pub fn clip8(v: i64) -> u8 {
    let shifted = v >> PRECISION_BITS;
    if shifted <= 0 {
        0
    } else if shifted >= 255 {
        255
    } else {
        shifted as u8
    }
}

/// Overflow-safe image/tensor buffer length check (`height * width * channels`).
/// Rejects any zero dimension or `usize` overflow.
#[inline]
pub fn checked_image_byte_len(height: usize, width: usize, channels: usize) -> Option<usize> {
    if height == 0 || width == 0 || channels == 0 {
        return None;
    }
    height.checked_mul(width)?.checked_mul(channels)
}

/// Overflow-safe HWC flat index calculation with strict bounds checks.
#[inline]
pub fn checked_hwc_index(
    y: usize,
    x: usize,
    c: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Option<usize> {
    if y >= height || x >= width || c >= channels {
        return None;
    }
    let _total = checked_image_byte_len(height, width, channels)?;
    let pixel = y.checked_mul(width)?.checked_add(x)?;
    pixel.checked_mul(channels)?.checked_add(c)
}

/// Overflow-safe CHW flat index calculation with strict bounds checks.
#[inline]
pub fn checked_chw_index(
    c: usize,
    y: usize,
    x: usize,
    channels: usize,
    height: usize,
    width: usize,
) -> Option<usize> {
    if c >= channels || y >= height || x >= width {
        return None;
    }
    let _total = checked_image_byte_len(height, width, channels)?;
    let plane = height.checked_mul(width)?;
    let offset = y.checked_mul(width)?.checked_add(x)?;
    c.checked_mul(plane)?.checked_add(offset)
}

/// Checked conversion from internal `usize` class index to ABI-portable `u32`.
#[inline]
pub fn checked_class_id_u32(idx: usize) -> Option<u32> {
    u32::try_from(idx).ok()
}

/// Pure parameter validity predicate for `topk_bounds(k=K,classes=C)`.
#[inline]
pub fn validate_topk_policy_params(k: usize, classes: usize) -> bool {
    k > 0 && classes > 0 && k <= classes
}

/// Pure zero-allocation runtime sanitizer contract corresponding to
/// `@sanitize %reg topk_bounds(k=K,classes=C)`.
pub fn validate_topk_bounds_slice(
    class_ids: &[u32],
    scores: &[f32],
    k: usize,
    classes: usize,
) -> Result<(), &'static str> {
    if class_ids.len() != scores.len() || class_ids.len() != k {
        return Err("prediction count does not match k");
    }
    let mut prev_score: Option<f32> = None;
    let mut i = 0;
    while i < k {
        if (class_ids[i] as usize) >= classes {
            return Err("class_id out of allowed bounds");
        }
        let sc = scores[i];
        if !sc.is_finite() {
            return Err("non-finite prediction score");
        }
        if sc < 0.0 || sc > 1.0 {
            return Err("prediction score outside [0.0, 1.0]");
        }
        if let Some(prev) = prev_score {
            if sc > prev {
                return Err("predictions are not sorted in descending score order");
            }
        }
        prev_score = Some(sc);
        i += 1;
    }
    Ok(())
}

/// Pure taint-gate predicate shared by static verification and Kani proofs:
/// returns `true` iff a value with `(taint, sanitized_by_allowed_policy)` is permitted
/// at a sink with `require_taint`.
#[inline]
pub fn sink_allows_taint(
    taint: Taint,
    require_taint: RequireTaint,
    was_sanitized: bool,
    sanitizer_allowed_for_sink: bool,
) -> bool {
    match require_taint {
        RequireTaint::Any => true,
        RequireTaint::Clean => {
            if taint != Taint::Clean {
                return false;
            }
            if was_sanitized && !sanitizer_allowed_for_sink {
                return false;
            }
            true
        }
    }
}

/// Tag-only summary of `Domain` for exhaustive symbolic proofs of domain transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainTag {
    U255,
    Unit,
    Norm,
    Logits,
    Probs,
}

impl DomainTag {
    pub fn of(domain: &Domain) -> Self {
        match domain {
            Domain::U255 => DomainTag::U255,
            Domain::Unit => DomainTag::Unit,
            Domain::Norm { .. } => DomainTag::Norm,
            Domain::Logits => DomainTag::Logits,
            Domain::Probs => DomainTag::Probs,
        }
    }
}

/// Pure domain/dtype transition for `@scale_u8`: only `(u8, U255) -> (f32, Unit)`.
#[inline]
pub fn transition_scale_u8(dtype: DType, domain: DomainTag) -> Option<(DType, DomainTag)> {
    if dtype == DType::U8 && domain == DomainTag::U255 {
        Some((DType::F32, DomainTag::Unit))
    } else {
        None
    }
}

/// Pure domain/dtype transition for `@norm`: only `(f32, Unit) -> (f32, Norm)`.
#[inline]
pub fn transition_norm(dtype: DType, domain: DomainTag) -> Option<(DType, DomainTag)> {
    if dtype == DType::F32 && domain == DomainTag::Unit {
        Some((DType::F32, DomainTag::Norm))
    } else {
        None
    }
}

/// Pure domain/dtype transition for `@softmax`: only `(f32, Logits) -> (f32, Probs)`.
#[inline]
pub fn transition_softmax(dtype: DType, domain: DomainTag) -> Option<(DType, DomainTag)> {
    if dtype == DType::F32 && domain == DomainTag::Logits {
        Some((DType::F32, DomainTag::Probs))
    } else {
        None
    }
}

/// Pure domain check for `@topk`: requires `Probs`.
#[inline]
pub fn transition_topk_allows(domain: DomainTag) -> bool {
    domain == DomainTag::Probs
}
