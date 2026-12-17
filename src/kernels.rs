use crate::manifest::RequireTaint;
use crate::types::{Color, DType, Domain, Layout, Taint};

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
    Embed,
}

impl DomainTag {
    pub fn of(domain: &Domain) -> Self {
        match domain {
            Domain::U255 => DomainTag::U255,
            Domain::Unit => DomainTag::Unit,
            Domain::Norm { .. } => DomainTag::Norm,
            Domain::Logits => DomainTag::Logits,
            Domain::Probs => DomainTag::Probs,
            Domain::Embed => DomainTag::Embed,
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

/// Checked dimension addition (`dim + delta`) rejecting `usize` overflow.
#[inline]
pub fn checked_add_dim(dim: usize, delta: usize) -> Option<usize> {
    dim.checked_add(delta)
}

/// Checked center-crop offsets using locked integer-floor convention:
/// `top = (in_h - out_h) / 2`, `left = (in_w - out_w) / 2`.
/// Returns `None` if any dimension is zero or `out > in`.
#[inline]
pub fn checked_center_crop_offsets(
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Option<(usize, usize)> {
    if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 || out_h > in_h || out_w > in_w {
        return None;
    }
    Some(((in_h - out_h) / 2, (in_w - out_w) / 2))
}

/// Checked constant-pad output dimensions and flat buffer length `(out_h, out_w, out_bytes)`.
/// Rejects zero input dimensions, zero channels, or any `usize` overflow.
#[inline]
pub fn checked_pad_dims(
    in_h: usize,
    in_w: usize,
    channels: usize,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
) -> Option<(usize, usize, usize)> {
    let _in_bytes = checked_image_byte_len(in_h, in_w, channels)?;
    let out_h = in_h.checked_add(top)?.checked_add(bottom)?;
    let out_w = in_w.checked_add(left)?.checked_add(right)?;
    let out_bytes = checked_image_byte_len(out_h, out_w, channels)?;
    Some((out_h, out_w, out_bytes))
}

/// Bit-exact Pillow (`Convert.c` `L24` + `0x8000`) BT.601 fixed-point RGB -> L grayscale:
/// `((r * 19595 + g * 38470 + b * 7471 + 32768) >> 16) as u8`.
/// Weights sum to exactly `65536`, preserving every neutral gray `(v, v, v) -> v`.
#[inline]
pub fn rgb_to_gray_bt601_u8(r: u8, g: u8, b: u8) -> u8 {
    let acc: u32 = (r as u32) * 19595 + (g as u32) * 38470 + (b as u32) * 7471 + 32768;
    (acc >> 16) as u8
}

/// Bit-exact Pillow BT.601 fixed-point BGR -> L grayscale (swaps R/B channels).
#[inline]
pub fn bgr_to_gray_bt601_u8(b: u8, g: u8, r: u8) -> u8 {
    rgb_to_gray_bt601_u8(r, g, b)
}

/// Pure channel-count lookup for color spaces (`RGB`/`BGR` => 3, `Gray` => 1, `None` => None).
#[inline]
pub fn color_expected_channels(color: Color) -> Option<usize> {
    color.expected_channels()
}

/// Pure transition rule for `@swap_channels`: allows `RGB <-> BGR` on `U255` or `Unit` domains only;
/// rejects same-color no-ops, `Gray`, `None`, and `Norm`/`Logits`/`Probs`.
#[inline]
pub fn transition_swap_channels(
    src_color: Color,
    from: Color,
    to: Color,
    domain: DomainTag,
) -> Option<Color> {
    if !matches!(domain, DomainTag::U255 | DomainTag::Unit) {
        return None;
    }
    if src_color != from {
        return None;
    }
    match (from, to) {
        (Color::Rgb, Color::Bgr) => Some(Color::Bgr),
        (Color::Bgr, Color::Rgb) => Some(Color::Rgb),
        _ => None,
    }
}

/// Pure transition rule for `@grayscale`: allows `RGB`/`BGR` in `U255` domain only -> `Color::Gray`.
#[inline]
pub fn transition_grayscale(src_color: Color, domain: DomainTag) -> Option<Color> {
    if domain != DomainTag::U255 {
        return None;
    }
    match src_color {
        Color::Rgb | Color::Bgr => Some(Color::Gray),
        Color::Gray | Color::None => None,
    }
}

/// Overflow-safe batched image buffer length (`batch * height * width * channels`).
#[inline]
pub fn checked_batch_image_byte_len(
    batch: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Option<usize> {
    if batch == 0 {
        return None;
    }
    let single = checked_image_byte_len(height, width, channels)?;
    batch.checked_mul(single)
}

/// Overflow-safe flat slice bounds `[start, end)` for item `item_idx` in a contiguous batch
/// of `batch` items each of length `item_len`. Guarantees `end <= batch * item_len`.
#[inline]
pub fn checked_batch_slice_range(
    item_idx: usize,
    batch: usize,
    item_len: usize,
) -> Option<(usize, usize)> {
    if batch == 0 || item_len == 0 || item_idx >= batch {
        return None;
    }
    let _total = batch.checked_mul(item_len)?;
    let start = item_idx.checked_mul(item_len)?;
    let end = start.checked_add(item_len)?;
    Some((start, end))
}

/// Pure parameter validity predicate for `topk_bounds_batch(n=N,k=K,classes=C)`.
#[inline]
pub fn validate_topk_batch_policy_params(n: usize, k: usize, classes: usize) -> bool {
    n > 0 && k > 0 && classes > 0 && k <= classes && n.checked_mul(k).is_some()
}

/// Pure parameter validity predicate for `finite_vec(dim=D)`.
#[inline]
pub fn validate_finite_vec_policy_params(dim: usize) -> bool {
    dim > 0
}

/// Pure parameter validity predicate for `finite_vec_batch(n=N,dim=D)`.
#[inline]
pub fn validate_finite_vec_batch_policy_params(n: usize, dim: usize) -> bool {
    n > 0 && dim > 0 && n.checked_mul(dim).is_some()
}

/// Pure zero-allocation runtime sanitizer contract corresponding to
/// `@sanitize %reg topk_bounds_batch(n=N,k=K,classes=C)` over flat row-major slices.
pub fn validate_topk_bounds_batch_slice(
    class_ids: &[u32],
    scores: &[f32],
    n: usize,
    k: usize,
    classes: usize,
) -> Result<(), &'static str> {
    if !validate_topk_batch_policy_params(n, k, classes) {
        return Err("invalid batch topk policy parameters");
    }
    let expected = match n.checked_mul(k) {
        Some(v) => v,
        None => return Err("batch topk size overflow"),
    };
    if class_ids.len() != scores.len() || class_ids.len() != expected {
        return Err("batched prediction count does not match n * k");
    }
    let mut row = 0;
    while row < n {
        let start = row * k;
        let end = start + k;
        validate_topk_bounds_slice(&class_ids[start..end], &scores[start..end], k, classes)?;
        row += 1;
    }
    Ok(())
}

/// Pure zero-allocation runtime sanitizer contract corresponding to
/// `@sanitize %reg finite_vec(dim=D)` and `@sanitize %reg finite_vec_batch(n=N,dim=D)`.
pub fn validate_finite_vec_slice(values: &[f32], expected_len: usize) -> Result<(), &'static str> {
    if expected_len == 0 || values.len() != expected_len {
        return Err("embedding vector length does not match expected dimension");
    }
    let mut i = 0;
    while i < values.len() {
        if !values[i].is_finite() {
            return Err("non-finite value in embedding vector");
        }
        i += 1;
    }
    Ok(())
}

/// Pure domain/dtype transition for `@l2_norm`: allows `(f32, Logits|Embed) -> (f32, Embed)`.
#[inline]
pub fn transition_l2_norm(dtype: DType, domain: DomainTag) -> Option<(DType, DomainTag)> {
    if dtype == DType::F32 && matches!(domain, DomainTag::Logits | DomainTag::Embed) {
        Some((DType::F32, DomainTag::Embed))
    } else {
        None
    }
}

/// Pure transition for `@softmax` across single-image (`rank=1, axis=0`) and static-batch
/// (`rank=2, axis=1, batch > 1`) tensors: only `(f32, Logits) -> (f32, Probs)`.
#[inline]
pub fn transition_batch_softmax(
    dtype: DType,
    domain: DomainTag,
    rank: usize,
    axis: usize,
    batch_size: usize,
) -> Option<(DType, DomainTag)> {
    let valid_rank_axis = (rank == 1 && axis == 0) || (rank == 2 && axis == 1 && batch_size > 1);
    if valid_rank_axis && dtype == DType::F32 && domain == DomainTag::Logits {
        Some((DType::F32, DomainTag::Probs))
    } else {
        None
    }
}

/// Pure bounded `T`-frame ring-buffer step function with modular `stride_phase` in
/// `0..frame_stride` (zero overflow on 24/7 streams).
///
/// Given valid `(capacity > 0, frame_stride > 0, write_pos < capacity, stored <= capacity,
/// stride_phase < frame_stride)`, returns `Some((next_write_pos, next_stored, next_phase, should_emit))`.
/// `should_emit` is `true` iff this frame was accepted (`stride_phase == 0`) and the buffer
/// now holds `capacity` chronological frames.
#[inline]
pub fn ring_buffer_step(
    capacity: usize,
    frame_stride: usize,
    write_pos: usize,
    stored: usize,
    stride_phase: usize,
) -> Option<(usize, usize, usize, bool)> {
    if capacity == 0
        || frame_stride == 0
        || write_pos >= capacity
        || stored > capacity
        || stride_phase >= frame_stride
    {
        return None;
    }
    let accept = stride_phase == 0;
    let next_phase = if stride_phase + 1 == frame_stride {
        0
    } else {
        stride_phase + 1
    };
    if !accept {
        return Some((write_pos, stored, next_phase, false));
    }
    let next_write_pos = if write_pos + 1 == capacity {
        0
    } else {
        write_pos + 1
    };
    let next_stored = if stored < capacity {
        stored + 1
    } else {
        capacity
    };
    let should_emit = next_stored == capacity;
    Some((next_write_pos, next_stored, next_phase, should_emit))
}

/// Pure chronological slot lookup for a full ring buffer of `capacity` frames whose next write
/// slot is `write_pos` (so the oldest frame resides at `write_pos`).
#[inline]
pub fn ring_buffer_chronological_slot(
    write_pos: usize,
    capacity: usize,
    chrono_idx: usize,
) -> Option<usize> {
    if capacity == 0 || write_pos >= capacity || chrono_idx >= capacity {
        return None;
    }
    let sum = write_pos.checked_add(chrono_idx)?;
    Some(if sum >= capacity { sum - capacity } else { sum })
}

/// Deterministic integer-floor uniform temporal frame sampling index:
/// maps output position `i in 0..t_out` into source frame index `0..t_in`.
/// Guarantees `src_idx = 0` when `t_out == 1`, exact endpoints `0` and `t_in - 1` when
/// `t_out > 1`, monotonic non-decreasing order, and exact identity when `t_out == t_in`.
#[inline]
pub fn sample_frame_source_index(i: usize, t_in: usize, t_out: usize) -> Option<usize> {
    if t_in == 0 || t_out == 0 || i >= t_out {
        return None;
    }
    if t_out == 1 {
        return Some(0);
    }
    let num = i.checked_mul(t_in - 1)?;
    Some(num / (t_out - 1))
}

/// Overflow-safe 4D THWC flat index (`[T, H, W, C]`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn checked_thwc_index(
    t: usize,
    y: usize,
    x: usize,
    c: usize,
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Option<usize> {
    if t >= frames || y >= height || x >= width || c >= channels {
        return None;
    }
    let _total = checked_batch_image_byte_len(frames, height, width, channels)?;
    let frame_stride = checked_image_byte_len(height, width, channels)?;
    let in_frame = checked_hwc_index(y, x, c, height, width, channels)?;
    t.checked_mul(frame_stride)?.checked_add(in_frame)
}

/// Overflow-safe 4D CTHW flat index (`[C, T, H, W]`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn checked_cthw_index(
    c: usize,
    t: usize,
    y: usize,
    x: usize,
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Option<usize> {
    if c >= channels || t >= frames || y >= height || x >= width {
        return None;
    }
    let _total = checked_batch_image_byte_len(frames, height, width, channels)?;
    let plane = height.checked_mul(width)?;
    let ch_stride = frames.checked_mul(plane)?;
    let t_off = t.checked_mul(plane)?;
    let px_off = y.checked_mul(width)?.checked_add(x)?;
    c.checked_mul(ch_stride)?.checked_add(t_off)?.checked_add(px_off)
}

/// Overflow-safe 4D TCHW flat index (`[T, C, H, W]`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn checked_tchw_index(
    t: usize,
    c: usize,
    y: usize,
    x: usize,
    frames: usize,
    channels: usize,
    height: usize,
    width: usize,
) -> Option<usize> {
    if t >= frames || c >= channels || y >= height || x >= width {
        return None;
    }
    let _total = checked_batch_image_byte_len(frames, height, width, channels)?;
    let frame_stride = checked_image_byte_len(height, width, channels)?;
    let in_frame = checked_chw_index(c, y, x, channels, height, width)?;
    t.checked_mul(frame_stride)?.checked_add(in_frame)
}

/// Pure axis-0 `@unsq` layout transition shared by `checker.rs` and Kani proofs.
#[inline]
pub fn transition_unsq_axis0(layout: Layout) -> Option<Layout> {
    match layout {
        Layout::Chw => Some(Layout::Nchw),
        Layout::Hwc => Some(Layout::Nhwc),
        Layout::C => Some(Layout::Nc),
        Layout::Cthw => Some(Layout::Ncthw),
        Layout::Tchw => Some(Layout::Ntchw),
        _ => None,
    }
}
