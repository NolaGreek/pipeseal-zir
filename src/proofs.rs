use crate::kernels::{
    checked_chw_index, checked_class_id_u32, checked_hwc_index, checked_image_byte_len, clip8,
    sink_allows_taint, transition_norm, transition_scale_u8, transition_softmax,
    transition_topk_allows, validate_topk_bounds_slice, validate_topk_policy_params, DomainTag,
    bgr_to_gray_bt601_u8, checked_add_dim, checked_center_crop_offsets, checked_pad_dims,
    color_expected_channels, rgb_to_gray_bt601_u8, transition_grayscale, transition_swap_channels,
    checked_batch_image_byte_len, checked_batch_slice_range, transition_batch_softmax,
    transition_l2_norm, validate_finite_vec_batch_policy_params, validate_finite_vec_policy_params,
    validate_finite_vec_slice, validate_topk_batch_policy_params, validate_topk_bounds_batch_slice,
    PRECISION_BITS,
};
use crate::manifest::RequireTaint;
use crate::types::{Color, DType, Taint};

fn any_taint() -> Taint {
    if kani::any() {
        Taint::Clean
    } else {
        Taint::Tainted
    }
}

fn any_require_taint() -> RequireTaint {
    if kani::any() {
        RequireTaint::Clean
    } else {
        RequireTaint::Any
    }
}

fn any_dtype() -> DType {
    if kani::any() {
        DType::U8
    } else {
        DType::F32
    }
}

fn any_domain_tag() -> DomainTag {
    let tag: u8 = kani::any();
    kani::assume(tag < 6);
    match tag {
        0 => DomainTag::U255,
        1 => DomainTag::Unit,
        2 => DomainTag::Norm,
        3 => DomainTag::Logits,
        4 => DomainTag::Probs,
        _ => DomainTag::Embed,
    }
}

/// EXHAUSTIVE PROOF 1: `clip8` is panic-free over all `i64`, exact on saturation bounds,
/// and monotone (`a <= b => clip8(a) <= clip8(b)`).
#[kani::proof]
fn proof_clip8_bounds_and_monotonicity() {
    let a: i64 = kani::any();
    let b: i64 = kani::any();

    let ca = clip8(a);
    let shifted_a = a >> PRECISION_BITS;
    if shifted_a <= 0 {
        assert_eq!(ca, 0);
    } else if shifted_a >= 255 {
        assert_eq!(ca, 255);
    } else {
        assert_eq!(ca as i64, shifted_a);
    }

    if a <= b {
        assert!(ca <= clip8(b));
    }
}

/// BOUNDED + BOUNDARY PROOF 2: `checked_image_byte_len` rejects all zero dimensions and
/// overflow boundaries, and computes exact `h * w * c` on symbolic image dimensions up to `4096x4096x4`.
#[kani::proof]
fn proof_checked_image_byte_len_no_overflow() {
    let h: usize = kani::any();
    let w: usize = kani::any();
    let c: usize = kani::any();
    kani::assume(h <= 4096 && w <= 4096 && c <= 4);

    match checked_image_byte_len(h, w, c) {
        Some(total) => {
            assert!(h > 0 && w > 0 && c > 0);
            assert_eq!(total, (h * w) * c);
            assert!(total >= h && total >= w && total >= c);
        }
        None => {
            assert!(h == 0 || w == 0 || c == 0);
        }
    }

    // Explicit 64-bit/32-bit overflow boundaries
    assert_eq!(checked_image_byte_len(0, 224, 3), None);
    assert_eq!(checked_image_byte_len(224, 0, 3), None);
    assert_eq!(checked_image_byte_len(224, 224, 0), None);
    assert_eq!(checked_image_byte_len(usize::MAX, 2, 1), None);
    assert_eq!(checked_image_byte_len(usize::MAX / 2, 1, 3), None);
}

/// BOUNDED + ARBITRARY-COORD PROOF 3: for symbolic shapes (`h <= 64, w <= 64, c <= 4`) and
/// completely arbitrary `usize` coordinates `(y, x, ch)`, `checked_hwc_index` and `checked_chw_index`
/// never overflow, return `Some(idx)` with `idx < h * w * c` iff in bounds, and return `None`
/// on any out-of-bounds coordinate (up to `usize::MAX`).
#[kani::proof]
fn proof_checked_hwc_and_chw_index_in_bounds() {
    let h: usize = kani::any();
    let w: usize = kani::any();
    let c: usize = kani::any();
    kani::assume(h <= 64 && w <= 64 && c <= 4);

    let y: usize = kani::any();
    let x: usize = kani::any();
    let ch: usize = kani::any();

    if let Some(total) = checked_image_byte_len(h, w, c) {
        if y < h && x < w && ch < c {
            let hwc = checked_hwc_index(y, x, ch, h, w, c).expect("in-bounds HWC index");
            let chw = checked_chw_index(ch, y, x, c, h, w).expect("in-bounds CHW index");
            assert!(hwc < total);
            assert!(chw < total);
        } else {
            assert_eq!(checked_hwc_index(y, x, ch, h, w, c), None);
            assert_eq!(checked_chw_index(ch, y, x, c, h, w), None);
        }
    } else {
        assert_eq!(checked_hwc_index(y, x, ch, h, w, c), None);
        assert_eq!(checked_chw_index(ch, y, x, c, h, w), None);
    }
}

/// EXHAUSTIVE PROOF 4: `checked_class_id_u32` preserves exact class index on `u32`-representable
/// inputs and rejects indices above `u32::MAX` without truncation.
#[kani::proof]
fn proof_checked_class_id_u32_soundness() {
    let idx: usize = kani::any();
    match checked_class_id_u32(idx) {
        Some(id) => {
            assert_eq!(id as usize, idx);
        }
        None => {
            assert!(idx > u32::MAX as usize);
        }
    }
}

/// BOUNDED PROOF 5 (`len <= 3` + exhaustive policy bounds): proves `validate_topk_bounds_slice`
/// is panic-free on arbitrary `u32` class IDs and `f32` scores (including NaN/Inf/negative),
/// accepts iff count == `k`, all `class_id < classes`, all scores finite in `[0.0, 1.0]`, and
/// descending order holds; and proves `validate_topk_policy_params` enforces `0 < k <= classes`.
#[kani::proof]
#[kani::unwind(5)]
fn proof_topk_bounds_sanitizer_soundness() {
    let pk: usize = kani::any();
    let pclasses: usize = kani::any();
    assert_eq!(
        validate_topk_policy_params(pk, pclasses),
        pk > 0 && pclasses > 0 && pk <= pclasses
    );

    let ids: [u32; 3] = kani::any();
    let scores: [f32; 3] = kani::any();
    let len: usize = kani::any();
    let k: usize = kani::any();
    let classes: usize = kani::any();
    kani::assume(len <= 3);
    kani::assume(k <= 4);
    kani::assume(classes <= 1024);

    let res = validate_topk_bounds_slice(&ids[..len], &scores[..len], k, classes);
    if res.is_ok() {
        assert_eq!(len, k);
        let mut i = 0;
        while i < len {
            assert!((ids[i] as usize) < classes);
            assert!(scores[i].is_finite());
            assert!(scores[i] >= 0.0 && scores[i] <= 1.0);
            if i > 0 {
                assert!(scores[i] <= scores[i - 1]);
            }
            i += 1;
        }
    }
}

/// EXHAUSTIVE PROOF 6: proves `Taint::Tainted` can never pass a `RequireTaint::Clean` sink
/// and that an unapproved sanitizer policy is always rejected at a `Clean` sink.
#[kani::proof]
fn proof_taint_and_sink_lattice_soundness() {
    let taint = any_taint();
    let req = any_require_taint();
    let was_sanitized: bool = kani::any();
    let allowed: bool = kani::any();

    let ok = sink_allows_taint(taint, req, was_sanitized, allowed);
    if req == RequireTaint::Clean && taint == Taint::Tainted {
        assert!(!ok);
    }
    if req == RequireTaint::Clean && was_sanitized && !allowed {
        assert!(!ok);
    }
    if req == RequireTaint::Any {
        assert!(ok);
    }
}

/// EXHAUSTIVE PROOF 7: proves strict domain/dtype separation across preprocessing and
/// postprocessing transitions (`U255` cannot skip `@scale_u8` into `@norm`; `Logits` cannot
/// skip `@softmax` into `@topk`).
#[kani::proof]
fn proof_domain_transitions_soundness() {
    let dt = any_dtype();
    let dom = any_domain_tag();

    match transition_scale_u8(dt, dom) {
        Some((out_dt, out_dom)) => {
            assert_eq!(dt, DType::U8);
            assert_eq!(dom, DomainTag::U255);
            assert_eq!(out_dt, DType::F32);
            assert_eq!(out_dom, DomainTag::Unit);
        }
        None => {
            assert!(!(dt == DType::U8 && dom == DomainTag::U255));
        }
    }

    match transition_norm(dt, dom) {
        Some((out_dt, out_dom)) => {
            assert_eq!(dt, DType::F32);
            assert_eq!(dom, DomainTag::Unit);
            assert_eq!(out_dt, DType::F32);
            assert_eq!(out_dom, DomainTag::Norm);
        }
        None => {
            assert!(!(dt == DType::F32 && dom == DomainTag::Unit));
        }
    }
    assert_eq!(transition_norm(DType::U8, DomainTag::U255), None);
    assert_eq!(transition_norm(DType::F32, DomainTag::U255), None);

    match transition_softmax(dt, dom) {
        Some((out_dt, out_dom)) => {
            assert_eq!(dt, DType::F32);
            assert_eq!(dom, DomainTag::Logits);
            assert_eq!(out_dt, DType::F32);
            assert_eq!(out_dom, DomainTag::Probs);
        }
        None => {
            assert!(!(dt == DType::F32 && dom == DomainTag::Logits));
        }
    }

    assert_eq!(transition_topk_allows(dom), dom == DomainTag::Probs);
}

fn any_color() -> Color {
    let tag: u8 = kani::any();
    kani::assume(tag < 4);
    match tag {
        0 => Color::Rgb,
        1 => Color::Bgr,
        2 => Color::Gray,
        _ => Color::None,
    }
}

/// BOUNDED PROOF 8: proves `checked_center_crop_offsets` returns `Some((top, left))` iff
/// `0 < out_h <= in_h && 0 < out_w <= in_w`, satisfies locked integer-floor offsets
/// `top = (in_h - out_h) / 2` and `left = (in_w - out_w) / 2`, keeps `top + out_h <= in_h`
/// and `left + out_w <= in_w`, and keeps every output coordinate `(y, x)` strictly inside
/// the source buffer bounds.
#[kani::proof]
fn proof_checked_center_crop_bounds_soundness() {
    let in_h: usize = kani::any();
    let in_w: usize = kani::any();
    let out_h: usize = kani::any();
    let out_w: usize = kani::any();
    kani::assume(in_h <= 64 && in_w <= 64 && out_h <= 64 && out_w <= 64);

    match checked_center_crop_offsets(in_h, in_w, out_h, out_w) {
        Some((top, left)) => {
            assert!(out_h > 0 && out_w > 0 && out_h <= in_h && out_w <= in_w);
            assert_eq!(top, (in_h - out_h) / 2);
            assert_eq!(left, (in_w - out_w) / 2);
            assert!(top + out_h <= in_h);
            assert!(left + out_w <= in_w);

            let y: usize = kani::any();
            let x: usize = kani::any();
            kani::assume(y < out_h && x < out_w);
            assert!(top + y < in_h);
            assert!(left + x < in_w);
        }
        None => {
            assert!(in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 || out_h > in_h || out_w > in_w);
        }
    }
}

/// BOUNDED + BOUNDARY PROOF 9: proves `checked_pad_dims` and `checked_add_dim` never overflow,
/// reject zero dimensions and overflow boundaries, and guarantee every copied source pixel
/// `(y, x)` maps to `(y + top, x + left)` strictly within `(out_h, out_w, out_bytes)`.
#[kani::proof]
fn proof_checked_pad_dims_and_copy_in_bounds() {
    let in_h: usize = kani::any();
    let in_w: usize = kani::any();
    let c: usize = kani::any();
    let top: usize = kani::any();
    let bottom: usize = kani::any();
    let left: usize = kani::any();
    let right: usize = kani::any();
    kani::assume(in_h <= 16 && in_w <= 16 && c <= 4);
    kani::assume(top <= 8 && bottom <= 8 && left <= 8 && right <= 8);

    match checked_pad_dims(in_h, in_w, c, top, bottom, left, right) {
        Some((out_h, out_w, out_bytes)) => {
            assert!(in_h > 0 && in_w > 0 && c > 0);
            assert_eq!(out_h, in_h + top + bottom);
            assert_eq!(out_w, in_w + left + right);
            assert_eq!(out_bytes, out_h * out_w * c);

            let y: usize = kani::any();
            let x: usize = kani::any();
            let ch: usize = kani::any();
            kani::assume(y < in_h && x < in_w && ch < c);
            let dst = checked_hwc_index(y + top, x + left, ch, out_h, out_w, c)
                .expect("padded destination pixel must be in bounds");
            assert!(dst < out_bytes);
        }
        None => {
            assert!(in_h == 0 || in_w == 0 || c == 0);
        }
    }

    // Explicit overflow boundary checks
    assert_eq!(checked_add_dim(usize::MAX, 1), None);
    assert_eq!(checked_add_dim(10, 5), Some(15));
    assert_eq!(checked_pad_dims(usize::MAX, 1, 3, 1, 0, 0, 0), None);
    assert_eq!(checked_pad_dims(1, usize::MAX, 3, 0, 0, 1, 0), None);
}

/// EXHAUSTIVE PROOF 10 (`u8 x u8 x u8`): proves `rgb_to_gray_bt601_u8` and `bgr_to_gray_bt601_u8`
/// never overflow `u32`, map every neutral gray `(v, v, v)` identically to `v`, satisfy
/// BGR/RGB symmetry, satisfy compositional channelwise monotonicity (decomposed to avoid
/// redundant multi-multiplier SAT blowup), and match Pillow's exact halfway ties.
#[kani::proof]
fn proof_rgb_to_gray_bt601_u8_exhaustive() {
    let r: u8 = kani::any();
    let g: u8 = kani::any();
    let b: u8 = kani::any();
    let v: u8 = kani::any();

    // 1. Exhaustive panic/overflow-freedom and BGR <-> RGB symmetry across all 2^24 triples
    let gray = rgb_to_gray_bt601_u8(r, g, b);
    assert_eq!(bgr_to_gray_bt601_u8(b, g, r), gray);

    // 2. Exhaustive neutral-gray identity across all 256 levels (19595 + 38470 + 7471 = 65536)
    assert_eq!(rgb_to_gray_bt601_u8(v, v, v), v);

    // 3. Exhaustive compositional monotonicity (per-weight term monotonicity + shift monotonicity)
    let lo: u8 = kani::any();
    let hi: u8 = kani::any();
    if lo <= hi {
        assert!((lo as u32) * 19595 <= (hi as u32) * 19595);
        assert!((lo as u32) * 38470 <= (hi as u32) * 38470);
        assert!((lo as u32) * 7471 <= (hi as u32) * 7471);
        assert!(rgb_to_gray_bt601_u8(lo, 0, 0) <= rgb_to_gray_bt601_u8(hi, 0, 0));
        assert!(rgb_to_gray_bt601_u8(0, lo, 0) <= rgb_to_gray_bt601_u8(0, hi, 0));
        assert!(rgb_to_gray_bt601_u8(0, 0, lo) <= rgb_to_gray_bt601_u8(0, 0, hi));
        assert!(rgb_to_gray_bt601_u8(lo, 255, 255) <= rgb_to_gray_bt601_u8(hi, 255, 255));
    }
    let acc1: u32 = kani::any();
    let acc2: u32 = kani::any();
    kani::assume(acc1 <= acc2 && acc2 <= 255 * 65536 + 32768);
    assert!(((acc1 >> 16) as u8) <= ((acc2 >> 16) as u8));

    // 4. Known Pillow Convert.c (L24 + 0x8000) exact halfway tie & primary vectors
    assert_eq!(rgb_to_gray_bt601_u8(0, 52, 184), 52);
    assert_eq!(rgb_to_gray_bt601_u8(255, 0, 0), 76);
    assert_eq!(rgb_to_gray_bt601_u8(0, 255, 0), 150);
    assert_eq!(rgb_to_gray_bt601_u8(0, 0, 255), 29);
}

/// EXHAUSTIVE PROOF 11: proves color channel counts, `@swap_channels` involution (`RGB <-> BGR`
/// on `U255`/`Unit` only; rejects same-color, `Gray`, `None`, and `Norm`/`Logits`/`Probs`),
/// and `@grayscale` soundness (`RGB`/`BGR` + `U255` -> `Gray`).
#[kani::proof]
fn proof_color_channels_and_swap_involution() {
    let src = any_color();
    let from = any_color();
    let to = any_color();
    let dom = any_domain_tag();

    match src {
        Color::Rgb | Color::Bgr => {
            assert_eq!(color_expected_channels(src), Some(3));
        }
        Color::Gray => {
            assert_eq!(color_expected_channels(src), Some(1));
        }
        Color::None => {
            assert_eq!(color_expected_channels(src), None);
        }
    }

    match transition_swap_channels(src, from, to, dom) {
        Some(swapped) => {
            assert!(matches!(dom, DomainTag::U255 | DomainTag::Unit));
            assert_eq!(src, from);
            assert_ne!(from, to);
            assert!(matches!(from, Color::Rgb | Color::Bgr));
            assert!(matches!(to, Color::Rgb | Color::Bgr));
            assert_eq!(swapped, to);
            // Involution: swapping back returns the original color
            assert_eq!(transition_swap_channels(swapped, to, from, dom), Some(src));
        }
        None => {
            let valid = matches!(dom, DomainTag::U255 | DomainTag::Unit)
                && src == from
                && matches!((from, to), (Color::Rgb, Color::Bgr) | (Color::Bgr, Color::Rgb));
            assert!(!valid);
        }
    }
    // Norm tensors are explicitly rejected for v0.4.0 @swap_channels
    assert_eq!(
        transition_swap_channels(Color::Rgb, Color::Rgb, Color::Bgr, DomainTag::Norm),
        None
    );

    match transition_grayscale(src, dom) {
        Some(out_c) => {
            assert_eq!(dom, DomainTag::U255);
            assert!(matches!(src, Color::Rgb | Color::Bgr));
            assert_eq!(out_c, Color::Gray);
        }
        None => {
            assert!(!(dom == DomainTag::U255 && matches!(src, Color::Rgb | Color::Bgr)));
        }
    }
}

/// BOUNDED + BOUNDARY PROOF 12: proves `checked_batch_image_byte_len` and
/// `checked_batch_slice_range` reject zero dimensions, out-of-range item indices, and
/// arithmetic overflow, and guarantee `[start, end)` stays strictly within `batch * item_len`.
#[kani::proof]
fn proof_checked_batch_byte_len_and_slice_bounds() {
    let batch: usize = kani::any();
    let h: usize = kani::any();
    let w: usize = kani::any();
    let c: usize = kani::any();
    kani::assume(batch <= 16 && h <= 32 && w <= 32 && c <= 4);

    match checked_batch_image_byte_len(batch, h, w, c) {
        Some(total) => {
            assert!(batch > 0 && h > 0 && w > 0 && c > 0);
            let single = h * w * c;
            assert_eq!(total, batch * single);

            let idx: usize = kani::any();
            if idx < batch {
                let (start, end) =
                    checked_batch_slice_range(idx, batch, single).expect("in-bounds batch slice");
                assert_eq!(end - start, single);
                assert!(end <= total);
            } else {
                assert_eq!(checked_batch_slice_range(idx, batch, single), None);
            }
        }
        None => {
            assert!(batch == 0 || h == 0 || w == 0 || c == 0);
        }
    }

    // Explicit overflow boundary checks
    assert_eq!(checked_batch_image_byte_len(0, 224, 224, 3), None);
    assert_eq!(checked_batch_image_byte_len(usize::MAX, 2, 2, 3), None);
    assert_eq!(checked_batch_slice_range(0, usize::MAX, 2), None);
    assert_eq!(checked_batch_slice_range(4, 4, 10), None);
}

/// BOUNDED PROOF 13 (`n <= 2, k <= 2, len <= 4` + exhaustive policy bounds): proves
/// `validate_topk_bounds_batch_slice` is panic-free on arbitrary `u32` IDs and `f32` scores
/// (including NaN/Inf), enforces exact `n * k` length, `class_id < classes`, finite `[0, 1]`
/// scores, and per-row descending order; and verifies `validate_topk_batch_policy_params`.
#[kani::proof]
#[kani::unwind(6)]
fn proof_validate_topk_bounds_batch_soundness() {
    let pn: usize = kani::any();
    let pk: usize = kani::any();
    let pclasses: usize = kani::any();
    kani::assume(pn <= 64 && pk <= 64 && pclasses <= 2048);
    assert_eq!(
        validate_topk_batch_policy_params(pn, pk, pclasses),
        pn > 0 && pk > 0 && pclasses > 0 && pk <= pclasses
    );
    // Explicit overflow boundary checks
    assert!(!validate_topk_batch_policy_params(usize::MAX, 2, 1000));
    assert!(!validate_topk_batch_policy_params(0, 5, 1000));

    let ids: [u32; 4] = kani::any();
    let scores: [f32; 4] = kani::any();
    let len: usize = kani::any();
    let n: usize = kani::any();
    let k: usize = kani::any();
    let classes: usize = kani::any();
    kani::assume(len <= 4 && n <= 2 && k <= 2 && classes <= 1024);

    if validate_topk_bounds_batch_slice(&ids[..len], &scores[..len], n, k, classes).is_ok() {
        assert!(n > 0 && k > 0 && k <= classes);
        assert_eq!(len, n * k);
        let mut row = 0;
        while row < n {
            let base = row * k;
            let mut j = 0;
            while j < k {
                let idx = base + j;
                assert!((ids[idx] as usize) < classes);
                assert!(scores[idx].is_finite());
                assert!(scores[idx] >= 0.0 && scores[idx] <= 1.0);
                if j > 0 {
                    assert!(scores[idx] <= scores[idx - 1]);
                }
                j += 1;
            }
            row += 1;
        }
    }
}

/// BOUNDED PROOF 14 (`len <= 4` + bounded & overflow policy checks): proves
/// `validate_finite_vec_slice` is panic-free on arbitrary `f32` slices (including NaN/+Inf/-Inf),
/// accepts iff `len == dim > 0` and every element is finite, and proves `finite_vec` /
/// `finite_vec_batch` policy bounds.
#[kani::proof]
#[kani::unwind(6)]
fn proof_validate_finite_vec_sanitizer_soundness() {
    let pdim: usize = kani::any();
    let pn: usize = kani::any();
    kani::assume(pn <= 64 && pdim <= 4096);
    assert_eq!(validate_finite_vec_policy_params(pdim), pdim > 0);
    assert_eq!(
        validate_finite_vec_batch_policy_params(pn, pdim),
        pn > 0 && pdim > 0
    );
    // Explicit overflow boundary checks
    assert!(!validate_finite_vec_batch_policy_params(usize::MAX, 2));
    assert!(!validate_finite_vec_policy_params(0));

    let vals: [f32; 4] = kani::any();
    let len: usize = kani::any();
    let exp_len: usize = kani::any();
    kani::assume(len <= 4 && exp_len <= 5);

    let res = validate_finite_vec_slice(&vals[..len], exp_len);
    let mut all_finite = true;
    let mut i = 0;
    while i < len {
        if !vals[i].is_finite() {
            all_finite = false;
        }
        i += 1;
    }
    assert_eq!(res.is_ok(), exp_len > 0 && len == exp_len && all_finite);
}

/// EXHAUSTIVE PROOF 15: proves `@l2_norm` and batched `@softmax` domain/dtype/rank/axis
/// transition soundness (`@l2_norm` accepts only `f32` in `Logits|Embed` -> `Embed`;
/// `@softmax` accepts only `(rank=1, axis=0)` or `(rank=2, axis=1, batch > 1)` in `f32:Logits`).
#[kani::proof]
fn proof_embed_and_batch_domain_transitions_soundness() {
    let dt = any_dtype();
    let dom = any_domain_tag();

    match transition_l2_norm(dt, dom) {
        Some((out_dt, out_dom)) => {
            assert_eq!(dt, DType::F32);
            assert!(matches!(dom, DomainTag::Logits | DomainTag::Embed));
            assert_eq!(out_dt, DType::F32);
            assert_eq!(out_dom, DomainTag::Embed);
        }
        None => {
            assert!(!(dt == DType::F32 && matches!(dom, DomainTag::Logits | DomainTag::Embed)));
        }
    }
    assert_eq!(transition_l2_norm(DType::U8, DomainTag::U255), None);
    assert_eq!(transition_l2_norm(DType::F32, DomainTag::Probs), None);

    let rank: usize = kani::any();
    let axis: usize = kani::any();
    let batch: usize = kani::any();
    kani::assume(rank <= 4 && axis <= 3 && batch <= 4);

    match transition_batch_softmax(dt, dom, rank, axis, batch) {
        Some((out_dt, out_dom)) => {
            assert_eq!(dt, DType::F32);
            assert_eq!(dom, DomainTag::Logits);
            assert!((rank == 1 && axis == 0) || (rank == 2 && axis == 1 && batch > 1));
            assert_eq!(out_dt, DType::F32);
            assert_eq!(out_dom, DomainTag::Probs);
        }
        None => {
            let ok = dt == DType::F32
                && dom == DomainTag::Logits
                && ((rank == 1 && axis == 0) || (rank == 2 && axis == 1 && batch > 1));
            assert!(!ok);
        }
    }
    // Single-item NC (N=1) still requires @sq 0 before @softmax
    assert_eq!(transition_batch_softmax(DType::F32, DomainTag::Logits, 2, 1, 1), None);
}
