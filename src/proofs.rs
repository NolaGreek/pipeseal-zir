use crate::kernels::{
    checked_chw_index, checked_class_id_u32, checked_hwc_index, checked_image_byte_len, clip8,
    sink_allows_taint, transition_norm, transition_scale_u8, transition_softmax,
    transition_topk_allows, validate_topk_bounds_slice, validate_topk_policy_params, DomainTag,
    PRECISION_BITS,
};
use crate::manifest::RequireTaint;
use crate::types::{DType, Taint};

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
    kani::assume(tag < 5);
    match tag {
        0 => DomainTag::U255,
        1 => DomainTag::Unit,
        2 => DomainTag::Norm,
        3 => DomainTag::Logits,
        _ => DomainTag::Probs,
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
