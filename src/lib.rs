//! Zero-dependency Rust library unifying high-level `.pipe` lowering, capability-gated
//! taint-tracked tensor SSA IR (`.zir`), deterministic Burn 0.22 + PyO3 + C ABI + Wasm
//! code generation, and Kani symbolic verification.
//!
//! # Security Model
//!
//! - **Default-deny capability manifest:** Both `.zir` and `.pipe` inputs require a host-owned
//!   TOML capability manifest (`--manifest <host.toml>`). Capabilities are never forged.
//! - **Single verifier core:** `.pipe` lowers directly into `ir::Program` and passes through
//!   `checker::check_program`; omitting explicit `sanitize(expr, policy="...")` against a
//!   `require_taint = "Clean"` sink fails closed with `E_TAINT_LEAK`.
//! - **Single verified runtime across 4 targets:** `emit-rs` and `emit-workspace` (Burn 0.22
//!   `#![no_std]`, PyO3 0.30, C ABI, and `wasm-bindgen` SIMD) share `rt.rs` and ABI-portable
//!   `#[repr(C)] Prediction { class_id: u32, score: f32 }`.
//!
//! # Quick Start: Verify & Lower `.pipe` into Verified `.zir` and Burn 0.22 Rust
//!
//! ```
//! use pipeseal_zir::{emit_rust_for_input, lower_pipe_source, verify_source};
//!
//! let manifest = r#"
//! [caps."cap.input.rgb_u8"]
//! kind = "input"
//! type = "u8[H,W,3]:HWC:RGB:U255"
//! taint = "Tainted"
//! max_uses = 1
//!
//! [caps."cap.onnx.mobilenet_v3"]
//! kind = "onnx"
//! path = "fixtures/mobilenetv3_small.onnx"
//! input = "f32[1,3,224,224]:NCHW:RGB:Norm(0.485,0.456,0.406|0.229,0.224,0.225)"
//! output = "f32[1,1000]:NC:Logits"
//! max_uses = 1
//!
//! [caps."cap.sink.top5_clean"]
//! kind = "sink"
//! type = "List[Prediction,5]"
//! require_taint = "Clean"
//! allowed_sanitizers = ["topk_bounds(k=5,classes=1000)"]
//! max_uses = 1
//! "#;
//!
//! let pipe = r#"
//! struct Prediction:
//!     class_id: u32
//!     score: f32
//!
//! model mobilenet_v3 = onnx("fixtures/mobilenetv3_small.onnx"):
//!     input:  Tensor[f32, [1, 3, 224, 224], layout=NCHW, color=RGB, domain=Normalized((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
//!     output: Tensor[f32, [1, 1000], layout=NC, domain=Logits]
//!
//! pipeline classify(
//!     img: Image[u8, [H, W, 3], layout=HWC, color=RGB, domain=Range(0, 255)]
//! ) -> List[Prediction, 5]:
//!     resized = resize(img, height=224, width=224, profile=Pillow12Bilinear)
//!     unit = scale_unit(resized)
//!     norm = normalize(unit, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
//!     chw = permute(norm, HWC -> CHW)
//!     batch = unsqueeze(chw, axis=0)
//!     logits = mobilenet_v3(batch)
//!     squeezed = squeeze(logits, axis=0)
//!     probs = softmax(squeezed, axis=0)
//!     top5 = topk(probs, k=5, into=Prediction)
//!     clean = sanitize(top5, policy="topk_bounds(k=5,classes=1000)")
//!     return clean
//! "#;
//!
//! let zir = lower_pipe_source(pipe, manifest).expect("valid .pipe lowers cleanly");
//! assert!(verify_source(&zir, manifest).is_ok());
//! let rust_code = emit_rust_for_input(pipe, manifest, true).unwrap();
//! assert!(rust_code.contains("rt::sanitize_topk_bounds"));
//! ```

#![forbid(unsafe_code)]

pub mod checker;
pub mod cli;
pub mod codegen;
pub mod ir;
pub mod kernels;
pub mod manifest;
pub mod pipe;
pub mod types;
pub mod workspace;

#[cfg(kani)]
mod proofs;

pub use checker::{check_program, CapUsage, CheckedProgram, CheckedStep, RegState};
pub use codegen::{
    classify_sink_output, classify_video_input, emit_rust, parse_finite_vec_batch_policy,
    parse_finite_vec_policy, parse_topk_bounds_batch_policy, parse_topk_bounds_policy, OutputKind,
    VideoInputSpec,
};
pub use ir::{format_ir_program, parse_ir, CapUse, Instruction, Op, Program};
pub use kernels::{
    bgr_to_gray_bt601_u8, checked_add_dim, checked_batch_image_byte_len, checked_batch_slice_range,
    checked_center_crop_offsets, checked_chw_index, checked_class_id_u32, checked_cthw_index,
    checked_hwc_index, checked_image_byte_len, checked_pad_dims, checked_tchw_index,
    checked_thwc_index, clip8, color_expected_channels, rgb_to_gray_bt601_u8,
    ring_buffer_chronological_slot, ring_buffer_step, sample_frame_source_index, sink_allows_taint,
    transition_batch_softmax, transition_grayscale, transition_l2_norm, transition_norm,
    transition_scale_u8, transition_softmax, transition_swap_channels, transition_topk_allows,
    transition_unsq_axis0, validate_finite_vec_batch_policy_params,
    validate_finite_vec_policy_params, validate_finite_vec_slice,
    validate_topk_batch_policy_params, validate_topk_bounds_batch_slice,
    validate_topk_bounds_slice, validate_topk_policy_params, DomainTag, PRECISION_BITS,
};
pub use manifest::{parse_manifest, CapKind, CapSpec, HostManifest, RequireTaint};
pub use pipe::{lower_pipe_to_ir, PipeMeta};
pub use types::{Color, DType, Diagnostic, Dim, Domain, Layout, Taint, TensorType, ValueType};
pub use workspace::{emit_workspace, Workspace};

/// Parses a host capability manifest and `.zir` program and runs full static verification.
pub fn verify_source(ir_src: &str, manifest_src: &str) -> Result<CheckedProgram, Diagnostic> {
    let host_manifest = manifest::parse_manifest(manifest_src)?;
    let prog = ir::parse_ir(ir_src)?;
    checker::check_program(&prog, &host_manifest)
}

/// Verifies either `.zir` (`is_pipe == false`) or `.pipe` (`is_pipe == true`) against a host manifest.
pub fn verify_input(
    src: &str,
    manifest_src: &str,
    is_pipe: bool,
) -> Result<CheckedProgram, Diagnostic> {
    let host_manifest = manifest::parse_manifest(manifest_src)?;
    let prog = if is_pipe {
        pipe::lower_pipe_to_ir(src, &host_manifest)?.0
    } else {
        ir::parse_ir(src)?
    };
    checker::check_program(&prog, &host_manifest)
}

/// Lowers a `.pipe` source file into canonical `.zir` text and verifies it against the host manifest.
pub fn lower_pipe_source(pipe_src: &str, manifest_src: &str) -> Result<String, Diagnostic> {
    let host_manifest = manifest::parse_manifest(manifest_src)?;
    let (prog, _) = pipe::lower_pipe_to_ir(pipe_src, &host_manifest)?;
    let _checked = checker::check_program(&prog, &host_manifest)?;
    Ok(ir::format_ir_program(&prog))
}

/// Verifies a `.zir` program and emits deterministic `#![no_std]` Burn 0.22 Rust (`ZirPipeline`).
pub fn emit_rust_source(ir_src: &str, manifest_src: &str) -> Result<String, Diagnostic> {
    emit_rust_for_input(ir_src, manifest_src, false)
}

/// Verifies either `.zir` or `.pipe` input and emits deterministic `#![no_std]` Burn 0.22 Rust.
pub fn emit_rust_for_input(
    src: &str,
    manifest_src: &str,
    is_pipe: bool,
) -> Result<String, Diagnostic> {
    let host_manifest = manifest::parse_manifest(manifest_src)?;
    let prog = if is_pipe {
        pipe::lower_pipe_to_ir(src, &host_manifest)?.0
    } else {
        ir::parse_ir(src)?
    };
    let checked = checker::check_program(&prog, &host_manifest)?;
    codegen::emit_rust(&prog, &host_manifest, &checked)
}

/// Verifies either `.zir` or `.pipe` input and emits a complete 4-target workspace
/// (`core` `#![no_std]` Burn 0.22 + `bindings/{python,wasm,c}`).
pub fn emit_workspace_for_input(
    src: &str,
    manifest_src: &str,
    is_pipe: bool,
    pipeline_name_override: Option<&str>,
    model_stem: Option<&str>,
) -> Result<Workspace, Diagnostic> {
    let host_manifest = manifest::parse_manifest(manifest_src)?;
    let (prog, inferred_name) = if is_pipe {
        let (p, meta) = pipe::lower_pipe_to_ir(src, &host_manifest)?;
        (p, meta.pipeline_name)
    } else {
        (ir::parse_ir(src)?, "classify".to_string())
    };
    let checked = checker::check_program(&prog, &host_manifest)?;
    let pipe_name = pipeline_name_override.unwrap_or(&inferred_name);
    workspace::emit_workspace(&prog, &host_manifest, &checked, pipe_name, model_stem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Taint;

    const HOST_MANIFEST: &str = r#"
[caps."cap.input.rgb_u8"]
kind = "input"
type = "u8[H,W,3]:HWC:RGB:U255"
taint = "Tainted"
max_uses = 1

[caps."cap.onnx.mobilenet_v3"]
kind = "onnx"
path = "fixtures/mobilenetv3_small.onnx"
input = "f32[1,3,224,224]:NCHW:RGB:Norm(0.485,0.456,0.406|0.229,0.224,0.225)"
output = "f32[1,1000]:NC:Logits"
max_uses = 1

[caps."cap.sink.top5_clean"]
kind = "sink"
type = "List[Prediction,5]"
require_taint = "Clean"
allowed_sanitizers = ["topk_bounds(k=5,classes=1000)"]
max_uses = 1
"#;

    const VALID_ZIR: &str = r#"
use $in0: cap.input.rgb_u8
use $m0:  cap.onnx.mobilenet_v3
use $s0:  cap.sink.top5_clean

%0  = @read     $in0
%1  = @resize   %0 224 224 pil12
%2  = @scale_u8 %1
%3  = @norm     %2 (0.485,0.456,0.406) (0.229,0.224,0.225)
%4  = @perm     %3 HWC->CHW
%5  = @unsq     %4 0
%6  = @infer    $m0 %5
%7  = @sq       %6 0
%8  = @softmax  %7 0
%9  = @topk     %8 5
%10 = @sanitize %9 topk_bounds(k=5,classes=1000)
      @emit     $s0 %10
"#;

    #[test]
    fn valid_mobilenet_zir_passes() {
        let checked = verify_source(VALID_ZIR, HOST_MANIFEST).expect("valid .zir should pass");
        assert_eq!(checked.steps.len(), 12);
        assert_eq!(checked.cap_usage.len(), 3);
        for c in &checked.cap_usage {
            assert_eq!(c.used, 1);
            assert_eq!(c.max_uses, 1);
        }
        assert_eq!(checked.steps[0].taint, Taint::Tainted);
        assert_eq!(checked.steps[6].taint, Taint::Tainted);
        assert_eq!(checked.steps[9].taint, Taint::Tainted);
        assert_eq!(checked.steps[10].taint, Taint::Clean);
        assert_eq!(checked.steps[11].taint, Taint::Clean);
    }

    #[test]
    fn rejects_forged_capability() {
        let bad = VALID_ZIR.replace("cap.sink.top5_clean", "cap.net.evil_webhook");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_CAP_DENIED");
        assert!(err.message.contains("cap.net.evil_webhook"));
    }

    #[test]
    fn rejects_capability_budget_exhausted() {
        let bad = VALID_ZIR.replace(
            "%6  = @infer    $m0 %5",
            "%6  = @infer    $m0 %5\n%6b = @infer    $m0 %5",
        );
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_CAP_EXHAUSTED");
        assert!(err.message.contains("max_uses = 1"));
    }

    #[test]
    fn rejects_taint_leak_to_clean_sink() {
        let bad = VALID_ZIR.replace(
            "%10 = @sanitize %9 topk_bounds(k=5,classes=1000)\n      @emit     $s0 %10",
            "      @emit     $s0 %9",
        );
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_TAINT_LEAK");
        assert!(err.message.contains("Tainted"));
        let help = err.help.as_deref().unwrap_or("");
        assert!(help.contains("@sanitize %9 <policy>"));
        assert!(help.contains("topk_bounds(k=5,classes=1000)"));
    }

    #[test]
    fn rejects_batched_softmax_with_sq_help() {
        let bad = VALID_ZIR
            .replace("%7  = @sq       %6 0\n", "")
            .replace("%8  = @softmax  %7 0", "%8  = @softmax  %6 1");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_DOMAIN_MISMATCH");
        let help = err.help.as_deref().unwrap_or("");
        assert!(help.contains("@sq %6 0"));
        assert!(help.contains("@softmax <reg> 0"));
    }

    #[test]
    fn rejects_unapproved_sanitizer() {
        let bad = VALID_ZIR.replace("topk_bounds(k=5,classes=1000)", "fake_bypass_all");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_BAD_SANITIZER");
        assert!(err.message.contains("fake_bypass_all"));
    }

    #[test]
    fn rejects_missing_scale_unit_domain_mismatch() {
        let bad = VALID_ZIR
            .replace("%2  = @scale_u8 %1\n", "")
            .replace("@norm     %2", "@norm     %1");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_DOMAIN_MISMATCH");
        assert!(err.help.as_deref().unwrap_or("").contains("@scale_u8"));
    }

    #[test]
    fn rejects_model_contract_mismatch() {
        let bad = VALID_ZIR
            .replace("%4  = @perm     %3 HWC->CHW\n", "")
            .replace("%5  = @unsq     %4 0\n", "")
            .replace("@infer    $m0 %5", "@infer    $m0 %3");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_MODEL_CONTRACT");
        assert!(err.message.contains("model contract mismatch"));
    }

    #[test]
    fn rejects_zero_std_in_norm() {
        let bad = VALID_ZIR.replace("(0.229,0.224,0.225)", "(0.229,0.0,0.225)");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_DOMAIN_BAD_STD");
    }

    #[test]
    fn rejects_ssa_redefinition_and_use_before_def() {
        let redef = VALID_ZIR.replace("%2  = @scale_u8 %1", "%1  = @scale_u8 %1");
        let err1 = verify_source(&redef, HOST_MANIFEST).unwrap_err();
        assert_eq!(err1.code, "E_SSA_REDEF");

        let undef = VALID_ZIR.replace("@resize   %0", "@resize   %99");
        let err2 = verify_source(&undef, HOST_MANIFEST).unwrap_err();
        assert_eq!(err2.code, "E_REG_UNDEF");
    }

    #[test]
    fn rejects_wrong_capability_kind() {
        let bad = VALID_ZIR.replace("@infer    $m0 %5", "@infer    $in0 %5");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_CAP_KIND");
    }

    #[test]
    fn rejects_missing_emit() {
        let bad = VALID_ZIR.replace("      @emit     $s0 %10", "");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_NO_EMIT");
    }

    #[test]
    fn rejects_unknown_opcode() {
        let bad = VALID_ZIR.replace("@emit     $s0 %10", "@net_post $s0 %10");
        let err = verify_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_UNKNOWN_OP");
    }

    #[test]
    fn emit_rs_generates_deterministic_burn_022_pipeline() {
        let code1 = emit_rust_source(VALID_ZIR, HOST_MANIFEST).expect("emit-rs should succeed");
        let code2 = emit_rust_source(VALID_ZIR, HOST_MANIFEST).expect("emit-rs should succeed");
        assert_eq!(code1, code2);
        assert!(code1.contains("let device = Device::flex();"));
        assert!(code1.contains("let bytes = Bytes::from_bytes_vec(weight_bytes.to_vec());"));
        assert!(code1.contains("let model = Model::from_bytes(bytes, &device);"));
        assert!(code1.contains("rt::resize_pil12_rgb(&r_0, height, width, 224, 224)?"));
        assert!(code1.contains("Tensor::<4>::from_data(TensorData::new(r_4, [1, 3, 224, 224]), &self.device)"));
        assert!(code1.contains("let r_10 = rt::sanitize_topk_bounds(r_9, 5, 1000)?;"));
        assert!(code1.contains("Ok(r_10)"));
    }

    #[test]
    fn emit_rs_blocks_taint_leak_before_codegen() {
        let bad = VALID_ZIR.replace(
            "%10 = @sanitize %9 topk_bounds(k=5,classes=1000)\n      @emit     $s0 %10",
            "      @emit     $s0 %9",
        );
        let err = emit_rust_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_TAINT_LEAK");
    }

    #[test]
    fn emit_rs_blocks_forged_cap_before_codegen() {
        let bad = VALID_ZIR.replace("cap.sink.top5_clean", "cap.net.evil_webhook");
        let err = emit_rust_source(&bad, HOST_MANIFEST).unwrap_err();
        assert_eq!(err.code, "E_CAP_DENIED");
    }

    #[test]
    fn emit_rs_rejects_malformed_sanitizer_policy() {
        let bad_manifest = HOST_MANIFEST.replace(
            "topk_bounds(k=5,classes=1000)",
            "topk_bounds(k=0,classes=1000)",
        );
        let bad_zir = VALID_ZIR.replace(
            "topk_bounds(k=5,classes=1000)",
            "topk_bounds(k=0,classes=1000)",
        );
        let err = emit_rust_source(&bad_zir, &bad_manifest).unwrap_err();
        assert_eq!(err.code, "E_BAD_SANITIZER");
    }

    #[test]
    fn emit_rs_lowers_chw_norm_order_cleanly() {
        let chw_first = r#"
use $in0: cap.input.rgb_u8
use $m0:  cap.onnx.mobilenet_v3
use $s0:  cap.sink.top5_clean

%0  = @read     $in0
%1  = @resize   %0 224 224 pil12
%2  = @scale_u8 %1
%3  = @perm     %2 HWC->CHW
%4  = @norm     %3 (0.485,0.456,0.406) (0.229,0.224,0.225)
%5  = @unsq     %4 0
%6  = @infer    $m0 %5
%7  = @sq       %6 0
%8  = @softmax  %7 0
%9  = @topk     %8 5
%10 = @sanitize %9 topk_bounds(k=5,classes=1000)
      @emit     $s0 %10
"#;
        let code = emit_rust_source(chw_first, HOST_MANIFEST).expect("chw-first emit-rs should succeed");
        assert!(code.contains("rt::perm_hwc_to_chw(&r_2, 224, 224, 3)?"));
        assert!(code.contains("rt::norm_chw(&r_3, 224, 224, [0.485_f32, 0.456_f32, 0.406_f32], [0.229_f32, 0.224_f32, 0.225_f32])?"));
    }

    const VALID_PIPE: &str = r#"
struct Prediction:
    class_id: u32
    score: f32

model mobilenet_v3 = onnx("fixtures/mobilenetv3_small.onnx"):
    input:  Tensor[f32, [1, 3, 224, 224], layout=NCHW, color=RGB, domain=Normalized((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    output: Tensor[f32, [1, 1000], layout=NC, domain=Logits]

pipeline classify(
    img: Image[u8, [H, W, 3], layout=HWC, color=RGB, domain=Range(0, 255)]
) -> List[Prediction, 5]:
    resized = resize(img, height=224, width=224, profile=Pillow12Bilinear)
    unit = scale_unit(resized)
    norm = normalize(
        unit,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    chw = permute(norm, HWC -> CHW)
    batch = unsqueeze(chw, axis=0)
    logits = mobilenet_v3(batch)
    squeezed = squeeze(logits, axis=0)
    probs = softmax(squeezed, axis=0)
    top5 = topk(probs, k=5, into=Prediction)
    clean = sanitize(top5, policy="topk_bounds(k=5,classes=1000)")
    return clean
"#;

    #[test]
    fn valid_pipe_lowers_and_matches_zir_codegen_byte_for_byte() {
        let lowered_zir = lower_pipe_source(VALID_PIPE, HOST_MANIFEST).expect("valid .pipe should lower");
        let checked_pipe = verify_input(VALID_PIPE, HOST_MANIFEST, true).expect("valid .pipe should verify");
        let checked_zir = verify_source(VALID_ZIR, HOST_MANIFEST).expect("valid .zir should verify");
        assert_eq!(checked_pipe.steps.len(), checked_zir.steps.len());

        let rs_from_pipe = emit_rust_for_input(VALID_PIPE, HOST_MANIFEST, true).unwrap();
        let rs_from_zir = emit_rust_source(VALID_ZIR, HOST_MANIFEST).unwrap();
        let rs_from_lowered = emit_rust_source(&lowered_zir, HOST_MANIFEST).unwrap();
        assert_eq!(rs_from_pipe, rs_from_zir);
        assert_eq!(rs_from_lowered, rs_from_zir);
        assert!(!rs_from_pipe.contains(".clone()"));
    }

    #[test]
    fn unsanitized_pipe_rejected_honestly_with_taint_leak_and_accepted_on_any_sink() {
        let unsanitized = VALID_PIPE
            .replace("    top5 = topk(probs, k=5, into=Prediction)\n", "")
            .replace("    clean = sanitize(top5, policy=\"topk_bounds(k=5,classes=1000)\")\n", "")
            .replace("    return clean", "    return topk(probs, k=5, into=Prediction)");

        let err = verify_input(&unsanitized, HOST_MANIFEST, true).unwrap_err();
        assert_eq!(err.code, "E_TAINT_LEAK");

        let err_lower = lower_pipe_source(&unsanitized, HOST_MANIFEST).unwrap_err();
        assert_eq!(err_lower.code, "E_TAINT_LEAK");

        // When host manifest explicitly allows require_taint = "Any", legacy unsanitized .pipe passes cleanly.
        let any_manifest = HOST_MANIFEST.replace("require_taint = \"Clean\"", "require_taint = \"Any\"");
        let checked = verify_input(&unsanitized, &any_manifest, true).unwrap();
        assert_eq!(checked.steps.len(), 11);
    }

    #[test]
    fn broken_domain_pipe_rejected_by_single_zir_checker() {
        let bad = VALID_PIPE
            .replace("    unit = scale_unit(resized)\n", "")
            .replace("        unit,", "        resized,");
        let err = verify_input(&bad, HOST_MANIFEST, true).unwrap_err();
        assert_eq!(err.code, "E_DOMAIN_MISMATCH");
    }

    #[test]
    fn pipe_rejects_ungranted_model_and_contract_mismatch_without_forging_caps() {
        let forged_model = VALID_PIPE.replace("fixtures/mobilenetv3_small.onnx", "fixtures/evil.onnx");
        let err1 = verify_input(&forged_model, HOST_MANIFEST, true).unwrap_err();
        assert_eq!(err1.code, "E_CAP_DENIED");

        let mismatched_contract = VALID_PIPE.replace("[1, 1000]", "[1, 10]");
        let err2 = verify_input(&mismatched_contract, HOST_MANIFEST, true).unwrap_err();
        assert_eq!(err2.code, "E_MODEL_CONTRACT");
    }

    #[test]
    fn codegen_handles_branched_ssa_fanout_with_clone_only_on_non_final_owned_uses() {
        let branched_pipe = VALID_PIPE.replace(
            "    probs = softmax(squeezed, axis=0)\n    top5 = topk(probs, k=5, into=Prediction)\n    clean = sanitize(top5, policy=\"topk_bounds(k=5,classes=1000)\")\n    return clean",
            "    probs_a = softmax(squeezed, axis=0)\n    probs_b = softmax(squeezed, axis=0)\n    top5 = topk(probs_b, k=5, into=Prediction)\n    clean = sanitize(top5, policy=\"topk_bounds(k=5,classes=1000)\")\n    return clean",
        );
        let rs = emit_rust_for_input(&branched_pipe, HOST_MANIFEST, true).unwrap();
        // Borrowed fan-out needs no clone, unused branch gets `_` prefix for -D warnings cleanliness.
        assert!(rs.contains("let _r_8 = rt::softmax_1d(&r_7)?;"));
        assert!(rs.contains("let r_9 = rt::softmax_1d(&r_7)?;"));
        assert!(!rs.contains(".clone()"));

        // Owned fan-out: two @sq consumers of Tensor<2> %6 -> first clones, final moves.
        let owned_fanout_zir = r#"
use $in0: cap.input.rgb_u8
use $m0:  cap.onnx.mobilenet_v3
use $s0:  cap.sink.top5_clean

%0  = @read     $in0
%1  = @resize   %0 224 224 pil12
%2  = @scale_u8 %1
%3  = @norm     %2 (0.485,0.456,0.406) (0.229,0.224,0.225)
%4  = @perm     %3 HWC->CHW
%5  = @unsq     %4 0
%6  = @infer    $m0 %5
%7a = @sq       %6 0
%7b = @sq       %6 0
%8  = @softmax  %7b 0
%9  = @topk     %8 5
%10 = @sanitize %9 topk_bounds(k=5,classes=1000)
      @emit     $s0 %10
"#;
        let rs_owned = emit_rust_source(owned_fanout_zir, HOST_MANIFEST).unwrap();
        assert!(rs_owned.contains("let _r_7a = rt::squeeze_nc_to_c(r_6.clone())?;"));
        assert!(rs_owned.contains("let r_7b = rt::squeeze_nc_to_c(r_6)?;"));
    }

    #[test]
    fn emit_workspace_generates_all_4_targets_from_single_verified_rt_and_codegen() {
        let ws = emit_workspace_for_input(VALID_PIPE, HOST_MANIFEST, true, None, None).unwrap();
        assert_eq!(ws.files.len(), 12);

        let core_lib = &ws.files["core/src/lib.rs"];
        let core_rt = &ws.files["core/src/rt.rs"];
        let core_gen = &ws.files["core/src/generated.rs"];
        let py = &ws.files["bindings/python/src/lib.rs"];
        let wasm = &ws.files["bindings/wasm/src/lib.rs"];
        let c = &ws.files["bindings/c/src/lib.rs"];

        assert!(core_lib.contains("#![no_std]"));
        assert!(core_lib.contains("#![forbid(unsafe_code)]"));
        assert!(core_lib.contains("pub type ClassifySession = ZirPipeline;"));
        assert!(core_rt.contains("#[repr(C)]"));
        assert!(core_rt.contains("pub class_id: u32,"));
        assert!(core_rt.contains("u32::try_from(idx)"));
        assert_eq!(core_gen, &emit_rust_source(VALID_ZIR, HOST_MANIFEST).unwrap());

        assert!(py.contains("#[pyclass(unsendable)]"));
        assert!(py.contains("from_weights(model_bytes)"));
        assert!(wasm.contains("pub struct WasmClassifySession"));
        assert!(wasm.contains("from_weights(model_bytes)"));
        assert!(c.contains("catch_unwind"));
        assert!(c.contains("classify_session_create"));
        assert!(c.contains("classify_session_run"));
        assert!(c.contains("classify_session_free"));

        // Model stem wiring emits `pub mod models;` and re-exports models::<stem>::Model
        let ws_real = emit_workspace_for_input(
            VALID_PIPE,
            HOST_MANIFEST,
            true,
            None,
            Some("mobilenetv3_small"),
        )
        .unwrap();
        assert!(ws_real.files["core/src/lib.rs"].contains("pub mod models;"));
        assert!(ws_real.files["core/src/model.rs"].contains("crate::models::mobilenetv3_small::Model"));
    }

    #[test]
    fn pure_kernel_invariants_hold_on_boundary_cases() {
        use crate::kernels::{
            checked_chw_index, checked_class_id_u32, checked_hwc_index, checked_image_byte_len,
            clip8, validate_topk_bounds_slice, PRECISION_BITS,
        };

        assert_eq!(clip8(-100), 0);
        assert_eq!(clip8(0), 0);
        assert_eq!(clip8(128_i64 << PRECISION_BITS), 128);
        assert_eq!(clip8(300_i64 << PRECISION_BITS), 255);

        assert_eq!(checked_image_byte_len(0, 224, 3), None);
        assert_eq!(checked_image_byte_len(usize::MAX, 2, 3), None);
        assert_eq!(checked_image_byte_len(224, 224, 3), Some(150_528));

        assert_eq!(checked_hwc_index(0, 0, 2, 2, 2, 3), Some(2));
        assert_eq!(checked_hwc_index(2, 0, 0, 2, 2, 3), None);
        assert_eq!(checked_chw_index(2, 1, 1, 3, 2, 2), Some(11));
        assert_eq!(checked_chw_index(3, 0, 0, 3, 2, 2), None);

        assert_eq!(checked_class_id_u32(999), Some(999));
        assert!(validate_topk_bounds_slice(&[1, 2], &[0.8, 0.2], 2, 10).is_ok());
        assert!(validate_topk_bounds_slice(&[1, 10], &[0.8, 0.2], 2, 10).is_err());
        assert!(validate_topk_bounds_slice(&[1, 2], &[0.2, 0.8], 2, 10).is_err());
        assert!(validate_topk_bounds_slice(&[1, 2], &[f32::NAN, 0.2], 2, 10).is_err());
    }

    const VISION_MANIFEST: &str = r#"
[caps."cap.input.bgr_u8"]
kind = "input"
type = "u8[H,W,3]:HWC:BGR:U255"
taint = "Tainted"
max_uses = 1

[caps."cap.onnx.mobilenet_v3"]
kind = "onnx"
path = "fixtures/mobilenetv3_small.onnx"
input = "f32[1,3,224,224]:NCHW:RGB:Norm(0.485,0.456,0.406|0.229,0.224,0.225)"
output = "f32[1,1000]:NC:Logits"
max_uses = 1

[caps."cap.sink.top5_clean"]
kind = "sink"
type = "List[Prediction,5]"
require_taint = "Clean"
allowed_sanitizers = ["topk_bounds(k=5,classes=1000)"]
max_uses = 1
"#;

    const VISION_BGR_PIPE: &str = r#"
struct Prediction:
    class_id: u32
    score: f32

model mobilenet_v3 = onnx("fixtures/mobilenetv3_small.onnx"):
    input:  Tensor[f32, [1, 3, 224, 224], layout=NCHW, color=RGB, domain=Normalized((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    output: Tensor[f32, [1, 1000], layout=NC, domain=Logits]

pipeline classify_bgr(
    img: Image[u8, [H, W, 3], layout=HWC, color=BGR, domain=Range(0, 255)]
) -> List[Prediction, 5]:
    rgb = swap_channels(img, BGR -> RGB)
    padded = pad(rgb, top=4, bottom=4, left=8, right=8, value=0)
    resized = resize(padded, height=256, width=256, profile=Pillow12Bilinear)
    cropped = center_crop(resized, height=224, width=224)
    unit = scale_unit(cropped)
    norm = normalize(unit, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    chw = permute(norm, HWC -> CHW)
    batch = unsqueeze(chw, axis=0)
    logits = mobilenet_v3(batch)
    squeezed = squeeze(logits, axis=0)
    probs = softmax(squeezed, axis=0)
    top5 = topk(probs, k=5, into=Prediction)
    clean = sanitize(top5, policy="topk_bounds(k=5,classes=1000)")
    return clean
"#;

    const VISION_BGR_ZIR: &str = r#"
use $in0: cap.input.bgr_u8
use $m0:  cap.onnx.mobilenet_v3
use $s0:  cap.sink.top5_clean

%0  = @read          $in0
%1  = @swap_channels %0 BGR->RGB
%2  = @pad           %1 4 4 8 8 0
%3  = @resize        %2 256 256 pil12
%4  = @center_crop   %3 224 224
%5  = @scale_u8      %4
%6  = @norm          %5 (0.485,0.456,0.406) (0.229,0.224,0.225)
%7  = @perm          %6 HWC->CHW
%8  = @unsq          %7 0
%9  = @infer         $m0 %8
%10 = @sq            %9 0
%11 = @softmax       %10 0
%12 = @topk          %11 5
%13 = @sanitize      %12 topk_bounds(k=5,classes=1000)
      @emit          $s0 %13
"#;

    #[test]
    fn vision_bgr_pad_crop_pipe_matches_zir_byte_for_byte_and_tracks_symbolic_pad_dims() {
        let lowered = lower_pipe_source(VISION_BGR_PIPE, VISION_MANIFEST).unwrap();
        let rs_pipe = emit_rust_for_input(VISION_BGR_PIPE, VISION_MANIFEST, true).unwrap();
        let rs_zir = emit_rust_source(VISION_BGR_ZIR, VISION_MANIFEST).unwrap();
        let rs_lowered = emit_rust_source(&lowered, VISION_MANIFEST).unwrap();

        assert_eq!(rs_pipe, rs_zir);
        assert_eq!(rs_lowered, rs_zir);
        assert!(rs_pipe.contains("rt::read_image_u8(rgb_u8, height, width, 3)?"));
        assert!(rs_pipe.contains("rt::swap_channels_hwc_u8(&r_0, height, width)?"));
        assert!(rs_pipe.contains("rt::pad_hwc_u8(&r_1, height, width, 3, 4, 4, 8, 8, 0)?"));
        // Symbolic height/width after pad(top=4, bottom=4, left=8, right=8) tracked via checked_add_dim!
        assert!(rs_pipe.contains(
            "rt::resize_pil12_rgb(&r_2, rt::checked_add_dim(height, 8)?, rt::checked_add_dim(width, 16)?, 256, 256)?"
        ));
        assert!(rs_pipe.contains("rt::center_crop_hwc_u8(&r_3, 256, 256, 3, 224, 224)?"));
        assert!(!rs_pipe.contains(".clone()"));
    }

    #[test]
    fn grayscale_pipeline_supports_hwc_and_chw_and_1ch_norm() {
        let gray_manifest = r#"
[caps."cap.input.rgb_u8"]
kind = "input"
type = "u8[H,W,3]:HWC:RGB:U255"
taint = "Tainted"
max_uses = 1

[caps."cap.onnx.gray_net"]
kind = "onnx"
path = "fixtures/gray_net.onnx"
input = "f32[1,1,64,64]:NCHW:Gray:Norm(0.5|0.25)"
output = "f32[1,10]:NC:Logits"
max_uses = 1

[caps."cap.sink.top3_clean"]
kind = "sink"
type = "List[Prediction,3]"
require_taint = "Clean"
allowed_sanitizers = ["topk_bounds(k=3,classes=10)"]
max_uses = 1
"#;
        let gray_pipe = r#"
struct Prediction:
    class_id: u32
    score: f32

model gray_net = onnx("fixtures/gray_net.onnx"):
    input:  Tensor[f32, [1, 1, 64, 64], layout=NCHW, color=Gray, domain=Normalized((0.5), (0.25))]
    output: Tensor[f32, [1, 10], layout=NC, domain=Logits]

pipeline classify_gray(
    img: Image[u8, [H, W, 3], layout=HWC, color=RGB, domain=Range(0, 255)]
) -> List[Prediction, 3]:
    g = grayscale(img)
    r = resize(g, height=64, width=64, profile=Pillow12Bilinear)
    u = scale_unit(r)
    n = normalize(u, mean=(0.5), std=(0.25))
    chw = permute(n, HWC -> CHW)
    batch = unsqueeze(chw, axis=0)
    logits = gray_net(batch)
    squeezed = squeeze(logits, axis=0)
    probs = softmax(squeezed, axis=0)
    top3 = topk(probs, k=3, into=Prediction)
    clean = sanitize(top3, policy="topk_bounds(k=3,classes=10)")
    return clean
"#;
        let rs = emit_rust_for_input(gray_pipe, gray_manifest, true).unwrap();
        assert!(rs.contains("rt::grayscale_hwc_rgb_u8(&r_0, height, width)?"));
        assert!(rs.contains("rt::resize_pil12_gray(&r_1, height, width, 64, 64)?"));
        assert!(rs.contains("rt::norm_hwc_c1(&r_3, [0.5_f32], [0.25_f32])?"));
        assert!(rs.contains("rt::perm_hwc_to_chw(&r_4, 64, 64, 1)?"));
        assert!(rs.contains("TensorData::new(r_5, [1, 1, 64, 64])"));

        // CHW grayscale path (after permute u8 HWC->CHW)
        let chw_gray_zir = r#"
use $in0: cap.input.rgb_u8
use $m0:  cap.onnx.gray_net
use $s0:  cap.sink.top3_clean

%0  = @read      $in0
%1  = @resize    %0 64 64 pil12
%2  = @perm      %1 HWC->CHW
%3  = @grayscale %2
%4  = @scale_u8  %3
%5  = @norm      %4 (0.5) (0.25)
%6  = @unsq      %5 0
%7  = @infer     $m0 %6
%8  = @sq        %7 0
%9  = @softmax   %8 0
%10 = @topk      %9 3
%11 = @sanitize  %10 topk_bounds(k=3,classes=10)
      @emit      $s0 %11
"#;
        let rs_chw = emit_rust_source(chw_gray_zir, gray_manifest).unwrap();
        assert!(rs_chw.contains("rt::perm_hwc_to_chw_u8(&r_1, 64, 64, 3)?"));
        assert!(rs_chw.contains("rt::grayscale_chw_rgb_u8(&r_2, 64, 64)?"));
        assert!(rs_chw.contains("rt::norm_chw_c1(&r_4, 64, 64, [0.5_f32], [0.25_f32])?"));
    }

    #[test]
    fn vision_ops_preserve_taint_and_reject_invalid_colors_domains_and_crop_bounds() {
        // 1. All 4 vision ops preserve Tainted (cannot bypass Clean sink without @sanitize)
        let unsanitized = VISION_BGR_ZIR
            .replace("%13 = @sanitize      %12 topk_bounds(k=5,classes=1000)\n", "")
            .replace("@emit          $s0 %13", "@emit          $s0 %12");
        assert_eq!(
            verify_source(&unsanitized, VISION_MANIFEST).unwrap_err().code,
            "E_TAINT_LEAK"
        );

        // 2. center_crop rejects static out-of-bounds crop (300 > 256) and zero dims
        let bad_crop = VISION_BGR_ZIR.replace("@center_crop   %3 224 224", "@center_crop   %3 300 224");
        assert_eq!(
            verify_source(&bad_crop, VISION_MANIFEST).unwrap_err().code,
            "E_BAD_ARG"
        );
        let zero_crop = VISION_BGR_ZIR.replace("@center_crop   %3 224 224", "@center_crop   %3 0 224");
        assert_eq!(
            verify_source(&zero_crop, VISION_MANIFEST).unwrap_err().code,
            "E_BAD_ARG"
        );

        // 3. pad rejects non-U255 domain (even with all-zero offsets!)
        let bad_pad_unit = VISION_BGR_ZIR.replace(
            "%5  = @scale_u8      %4",
            "%5  = @scale_u8      %4\n%5p = @pad           %5 0 0 0 0 0",
        );
        assert_eq!(
            verify_source(&bad_pad_unit, VISION_MANIFEST).unwrap_err().code,
            "E_DOMAIN_MISMATCH"
        );

        // 4. pad with all-zero offsets on U255 is a valid no-op and preserves exact dim expression
        let zero_pad_ok = VISION_BGR_ZIR.replace("@pad           %1 4 4 8 8 0", "@pad           %1 0 0 0 0 0");
        let rs_zero_pad = emit_rust_source(&zero_pad_ok, VISION_MANIFEST).unwrap();
        assert!(rs_zero_pad.contains("rt::resize_pil12_rgb(&r_2, height, width, 256, 256)?"));

        // 5. swap_channels rejects same-color no-op, Gray, and Norm domain
        let bad_noop_swap = VISION_BGR_ZIR.replace("BGR->RGB", "BGR->BGR");
        assert_eq!(
            verify_source(&bad_noop_swap, VISION_MANIFEST).unwrap_err().code,
            "E_COLOR_MISMATCH"
        );
        let bad_norm_swap = VISION_BGR_ZIR.replace(
            "%7  = @perm          %6 HWC->CHW",
            "%6s = @swap_channels %6 RGB->BGR\n%7  = @perm          %6s HWC->CHW",
        );
        assert_eq!(
            verify_source(&bad_norm_swap, VISION_MANIFEST).unwrap_err().code,
            "E_DOMAIN_MISMATCH"
        );

        // 6. swap_channels works on CHW f32:Unit tensors
        let chw_unit_swap = r#"
use $in0: cap.input.bgr_u8
use $m0:  cap.onnx.mobilenet_v3
use $s0:  cap.sink.top5_clean

%0  = @read          $in0
%1  = @resize        %0 224 224 pil12
%2  = @scale_u8      %1
%3  = @perm          %2 HWC->CHW
%4  = @swap_channels %3 BGR->RGB
%5  = @norm          %4 (0.485,0.456,0.406) (0.229,0.224,0.225)
%6  = @unsq          %5 0
%7  = @infer         $m0 %6
%8  = @sq            %7 0
%9  = @softmax       %8 0
%10 = @topk          %9 5
%11 = @sanitize      %10 topk_bounds(k=5,classes=1000)
      @emit          $s0 %11
"#;
        let rs_chw_swap = emit_rust_source(chw_unit_swap, VISION_MANIFEST).unwrap();
        assert!(rs_chw_swap.contains("rt::swap_channels_chw_f32(&r_3, 224, 224)?"));

        // 7. Grayscale rejects already-Gray input
        let double_gray = r#"
use $in0: cap.input.bgr_u8
use $m0:  cap.onnx.mobilenet_v3
use $s0:  cap.sink.top5_clean

%0 = @read      $in0
%1 = @grayscale %0
%2 = @grayscale %1
     @emit      $s0 %2
"#;
        assert_eq!(
            verify_source(double_gray, VISION_MANIFEST).unwrap_err().code,
            "E_COLOR_MISMATCH"
        );
    }

    #[test]
    fn vision_kernel_helpers_match_bt601_and_bounds_invariants() {
        use crate::kernels::{
            bgr_to_gray_bt601_u8, checked_center_crop_offsets, checked_pad_dims,
            rgb_to_gray_bt601_u8,
        };

        // Exact Pillow halfway ties & neutral-gray identity
        assert_eq!(rgb_to_gray_bt601_u8(0, 52, 184), 52);
        assert_eq!(bgr_to_gray_bt601_u8(184, 52, 0), 52);
        assert_eq!(rgb_to_gray_bt601_u8(127, 127, 127), 127);
        assert_eq!(rgb_to_gray_bt601_u8(255, 0, 0), 76);
        assert_eq!(rgb_to_gray_bt601_u8(0, 255, 0), 150);
        assert_eq!(rgb_to_gray_bt601_u8(0, 0, 255), 29);

        // Integer-floor center crop offsets
        assert_eq!(checked_center_crop_offsets(17, 19, 10, 11), Some((3, 4)));
        assert_eq!(checked_center_crop_offsets(10, 10, 11, 10), None);
        assert_eq!(checked_pad_dims(17, 19, 3, 3, 5, 2, 4), Some((25, 25, 1875)));
        assert_eq!(checked_pad_dims(0, 19, 3, 1, 1, 1, 1), None);
    }

    #[test]
    fn codegen_dispatches_u8_perm_roundtrip_and_rejects_u8_unsq_cleanly() {
        let u8_roundtrip = r#"
use $in0: cap.input.rgb_u8
use $m0:  cap.onnx.mobilenet_v3
use $s0:  cap.sink.top5_clean

%0  = @read     $in0
%1  = @resize   %0 224 224 pil12
%2  = @perm     %1 HWC->CHW
%3  = @perm     %2 CHW->HWC
%4  = @scale_u8 %3
%5  = @norm     %4 (0.485,0.456,0.406) (0.229,0.224,0.225)
%6  = @perm     %5 HWC->CHW
%7  = @unsq     %6 0
%8  = @infer    $m0 %7
%9  = @sq       %8 0
%10 = @softmax  %9 0
%11 = @topk     %10 5
%12 = @sanitize %11 topk_bounds(k=5,classes=1000)
      @emit     $s0 %12
"#;
        let rs = emit_rust_source(u8_roundtrip, HOST_MANIFEST).unwrap();
        assert!(rs.contains("rt::perm_hwc_to_chw_u8(&r_1, 224, 224, 3)?"));
        assert!(rs.contains("rt::perm_chw_to_hwc_u8(&r_2, 3, 224, 224)?"));
        assert!(rs.contains("rt::perm_hwc_to_chw(&r_5, 224, 224, 3)?"));

        let u8_model_manifest = r#"
[caps."cap.input.rgb_u8"]
kind = "input"
type = "u8[H,W,3]:HWC:RGB:U255"
taint = "Tainted"
max_uses = 1

[caps."cap.onnx.u8_net"]
kind = "onnx"
path = "fixtures/u8_net.onnx"
input = "u8[1,3,224,224]:NCHW:RGB:U255"
output = "f32[1,1000]:NC:Logits"
max_uses = 1

[caps."cap.sink.top5_clean"]
kind = "sink"
type = "List[Prediction,5]"
require_taint = "Clean"
allowed_sanitizers = ["topk_bounds(k=5,classes=1000)"]
max_uses = 1
"#;
        let u8_unsq = r#"
use $in0: cap.input.rgb_u8
use $m0:  cap.onnx.u8_net
use $s0:  cap.sink.top5_clean

%0 = @read     $in0
%1 = @resize   %0 224 224 pil12
%2 = @perm     %1 HWC->CHW
%3 = @unsq     %2 0
%4 = @infer    $m0 %3
%5 = @sq       %4 0
%6 = @softmax  %5 0
%7 = @topk     %6 5
%8 = @sanitize %7 topk_bounds(k=5,classes=1000)
     @emit     $s0 %8
"#;
        assert_eq!(
            emit_rust_source(u8_unsq, u8_model_manifest).unwrap_err().code,
            "E_CODEGEN_UNSUPPORTED"
        );
    }

    const BATCH4_MANIFEST: &str = include_str!("../examples/batch4_host.toml");
    const BATCH4_PIPE: &str = include_str!("../examples/mobilenet_batch4.pipe");
    const BATCH4_ZIR: &str = include_str!("../examples/mobilenet_batch4.zir");
    const EMBED_MANIFEST: &str = include_str!("../examples/embed_host.toml");
    const EMBED_PIPE: &str = include_str!("../examples/mobilenet_embed.pipe");
    const EMBED_BATCH4_MANIFEST: &str = include_str!("../examples/embed_batch4_host.toml");
    const EMBED_BATCH4_PIPE: &str = include_str!("../examples/mobilenet_embed_batch4.pipe");

    #[test]
    fn static_batch4_pipe_and_zir_lower_and_emit_identically() {
        let lowered = lower_pipe_source(BATCH4_PIPE, BATCH4_MANIFEST).unwrap();
        let rs_pipe = emit_rust_for_input(BATCH4_PIPE, BATCH4_MANIFEST, true).unwrap();
        let rs_zir = emit_rust_source(BATCH4_ZIR, BATCH4_MANIFEST).unwrap();
        let rs_lowered = emit_rust_source(&lowered, BATCH4_MANIFEST).unwrap();
        assert_eq!(rs_pipe, rs_zir);
        assert_eq!(rs_lowered, rs_zir);
        assert!(rs_pipe.contains("pub const BATCH_SIZE: usize = 4;"));
        assert!(rs_pipe.contains("rt::read_batch_image_u8(rgb_u8, 4, height, width, 3)?"));
        assert!(rs_pipe.contains("rt::resize_pil12_rgb_batch(&r_0, 4, height, width, 224, 224)?"));
        assert!(rs_pipe.contains("rt::perm_nhwc_to_nchw(&r_3, 4, 224, 224, 3)?"));
        assert!(rs_pipe.contains("rt::softmax_nc(&rt::tensor_nc_to_flat(r_5, 4)?, 4, 1000)?"));
        assert!(rs_pipe.contains("rt::topk_nc(&r_6, 4, 1000, 5)?"));
        assert!(rs_pipe.contains("rt::sanitize_topk_bounds_batch(r_7, 4, 5, 1000)?"));
        assert!(!rs_pipe.contains("pub fn run_batch("));
        assert!(!rs_pipe.contains(".clone()"));
    }

    #[test]
    fn batch_list_type_is_statically_distinct_from_flat_list_of_equal_total_len() {
        // BatchList[Prediction,4,5] (total 20) MUST NOT satisfy a List[Prediction,20] sink!
        let flat_20_manifest = BATCH4_MANIFEST.replace("BatchList[Prediction,4,5]", "List[Prediction,20]");
        let err = verify_source(BATCH4_ZIR, &flat_20_manifest).unwrap_err();
        assert_eq!(err.code, "E_TYPE_MISMATCH");

        // BatchList[Prediction,2,10] (total 20) MUST NOT satisfy BatchList[Prediction,4,5]!
        let wrong_shape_manifest =
            BATCH4_MANIFEST.replace("BatchList[Prediction,4,5]", "BatchList[Prediction,2,10]");
        let err2 = verify_source(BATCH4_ZIR, &wrong_shape_manifest).unwrap_err();
        assert_eq!(err2.code, "E_TYPE_MISMATCH");

        // Unsanitized static batch fails honestly with E_TAINT_LEAK
        let unsanitized = BATCH4_ZIR
            .replace("%8 = @sanitize %7 topk_bounds_batch(n=4,k=5,classes=1000)\n", "")
            .replace("@emit     $s0 %8", "@emit     $s0 %7");
        assert_eq!(
            verify_source(&unsanitized, BATCH4_MANIFEST).unwrap_err().code,
            "E_TAINT_LEAK"
        );
    }

    #[test]
    fn single_image_workspace_emits_heterogeneous_run_batch_across_all_4_targets() {
        let ws = emit_workspace_for_input(VALID_PIPE, HOST_MANIFEST, true, None, None).unwrap();
        let gen = &ws.files["core/src/generated.rs"];
        let py = &ws.files["bindings/python/src/lib.rs"];
        let wasm = &ws.files["bindings/wasm/src/lib.rs"];
        let c = &ws.files["bindings/c/src/lib.rs"];

        assert!(gen.contains("pub fn run_batch("));
        assert!(py.contains("use pyo3::types::PyBytes;"));
        assert!(py.contains("fn run_batch("));
        assert!(py.contains("b.as_bytes()"));
        assert!(wasm.contains("pub fn run_batch("));
        assert!(c.contains("classify_session_run_batch"));
        assert!(c.contains("catch_unwind"));
    }

    #[test]
    fn embedding_single_and_batch4_pipelines_verify_and_emit_f32_target_bindings() {
        let ws_single =
            emit_workspace_for_input(EMBED_PIPE, EMBED_MANIFEST, true, None, None).unwrap();
        let gen = &ws_single.files["core/src/generated.rs"];
        let py = &ws_single.files["bindings/python/src/lib.rs"];
        let wasm = &ws_single.files["bindings/wasm/src/lib.rs"];
        let c = &ws_single.files["bindings/c/src/lib.rs"];

        assert!(gen.contains("-> Result<Vec<f32>, PipelineError>"));
        assert!(gen.contains("rt::l2_norm_1d(&r_7)?"));
        assert!(gen.contains("rt::sanitize_finite_vec(r_8, 1000)?"));
        assert!(gen.contains("pub fn run_batch("));
        assert!(py.contains("-> PyResult<Vec<f32>>"));
        assert!(wasm.contains("-> Result<Vec<f32>, JsValue>"));
        assert!(!wasm.contains("JsPrediction"));
        assert!(c.contains("out_buf: *mut f32"));
        assert!(c.contains("embed_image_session_run_batch"));

        let ws_b4 =
            emit_workspace_for_input(EMBED_BATCH4_PIPE, EMBED_BATCH4_MANIFEST, true, None, None)
                .unwrap();
        let gen_b4 = &ws_b4.files["core/src/generated.rs"];
        assert!(gen_b4.contains("pub const BATCH_SIZE: usize = 4;"));
        assert!(gen_b4.contains("rt::l2_norm_nc(&rt::tensor_nc_to_flat(r_5, 4)?, 4, 1000)?"));
        assert!(gen_b4.contains("rt::sanitize_finite_vec(r_6, 4000)?"));
        assert!(!gen_b4.contains("pub fn run_batch("));
    }

    #[test]
    fn embedding_rejects_unsanitized_clean_sink_and_wrong_domain_l2_norm() {
        let unsanitized = EMBED_PIPE
            .replace("    clean = sanitize(emb, policy=\"finite_vec(dim=1000)\")\n", "")
            .replace("    return clean", "    return emb");
        assert_eq!(
            verify_input(&unsanitized, EMBED_MANIFEST, true).unwrap_err().code,
            "E_TAINT_LEAK"
        );

        // l2_norm rejects Probs domain (must run on Logits or Embed)
        let bad_l2_probs = EMBED_PIPE.replace(
            "    emb = l2_norm(squeezed, axis=0)",
            "    probs = softmax(squeezed, axis=0)\n    emb = l2_norm(probs, axis=0)",
        );
        assert_eq!(
            verify_input(&bad_l2_probs, EMBED_MANIFEST, true).unwrap_err().code,
            "E_DOMAIN_MISMATCH"
        );
    }

    #[test]
    fn batch_vision_ops_and_kernel_validators_enforce_bounds() {
        use crate::kernels::{
            checked_batch_image_byte_len, checked_batch_slice_range, validate_finite_vec_slice,
            validate_topk_bounds_batch_slice,
        };

        assert_eq!(checked_batch_image_byte_len(4, 224, 224, 3), Some(602_112));
        assert_eq!(checked_batch_image_byte_len(0, 224, 224, 3), None);
        assert_eq!(checked_batch_slice_range(3, 4, 100), Some((300, 400)));
        assert_eq!(checked_batch_slice_range(4, 4, 100), None);

        assert!(validate_topk_bounds_batch_slice(&[1, 2, 3, 4], &[0.8, 0.2, 0.7, 0.3], 2, 2, 10).is_ok());
        assert!(validate_topk_bounds_batch_slice(&[1, 2, 3, 4], &[0.8, 0.2, 0.3, 0.7], 2, 2, 10).is_err());
        assert!(validate_finite_vec_slice(&[0.0, 1.0, -0.5], 3).is_ok());
        assert!(validate_finite_vec_slice(&[0.0, f32::INFINITY, -0.5], 3).is_err());
    }

    const VIDEO_MANIFEST: &str = include_str!("../examples/video_host.toml");
    const VIDEO_PIPE: &str = include_str!("../examples/video_cnn3d.pipe");
    const VIDEO_ZIR: &str = include_str!("../examples/video_cnn3d.zir");
    const VIDEO_EMBED_MANIFEST: &str = include_str!("../examples/video_embed_host.toml");
    const VIDEO_EMBED_PIPE: &str = include_str!("../examples/video_embed.pipe");

    #[test]
    fn video_3d_pipe_and_zir_lower_and_emit_rank5_and_stream_identically() {
        let lowered = lower_pipe_source(VIDEO_PIPE, VIDEO_MANIFEST).unwrap();
        let rs_pipe = emit_rust_for_input(VIDEO_PIPE, VIDEO_MANIFEST, true).unwrap();
        let rs_zir = emit_rust_source(VIDEO_ZIR, VIDEO_MANIFEST).unwrap();
        let rs_lowered = emit_rust_source(&lowered, VIDEO_MANIFEST).unwrap();
        assert_eq!(rs_pipe, rs_zir);
        assert_eq!(rs_lowered, rs_zir);
        assert!(rs_pipe.contains("pub const CLIP_FRAMES: usize = 4;"));
        assert!(rs_pipe.contains("rt::perm_thwc_to_cthw(&r_3, 4, 32, 32, 3)?"));
        assert!(rs_pipe.contains("Tensor::<5>::from_data(TensorData::new(r_4, [1, 3, 4, 32, 32]), &self.device)"));
        assert!(rs_pipe.contains("pub struct ZirVideoStream"));
        assert!(rs_pipe.contains("rt::FrameRingBuffer::new(4, 3, frame_stride)?"));
        assert!(!rs_pipe.contains("pub fn run_batch("));
        assert!(!rs_pipe.contains(".clone()"));
    }

    #[test]
    fn video_workspace_emits_stream_sessions_across_all_4_targets() {
        let ws = emit_workspace_for_input(VIDEO_PIPE, VIDEO_MANIFEST, true, None, None).unwrap();
        let core_lib = &ws.files["core/src/lib.rs"];
        let model_rs = &ws.files["core/src/model.rs"];
        let py = &ws.files["bindings/python/src/lib.rs"];
        let wasm = &ws.files["bindings/wasm/src/lib.rs"];
        let c = &ws.files["bindings/c/src/lib.rs"];

        assert!(core_lib.contains("pub type ClassifyVideoStreamSession = ZirVideoStream;"));
        assert!(model_rs.contains("pub fn forward(&self, x: Tensor<5>) -> Tensor<2>"));
        assert!(py.contains("struct ClassifyVideoStreamSession"));
        assert!(py.contains("fn push_frame("));
        assert!(!py.contains("use pyo3::types::PyBytes;"));
        assert!(wasm.contains("pub struct WasmClassifyVideoStreamSession"));
        assert!(wasm.contains("pub fn push_frame("));
        assert!(c.contains("classify_video_stream_create"));
        assert!(c.contains("classify_video_stream_push_frame"));
        assert!(c.contains("classify_video_stream_reset"));
        assert!(c.contains("classify_video_stream_buffered_frames"));
        assert!(c.contains("classify_video_stream_free"));
    }

    #[test]
    fn video_sample_frames_and_embed_pipeline_verifies_and_emits_f32_stream() {
        let ws = emit_workspace_for_input(
            VIDEO_EMBED_PIPE,
            VIDEO_EMBED_MANIFEST,
            true,
            None,
            None,
        )
        .unwrap();
        let gen = &ws.files["core/src/generated.rs"];
        let py = &ws.files["bindings/python/src/lib.rs"];
        let wasm = &ws.files["bindings/wasm/src/lib.rs"];
        let c = &ws.files["bindings/c/src/lib.rs"];

        assert!(gen.contains("pub const CLIP_FRAMES: usize = 8;"));
        assert!(gen.contains("rt::sample_frames_thwc_u8(&r_0, 8, 4, height, width, 3)?"));
        assert!(gen.contains("rt::l2_norm_1d(&r_8)?"));
        assert!(gen.contains("rt::sanitize_finite_vec(r_9, 10)?"));
        assert!(gen.contains("rt::FrameRingBuffer::new(8, 3, frame_stride)?"));
        assert!(py.contains("struct EmbedVideoStreamSession"));
        assert!(py.contains("-> PyResult<Option<Vec<f32>>>"));
        assert!(wasm.contains("pub struct WasmEmbedVideoStreamSession"));
        assert!(wasm.contains("-> Result<Vec<f32>, JsValue>"));
        assert!(!wasm.contains("JsPrediction"));
        assert!(c.contains("embed_video_stream_push_frame"));
        assert!(c.contains("out_buf: *mut f32"));
    }

    #[test]
    fn video_sample_frames_preserves_taint_and_rejects_invalid_args() {
        let unsanitized = VIDEO_EMBED_PIPE
            .replace("    clean = sanitize(emb, policy=\"finite_vec(dim=10)\")\n", "")
            .replace("    return clean", "    return emb");
        assert_eq!(
            verify_input(&unsanitized, VIDEO_EMBED_MANIFEST, true)
                .unwrap_err()
                .code,
            "E_TAINT_LEAK"
        );

        let bad_zero = VIDEO_EMBED_PIPE.replace("count=4", "count=0");
        assert_eq!(
            verify_input(&bad_zero, VIDEO_EMBED_MANIFEST, true)
                .unwrap_err()
                .code,
            "E_BAD_ARG"
        );
    }

    #[test]
    fn video_ntchw_layout_path_verifies_and_emits_rank5() {
        let ntchw_manifest = VIDEO_MANIFEST.replace(
            "f32[1,3,4,32,32]:NCTHW:RGB:",
            "f32[1,4,3,32,32]:NTCHW:RGB:",
        );
        let ntchw_zir = VIDEO_ZIR.replace("THWC->CTHW", "THWC->TCHW");
        let rs = emit_rust_source(&ntchw_zir, &ntchw_manifest).unwrap();
        assert!(rs.contains("rt::perm_thwc_to_tchw(&r_3, 4, 32, 32, 3)?"));
        assert!(rs.contains("Tensor::<5>::from_data(TensorData::new(r_4, [1, 4, 3, 32, 32]), &self.device)"));
    }

    #[test]
    fn video_pure_kernel_ring_buffer_and_sampling_invariants_hold() {
        use crate::kernels::{
            checked_cthw_index, checked_tchw_index, checked_thwc_index,
            ring_buffer_chronological_slot, ring_buffer_step, sample_frame_source_index,
            transition_unsq_axis0,
        };
        use crate::types::Layout;

        assert_eq!(ring_buffer_step(4, 2, 0, 0, 0), Some((1, 1, 1, false)));
        assert_eq!(ring_buffer_step(4, 2, 1, 1, 1), Some((1, 1, 0, false)));
        assert_eq!(ring_buffer_step(4, 2, 3, 3, 0), Some((0, 4, 1, true)));
        assert_eq!(ring_buffer_chronological_slot(2, 4, 0), Some(2));
        assert_eq!(ring_buffer_chronological_slot(2, 4, 3), Some(1));
        assert_eq!(ring_buffer_step(0, 1, 0, 0, 0), None);

        let idxs: Vec<usize> = (0..4)
            .map(|i| sample_frame_source_index(i, 8, 4).unwrap())
            .collect();
        assert_eq!(idxs, vec![0, 2, 4, 7]);
        assert_eq!(sample_frame_source_index(0, 8, 1), Some(0));
        assert_eq!(sample_frame_source_index(0, 8, 0), None);

        assert!(checked_thwc_index(3, 31, 31, 2, 4, 32, 32, 3).is_some());
        assert!(checked_cthw_index(2, 3, 31, 31, 3, 4, 32, 32).is_some());
        assert!(checked_tchw_index(3, 2, 31, 31, 4, 3, 32, 32).is_some());
        assert_eq!(transition_unsq_axis0(Layout::Cthw), Some(Layout::Ncthw));
        assert_eq!(transition_unsq_axis0(Layout::Tchw), Some(Layout::Ntchw));
        assert_eq!(transition_unsq_axis0(Layout::Ncthw), None);
    }

    #[test]
    fn video_checked_in_generated_snapshots_match_emit_rs_byte_for_byte() {
        let single_expected = include_str!("../integration/burn-parity/src/generated.rs");
        let single_actual = emit_rust_for_input(VALID_PIPE, HOST_MANIFEST, true).unwrap();
        assert_eq!(single_actual, single_expected);

        let b4_expected = include_str!("../integration/burn-parity/src/generated_batch4.rs");
        let b4_actual = emit_rust_for_input(BATCH4_PIPE, BATCH4_MANIFEST, true).unwrap();
        assert_eq!(b4_actual, b4_expected);

        let vid_expected = include_str!("../integration/burn-parity/src/generated_video.rs");
        let vid_actual = emit_rust_for_input(VIDEO_PIPE, VIDEO_MANIFEST, true).unwrap();
        assert_eq!(vid_actual, vid_expected);
    }
}
