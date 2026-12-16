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
pub use codegen::{emit_rust, parse_topk_bounds_policy};
pub use ir::{format_ir_program, parse_ir, CapUse, Instruction, Op, Program};
pub use kernels::{
    checked_chw_index, checked_class_id_u32, checked_hwc_index, checked_image_byte_len, clip8,
    sink_allows_taint, transition_norm, transition_scale_u8, transition_softmax,
    transition_topk_allows, validate_topk_bounds_slice, validate_topk_policy_params, DomainTag,
    PRECISION_BITS,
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
}
