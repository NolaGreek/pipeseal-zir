#![forbid(unsafe_code)]

mod checker;
mod cli;
mod codegen;
mod ir;
mod manifest;
mod types;

use checker::CheckedProgram;
use types::Diagnostic;

pub fn verify_source(ir_src: &str, manifest_src: &str) -> Result<CheckedProgram, Diagnostic> {
    let host_manifest = manifest::parse_manifest(manifest_src)?;
    let prog = ir::parse_ir(ir_src)?;
    checker::check_program(&prog, &host_manifest)
}

pub fn emit_rust_source(ir_src: &str, manifest_src: &str) -> Result<String, Diagnostic> {
    let host_manifest = manifest::parse_manifest(manifest_src)?;
    let prog = ir::parse_ir(ir_src)?;
    let checked = checker::check_program(&prog, &host_manifest)?;
    codegen::emit_rust(&prog, &host_manifest, &checked)
}

fn main() {
    cli::run();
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
}
