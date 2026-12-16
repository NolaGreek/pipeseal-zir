#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

#[allow(warnings)]
pub mod model {
    include!(concat!(env!("OUT_DIR"), "/model/mobilenetv3_small.rs"));
}

pub mod generated;
pub mod rt;

#[cfg(test)]
mod tests {
    use crate::generated::ZirPipeline;
    use crate::rt::{self, PipelineError, Prediction};
    use std::fs;
    use std::path::Path;

    #[test]
    fn sanitize_topk_bounds_accepts_valid_and_rejects_invalid_without_panicking() {
        let valid = vec![
            Prediction { class_id: 10, score: 0.60 },
            Prediction { class_id: 20, score: 0.25 },
            Prediction { class_id: 30, score: 0.10 },
            Prediction { class_id: 40, score: 0.03 },
            Prediction { class_id: 50, score: 0.02 },
        ];
        assert!(rt::sanitize_topk_bounds(valid.clone(), 5, 1000).is_ok());

        // Wrong length
        let mut short = valid.clone();
        short.pop();
        assert!(matches!(
            rt::sanitize_topk_bounds(short, 5, 1000),
            Err(PipelineError::SanitizerViolation(_))
        ));

        // Class ID out of bounds (>= 1000)
        let mut oob = valid.clone();
        oob[2].class_id = 1000;
        assert!(matches!(
            rt::sanitize_topk_bounds(oob, 5, 1000),
            Err(PipelineError::SanitizerViolation(_))
        ));

        // NaN score
        let mut nan_case = valid.clone();
        nan_case[0].score = f32::NAN;
        assert!(matches!(
            rt::sanitize_topk_bounds(nan_case, 5, 1000),
            Err(PipelineError::SanitizerViolation(_))
        ));

        // Score > 1.0
        let mut high_score = valid.clone();
        high_score[0].score = 1.05;
        assert!(matches!(
            rt::sanitize_topk_bounds(high_score, 5, 1000),
            Err(PipelineError::SanitizerViolation(_))
        ));

        // Unsorted order
        let mut unsorted = valid;
        unsorted.swap(0, 1);
        assert!(matches!(
            rt::sanitize_topk_bounds(unsorted, 5, 1000),
            Err(PipelineError::SanitizerViolation(_))
        ));
    }

    #[test]
    fn runtime_guards_reject_empty_weights_and_bad_input_length() {
        assert_eq!(
            ZirPipeline::from_weights(&[]).err(),
            Some(PipelineError::EmptyWeights)
        );
        assert_eq!(
            rt::read_rgb_u8(&[0u8; 10], 4, 4),
            Err(PipelineError::InputLength {
                expected: 48,
                actual: 10
            })
        );
    }

    #[test]
    fn end_to_end_mobilenetv3_parity_against_pytorch_golden() {
        let bpk_path = concat!(env!("OUT_DIR"), "/model/mobilenetv3_small.bpk");
        let weights = fs::read(bpk_path).expect("failed to read generated mobilenetv3_small.bpk");
        let pipeline = ZirPipeline::from_weights(&weights).expect("failed to load Burn 0.22 model");

        let fixtures_dir = Path::new("fixtures");
        let golden_txt =
            fs::read_to_string(fixtures_dir.join("golden.txt")).expect("missing fixtures/golden.txt");

        let mut cases_checked = 0usize;
        let mut global_max_drift = 0.0_f32;
        const SCORE_TOLERANCE: f32 = 1e-4;

        for raw_line in golden_txt.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            // Format: name|h|w|raw_file|resized_file|c0:s0,c1:s1,c2:s2,c3:s3,c4:s4
            let parts: Vec<&str> = line.split('|').collect();
            assert_eq!(parts.len(), 6, "malformed golden line: {}", line);
            let name = parts[0];
            let h: usize = parts[1].parse().unwrap();
            let w: usize = parts[2].parse().unwrap();
            let raw_rgb = fs::read(fixtures_dir.join(parts[3])).unwrap();
            let expected_resized = fs::read(fixtures_dir.join(parts[4])).unwrap();

            // 1. Exact 0-pixel-diff Pillow12Bilinear resize check
            let got_resized = rt::resize_pil12_rgb(&raw_rgb, h, w, 224, 224).unwrap();
            assert_eq!(
                got_resized, expected_resized,
                "case '{}': resize_pil12_rgb drifted from Pillow BILINEAR",
                name
            );

            // 2. Parse PyTorch golden Top-5
            let expected_top5: Vec<(u32, f32)> = parts[5]
                .split(',')
                .map(|pair| {
                    let (cid, sc) = pair.split_once(':').unwrap();
                    (cid.parse::<u32>().unwrap(), sc.parse::<f32>().unwrap())
                })
                .collect();
            assert_eq!(expected_top5.len(), 5);

            // 3. Run the `zir emit-rs` generated pipeline end-to-end (including @sanitize!)
            let got_top5 = pipeline
                .run(&raw_rgb, h, w)
                .expect("generated ZirPipeline::run failed");
            assert_eq!(got_top5.len(), 5);

            let mut case_max_drift = 0.0_f32;
            for idx in 0..5 {
                let (exp_id, exp_score) = expected_top5[idx];
                let got = &got_top5[idx];
                assert_eq!(
                    got.class_id, exp_id,
                    "case '{}' rank {}: class_id mismatch (got {}, expected {})",
                    name, idx, got.class_id, exp_id
                );
                let drift = (got.score - exp_score).abs();
                if drift > case_max_drift {
                    case_max_drift = drift;
                }
                assert!(
                    drift <= SCORE_TOLERANCE,
                    "case '{}' rank {}: score drift {} exceeds tolerance {} (got {}, expected {})",
                    name,
                    idx,
                    drift,
                    SCORE_TOLERANCE,
                    got.score,
                    exp_score
                );
            }
            if case_max_drift > global_max_drift {
                global_max_drift = case_max_drift;
            }
            println!(
                "PARITY OK [{} ({}x{})]: resize=0px_diff | top5_ids=5/5 | max_score_drift={:.3e} | top1=({}, {:.6})",
                name, h, w, case_max_drift, got_top5[0].class_id, got_top5[0].score
            );
            cases_checked += 1;
        }

        assert!(cases_checked >= 4, "expected at least 4 parity test cases");
        println!(
            "ALL {} PARITY CASES PASSED (global max score drift = {:.3e}, tolerance = {:.1e})",
            cases_checked, global_max_drift, SCORE_TOLERANCE
        );
    }

    #[test]
    fn vision_ops_match_pillow_goldens_bit_exact_and_enforce_bounds() {
        let fixtures_dir = Path::new("fixtures");
        let raw_rgb = fs::read(fixtures_dir.join("vision_rgb_17x19.bin")).unwrap();
        let exp_gray = fs::read(fixtures_dir.join("vision_gray_17x19.bin")).unwrap();
        let exp_gray_res = fs::read(fixtures_dir.join("vision_gray_resized_25x13.bin")).unwrap();
        let exp_crop = fs::read(fixtures_dir.join("vision_crop_10x11.bin")).unwrap();
        let exp_pad = fs::read(fixtures_dir.join("vision_pad_3_5_2_4_v77.bin")).unwrap();

        // 1. Grayscale HWC RGB -> bit-exact 0px diff vs Pillow convert("L") (including halfway ties!)
        let got_gray_hwc = rt::grayscale_hwc_rgb_u8(&raw_rgb, 17, 19).unwrap();
        assert_eq!(got_gray_hwc, exp_gray, "grayscale_hwc_rgb_u8 drifted from Pillow convert('L')");

        // 2. Swap RGB <-> BGR involution (HWC + CHW, u8 + f32) + Grayscale on BGR and CHW
        let bgr_hwc = rt::swap_channels_hwc_u8(&raw_rgb, 17, 19).unwrap();
        assert_eq!(rt::swap_channels_hwc_u8(&bgr_hwc, 17, 19).unwrap(), raw_rgb);
        assert_eq!(rt::grayscale_hwc_bgr_u8(&bgr_hwc, 17, 19).unwrap(), exp_gray);

        let mut rgb_chw = vec![0u8; raw_rgb.len()];
        let plane = 17 * 19;
        for i in 0..plane {
            rgb_chw[i] = raw_rgb[i * 3];
            rgb_chw[plane + i] = raw_rgb[i * 3 + 1];
            rgb_chw[2 * plane + i] = raw_rgb[i * 3 + 2];
        }
        let bgr_chw = rt::swap_channels_chw_u8(&rgb_chw, 17, 19).unwrap();
        assert_eq!(rt::swap_channels_chw_u8(&bgr_chw, 17, 19).unwrap(), rgb_chw);
        assert_eq!(rt::grayscale_chw_rgb_u8(&rgb_chw, 17, 19).unwrap(), exp_gray);
        assert_eq!(rt::grayscale_chw_bgr_u8(&bgr_chw, 17, 19).unwrap(), exp_gray);

        let unit_hwc = rt::scale_u8(&raw_rgb);
        let swapped_f32 = rt::swap_channels_hwc_f32(&unit_hwc, 17, 19).unwrap();
        assert_eq!(rt::swap_channels_hwc_f32(&swapped_f32, 17, 19).unwrap(), unit_hwc);
        let unit_chw = rt::perm_hwc_to_chw(&unit_hwc, 17, 19, 3).unwrap();
        let swapped_chw_f32 = rt::swap_channels_chw_f32(&unit_chw, 17, 19).unwrap();
        assert_eq!(rt::swap_channels_chw_f32(&swapped_chw_f32, 17, 19).unwrap(), unit_chw);

        // 3. Grayscale 1-channel Pillow12Bilinear resize -> bit-exact 0px diff vs Pillow
        let got_gray_res = rt::resize_pil12_gray(&got_gray_hwc, 17, 19, 25, 13).unwrap();
        assert_eq!(got_gray_res, exp_gray_res, "resize_pil12_gray drifted from Pillow BILINEAR");

        // 4. Center crop (integer-floor offset) -> bit-exact vs Pillow crop
        let got_crop = rt::center_crop_hwc_u8(&raw_rgb, 17, 19, 3, 10, 11).unwrap();
        assert_eq!(got_crop, exp_crop, "center_crop_hwc_u8 drifted from Pillow crop");
        assert_eq!(
            rt::center_crop_hwc_u8(&raw_rgb, 17, 19, 3, 18, 11),
            Err(PipelineError::InvalidDimensions)
        );
        let got_crop_f32 = rt::center_crop_hwc_f32(&unit_hwc, 17, 19, 3, 10, 11).unwrap();
        assert_eq!(got_crop_f32, rt::scale_u8(&exp_crop));

        // 5. Constant pad (including all-zero no-op) -> bit-exact vs Pillow ImageOps.expand
        let got_pad = rt::pad_hwc_u8(&raw_rgb, 17, 19, 3, 3, 5, 2, 4, 77).unwrap();
        assert_eq!(got_pad, exp_pad, "pad_hwc_u8 drifted from Pillow ImageOps.expand");
        assert_eq!(rt::pad_hwc_u8(&raw_rgb, 17, 19, 3, 0, 0, 0, 0, 0).unwrap(), raw_rgb);

        // 6. 1-channel Grayscale normalize (HWC and CHW match)
        let gray_unit = rt::scale_u8(&got_gray_hwc);
        let n_hwc = rt::norm_hwc_c1(&gray_unit, [0.5_f32], [0.25_f32]).unwrap();
        let n_chw = rt::norm_chw_c1(&gray_unit, 17, 19, [0.5_f32], [0.25_f32]).unwrap();
        assert_eq!(n_hwc, n_chw);

        println!("VISION OPS PARITY OK: grayscale=0px_diff | gray_resize=0px_diff | center_crop=0px_diff | pad=0px_diff | swap_involution=exact");
    }
}
