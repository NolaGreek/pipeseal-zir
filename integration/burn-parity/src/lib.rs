#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

#[allow(warnings)]
pub mod model {
    include!(concat!(env!("OUT_DIR"), "/model/mobilenetv3_small.rs"));
}

#[allow(warnings)]
pub mod model_b4 {
    include!(concat!(env!("OUT_DIR"), "/model/mobilenetv3_small_b4.rs"));
}

#[allow(warnings)]
pub mod model_video3d {
    include!(concat!(env!("OUT_DIR"), "/model/video_cnn3d.rs"));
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

        let rgb_chw = rt::perm_hwc_to_chw_u8(&raw_rgb, 17, 19, 3).unwrap();
        assert_eq!(rt::perm_chw_to_hwc_u8(&rgb_chw, 3, 17, 19).unwrap(), raw_rgb);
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

    #[test]
    fn end_to_end_mobilenetv3_batch4_run_batch_and_l2_norm_parity_against_pytorch_golden() {
        use burn::tensor::{Bytes, Device, Tensor, TensorData};

        let fixtures_dir = Path::new("fixtures");

        // 1. Reusable-session heterogeneous `ZirPipeline::run_batch` across all 4 variable-sized images
        let single_bpk = concat!(env!("OUT_DIR"), "/model/mobilenetv3_small.bpk");
        let single_weights = fs::read(single_bpk).expect("missing single mobilenetv3_small.bpk");
        let single_pipe = ZirPipeline::from_weights(&single_weights).expect("load single model");

        let golden_txt = fs::read_to_string(fixtures_dir.join("golden.txt")).unwrap();
        let mut raw_bufs: Vec<(Vec<u8>, usize, usize, Vec<(u32, f32)>)> = Vec::new();
        for raw_line in golden_txt.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split('|').collect();
            let h: usize = parts[1].parse().unwrap();
            let w: usize = parts[2].parse().unwrap();
            let raw = fs::read(fixtures_dir.join(parts[3])).unwrap();
            let exp: Vec<(u32, f32)> = parts[5]
                .split(',')
                .map(|p| {
                    let (cid, sc) = p.split_once(':').unwrap();
                    (cid.parse::<u32>().unwrap(), sc.parse::<f32>().unwrap())
                })
                .collect();
            raw_bufs.push((raw, h, w, exp));
        }
        let batch_views: Vec<(&[u8], usize, usize)> = raw_bufs
            .iter()
            .map(|(b, h, w, _)| (b.as_slice(), *h, *w))
            .collect();
        let het_out = single_pipe
            .run_batch(&batch_views)
            .expect("heterogeneous ZirPipeline::run_batch failed");
        assert_eq!(het_out.len(), raw_bufs.len());
        for (idx, (preds, (_, _, _, exp))) in het_out.iter().zip(raw_bufs.iter()).enumerate() {
            assert_eq!(preds.len(), 5);
            for r in 0..5 {
                assert_eq!(preds[r].class_id, exp[r].0, "run_batch item {} rank {} id mismatch", idx, r);
                assert!((preds[r].score - exp[r].1).abs() <= 1e-4);
            }
        }
        println!("RUN_BATCH HETEROGENEOUS PARITY OK: {} variable-size images matched 5/5 Top-5", het_out.len());

        // 2. Static fixed-batch N=4 Burn 0.22 MobileNetV3-Small parity (exact generated_batch4.rs path)
        let b4_bpk = concat!(env!("OUT_DIR"), "/model/mobilenetv3_small_b4.bpk");
        let b4_weights = fs::read(b4_bpk).expect("missing mobilenetv3_small_b4.bpk");
        let device = Device::flex();
        let model_b4 = crate::model_b4::Model::from_bytes(Bytes::from_bytes_vec(b4_weights), &device);

        let batch4_raw = fs::read(fixtures_dir.join("batch4_64x64_raw.bin")).unwrap();
        let r_0 = rt::read_batch_image_u8(&batch4_raw, 4, 64, 64, 3).unwrap();
        let r_1 = rt::resize_pil12_rgb_batch(&r_0, 4, 64, 64, 224, 224).unwrap();
        let r_2 = rt::scale_u8(&r_1);
        let r_3 = rt::norm_nhwc(
            &r_2,
            [0.485_f32, 0.456_f32, 0.406_f32],
            [0.229_f32, 0.224_f32, 0.225_f32],
        )
        .unwrap();
        let r_4 = rt::perm_nhwc_to_nchw(&r_3, 4, 224, 224, 3).unwrap();
        let r_5 = model_b4.forward(Tensor::<4>::from_data(TensorData::new(r_4, [4, 3, 224, 224]), &device));
        let flat_logits = rt::tensor_nc_to_flat(r_5, 4).unwrap();
        let r_6 = rt::softmax_nc(&flat_logits, 4, 1000).unwrap();
        let r_7 = rt::topk_nc(&r_6, 4, 1000, 5).unwrap();
        let r_8 = rt::sanitize_topk_bounds_batch(r_7, 4, 5, 1000).unwrap();
        assert_eq!(r_8.len(), 20);

        let b4_golden = fs::read_to_string(fixtures_dir.join("golden_batch4.txt")).unwrap();
        let mut b4_max_drift = 0.0_f32;
        let mut rows_checked = 0usize;
        for raw_line in b4_golden.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split('|').collect();
            let row_idx: usize = parts[0].parse().unwrap();
            let exp_top5: Vec<(u32, f32)> = parts[1]
                .split(',')
                .map(|p| {
                    let (cid, sc) = p.split_once(':').unwrap();
                    (cid.parse::<u32>().unwrap(), sc.parse::<f32>().unwrap())
                })
                .collect();
            let got_row = &r_8[row_idx * 5..(row_idx + 1) * 5];
            for j in 0..5 {
                assert_eq!(got_row[j].class_id, exp_top5[j].0, "batch4 row {} rank {} id mismatch", row_idx, j);
                let drift = (got_row[j].score - exp_top5[j].1).abs();
                if drift > b4_max_drift {
                    b4_max_drift = drift;
                }
                assert!(drift <= 1e-4, "batch4 row {} rank {} drift {}", row_idx, j, drift);
            }
            rows_checked += 1;
        }
        assert_eq!(rows_checked, 4);

        // 3. L2-norm (`rt::l2_norm_nc` + `rt::l2_norm_1d` + `rt::sanitize_finite_vec`) parity vs PyTorch F.normalize(p=2, eps=1e-12)
        let emb_batch = rt::l2_norm_nc(&flat_logits, 4, 1000).unwrap();
        let emb_clean = rt::sanitize_finite_vec(emb_batch, 4000).unwrap();
        let exp_emb_bytes = fs::read(fixtures_dir.join("batch4_l2norm_f32.bin")).unwrap();
        assert_eq!(exp_emb_bytes.len(), 4000 * 4);
        let mut l2_max_drift = 0.0_f32;
        for i in 0..4000 {
            let exp_v = f32::from_le_bytes([
                exp_emb_bytes[i * 4],
                exp_emb_bytes[i * 4 + 1],
                exp_emb_bytes[i * 4 + 2],
                exp_emb_bytes[i * 4 + 3],
            ]);
            let d = (emb_clean[i] - exp_v).abs();
            if d > l2_max_drift {
                l2_max_drift = d;
            }
            assert!(d <= 1e-4, "l2_norm drift {} at index {}", d, i);
        }

        // Edge cases: all-zero vector -> exact zeros; huge finite f32 (1e25) -> no f32 overflow; NaN rejected by sanitizer
        assert_eq!(rt::l2_norm_1d(&[0.0_f32, 0.0, 0.0]).unwrap(), vec![0.0_f32, 0.0, 0.0]);
        let huge = rt::l2_norm_1d(&[1e25_f32, 1e25_f32]).unwrap();
        assert!((huge[0] - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!(matches!(
            rt::sanitize_finite_vec(vec![0.5, f32::NAN], 2),
            Err(PipelineError::SanitizerViolation(_))
        ));

        println!(
            "STATIC BATCH4 & L2_NORM PARITY OK: 4/4 rows top5=5/5 (max_drift={:.3e}) | l2_norm_4x1000 max_drift={:.3e}",
            b4_max_drift, l2_max_drift
        );
    }

    #[test]
    fn end_to_end_video_cnn3d_clip_ring_buffer_and_sample_frames_parity_against_pytorch_golden() {
        use burn::tensor::{Bytes, Device, Tensor, TensorData};

        let fixtures_dir = Path::new("fixtures");
        let vid_bpk = concat!(env!("OUT_DIR"), "/model/video_cnn3d.bpk");
        let vid_weights = fs::read(vid_bpk).expect("missing video_cnn3d.bpk");
        let device = Device::flex();
        let model_v = crate::model_video3d::Model::from_bytes(Bytes::from_bytes_vec(vid_weights), &device);

        // Helper matching exact generated_video.rs clip pipeline over model_video3d
        let run_clip = |clip_u8: &[u8], h: usize, w: usize| -> Vec<rt::Prediction> {
            let r_0 = rt::read_batch_image_u8(clip_u8, 4, h, w, 3).unwrap();
            let r_1 = rt::resize_pil12_rgb_batch(&r_0, 4, h, w, 32, 32).unwrap();
            let r_2 = rt::scale_u8(&r_1);
            let r_3 = rt::norm_nhwc(
                &r_2,
                [0.485_f32, 0.456_f32, 0.406_f32],
                [0.229_f32, 0.224_f32, 0.225_f32],
            )
            .unwrap();
            let r_4 = rt::perm_thwc_to_cthw(&r_3, 4, 32, 32, 3).unwrap();
            let r_5 = Tensor::<5>::from_data(TensorData::new(r_4, [1, 3, 4, 32, 32]), &device);
            let r_6 = model_v.forward(r_5);
            let r_7 = rt::squeeze_nc_to_c(r_6).unwrap();
            let r_8 = rt::softmax_1d(&r_7).unwrap();
            let r_9 = rt::topk(&r_8, 3).unwrap();
            rt::sanitize_topk_bounds(r_9, 3, 10).unwrap()
        };

        // Load 10 frames of 48x64 RGB stream
        let stream_raw = fs::read(fixtures_dir.join("video_stream_10x48x64.bin")).unwrap();
        let frame_len = 48 * 64 * 3;
        assert_eq!(stream_raw.len(), 10 * frame_len);

        // Parse golden windows: `label|class0:score0,class1:score1,class2:score2`
        let golden_txt = fs::read_to_string(fixtures_dir.join("golden_video.txt")).unwrap();
        let mut expected: std::collections::BTreeMap<String, Vec<(u32, f32)>> =
            std::collections::BTreeMap::new();
        for raw_line in golden_txt.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (label, top3_s) = line.split_once('|').unwrap();
            let top3: Vec<(u32, f32)> = top3_s
                .split(',')
                .map(|p| {
                    let (cid, sc) = p.split_once(':').unwrap();
                    (cid.parse::<u32>().unwrap(), sc.parse::<f32>().unwrap())
                })
                .collect();
            expected.insert(label.to_string(), top3);
        }

        let mut max_video_drift = 0.0_f32;
        let mut check_top3 = |label: &str, got: &[rt::Prediction]| {
            let exp = &expected[label];
            assert_eq!(got.len(), 3);
            for j in 0..3 {
                assert_eq!(got[j].class_id, exp[j].0, "video {} rank {} id mismatch", label, j);
                let d = (got[j].score - exp[j].1).abs();
                if d > max_video_drift {
                    max_video_drift = d;
                }
                assert!(d <= 1e-4, "video {} rank {} drift {}", label, j, d);
            }
        };

        // 1. Direct 4-frame clip [0, 1, 2, 3] vs PyTorch golden
        let clip_0123 = &stream_raw[0..4 * frame_len];
        let direct_0123 = run_clip(clip_0123, 48, 64);
        check_top3("clip_0123", &direct_0123);

        // 2. Stateful ring buffer (stride = 1): pushing frames 0..4 MUST be bit-identical to direct clip_0123,
        //    and pushing frame 4 MUST wrap around chronologically to [1, 2, 3, 4]!
        let mut ring1 = rt::FrameRingBuffer::new(4, 3, 1).unwrap();
        assert!(!ring1.is_ready());
        assert_eq!(ring1.buffered_frames(), 0);
        for f in 0..3 {
            let frame = &stream_raw[f * frame_len..(f + 1) * frame_len];
            assert!(ring1.push_frame(frame, 48, 64).unwrap().is_none());
            assert_eq!(ring1.buffered_frames(), f + 1);
            assert!(!ring1.is_ready());
        }
        // Mid-stream invalid length and dimension changes MUST fail without mutating state
        assert!(matches!(
            ring1.push_frame(&[0u8; 10], 48, 64),
            Err(rt::PipelineError::InputLength { .. })
        ));
        assert!(matches!(
            ring1.push_frame(&vec![0u8; 32 * 32 * 3], 32, 32),
            Err(rt::PipelineError::ShapeMismatch)
        ));
        assert_eq!(ring1.buffered_frames(), 3);

        let assembled_0123 = ring1
            .push_frame(&stream_raw[3 * frame_len..4 * frame_len], 48, 64)
            .unwrap()
            .expect("4th frame fills ring buffer");
        assert!(ring1.is_ready());
        assert_eq!(assembled_0123.as_slice(), clip_0123);
        let stream_0123 = run_clip(&assembled_0123, 48, 64);
        assert_eq!(stream_0123, direct_0123);

        let assembled_1234 = ring1
            .push_frame(&stream_raw[4 * frame_len..5 * frame_len], 48, 64)
            .unwrap()
            .expect("5th frame emits wrapped window [1,2,3,4]");
        let stream_1234 = run_clip(&assembled_1234, 48, 64);
        check_top3("clip_1234", &stream_1234);

        // Reset unlocks dimensions cleanly
        ring1.reset();
        assert_eq!(ring1.buffered_frames(), 0);
        assert!(!ring1.is_ready());

        // 3. Stateful ring buffer (stride = 2) over frames 0..10:
        //    accepts frames 0, 2, 4, 6 -> emits [0, 2, 4, 6] at f=6, skips f=7, emits [2, 4, 6, 8] at f=8, skips f=9!
        let mut ring2 = rt::FrameRingBuffer::new(4, 3, 2).unwrap();
        let mut emitted_at: Vec<(usize, Vec<u8>)> = Vec::new();
        for f in 0..10 {
            let frame = &stream_raw[f * frame_len..(f + 1) * frame_len];
            if let Some(win) = ring2.push_frame(frame, 48, 64).unwrap() {
                emitted_at.push((f, win));
            }
        }
        assert_eq!(emitted_at.len(), 2);
        assert_eq!(emitted_at[0].0, 6);
        assert_eq!(emitted_at[1].0, 8);
        check_top3("stride2_0246", &run_clip(&emitted_at[0].1, 48, 64));
        check_top3("stride2_2468", &run_clip(&emitted_at[1].1, 48, 64));

        // 4. @sample_frames (T_in=8 -> T_out=4 on frames 0..8 -> picks indices [0, 2, 4, 7]) vs PyTorch golden
        let sampled_8_to_4 =
            rt::sample_frames_thwc_u8(&stream_raw[0..8 * frame_len], 8, 4, 48, 64, 3).unwrap();
        check_top3("sampled_0247", &run_clip(&sampled_8_to_4, 48, 64));

        // 5. Verify CTHW <-> THWC and TCHW <-> THWC exact round-trips
        let cthw = rt::perm_thwc_to_cthw_u8(clip_0123, 4, 48, 64, 3).unwrap();
        assert_eq!(rt::perm_cthw_to_thwc_u8(&cthw, 3, 4, 48, 64).unwrap(), clip_0123);
        let tchw = rt::perm_thwc_to_tchw_u8(clip_0123, 4, 48, 64, 3).unwrap();
        assert_eq!(rt::perm_tchw_to_thwc_u8(&tchw, 4, 3, 48, 64).unwrap(), clip_0123);

        println!(
            "VIDEO 3D-CNN & RING BUFFER PARITY OK: clip_0123 (bit-exact stream), clip_1234, stride2 (0246, 2468), sample_frames (0247) | max_drift={:.3e}",
            max_video_drift
        );
    }
}
