#!/usr/bin/env python3
"""
Exports static-shape MobileNetV3-Small (opset 17, dynamo=False) to ONNX and
generates deterministic RGB fixtures + Pillow BILINEAR resized references +
PyTorch Top-5 golden outputs for `pipeseal-zir` Path 1 Burn 0.22 parity tests.
"""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import PIL
from PIL import Image, ImageOps

assert int(PIL.__version__.split(".")[0]) < 13, f"Pillow12Bilinear requires Pillow < 13, found {PIL.__version__}"
import torch
import torchvision.models as models


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def make_pattern_image(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    r = ((np.sin(xx * 9.0 + seed) * 0.5 + 0.5) * 180.0 + rng.integers(0, 75, size=(h, w))).clip(0, 255)
    g = ((np.cos(yy * 7.0 + seed) * 0.5 + 0.5) * 180.0 + rng.integers(0, 75, size=(h, w))).clip(0, 255)
    b = ((((xx + yy) * 0.5) * 180.0) + rng.integers(0, 75, size=(h, w))).clip(0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("integration/burn-parity/fixtures"))
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights).eval()

    onnx_path = out_dir / "mobilenetv3_small.onnx"
    dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size:,} bytes)")

    cases = [
        ("upsample_64x64", 64, 64, 101),
        ("downsample_300x400", 300, 400, 202),
        ("identity_224x224", 224, 224, 303),
        ("odd_127x253", 127, 253, 404),
    ]

    golden_lines = [
        "# name|h|w|raw_file|resized_file|class0:score0,...,class4:score4"
    ]

    with torch.no_grad():
        for name, h, w, seed in cases:
            raw_arr = make_pattern_image(h, w, seed)
            raw_file = f"{name}_raw.bin"
            (out_dir / raw_file).write_bytes(raw_arr.tobytes())

            pil_resized = Image.fromarray(raw_arr, mode="RGB").resize(
                (224, 224), Image.Resampling.BILINEAR
            )
            resized_arr = np.array(pil_resized, dtype=np.uint8)
            resized_bytes = resized_arr.tobytes()
            resized_file = f"{name}_resized224.bin"
            (out_dir / resized_file).write_bytes(resized_bytes)
            sha = hashlib.sha256(resized_bytes).hexdigest()[:16]

            x = resized_arr.astype(np.float32) / np.float32(255.0)
            x = (x - MEAN) / STD
            x = np.transpose(x, (2, 0, 1))[None, :, :, :]
            logits = model(torch.from_numpy(x)).squeeze(0)
            probs = torch.softmax(logits, dim=0)
            vals, idxs = torch.topk(probs, k=5)

            top5_str = ",".join(
                f"{int(i)}:{float(v):.8f}" for i, v in zip(idxs.tolist(), vals.tolist())
            )
            golden_lines.append(f"{name}|{h}|{w}|{raw_file}|{resized_file}|{top5_str}")
            print(
                f"Golden [{name} ({h}x{w})]: resized_sha256={sha}... top1=({int(idxs[0])}, {float(vals[0]):.6f})"
            )

    (out_dir / "golden.txt").write_text("\n".join(golden_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'golden.txt'}")

    # Deterministic Pillow golden fixtures for v0.4.0 vision ops (grayscale, gray resize, center_crop, pad)
    vh, vw = 17, 19
    v_rgb = np.zeros((vh, vw, 3), dtype=np.uint8)
    for y in range(vh):
        for x in range(vw):
            v_rgb[y, x, 0] = (y * 37 + x * 13 + 7) % 256
            v_rgb[y, x, 1] = (y * 19 + x * 53 + 29) % 256
            v_rgb[y, x, 2] = (y * 71 + x * 11 + 101) % 256
    # Inject exact halfway tie pixels into row 0
    ties = [
        (0, 52, 184),
        (1, 53, 185),
        (2, 54, 186),
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (128, 128, 128),
        (0, 0, 0),
        (255, 255, 255),
    ]
    for idx, triple in enumerate(ties):
        v_rgb[0, idx] = triple

    v_pil_rgb = Image.fromarray(v_rgb, mode="RGB")
    v_pil_gray = v_pil_rgb.convert("L")
    v_pil_gray_res = v_pil_gray.resize((13, 25), Image.Resampling.BILINEAR)
    top, left = (vh - 10) // 2, (vw - 11) // 2
    v_pil_crop = v_pil_rgb.crop((left, top, left + 11, top + 10))
    v_pil_pad = ImageOps.expand(v_pil_rgb, border=(2, 3, 4, 5), fill=(77, 77, 77))

    (out_dir / "vision_rgb_17x19.bin").write_bytes(v_rgb.tobytes())
    (out_dir / "vision_gray_17x19.bin").write_bytes(np.array(v_pil_gray, dtype=np.uint8).tobytes())
    (out_dir / "vision_gray_resized_25x13.bin").write_bytes(np.array(v_pil_gray_res, dtype=np.uint8).tobytes())
    (out_dir / "vision_crop_10x11.bin").write_bytes(np.array(v_pil_crop, dtype=np.uint8).tobytes())
    (out_dir / "vision_pad_3_5_2_4_v77.bin").write_bytes(np.array(v_pil_pad, dtype=np.uint8).tobytes())
    print("Wrote deterministic Pillow v0.4.0 vision-op golden fixtures (grayscale, gray resize, center_crop, pad)")

    # Static fixed-batch N=4 MobileNetV3-Small ONNX export and PyTorch Top-5 + F.normalize(p=2, eps=1e-12) goldens
    b4_onnx_path = out_dir / "mobilenetv3_small_b4.onnx"
    dummy_b4 = torch.zeros(4, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_b4,
        str(b4_onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {b4_onnx_path} ({b4_onnx_path.stat().st_size:,} bytes)")

    b4_raw_frames = []
    b4_tensors = []
    for idx, seed in enumerate([501, 502, 503, 504]):
        raw_f = make_pattern_image(64, 64, seed)
        b4_raw_frames.append(raw_f)
        pil_res = Image.fromarray(raw_f, mode="RGB").resize((224, 224), Image.Resampling.BILINEAR)
        res_arr = np.array(pil_res, dtype=np.uint8)
        x = (res_arr.astype(np.float32) / np.float32(255.0) - MEAN) / STD
        b4_tensors.append(np.transpose(x, (2, 0, 1)))

    (out_dir / "batch4_64x64_raw.bin").write_bytes(np.stack(b4_raw_frames, axis=0).tobytes())
    b4_nchw = np.stack(b4_tensors, axis=0).astype(np.float32)
    with torch.no_grad():
        b4_logits = model(torch.from_numpy(b4_nchw))
        b4_probs = torch.softmax(b4_logits, dim=1)
        b4_vals, b4_idxs = torch.topk(b4_probs, k=5, dim=1)
        b4_l2 = torch.nn.functional.normalize(b4_logits, p=2.0, dim=1, eps=1e-12)

    b4_lines = ["# row_idx|class0:score0,...,class4:score4"]
    for row in range(4):
        top5_s = ",".join(
            f"{int(i)}:{float(v):.8f}" for i, v in zip(b4_idxs[row].tolist(), b4_vals[row].tolist())
        )
        b4_lines.append(f"{row}|{top5_s}")
    (out_dir / "golden_batch4.txt").write_text("\n".join(b4_lines) + "\n", encoding="utf-8")
    (out_dir / "batch4_l2norm_f32.bin").write_bytes(b4_l2.numpy().astype("<f4").tobytes())
    print("Wrote static N=4 MobileNetV3-Small Top-5 and F.normalize(p=2, eps=1e-12) golden fixtures")

    # Deterministic seeded 5D 3D-CNN ([1, 3, 4, 32, 32] -> [1, 10]) for live Burn 0.22 video & ring-buffer parity
    torch.manual_seed(20260601)

    class TinyVideo3DCNN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv3d(3, 8, kernel_size=3, padding=1)
            self.fc = torch.nn.Linear(8, 10)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.conv(x))
            h = h.mean(dim=4).mean(dim=3).mean(dim=2)
            return self.fc(h)

    vid_model = TinyVideo3DCNN().eval()
    vid_onnx_path = out_dir / "video_cnn3d.onnx"
    dummy_vid = torch.zeros(1, 3, 4, 32, 32, dtype=torch.float32)
    torch.onnx.export(
        vid_model,
        dummy_vid,
        str(vid_onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {vid_onnx_path} ({vid_onnx_path.stat().st_size:,} bytes)")

    # 10 synthetic RGB frames (48x64) to verify clip, ring-buffer wraparound, stride=2, and sample_frames(8->4)
    stream_frames = [make_pattern_image(48, 64, 700 + i) for i in range(10)]
    (out_dir / "video_stream_10x48x64.bin").write_bytes(np.stack(stream_frames, axis=0).tobytes())

    def eval_video_window(indices: list[int]) -> str:
        t_list = []
        for idx_f in indices:
            pil_res = Image.fromarray(stream_frames[idx_f], mode="RGB").resize(
                (32, 32), Image.Resampling.BILINEAR
            )
            arr_u8 = np.array(pil_res, dtype=np.uint8)
            x = (arr_u8.astype(np.float32) / np.float32(255.0) - MEAN) / STD
            t_list.append(x)  # HWC
        thwc = np.stack(t_list, axis=0)  # [4, 32, 32, 3]
        ncthw = np.transpose(thwc, (3, 0, 1, 2))[None, ...].astype(np.float32)
        with torch.no_grad():
            probs = torch.softmax(vid_model(torch.from_numpy(ncthw)).squeeze(0), dim=0)
            vals, idxs = torch.topk(probs, k=3)
        return ",".join(f"{int(i)}:{float(v):.8f}" for i, v in zip(idxs.tolist(), vals.tolist()))

    vid_lines = [
        "# label|class0:score0,class1:score1,class2:score2",
        f"clip_0123|{eval_video_window([0, 1, 2, 3])}",
        f"clip_1234|{eval_video_window([1, 2, 3, 4])}",
        f"stride2_0246|{eval_video_window([0, 2, 4, 6])}",
        f"stride2_2468|{eval_video_window([2, 4, 6, 8])}",
        f"sampled_0247|{eval_video_window([0, 2, 4, 7])}",
    ]
    (out_dir / "golden_video.txt").write_text("\n".join(vid_lines) + "\n", encoding="utf-8")
    print("Wrote deterministic TinyVideo3DCNN 5D clip, ring-buffer, stride=2, and sample_frames golden fixtures")


if __name__ == "__main__":
    main()
