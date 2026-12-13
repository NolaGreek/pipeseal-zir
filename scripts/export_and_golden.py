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
from PIL import Image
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


if __name__ == "__main__":
    main()
