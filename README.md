# pipeseal-zir

[![CI](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml)
[![Parity Burn 0.22](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/parity-burn.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/parity-burn.yml)
[![Kani Symbolic Proofs](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/kani.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/kani.yml)

Zero-dependency Rust **library (`pipeseal_zir`) and CLI (`zir`)** unifying high-level **`.pipe` lowering**, capability-gated taint-tracked **tensor SSA IR (`.zir`)**, basic **vision preprocessing ops**, deterministic **4-target Burn 0.22 + PyO3 0.30 + C ABI + `wasm-bindgen` SIMD code generation**, and **11 Kani `0.68.0` symbolic proofs** (`#![forbid(unsafe_code)]`).

## Architecture (v0.4.0 — Unified Backend + Basic Vision Ops)

* **Single-Source-of-Truth `.pipe` -> `.zir` Lowering (`src/pipe.rs`, `src/ir.rs`, `src/types.rs`):**
  * Lowers `.pipe` pipelines directly into `ir::Program` bound against a mandatory host-owned `--manifest <host.toml>` (default-deny), enforcing `Color::{Rgb, Bgr, Gray, None}` channel invariants (`RGB`/`BGR` = 3ch, `Gray` = 1ch).
  * **Honest security boundary:** Never forges capabilities or synthesizes `@sanitize`. Pipelines targeting a `require_taint = "Clean"` sink must declare explicit `sanitize(expr, policy="...")` or fail closed with `E_TAINT_LEAK`.
* **4 Basic Vision Ops Implemented Once Across `.zir`, `.pipe`, Checker, Codegen, and Unified `rt.rs`:**
  * `@center_crop` / `center_crop(img, height=H, width=W)`: HWC `u8:U255` or `f32:(Unit|Norm)`, locked integer-floor offsets `top = (in_h - out_h) / 2`, `left = (in_w - out_w) / 2`, static bounds check on fixed dims + runtime check on symbolic dims.
  * `@pad` / `pad(img, top=T, bottom=B, left=L, right=R, value=V)`: HWC `u8:U255` constant fill (`0..=255`), compile-time `checked_add` on fixed dims and per-register runtime `(h_expr, w_expr)` tracking via `rt::checked_add_dim` for symbolic dims.
  * `@grayscale` / `grayscale(img)`: HWC or CHW `u8:U255` `RGB`/`BGR` -> `Gray` (`C = 1`), using Pillow's bit-exact BT.601 fixed-point formula `((r * 19595 + g * 38470 + b * 7471 + 32768) >> 16) as u8`.
  * `@swap_channels` / `swap_channels(img, RGB -> BGR)`: HWC or CHW `u8:U255` or `f32:Unit`, `RGB <-> BGR` only (rejects same-color, `Gray`, `None`, and `Norm`).
  * Additive 1-channel/BGR runtime helpers (`read_image_u8`, `resize_pil12_gray`, `norm_hwc_c1`, `norm_chw_c1`) leave existing 3-channel RGB MobileNetV3 helpers untouched.
* **Unified 4-Target Workspace Codegen (`src/codegen.rs`, `src/workspace.rs`, `integration/burn-parity/src/rt.rs`):**
  * Standardized `#[repr(C)] pub struct Prediction { pub class_id: u32, pub score: f32 }`, zero-clone linear codegen, and single verified `rt.rs` across Burn 0.22 `#![no_std]`, PyO3 0.30, C ABI (`catch_unwind`), and `wasm-bindgen` SIMD.
* **Isolated Kani `0.68.0` Symbolic Proofs (`src/kernels.rs`, `src/proofs.rs`, `.github/workflows/kani.yml`):**
  * **11 pure zero-allocation harnesses** verified on `--lib`: `clip8`, overflow-safe image byte length, HWC/CHW bounds, checked `u32` class IDs, `topk_bounds` sanitizer soundness, taint/sink lattice soundness, domain transitions, center-crop bounds, pad dims & copy bounds, exhaustive `u8 x u8 x u8` BT.601 grayscale, and color channels & swap involution.

## Quick Start

```bash
# Run all 29 library unit tests + executable doctest (warnings denied)
RUSTFLAGS="-D warnings" cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# Verify MobileNetV3 and v0.4.0 vision pipelines (.pipe and .zir)
cargo run --release -- check examples/mobilenet.pipe --manifest examples/host.toml
cargo run --release -- check examples/vision_bgr_crop_pad.pipe --manifest examples/vision_host.toml
cargo run --release -- check examples/vision_gray.pipe --manifest examples/vision_gray_host.toml

# Emit the unified 4-target workspace (Burn 0.22 #![no_std] + PyO3 + C ABI + Wasm)
cargo run --release -- emit-workspace examples/vision_bgr_crop_pad.pipe --manifest examples/vision_host.toml --out ./out
(cd out/core && RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --release)
(cd out && cargo check --release -p pipeline-c)

# Run all 11 Kani 0.68.0 symbolic proofs (requires kani-verifier 0.68.0)
cargo kani --lib --output-format terse
```

## Explicit v0.4.0 Scope Boundary
* `@swap_channels` is restricted to `U255` and `Unit` domains (`Norm` channel-swapping is out of scope); `@pad` is restricted to constant `u8` fills on `U255`.
* Kani proofs verify pure zero-allocation kernel, bounds, grayscale, color-transition, sanitizer, taint, and domain invariants—not the full parser or Burn runtime.
