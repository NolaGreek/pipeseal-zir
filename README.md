# pipeseal-zir

[![CI](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml)
[![Parity Burn 0.22](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/parity-burn.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/parity-burn.yml)
[![Kani Symbolic Proofs](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/kani.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/kani.yml)

Zero-dependency Rust **library (`pipeseal_zir`) and CLI (`zir`)** unifying high-level **`.pipe` lowering**, capability-gated taint-tracked **tensor SSA IR (`.zir`)**, basic **vision preprocessing ops**, **static fixed-batch (`N > 1`) & reusable-session heterogeneous `run_batch`**, **`@l2_norm` finite-vector embeddings**, **rank-5 video clips & bounded `T`-frame streaming ring buffers**, deterministic **4-target Burn 0.22 + PyO3 0.30 + C ABI + `wasm-bindgen` SIMD code generation**, and **19 Kani `0.68.0` symbolic proofs** (`#![forbid(unsafe_code)]`).

> **Ecosystem Overview**
> - **[`pipeseal`](https://github.com/NolaGreek/pipeseal) (`v0.4.0`):** User-facing Python-syntax DSL for ML inference pipelines (compiles via `pipeseal-zir`).
> - **[`pipeseal-zir`](https://github.com/NolaGreek/pipeseal-zir) (`v0.6.0`):** Zero-dependency Rust SSA compiler, static verifier, Kani-proved core, and 4-target code generator powering `pipeseal`.
> - **[`zir-agent`](https://github.com/NolaGreek/zir-agent) (`v1.3.0`):** Independent, standalone AI-agent 2-axis IFC security gate, 3-lock `SessionState`, and MCP policy proxy built with the same formal-verification approach.

## Architecture (v0.6.0 — Video Frame Streams & Bounded `T`-Frame Ring Buffers)

* **Static `THWC` `[T, H, W, C]` Video Clips & Rank-5 `NCTHW`/`NTCHW` Inference:**
  * Supports `THWC`, `CTHW`, `TCHW`, `NCTHW`, and `NTCHW` layouts, frame-wise vision ops (`@resize`, `@center_crop`, `@pad`, `@grayscale`, `@swap_channels`, `@scale_u8`, `@norm`), deterministic integer-floor uniform temporal sampling (`@sample_frames %src T_OUT`), `@perm THWC->CTHW|TCHW`, and axis-0 `@unsq` into Burn 0.22 `Tensor<5>`.
* **Stateful Bounded `T`-Frame Ring-Buffer `StreamSession` Across All 4 Targets:**
  * Emitted automatically for every `THWC` video pipeline (host supplies already-decoded raw pixel frames; no video codecs in core).
  * Uses a bounded modular `stride_phase` in `0..frame_stride` (zero overflow on 24/7 streams), rejects invalid byte lengths and mid-stream `(H, W)` changes *before* mutating internal state, and delegates each assembled chronological `T`-frame clip directly to `ZirPipeline::run()`—guaranteeing bit-exact parity between pushing `T` accepted frames via `push_frame` and direct clip execution.
  * Target APIs: Rust `Option<Vec<...>>`, PyO3 0.30 `<Name>StreamSession` (`&mut self` -> `Option<Vec<...>>`), C ABI `<name>_stream_*` (`0` warming up/skipped, `> 0` items written, `< 0` error, all `catch_unwind`), and Wasm `Wasm<Name>StreamSession` (empty array when warming up/skipped + `is_ready()` / `buffered_frames()`).
* **Untouched Single-Image, Batch4, Embedding, & Vision-Op Parity + 19 Kani `0.68.0` Proofs:**
  * All existing single-image MobileNetV3, static `N = 4`, `run_batch`, `l2_norm`, and Pillow vision-op kernels and goldens remain unmodified, verified alongside a live Burn 0.22 5D `Conv3d` PyTorch parity suite and 19 pure zero-allocation Kani harnesses.

## Quick Start

```bash
# Run all 43 library unit tests + executable doctest (warnings denied)
RUSTFLAGS="-D warnings" cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# Verify single-image, batch4, embedding, and 5D video pipelines
cargo run --release -- check examples/video_cnn3d.pipe --manifest examples/video_host.toml
cargo run --release -- check examples/video_embed.pipe --manifest examples/video_embed_host.toml

# Emit 4-target video workspace and verify #![no_std] wasm32 SIMD + pipeline-wasm + C ABI
cargo run --release -- emit-workspace examples/video_cnn3d.pipe --manifest examples/video_host.toml --out ./out_video
(cd out_video/core && RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --release)
(cd out_video && RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --release -p pipeline-wasm)
(cd out_video && cargo check --release -p pipeline-c)

# Run all 19 Kani 0.68.0 symbolic proofs (requires kani-verifier 0.68.0)
cargo kani --lib --output-format terse
```
