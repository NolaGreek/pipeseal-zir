# pipeseal-zir

[![CI](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml)
[![Parity Burn 0.22](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/parity-burn.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/parity-burn.yml)
[![Kani Symbolic Proofs](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/kani.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/kani.yml)

Zero-dependency Rust **library (`pipeseal_zir`) and CLI (`zir`)** unifying high-level **`.pipe` lowering**, capability-gated taint-tracked **tensor SSA IR (`.zir`)**, basic **vision preprocessing ops**, **static fixed-batch (`N > 1`) & reusable-session heterogeneous `run_batch`**, **`@l2_norm` finite-vector embeddings**, deterministic **4-target Burn 0.22 + PyO3 0.30 + C ABI + `wasm-bindgen` SIMD code generation**, and **15 Kani `0.68.0` symbolic proofs** (`#![forbid(unsafe_code)]`).

## Architecture (v0.5.0 — Multi-Photo Batching + Embeddings)

* **Two-Path Multi-Photo Batching (Host Supplies Raw Pixel Buffers; No Image Codecs in Core):**
  * **Static Fixed-Batch `NHWC` `[N, H, W, C]` (Preferred Burn SIMD Path):** Supports batched `@resize`, `@center_crop`, `@pad`, `@grayscale`, `@swap_channels`, `@scale_u8`, `@norm`, `@perm NHWC<->NCHW`, direct rank-4 `@infer`, row-wise `@softmax axis=1`, batched `@topk` returning `BatchList[Prediction,N,K]` (statically distinct from flat `List[Prediction, N*K]`), and `@sanitize topk_bounds_batch(n=N,k=K,classes=C)`.
  * **Reusable-Session Heterogeneous `run_batch` (Single-Image Sessions):** Emitted automatically alongside `run()` across Rust (`&[(&[u8], usize, usize)]`), PyO3 0.30 (`Vec<(Bound<'_, PyBytes>, usize, usize)>` using safe `.as_bytes()`), C ABI (`<name>_session_run_batch` with `catch_unwind`), and Wasm (concatenated pixel buffer + length/height/width arrays)—reusing already-loaded Burn weights across variable `(H_i, W_i)` photos without changing `run()`.
* **L2-Normalized Finite-Vector Embeddings (`Domain::Embed`, `@l2_norm`):**
  * `@l2_norm` (`axis=0` on `f32[D]:C`, `axis=1` on `f32[N,D]:NC`) accumulates squared norms in `f64` with `eps = 1e-12` (matching `torch.nn.functional.normalize`, preventing intermediate `f32` overflow, and returning exact zeros on all-zero vectors).
  * Enforces Clean-sink taint gates via `finite_vec(dim=D)` and `finite_vec_batch(n=N,dim=D)` sanitizers, emitting `Vec<f32>` (Rust/PyO3), JS `Float32Array` (`wasm-bindgen`), and `*mut f32` (C ABI).
* **Untouched Single-Image RGB MobileNetV3 Path + 15 Kani `0.68.0` Proofs:**
  * Leaves all single-image 3-channel RGB helpers unmodified; verifies 15 pure zero-allocation harnesses on `--lib` (adding batch length/slice bounds, `topk_bounds_batch`, `finite_vec`, and embed/batch domain transition proofs).

## Quick Start

```bash
# Run all 36 library unit tests + executable doctest (warnings denied)
RUSTFLAGS="-D warnings" cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# Verify single-image, static batch4, and embedding pipelines
cargo run --release -- check examples/mobilenet.pipe --manifest examples/host.toml
cargo run --release -- check examples/mobilenet_batch4.pipe --manifest examples/batch4_host.toml
cargo run --release -- check examples/mobilenet_embed.pipe --manifest examples/embed_host.toml

# Emit 4-target workspaces and check #![no_std] wasm32 SIMD + C ABI
cargo run --release -- emit-workspace examples/mobilenet_batch4.pipe --manifest examples/batch4_host.toml --out ./out_batch4
(cd out_batch4/core && RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --release)
(cd out_batch4 && cargo check --release -p pipeline-c)

# Run all 15 Kani 0.68.0 symbolic proofs (requires kani-verifier 0.68.0)
cargo kani --lib --output-format terse
```
