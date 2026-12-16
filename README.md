# pipeseal-zir

[![CI](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml)
[![Parity Burn 0.22](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/parity-burn.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/parity-burn.yml)
[![Kani Symbolic Proofs](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/kani.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/kani.yml)

Zero-dependency Rust **library (`pipeseal_zir`) and CLI (`zir`)** unifying high-level **`.pipe` lowering**, capability-gated taint-tracked **tensor SSA IR (`.zir`)**, deterministic **4-target Burn 0.22 + PyO3 0.30 + C ABI + `wasm-bindgen` SIMD code generation**, and **7 Kani `0.68.0` symbolic proofs** (`#![forbid(unsafe_code)]`).

## Architecture (v0.3.0 — Unified ML Backend)

* **Single-Source-of-Truth `.pipe` -> `.zir` Lowering (`src/pipe.rs`, `src/ir.rs`):**
  * Lowers `.pipe` pipelines directly into `ir::Program` bound against a mandatory host-owned `--manifest <host.toml>` (default-deny).
  * **Honest security boundary:** Never forges capabilities or synthesizes `@sanitize`. Pipelines targeting a `require_taint = "Clean"` sink must declare explicit `sanitize(expr, policy="...")` or fail closed with `E_TAINT_LEAK`.
  * Reuses `checker::check_program` as the sole static verifier (zero duplicated domain, layout, or taint checks).
* **Unified Verified Runtime & 4-Target Workspace Codegen (`src/codegen.rs`, `src/workspace.rs`, `integration/burn-parity/src/rt.rs`):**
  * Standardized ABI-portable `#[repr(C)] pub struct Prediction { pub class_id: u32, pub score: f32 }` with checked `u32::try_from` conversion in `rt::topk`.
  * Reuse-aware register codegen emits zero `.clone()` calls on linear pipelines and clones only on non-final owned uses on branched SSA fan-out.
  * `zir emit-workspace` emits `core` (`#![no_std]`, `#![forbid(unsafe_code)]`, Burn 0.22 `flex` + `simd` + `store`) plus `bindings/python` (PyO3 0.30), `bindings/wasm` (`wasm-bindgen` + SIMD `wasm-opt`), and `bindings/c` (`catch_unwind` C FFI) backed by **one single `rt.rs`** and **`emit_rust`** output.
* **Isolated Kani `0.68.0` Symbolic Proofs (`src/kernels.rs`, `src/proofs.rs`, `.github/workflows/kani.yml`):**
  * 7 pure zero-allocation harnesses verified on `--lib`: `proof_clip8_bounds_and_monotonicity`, `proof_checked_image_byte_len_no_overflow`, `proof_checked_hwc_and_chw_index_in_bounds`, `proof_checked_class_id_u32_soundness`, `proof_topk_bounds_sanitizer_soundness`, `proof_taint_and_sink_lattice_soundness`, and `proof_domain_transitions_soundness`.
* **Live Burn 0.22 MobileNetV3-Small Golden Parity (`integration/burn-parity`, `parity-burn.yml`):**
  * Proves byte-for-byte codegen equivalence between `examples/mobilenet.pipe` and `examples/mobilenet.zir`, 0-pixel-diff Pillow12Bilinear resizing, and 5/5 PyTorch Top-5 parity with runtime `@sanitize` bounds enforcement.

## Quick Start

```bash
# Run all 25 library unit tests + executable doctest (warnings denied)
RUSTFLAGS="-D warnings" cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# Check, inspect, and lower .pipe or .zir against a host capability manifest
cargo run --release -- check examples/mobilenet.pipe --manifest examples/host.toml
cargo run --release -- lower examples/mobilenet.pipe --manifest examples/host.toml
cargo run --release -- emit-rs examples/mobilenet.pipe --manifest examples/host.toml

# Emit the unified 4-target workspace (Burn 0.22 #![no_std] + PyO3 + C ABI + Wasm)
cargo run --release -- emit-workspace examples/mobilenet.pipe --manifest examples/host.toml --out ./out
(cd out/core && RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --release)
(cd out && cargo check --release -p pipeline-c)

# Run all 7 Kani 0.68.0 symbolic proofs (requires kani-verifier 0.68.0)
cargo kani --lib --output-format terse
```

## Explicit v0.3.0 Scope Boundary
* Vision ops (`center_crop`, `pad`, `grayscale`, `RGB <-> BGR` channel swaps) are deferred to `v0.4.0` now that `.pipe`, `.zir`, and all 4 targets share a single verified backend and runtime.
* Kani proofs verify the pure zero-allocation kernel, bounds, sanitizer, taint, and domain invariants — not the full parser or Burn runtime.
