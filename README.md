# pipeseal-zir

[![CI](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml)

Zero-dependency Rust parser, static capability/taint verifier, and deterministic Burn `0.22` code generator for a flat, straight-line SSA Intermediate Representation (`.zir`), built as an isolated sibling to [`pipeseal` v0.1.2](https://github.com/NolaGreek/pipeseal) and [`zir-agent` v0.1.0](https://github.com/NolaGreek/zir-agent).

## Architecture (v0.2.0)

* **Zero-dependency front-end & codegen (`std` only, `#![forbid(unsafe_code)]`):** The root `pipeseal-zir` crate has zero external crates and runs in ~12 seconds on CI.
* **Host-owned capability manifest (`--manifest host.toml`):** Default-deny. `.zir` programs cannot mint capabilities; they may only bind (`use`) pre-granted capabilities with linear `max_uses` budgets.
* **Static type, layout, domain, and taint checking:** Enforces `U255 -> Unit -> Norm`, `HWC -> CHW -> NCHW`, ONNX input/output contracts, and `Tainted -> Clean` sanitization before `@emit`.
* **Verify-before-emit Rust/Burn `0.22` codegen (`zir emit-rs`):** Lowers verified `.zir` programs to deterministic `#![no_std]` + `alloc` Rust targeting Burn `0.22` (`flex` + `simd` + `store`, `LoadStrategy::Bytes`) and enforces `@sanitize topk_bounds(k=K,classes=C)` as a real, non-panicking runtime guard (`rt::sanitize_topk_bounds`).
* **Isolated Burn `0.22` parity harness (`integration/burn-parity/`):** Kept outside the root Cargo crate so root builds stay dependency-free, while a dedicated CI workflow (`Parity Burn 0.22`) compiles the emitted Rust against live `mobilenetv3_small.onnx` and checks 0-pixel Pillow bilinear parity, 5/5 Top-5 class ID match, and `<= 1e-4` score drift against PyTorch.

## Quick Start

```bash
# Run all 18 zero-dependency parser, verifier, and codegen tests
cargo test

# Verify the MobileNetV3-Small SSA IR against the host manifest
cargo run --release -- check examples/mobilenet.zir --manifest examples/host.toml

# Inspect verified types, domains, taint flow, and capability budgets
cargo run --release -- inspect examples/mobilenet.zir --manifest examples/host.toml

# Emit deterministic #![no_std] Rust/Burn 0.22 code (refuses to emit if verification fails)
cargo run --release -- emit-rs examples/mobilenet.zir --manifest examples/host.toml --out integration/burn-parity/src/generated.rs
```

### Running the Isolated Burn 0.22 Parity Harness

```bash
# 1. Export static-shape MobileNetV3-Small (opset 17) + PyTorch golden fixtures
python3 scripts/export_and_golden.py --out-dir integration/burn-parity/fixtures

# 2. Check #![no_std] compilation and run end-to-end Burn 0.22 parity + @sanitize tests
cargo check --manifest-path integration/burn-parity/Cargo.toml --lib
cargo test --manifest-path integration/burn-parity/Cargo.toml --release -- --nocapture
```

## Explicit v0.2.0 Scope Boundary

* **ML-only straight-line SSA:** No loops, branches, recursion, multi-model graphs, network/filesystem opcodes, or agent/tool opcodes (those live in [`zir-agent`](https://github.com/NolaGreek/zir-agent)).
* **Core `#![no_std]` parity proof:** Proves `.zir -> #![no_std] Rust/Burn 0.22 -> MobileNetV3-Small parity` without duplicating PyO3, C ABI, or Wasm binding generators already proven in `pipeseal` v0.1.2.
