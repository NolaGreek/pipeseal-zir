# pipeseal-zir

[![CI](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal-zir/actions/workflows/ci.yml)

Zero-dependency Rust parser and static security verifier for a **capability-gated, taint-tracked SSA Intermediate Representation (`.zir`)**.

This is an isolated experimental sibling repository to [`pipeseal` v0.1.2](https://github.com/NolaGreek/pipeseal), leaving the tagged v0.1.2 release completely untouched while testing a flatter SSA front-end and default-deny capability/taint security model on the exact same MobileNetV3-Small vertical slice.

## Design Rules (v0 Front-End)

* **Host-owned capability manifest (`--manifest host.toml`):** Capabilities cannot be minted inside AI-emitted IR. The host supplies a read-only TOML policy manifest, and the `.zir` program may only bind (`use`) pre-granted capability IDs.
* **Linear capability budgets (`max_uses`):** Every effectful opcode (`@read`, `@infer`, `@emit`) consumes one unit from its capability's compile-time budget.
* **Two-point taint lattice (`Clean < Tainted`):** External inputs start `Tainted`, pure transforms and `@infer` conservatively propagate taint, and sinks marked `require_taint = "Clean"` reject `Tainted` registers unless declassified through a host-approved `@sanitize` policy.
* **Strict acyclic SSA + zero-skew contracts:** Write-once registers defined before use (guaranteed DAG termination) with compile-time shape, layout, color, and normalization domain verification.
* **Zero external crates + `#![forbid(unsafe_code)]`:** Built entirely on Rust `std`.

## Quick Start

```bash
# Run all 13 parser, capability, taint, and domain verification tests
cargo test

# Verify the MobileNetV3-Small SSA IR against the host capability manifest
cargo run --release -- check examples/mobilenet.zir --manifest examples/host.toml

# Inspect verified SSA register types, taint transitions, and capability budgets
cargo run --release -- inspect examples/mobilenet.zir --manifest examples/host.toml
```

## Example (`examples/mobilenet.zir`)

```text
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
```

## Explicit v0 Scope Boundary (What This Does NOT Do)

* No network, HTTP, database, or filesystem opcodes.
* No loops, branches, or functions (straight-line acyclic SSA only).
* No embedded Wasm host runtime (`wasmtime` / `wasmi`).
* No LLM-in-the-loop CLI or external API calls.
* No backend codegen yet (front-end verification must pass cleanly first before deciding whether to wire to `pipeseal`'s `pipeline-core` backend).
