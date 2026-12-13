use burn_onnx::{LoadStrategy, ModelGen};
use std::path::Path;

fn main() {
    let onnx_path = Path::new("fixtures/mobilenetv3_small.onnx");
    println!("cargo:rerun-if-changed={}", onnx_path.display());
    if !onnx_path.exists() {
        panic!(
            "missing {}; run `python3 scripts/export_and_golden.py --out-dir integration/burn-parity/fixtures` first",
            onnx_path.display()
        );
    }

    ModelGen::new()
        .input(onnx_path.to_str().expect("valid utf-8 path"))
        .out_dir("model/")
        .load_strategy(LoadStrategy::Bytes)
        .run_from_script();
}
