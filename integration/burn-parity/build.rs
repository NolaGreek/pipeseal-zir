use burn_onnx::{LoadStrategy, ModelGen};
use std::path::Path;

fn main() {
    let single_onnx = Path::new("fixtures/mobilenetv3_small.onnx");
    let batch4_onnx = Path::new("fixtures/mobilenetv3_small_b4.onnx");
    let video_onnx = Path::new("fixtures/video_cnn3d.onnx");
    println!("cargo:rerun-if-changed={}", single_onnx.display());
    println!("cargo:rerun-if-changed={}", batch4_onnx.display());
    println!("cargo:rerun-if-changed={}", video_onnx.display());
    if !single_onnx.exists() || !batch4_onnx.exists() || !video_onnx.exists() {
        panic!(
            "missing ONNX fixtures ({} / {} / {}); run `python3 scripts/export_and_golden.py --out-dir integration/burn-parity/fixtures` first",
            single_onnx.display(),
            batch4_onnx.display(),
            video_onnx.display()
        );
    }

    ModelGen::new()
        .input(single_onnx.to_str().expect("valid utf-8 path"))
        .input(batch4_onnx.to_str().expect("valid utf-8 path"))
        .input(video_onnx.to_str().expect("valid utf-8 path"))
        .out_dir("model/")
        .load_strategy(LoadStrategy::Bytes)
        .run_from_script();
}
