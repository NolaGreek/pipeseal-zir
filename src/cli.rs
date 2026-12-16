use crate::{
    emit_rust_for_input, emit_workspace_for_input, lower_pipe_source, verify_input,
};
use std::env;
use std::fs;
use std::path::Path;
use std::process;

struct CliArgs {
    cmd: String,
    input_path: String,
    manifest_path: String,
    out_path: Option<String>,
    pipeline_name: Option<String>,
    model_stem: Option<String>,
}

fn usage() {
    eprintln!("Usage:");
    eprintln!("  zir check <pipeline.zir|pipeline.pipe> --manifest <host.toml>");
    eprintln!("  zir inspect <pipeline.zir|pipeline.pipe> --manifest <host.toml>");
    eprintln!("  zir lower <pipeline.pipe> --manifest <host.toml> [--out <out.zir>]");
    eprintln!("  zir emit-rs <pipeline.zir|pipeline.pipe> --manifest <host.toml> [--out <generated.rs>]");
    eprintln!("  zir emit-workspace <pipeline.zir|pipeline.pipe> --manifest <host.toml> --out <dir> [--pipeline-name <name>] [--model-stem <stem>]");
}

fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    if args.len() < 2 {
        return Err(
            "missing subcommand (expected 'check', 'inspect', 'lower', 'emit-rs', or 'emit-workspace')"
                .to_string(),
        );
    }
    let cmd = args[1].clone();
    if !matches!(
        cmd.as_str(),
        "check" | "inspect" | "lower" | "emit-rs" | "emit-workspace"
    ) {
        return Err(format!("unknown subcommand '{}'", cmd));
    }

    let mut input_path: Option<String> = None;
    let mut manifest_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut pipeline_name: Option<String> = None;
    let mut model_stem: Option<String> = None;

    let mut i = 2;
    while i < args.len() {
        let a = &args[i];
        if a == "--manifest" {
            i += 1;
            if i >= args.len() {
                return Err("expected file path after --manifest".to_string());
            }
            manifest_path = Some(args[i].clone());
        } else if let Some(val) = a.strip_prefix("--manifest=") {
            manifest_path = Some(val.to_string());
        } else if a == "--out" {
            i += 1;
            if i >= args.len() {
                return Err("expected path after --out".to_string());
            }
            out_path = Some(args[i].clone());
        } else if let Some(val) = a.strip_prefix("--out=") {
            out_path = Some(val.to_string());
        } else if a == "--pipeline-name" {
            i += 1;
            if i >= args.len() {
                return Err("expected identifier after --pipeline-name".to_string());
            }
            pipeline_name = Some(args[i].clone());
        } else if let Some(val) = a.strip_prefix("--pipeline-name=") {
            pipeline_name = Some(val.to_string());
        } else if a == "--model-stem" {
            i += 1;
            if i >= args.len() {
                return Err("expected Rust module stem after --model-stem".to_string());
            }
            model_stem = Some(args[i].clone());
        } else if let Some(val) = a.strip_prefix("--model-stem=") {
            model_stem = Some(val.to_string());
        } else if a.starts_with('-') {
            return Err(format!("unknown flag '{}'", a));
        } else if input_path.is_none() {
            input_path = Some(a.clone());
        } else {
            return Err(format!("unexpected positional argument '{}'", a));
        }
        i += 1;
    }

    let input = input_path.ok_or_else(|| "missing <pipeline.zir|pipeline.pipe> file path".to_string())?;
    let manifest = manifest_path.ok_or_else(|| {
        "missing required --manifest <host.toml> (default-deny: host capability manifest is mandatory)"
            .to_string()
    })?;
    if out_path.is_some() && !matches!(cmd.as_str(), "lower" | "emit-rs" | "emit-workspace") {
        return Err("--out is only valid with 'lower', 'emit-rs', or 'emit-workspace'".to_string());
    }
    if cmd == "emit-workspace" && out_path.is_none() {
        return Err("'emit-workspace' requires --out <dir>".to_string());
    }
    if (pipeline_name.is_some() || model_stem.is_some()) && cmd != "emit-workspace" {
        return Err("--pipeline-name and --model-stem are only valid with 'emit-workspace'".to_string());
    }

    Ok(CliArgs {
        cmd,
        input_path: input,
        manifest_path: manifest,
        out_path,
        pipeline_name,
        model_stem,
    })
}

pub fn run() {
    let args: Vec<String> = env::args().collect();
    let cli = match parse_args(&args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {}", e);
            usage();
            process::exit(1);
        }
    };

    let manifest_src = match fs::read_to_string(&cli.manifest_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read manifest '{}': {}", cli.manifest_path, e);
            process::exit(1);
        }
    };
    let src = match fs::read_to_string(&cli.input_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read input '{}': {}", cli.input_path, e);
            process::exit(1);
        }
    };
    let is_pipe = cli.input_path.ends_with(".pipe");

    match cli.cmd.as_str() {
        "lower" => {
            let zir_text = match lower_pipe_source(&src, &manifest_src) {
                Ok(t) => t,
                Err(diag) => {
                    eprintln!("{}", diag);
                    process::exit(1);
                }
            };
            if let Some(out_file) = &cli.out_path {
                if let Err(e) = fs::write(out_file, &zir_text) {
                    eprintln!("error: failed to write '{}': {}", out_file, e);
                    process::exit(1);
                }
                println!(
                    "OK: lowered and verified {} to {} ({} bytes)",
                    cli.input_path,
                    out_file,
                    zir_text.len()
                );
            } else {
                print!("{}", zir_text);
            }
        }
        "emit-rs" => {
            let generated = match emit_rust_for_input(&src, &manifest_src, is_pipe) {
                Ok(code) => code,
                Err(diag) => {
                    eprintln!("{}", diag);
                    process::exit(1);
                }
            };
            if let Some(out_file) = &cli.out_path {
                if let Err(e) = fs::write(out_file, &generated) {
                    eprintln!("error: failed to write '{}': {}", out_file, e);
                    process::exit(1);
                }
                println!(
                    "OK: emitted verified #![no_std] Burn 0.22 Rust to {} ({} bytes)",
                    out_file,
                    generated.len()
                );
            } else {
                print!("{}", generated);
            }
        }
        "emit-workspace" => {
            let out_dir = cli.out_path.as_deref().unwrap();
            let ws = match emit_workspace_for_input(
                &src,
                &manifest_src,
                is_pipe,
                cli.pipeline_name.as_deref(),
                cli.model_stem.as_deref(),
            ) {
                Ok(w) => w,
                Err(diag) => {
                    eprintln!("{}", diag);
                    process::exit(1);
                }
            };
            for (rel_path, content) in &ws.files {
                let full = Path::new(out_dir).join(rel_path);
                if let Some(parent) = full.parent() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        eprintln!("error: failed to create directory '{}': {}", parent.display(), e);
                        process::exit(1);
                    }
                }
                if let Err(e) = fs::write(&full, content) {
                    eprintln!("error: failed to write '{}': {}", full.display(), e);
                    process::exit(1);
                }
            }
            println!(
                "OK: emitted verified 4-target workspace ({} files) to {}",
                ws.files.len(),
                out_dir
            );
        }
        "check" | "inspect" => match verify_input(&src, &manifest_src, is_pipe) {
            Ok(checked) => {
                if cli.cmd == "check" {
                    let total_uses: usize = checked.cap_usage.iter().map(|c| c.used).sum();
                    println!(
                        "OK: {} verified against {} ({} instructions, {} capability uses, 0 taint leaks)",
                        cli.input_path,
                        cli.manifest_path,
                        checked.steps.len(),
                        total_uses
                    );
                } else {
                    println!("=== Capabilities ({}) ===", cli.manifest_path);
                    for c in &checked.cap_usage {
                        println!(
                            "  {:<5} -> {:<24} kind={:<5} uses={}/{}",
                            c.cap_id,
                            c.manifest_name,
                            c.kind.as_str(),
                            c.used,
                            c.max_uses
                        );
                    }
                    println!("=== Verified SSA Trace ({}) ===", cli.input_path);
                    for s in &checked.steps {
                        println!(
                            "  L{:02} | {:<40} | {:<7} | {}",
                            s.line, s.label, s.taint, s.ty
                        );
                    }
                }
            }
            Err(diag) => {
                eprintln!("{}", diag);
                process::exit(1);
            }
        },
        _ => unreachable!(),
    }
}
