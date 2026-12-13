use crate::{emit_rust_source, verify_source};
use std::env;
use std::fs;
use std::process;

struct CliArgs {
    cmd: String,
    ir_path: String,
    manifest_path: String,
    out_path: Option<String>,
}

fn usage() {
    eprintln!("Usage:");
    eprintln!("  zir check <pipeline.zir> --manifest <host.toml>");
    eprintln!("  zir inspect <pipeline.zir> --manifest <host.toml>");
    eprintln!("  zir emit-rs <pipeline.zir> --manifest <host.toml> [--out <generated.rs>]");
}

fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    if args.len() < 2 {
        return Err("missing subcommand (expected 'check', 'inspect', or 'emit-rs')".to_string());
    }
    let cmd = args[1].clone();
    if cmd != "check" && cmd != "inspect" && cmd != "emit-rs" {
        return Err(format!("unknown subcommand '{}'", cmd));
    }

    let mut ir_path: Option<String> = None;
    let mut manifest_path: Option<String> = None;
    let mut out_path: Option<String> = None;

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
                return Err("expected file path after --out".to_string());
            }
            out_path = Some(args[i].clone());
        } else if let Some(val) = a.strip_prefix("--out=") {
            out_path = Some(val.to_string());
        } else if a.starts_with('-') {
            return Err(format!("unknown flag '{}'", a));
        } else if ir_path.is_none() {
            ir_path = Some(a.clone());
        } else {
            return Err(format!("unexpected positional argument '{}'", a));
        }
        i += 1;
    }

    let ir = ir_path.ok_or_else(|| "missing <pipeline.zir> file path".to_string())?;
    let manifest = manifest_path.ok_or_else(|| {
        "missing required --manifest <host.toml> (default-deny: host capability manifest is mandatory)"
            .to_string()
    })?;
    if out_path.is_some() && cmd != "emit-rs" {
        return Err("--out is only valid with the 'emit-rs' subcommand".to_string());
    }

    Ok(CliArgs {
        cmd,
        ir_path: ir,
        manifest_path: manifest,
        out_path,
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
    let ir_src = match fs::read_to_string(&cli.ir_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read IR '{}': {}", cli.ir_path, e);
            process::exit(1);
        }
    };

    if cli.cmd == "emit-rs" {
        let generated = match emit_rust_source(&ir_src, &manifest_src) {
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
        return;
    }

    match verify_source(&ir_src, &manifest_src) {
        Ok(checked) => {
            if cli.cmd == "check" {
                let total_uses: usize = checked.cap_usage.iter().map(|c| c.used).sum();
                println!(
                    "OK: {} verified against {} ({} instructions, {} capability uses, 0 taint leaks)",
                    cli.ir_path,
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
                println!("=== Verified SSA Trace ({}) ===", cli.ir_path);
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
    }
}
