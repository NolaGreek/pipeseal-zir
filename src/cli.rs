use crate::verify_source;
use std::env;
use std::fs;
use std::process;

fn usage() {
    eprintln!("Usage:");
    eprintln!("  zir check <pipeline.zir> --manifest <host.toml>");
    eprintln!("  zir inspect <pipeline.zir> --manifest <host.toml>");
}

fn parse_args(args: &[String]) -> Result<(String, String, String), String> {
    if args.len() < 2 {
        return Err("missing subcommand (expected 'check' or 'inspect')".to_string());
    }
    let cmd = args[1].clone();
    if cmd != "check" && cmd != "inspect" {
        return Err(format!("unknown subcommand '{}'", cmd));
    }

    let mut ir_path: Option<String> = None;
    let mut manifest_path: Option<String> = None;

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
        "missing required --manifest <host.toml> (default-deny: host capability manifest is mandatory)".to_string()
    })?;
    Ok((cmd, ir, manifest))
}

pub fn run() {
    let args: Vec<String> = env::args().collect();
    let (cmd, ir_path, manifest_path) = match parse_args(&args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {}", e);
            usage();
            process::exit(1);
        }
    };

    let manifest_src = match fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read manifest '{}': {}", manifest_path, e);
            process::exit(1);
        }
    };
    let ir_src = match fs::read_to_string(&ir_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read IR '{}': {}", ir_path, e);
            process::exit(1);
        }
    };

    let checked = match verify_source(&ir_src, &manifest_src) {
        Ok(c) => c,
        Err(diag) => {
            eprintln!("{}", diag);
            process::exit(1);
        }
    };

    if cmd == "check" {
        let total_uses: usize = checked.cap_usage.iter().map(|c| c.used).sum();
        println!(
            "OK: {} verified against {} ({} instructions, {} capability uses, 0 taint leaks)",
            ir_path,
            manifest_path,
            checked.steps.len(),
            total_uses
        );
    } else {
        println!("=== Capabilities ({}) ===", manifest_path);
        for c in &checked.cap_usage {
            println!(
                "  {:<5} -> {:<24} kind={:<6} uses={}/{}",
                c.cap_id,
                c.manifest_name,
                c.kind.as_str(),
                c.used,
                c.max_uses
            );
        }
        println!("=== Verified SSA Trace ({}) ===", ir_path);
        for s in &checked.steps {
            println!(
                "  L{:02} | {:<46} | {:<7} | {}",
                s.line, s.label, s.taint, s.ty
            );
        }
    }
}
