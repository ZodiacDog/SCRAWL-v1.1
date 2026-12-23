//! `rosetta`: compile, decompile, list and run ROSETTA programs.
//!
//! ```text
//! rosetta compile <file.rosetta> [-o <out.synapse>]   SYNAPSE frame (hex to stdout, or binary to a file)
//! rosetta decompile <file.synapse | -x <hex>>         canonical ROSETTA text
//! rosetta list <file.rosetta>                         each instruction: text | mnemonic | bytes
//! rosetta run [--backend <naive|blocked|blas>] <file.rosetta>  compile and execute on the SCRAWL VM
//! rosetta check <file.rosetta>                        compile only; exit 0 if it compiles
//! rosetta backend                                     show active math backend and CPU SIMD capabilities
//! rosetta --version                                   crate and ROSETTA language versions
//! ```
//!
//! Errors and notes go to stderr as `<file>: line <N>: ...`, so other tools
//! (for example Code Cleaner) can read them.
//!
//! SCRAWL created by Michael L. McKnight (ML) / ML Innovations Research Lab.
//! Contributor: Korg (AI assistant, Grok Bot).

use std::env;
use std::fs;
use std::process::ExitCode;

use scrawl::backend::{backend_info, MathBackend};
use scrawl::rosetta;
use scrawl::vm::ScrawlVM;

const USAGE: &str = "usage:
  rosetta compile <file.rosetta> [-o <out.synapse>]
  rosetta decompile <file.synapse | -x <hex>>
  rosetta list <file.rosetta>
  rosetta run [--backend <naive|blocked|blas>] <file.rosetta>
  rosetta check <file.rosetta>
  rosetta backend
  rosetta --version";

fn read_source(path: &str) -> Result<rosetta::Program, String> {
    let src = fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
    let base_dir = std::path::Path::new(path).parent().and_then(|p| p.to_str());
    let program = rosetta::compile_program_with_dir(&src, base_dir).map_err(|e| format!("{}: {}", path, e))?;
    for note in &program.notes {
        eprintln!("{}: line {}: note: {}", path, note.line, note.message);
    }
    Ok(program)
}

fn parse_hex(s: &str) -> Result<Vec<u8>, String> {
    let digits: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if digits.len() % 2 != 0 {
        return Err("hex input has an odd number of digits".into());
    }
    (0..digits.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&digits[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

fn main_inner(args: &[String]) -> Result<(), String> {
    let cmd = args.first().map(String::as_str).ok_or(USAGE)?;
    let arg = args.get(1).map(String::as_str);
    match (cmd, arg) {
        ("compile", Some(path)) => {
            let program = read_source(path)?;
            let frame = rosetta::encode(&program.instructions);
            match (args.get(2).map(String::as_str), args.get(3)) {
                (Some("-o"), Some(out)) => {
                    fs::write(out, &frame).map_err(|e| format!("{}: {}", out, e))?;
                    eprintln!(
                        "{} instructions, {} byte frame -> {}",
                        program.instructions.len(),
                        frame.len(),
                        out
                    );
                }
                (None, _) => println!("{}", rosetta::hex(&frame)),
                _ => return Err(USAGE.into()),
            }
        }
        ("decompile", Some("-x")) => {
            let bytes = parse_hex(args.get(2).ok_or(USAGE)?)?;
            print!("{}", rosetta::decompile_frame(&bytes)?);
        }
        ("decompile", Some(path)) => {
            let bytes = fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
            print!("{}", rosetta::decompile_frame(&bytes)?);
        }
        ("list", Some(path)) => {
            let program = read_source(path)?;
            for inst in &program.instructions {
                println!(
                    "{} | {} | {}",
                    rosetta::decompile_instruction(inst),
                    inst.mnemonic(),
                    rosetta::hex(&rosetta::instruction_bytes(inst))
                );
            }
            println!(
                "frame: {} bytes",
                rosetta::encode(&program.instructions).len()
            );
        }
        ("check", Some(path)) => {
            let program = read_source(path)?;
            println!(
                "{}: ok, {} instructions, {} byte frame",
                path,
                program.instructions.len(),
                rosetta::encode(&program.instructions).len()
            );
        }
        ("backend", None) => {
            let active = MathBackend::from_env().unwrap_or_else(MathBackend::default_best);
            println!("{}", backend_info(active));
        }
        ("--version" | "-V" | "version", None) => {
            println!(
                "rosetta {} (ROSETTA {})",
                env!("CARGO_PKG_VERSION"),
                rosetta::ROSETTA_VERSION
            );
        }
        ("run", Some(_)) => {
            let (backend_opt, path) = match (args.get(1).map(String::as_str), args.get(2).map(String::as_str), args.get(3).map(String::as_str)) {
                (Some("--backend"), Some(b), Some(p)) => {
                    let parsed = MathBackend::from_name(b)
                        .ok_or_else(|| format!("unknown backend '{}' (expected naive, blocked, blas, or gpu)", b))?;
                    (Some(parsed), p)
                }
                (Some(p), None, None) => (None, p),
                _ => return Err(USAGE.into()),
            };
            let program = read_source(path)?;
            let mut vm = ScrawlVM::new();
            if let Some(b) = backend_opt {
                vm.backend = b;
            }
            let result = vm.execute(&program.instructions);
            println!("success: {}", result.success);
            println!("halted: {}", result.halted);
            println!("instructions executed: {}", result.instructions_executed);
            println!("yielded: {:?}", result.yielded_values);
            if !result.success {
                println!("error: {}", result.error_message);
                return Err("program trapped".into());
            }
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match main_inner(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}", e);
            ExitCode::FAILURE
        }
    }
}
