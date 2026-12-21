// SPDX-License-Identifier: MIT
mod native;

use bpftime_object::Object;
use std::collections::HashSet;
use std::ffi::{CString, OsStr};
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::{env, fs};

const HELP: &str = "Usage: bpftime-aot [--help] [--version] {build,compile,load,run}
  build EBPF_ELF [-o DIR] [-e]   Build native objects from an eBPF ELF
  compile [-o DIR] [-e]          Compile programs in shared memory
  load PATH ID                   Load a native object into shared memory
  run PATH [MEMORY]              Execute a native object
  -o, --output DIR               Output directory (default: .)
  -e, --emit_llvm                Print LLVM IR
  -h, --help                     Show this help
  -v, --version                  Show version";

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, HELP)
}

fn log(message: &str) {
    if let Some(dest) = env::var_os("BPFTIME_LOG_OUTPUT") {
        if dest == "console" {
            eprintln!("{message}");
        } else if !dest.is_empty() {
            let mut path = PathBuf::from(dest);
            if let (Ok(rest), Some(home)) = (path.strip_prefix("~"), env::var_os("HOME")) {
                path = PathBuf::from(home).join(rest);
            }
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if path.symlink_metadata().is_ok_and(|m| !m.is_file()) {
                return;
            }
            if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(path) {
                if file
                    .metadata()
                    .is_ok_and(|m| m.len() + (message.len() as u64) < (5 << 20))
                {
                    let _ = writeln!(file, "{message}");
                }
            }
        }
    }
}

fn unique_name(names: &mut HashSet<String>, mut name: String, fd: i32) -> String {
    if name.is_empty() {
        name = format!("prog-{fd}");
    }
    while !names.insert(name.clone()) {
        name.push_str(&format!("-{fd}"));
    }
    name
}

fn execute() -> io::Result<()> {
    let mut args = env::args_os().skip(1).peekable();
    let mut cmd = None;
    let mut output = None;
    let mut emit = false;
    let mut paths = Vec::new();
    while let Some(arg) = args.next() {
        let compiling = matches!(cmd.as_deref(), Some("build" | "compile"));
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{HELP}");
                return Ok(());
            }
            Some("-v" | "--version") => {
                println!("1.0");
                return Ok(());
            }
            Some(s @ ("build" | "compile" | "load" | "run")) if cmd.is_none() => {
                cmd = Some(s.to_owned())
            }
            _ if cmd.is_none() => return Err(invalid()),
            Some("-e" | "--emit_llvm") if compiling && !emit => emit = true,
            Some("-o" | "--output" | "-eo") if compiling && output.is_none() => {
                if arg == "-eo" {
                    if emit {
                        return Err(invalid());
                    }
                    emit = true;
                }
                output = Some(
                    args.next_if(|p| !p.as_bytes().starts_with(b"-"))
                        .unwrap_or_else(|| ".".into()),
                );
            }
            _ if compiling && output.is_none() && arg.as_bytes().starts_with(b"--output=") => {
                output = Some(OsStr::from_bytes(&arg.as_bytes()[9..]).to_owned())
            }
            Some(s) if s.starts_with('-') && s.parse::<i32>().is_err() => return Err(invalid()),
            _ => paths.push(arg),
        }
    }
    let output = PathBuf::from(output.unwrap_or_else(|| ".".into()));
    let cmd = cmd.as_deref().ok_or_else(invalid)?;
    let save = |name: &str, code: Vec<u64>, fd: Option<i32>| -> io::Result<()> {
        if Path::new(name).file_name() != Some(name.as_ref()) {
            return Err(io::Error::other("Invalid program name"));
        }
        let path = output.join(format!("{name}.o"));
        native::compile(code, emit, |bytes| {
            fs::write(&path, bytes)?;
            log(&format!("Program {name} written to {}", path.display()));
            if let Some(fd) = fd {
                native::store(fd, bytes)?;
            }
            Ok(())
        })
    };
    match (cmd, paths.as_slice()) {
        ("build", [path]) => {
            native::init(false)?;
            let path = CString::new(path.as_bytes())?;
            let obj =
                Object::open(&path).ok_or_else(|| io::Error::other("Unable to open BPF elf"))?;
            for (name, code) in obj.programs() {
                let words = code.iter().copied().map(u64::from_ne_bytes).collect();
                save(&name.to_string_lossy(), words, None)?;
            }
        }
        ("compile", []) => {
            native::init(true)?;
            let mut names = HashSet::new();
            for (fd, name, code) in native::programs() {
                save(&unique_name(&mut names, name, fd), code, Some(fd))?;
            }
        }
        ("load", [path, id]) => {
            let fd = id
                .to_str()
                .filter(|s| !s.starts_with('+'))
                .and_then(|s| s.parse::<i32>().ok())
                .ok_or_else(invalid)?;
            let bytes = fs::read(path)?;
            native::init(true)?;
            native::store(fd, &bytes)?;
        }
        ("run", [path, memory @ ..]) if memory.len() <= 1 => {
            let bytes = fs::read(path)?;
            let mut mem = memory
                .first()
                .map(fs::read)
                .transpose()?
                .unwrap_or_default();
            native::init(false)?;
            println!("Output: {}", native::run(&bytes, &mut mem)?);
        }
        _ => return Err(invalid()),
    }
    Ok(())
}

#[cfg_attr(not(test), no_mangle)]
pub extern "C" fn main() -> i32 {
    match execute() {
        Ok(()) => 0,
        Err(e) => {
            if e.kind() == io::ErrorKind::InvalidInput {
                eprintln!("{e}");
            } else {
                log(&e.to_string());
            }
            1
        }
    }
}

#[test]
fn slot_suffix_can_itself_be_taken() {
    let mut names = HashSet::from(["same".into(), "same-9".into(), "prog-11".into()]);
    assert_eq!(unique_name(&mut names, "same".into(), 9), "same-9-9");
    assert_eq!(unique_name(&mut names, String::new(), 11), "prog-11-11");
}
