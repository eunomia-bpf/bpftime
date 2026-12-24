// SPDX-License-Identifier: MIT
use crate::{executable as exec, shm_json, Result};
use bpftime_runtime::return_if;
use std::io::{self, Write};
use std::{ffi::OsStr, fs, os::unix::ffi::OsStrExt, path::Path};
#[cfg(feature = "cuda")]
use Command::Cuda;
use Command::{Export, Help, Import, Load, Remove, Run};

const COMMANDS: &str = if cfg!(feature = "cuda") {
    "export,import,load,remove,run,run-on-cuda"
} else {
    "export,import,load,remove,run"
};
const HELP: &str = "\nOptional arguments:\n  -h, --help  shows help message and exits \n";

fn usage(program: &str, cmd: &str) -> String {
    let head = format!("Usage: {cmd} [--help]");
    let pos = "\n\nPositional arguments:\n";
    match cmd {
        "run" => format!("{head} [--repeat VAR] [--type VAR] id data_file{pos}  id          \n  data_file   \n{HELP}  --repeat    \n  --type      \n\nLegacy syntax: run <id> <data_file> [repeat N] [type RUN_TYPE]\n\n"),
        "remove" => format!("{head} [--prog VAR]\n{HELP}  --prog      remove only this program and its links \n"),
        "export" | "import" => format!("{head} filename{pos}  filename    \n{HELP}"),
        "load" => format!("{head} fd JSON{pos}  fd          \n  JSON        \n{HELP}"),
        #[cfg(feature="cuda")]
        "run-on-cuda" => format!("{head} program count dimensions{pos}  program     \n  count       [nargs=0..1] \n  dimensions  gridX gridY gridZ blockX blockY blockZ (all six required) [nargs=0..6] \n{HELP}"),
        _ => {
            let names: String = COMMANDS.split(',').map(|name| format!("  {name:10} \n")).collect();
            format!("Usage: {program} [--help] {{{COMMANDS}}}\n\nInspect and manage userspace eBPF objects\n{HELP}\nSubcommands:\n{names}")
        }
    }
}

fn help(arg: &[u8]) -> bool {
    arg.starts_with(b"-h") || arg == b"--help" || arg.starts_with(b"--help=")
}

fn option(arg: &OsStr) -> bool {
    // The legacy grammar accepts -00.5 and -00e1, but rejects plain -00.
    match arg.as_bytes() {
        [b'-', b'0', b'0'..=b'9', tail @ ..] if tail.iter().all(u8::is_ascii_digit) => true,
        [b'-', b'0'..=b'9' | b'.', ..] => arg.to_string_lossy().parse::<f64>().is_err(),
        [b'-', _, ..] => true,
        _ => false,
    }
}

enum Command<'a> {
    Help(&'a str),
    Load(i32, &'a OsStr),
    Export(&'a Path),
    Import(&'a Path),
    Remove(Option<i32>),
    Run(i32, &'a Path, i32, &'static str),
    #[cfg(feature = "cuda")]
    Cuda(&'a OsStr, [i32; 7]),
}

fn parse(args: &[impl AsRef<OsStr>]) -> Result<Command<'_>> {
    let mut args = args.iter().map(AsRef::as_ref);
    let first = args.next().ok_or("a command is required")?;
    return_if!(help(first.as_bytes()), Ok(Help("")));
    let name = first.to_string_lossy();
    ensure!(!option(first), "Unknown argument: {name}");
    let cmd = first.to_str().unwrap_or_default();
    let (max, field) = match cmd {
        "run" => (2, "data_file"),
        "load" => (2, "JSON"),
        "remove" => (0, ""),
        "export" | "import" => (1, "filename"),
        #[cfg(feature = "cuda")]
        "run-on-cuda" => (8, "program"),
        _ => return Err(format!("Failed to parse '{name}'").into()),
    };

    // Numeric errors are reported only after help and arity checks.
    let mut error = None;
    let mut number = |arg: &OsStr, key: &str, min: u32| {
        let s = arg.to_string_lossy();
        let max = i32::MAX as u32;
        let n = s.trim_ascii_start().parse::<u32>().unwrap_or(u32::MAX);
        if !(min..=max).contains(&n) && error.is_none() {
            error = Some(format!(
                "invalid {key} '{s}'; expected an integer from {min} to {max}"
            ));
        }
        n as i32
    };

    // Split only recognized long options. Keep paths and JSON byte-for-byte.
    let mut args = args.flat_map(|arg| {
        let raw = arg.as_bytes();
        let inline = match cmd {
            "run" => raw.starts_with(b"--type=") || raw.starts_with(b"--repeat="),
            "remove" => raw.starts_with(b"--prog="),
            _ => false,
        };
        raw.splitn(if inline { 2 } else { 1 }, |&b| b == b'=')
            .map(OsStr::from_bytes)
    });
    let mut pos = Vec::with_capacity(max);
    let mut id = 0;
    let (mut prog, mut repeat, mut mode) = (None, None, None);
    while let Some(arg) = args.next() {
        let raw = arg.as_bytes();
        return_if!(help(raw), Ok(Help(cmd)));
        let text = arg.to_string_lossy();
        let legacy = (cmd == "run" && pos.len() == 2).then_some(&*text);
        let key = text.strip_prefix("--").or(legacy).unwrap_or_default();
        let mut value = |duplicate: bool| -> Result<_> {
            ensure!(!duplicate, "Duplicate argument");
            let v = args
                .next()
                .ok_or_else(|| format!("Too few arguments for '--{key}'."))?;
            ensure!(key == "type" || !option(v), "Too few arguments");
            Ok(v)
        };
        match (cmd, key) {
            ("remove", "prog") => prog = Some(number(value(prog.is_some())?, key, 0)),
            ("run", "repeat") => repeat = Some(number(value(repeat.is_some())?, key, 1)),
            ("run", "type") => {
                let v = value(mode.is_some())?.to_string_lossy();
                mode = Some(["JIT", "AOT", "INTERPRET"].into_iter().find(|&s| s == v)
                    .ok_or_else(|| format!("Invalid argument \"{v}\" - allowed options: {{JIT, AOT, INTERPRET}}"))?);
            }
            _ => {
                ensure!(!option(arg), "Unknown argument: {text}");
                if cmd == "remove" {
                    return Err(if prog.is_some() {
                        "Zero positional arguments expected"
                    } else {
                        "Zero positional arguments expected, did you mean --prog VAR"
                    }
                    .into());
                }
                ensure!(
                    pos.len() < max,
                    "Maximum number of positional arguments exceeded, failed to parse '{text}'"
                );
                if pos.is_empty() && matches!(cmd, "run" | "load") {
                    id = number(arg, if cmd == "run" { "id" } else { "fd" }, 0);
                }
                pos.push(arg);
            }
        }
    }

    let command = match (cmd, pos.as_slice()) {
        ("remove", _) => Remove(prog),
        ("export", [path]) => Export(Path::new(*path)),
        ("import", [path]) => Import(Path::new(*path)),
        ("load", [_, json]) => Load(id, json),
        ("run", [_, path]) => Run(
            id,
            Path::new(*path),
            repeat.unwrap_or(1),
            mode.unwrap_or("JIT"),
        ),
        #[cfg(feature = "cuda")]
        ("run-on-cuda", [program, values @ ..]) => {
            let mut dims = [1; 7];
            for (i, arg) in values.iter().enumerate() {
                dims[i] = number(arg, if i == 0 { "count" } else { "dimension" }, 1);
            }
            if !matches!(values.len(), 0 | 1 | 7) && error.is_none() {
                return Err("provide all six CUDA dimensions".into());
            }
            Cuda(program, dims)
        }
        _ => return Err(format!("{field}: 1 argument(s) expected. 0 provided.").into()),
    };
    error.map_or(Ok(command), |e| Err(e.into()))
}

fn run(id: i32, path: &Path, repeat: i32, mode: &str) -> Result<()> {
    {
        let mut out = io::stdout().lock();
        write!(out, "Running eBPF program with id {id} and data in file ")?;
        out.write_all(path.as_os_str().as_bytes())?;
        writeln!(out, "\nRepeat N: {repeat} with run type {mode}")?;
    }
    ensure!(!path.is_dir(), "Data in file is a directory");
    let mut data = fs::read(path).map_err(|_| "Unable to open data in file")?;
    exec::open(false)?;
    let (ns, value) = exec::run(id, mode, &mut data, repeat)?;
    println!("Time taken: {ns} ns\nReturn value: {value}");
    Ok(())
}

fn dispatch(program: &str, cmd: Command, minimum: i32) -> Result<i32> {
    let error = |msg: std::fmt::Arguments| exec::log(minimum, 4, msg);
    if matches!(cmd, Import(_) | Load(..)) {
        exec::open(true)?;
    }
    let result = match cmd {
        Help(name) => {
            print!("{}", usage(program, name));
            return Ok(0);
        }
        Load(fd, json) => shm_json::load(fd, json)
            .inspect_err(|e| error(format_args!("JSON load handler failed: {e}"))),
        Export(path) => {
            let device = exec::shm_path();
            ensure!(
                path.as_os_str() != device,
                "Error: Output file cannot be the shared memory device file.\n\
                    Hint: export outputs to JSON file, not to shared memory itself.\n\
                    Current shared memory: {}\nExample: {program} export /tmp/output.json",
                device.to_string_lossy()
            );
            exec::open(false)?;
            shm_json::export(path, |msg| exec::log(minimum, 2, msg))
                .inspect_err(|e| error(format_args!("Export to {} failed: {e}", path.display())))
        }
        Import(path) => shm_json::read(path).inspect_err(|e| {
            let path = path.display();
            let io_error = "open JSON import failed";
            let reason: &dyn std::fmt::Display = if e.is::<io::Error>() { &io_error } else { e };
            error(format_args!("JSON import {path} failed: {reason}"));
        }),
        Remove(id) => return exec::remove(id).map(|_| 0),
        Run(id, path, repeat, mode) => return run(id, path, repeat, mode).map(|_| 0),
        #[cfg(feature = "cuda")]
        Cuda(name, dims) => {
            exec::open(false)?;
            return exec::cuda(name, &dims);
        }
    };
    Ok(if result.is_ok() { 0 } else { -1 })
}

pub fn main(program: &OsStr, args: &[impl AsRef<OsStr>], minimum: i32) -> i32 {
    let program = &program.to_string_lossy();
    match parse(args) {
        Err(e) => eprint!("Error: {e}\n{}", usage(program, "")),
        Ok(cmd) => match dispatch(program, cmd, minimum) {
            Ok(code) => return code,
            Err(e) => eprintln!("{e}"),
        },
    }
    1
}
