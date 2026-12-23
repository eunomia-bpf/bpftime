// SPDX-License-Identifier: MIT
use crate::{executable as exec, shm_json, Result};
use bpftime_runtime::return_if;
use std::io::{self, Write};
use std::{ffi::OsStr, fs, os::unix::ffi::OsStrExt, path::Path};
use Command::*;

const COMMANDS: &str = if cfg!(feature = "cuda") {
    "export,import,load,remove,run,run-on-cuda"
} else {
    "export,import,load,remove,run"
};
const HELP: &str = "\nOptional arguments:\n  -h, --help  shows help message and exits \n";

fn usage(program: &OsStr, cmd: &str) -> String {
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
            let program = program.to_string_lossy();
            let names: String = COMMANDS.split(',').map(|name| format!("  {name:10} \n")).collect();
            format!("Usage: {program} [--help] {{{COMMANDS}}}\n\nInspect and manage userspace eBPF objects\n{HELP}\nSubcommands:\n{names}")
        }
    }
}

// Match the original parser's nearest subcommand suggestion (lexical tie break).
fn distance(name: &str, input: &[u8]) -> usize {
    let mut row: Vec<_> = (0..=name.len()).collect();
    for (i, &a) in input.iter().enumerate() {
        let mut diagonal = i;
        row[0] = i + 1;
        for (j, b) in name.bytes().enumerate() {
            let cost = (diagonal + usize::from(a != b)).min(row[j].min(row[j + 1]) + 1);
            diagonal = std::mem::replace(&mut row[j + 1], cost);
        }
    }
    row[name.len()]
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
    let cmd = first.to_str().unwrap_or_default();
    let names = COMMANDS.split(',');
    if !names.clone().any(|s| s == cmd) {
        let name = first.to_string_lossy();
        ensure!(!option(first), "Unknown argument: {name}");
        let guess = names.min_by_key(|s| distance(s, first.as_bytes())).unwrap();
        return Err(format!("Failed to parse '{name}', did you mean '{guess}'").into());
    }
    let mut args = args.flat_map(|arg| {
        let raw = arg.as_bytes();
        let inline = match cmd {
            "run" => raw.starts_with(b"--type=") || raw.starts_with(b"--repeat="),
            "remove" => raw.starts_with(b"--prog="),
            _ => false,
        };
        raw.splitn(1 + usize::from(inline), |&b| b == b'=')
            .map(OsStr::from_bytes)
    });
    let mut pos = vec![];
    let (mut prog, mut repeat, mut mode) = (None, None, None);
    // Numeric errors are reported only after help and arity checks.
    let mut error = None;
    let mut number = |arg: &OsStr, key: &str, min: u32| {
        let s = arg.to_string_lossy();
        let max = i32::MAX as u32;
        let n = s.trim_ascii_start().parse::<u32>().ok();
        if let Some(n) = n.filter(|n| (min..=max).contains(n)) {
            return n as i32;
        }
        error.get_or_insert_with(|| {
            format!("invalid {key} '{s}'; expected an integer from {min} to {max}")
        });
        0
    };
    let mut id = 0;
    while let Some(arg) = args.next() {
        let raw = arg.as_bytes();
        return_if!(help(raw), Ok(Help(cmd)));
        let legacy = (cmd == "run" && pos.len() == 2).then_some(raw);
        let key = raw.strip_prefix(b"--").or(legacy);
        let mut value = |name: &str, duplicate: bool| -> Result<_> {
            ensure!(!duplicate, "Duplicate argument");
            let v = args
                .next()
                .ok_or_else(|| format!("Too few arguments for '--{name}'."))?;
            ensure!(name == "type" || !option(v), "Too few arguments");
            Ok(v)
        };
        match (cmd, key) {
            ("remove", Some(b"prog")) => {
                prog = Some(number(value("prog", prog.is_some())?, "prog", 0))
            }
            ("run", Some(b"repeat")) => {
                repeat = Some(number(value("repeat", repeat.is_some())?, "repeat", 1))
            }
            ("run", Some(b"type")) => {
                let v = value("type", mode.is_some())?.to_string_lossy();
                mode = Some(["JIT", "AOT", "INTERPRET"].into_iter().find(|&s| s == v)
                    .ok_or_else(|| format!("Invalid argument \"{v}\" - allowed options: {{JIT, AOT, INTERPRET}}"))?);
            }
            _ => {
                ensure!(!option(arg), "Unknown argument: {}", arg.to_string_lossy());
                match (cmd, pos.len()) {
                    ("remove", _) => {
                        let suggestion = ", did you mean --prog VAR";
                        let hint = if prog.is_none() { suggestion } else { "" };
                        return Err(format!("Zero positional arguments expected{hint}").into());
                    }
                    ("load", 0) => id = number(arg, "fd", 0),
                    ("run", 0) => id = number(arg, "id", 0),
                    ("load" | "run", 1) | ("export" | "import", 0) => {}
                    #[cfg(feature = "cuda")]
                    ("run-on-cuda", 0..=7) => {}
                    _ => {
                        let text = arg.to_string_lossy();
                        let msg = "Maximum number of positional arguments exceeded";
                        return Err(format!("{msg}, failed to parse '{text}'").into());
                    }
                }
                pos.push(arg);
            }
        }
    }
    let missing = |field: &str| format!("{field}: 1 argument(s) expected. 0 provided.");
    let (n, ty) = (repeat.unwrap_or(1), mode.unwrap_or("JIT"));
    let command = match (cmd, pos.as_slice()) {
        ("remove", _) => Remove(prog),
        ("export", [path]) => Export(Path::new(*path)),
        ("import", [path]) => Import(Path::new(*path)),
        ("load", [_, json]) => Load(id, json),
        ("run", [_, path]) => Run(id, Path::new(*path), n, ty),
        ("run", _) => return Err(missing("data_file").into()),
        ("load", _) => return Err(missing("JSON").into()),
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
        #[cfg(feature = "cuda")]
        ("run-on-cuda", _) => return Err(missing("program").into()),
        _ => return Err(missing("filename").into()),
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

fn dispatch(program: &OsStr, cmd: Command, minimum: i32) -> Result<i32> {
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
                    Current shared memory: {}\nExample: {} export /tmp/output.json",
                device.to_string_lossy(),
                program.to_string_lossy()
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
    match parse(args) {
        Err(e) => eprint!("Error: {e}\n{}", usage(program, "")),
        Ok(cmd) => match dispatch(program, cmd, minimum) {
            Ok(code) => return code,
            Err(e) => eprintln!("{e}"),
        },
    }
    1
}
