// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::expect_used))]
//! Library backing `bpftimetool`, shared CLI helpers, and C ABI JSON exports (`libbpftimetool.a`).

macro_rules! ensure {
    ($ok:expr, $($msg:tt)+) => { if !$ok { return Err(format!($($msg)+).into()); } };
}

#[cfg(feature = "bpftime_frida")]
use bpftime_frida as _;
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;
#[cfg(feature = "bpftime_trap")]
use bpftime_trap as _;

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod cuda_patch;
pub mod ffi;
mod json;
mod shm_json;
#[cfg(feature = "verifier")]
pub mod verify;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
use bpftime_runtime::*;
use std::path::{Path, PathBuf};
use std::{collections::VecDeque, ffi::OsStr, io, os::unix::ffi::OsStrExt};

pub const LOG_INFO: i32 = 2;
pub const LOG_WARN: i32 = 3;
pub const LOG_ERR: i32 = 4;

// Emit a formatted log line through the shared standalone logger when enabled.
pub fn log(min_level: i32, level: i32, msg: std::fmt::Arguments) {
    if level >= min_level {
        bpftime_standalone::message(level, msg.to_string().as_bytes());
    }
}

// Reject -00 and malformed numeric flags while keeping negative floats (-00.5, -00e1) as values.
pub fn is_option(arg: &OsStr) -> bool {
    match arg.as_bytes() {
        [b'-', b'0', b'0'..=b'9', rest @ ..] if rest.iter().all(u8::is_ascii_digit) => true,
        [b'-', b'0'..=b'9' | b'.', ..] => arg.to_string_lossy().parse::<f64>().is_err(),
        [b'-', _, ..] => true,
        _ => false,
    }
}

// Split `--flag=value`, pushing `value` back onto the front of `args`.
pub fn split_long<'a>(raw: &'a OsStr, args: &mut VecDeque<&'a OsStr>) -> &'a OsStr {
    let raw_b = raw.as_bytes();
    return_if!(!raw_b.starts_with(b"--"), raw);
    let idx = some_or_return!(raw_b.iter().position(|&ch| ch == b'='), raw);
    args.push_front(OsStr::from_bytes(&raw_b[idx + 1..]));
    OsStr::from_bytes(&raw_b[..idx])
}

// Parse C-style decimal, 0x hex, 0b binary, or 0 octal signed 32-bit integers.
pub fn parse_int(val: &OsStr) -> std::result::Result<i32, String> {
    let txt = val.to_string_lossy();
    let (rad, dig) = match txt.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16, &txt[2..]),
        [b'0', b'b' | b'B', ..] => (2, &txt[2..]),
        [b'0', ..] => (8, &*txt),
        _ => (10, &*txt),
    };
    return_if!(dig.starts_with('+'), Err(format!("invalid '{txt}'")));
    i32::from_str_radix(dig, rad).map_err(|_| format!("invalid '{txt}'"))
}

pub fn shm_path() -> std::result::Result<PathBuf, &'static str> {
    let mut buf = [0; 265];
    let path = with_shm_name(|raw| bpftime_runtime::path(&mut buf, raw));
    path.map(|val| OsStr::from_bytes(val.to_bytes()).into())
        .map_err(|_| "trace: invalid SHM name")
}

pub fn open_shm(create: bool) -> Result<()> {
    ffi::shm_ctl(if create { 3 } else { 1 });
    return_if!(is_shm_initialized(), Ok(()));
    let dir = shm_path().unwrap_or_else(|_| PathBuf::from("/dev/shm"));
    let disp = dir.display();
    Err(format!("Failed to access {disp}. Ensure the server is running.").into())
}

pub(crate) fn publish(plan: &shm_json::Plan) -> Result<()> {
    use shm_json::Definition::{Event, Link, Map, Program};
    #[cfg(feature = "verifier")]
    let maps = {
        let mut rows = Vec::new();
        for (&fd, def) in plan {
            if let Map(_, at) = def {
                let (ty, ks, vs, me) = (at.ty as u32, at.key_size, at.value_size, at.max_ents);
                rows.push([fd as u32, ty, ks, vs, me]);
            }
        }
        (!rows.is_empty())
            .then(|| bpftime_verifier::snapshot_maps(&rows))
            .transpose()
            .map_err(|_| io::Error::from_raw_os_error(12))?
    };
    // Publish links last so endpoint handlers exist first; stable fd order lets rollback replay.
    let link = |(_, def): &(_, &shm_json::Definition)| matches!(def, Link(..));
    let (head, tail) = (plan.iter().filter(|it| !link(it)), plan.iter().filter(link));
    let ord = head.chain(tail);
    for (idx, (&fd, def)) in ord.clone().enumerate() {
        let rc = match def {
            Map(name, attr) => create_map(fd, name.as_bytes(), *attr),
            Program(name, ty, code) => publish_program(fd, code, name.as_bytes(), *ty, &[]),
            Event(ty, id, nm, val, aux, _) => probe_event(fd, *id, nm.as_bytes(), *val, *ty, *aux),
            Link(prog, tgt) if *prog >= 3 && *tgt >= 3 => attach_link(fd, *tgt, *prog, None, 0),
            Link(..) => -22,
        };
        if rc != fd {
            // Undo only earlier publications from this import batch.
            ord.take(idx).for_each(|(&id, _)| bpftime_unpublish(id));
            return Err(io::Error::from_raw_os_error(-rc).into());
        }
        if let Event(.., en) = def {
            set_event_enabled(fd, *en);
        }
    }
    #[cfg(feature = "verifier")]
    if let Some(snap) = maps {
        bpftime_verifier::set_maps(snap);
    }
    Ok(())
}

#[cfg(feature = "cli")]
fn range(val: &OsStr, min: u32, name: &str) -> Result<i32> {
    let txt = val.to_string_lossy();
    match txt.trim_ascii_start().parse::<u32>() {
        Ok(num) if num >= min && num <= i32::MAX as u32 => Ok(num as i32),
        _ => Err(format!("invalid {name} '{txt}'").into()),
    }
}

#[cfg(feature = "cli")]
fn tool_usage(bin: &str, sub: &str) -> String {
    let tail = if cfg!(all(feature = "cuda", target_os = "linux")) {
        "run,run-on-cuda"
    } else {
        "run"
    };
    match sub {
        "run" => "Usage: run [--repeat N] [--type JIT|AOT|INTERPRET] ID DATA\n".into(),
        "remove" => "Usage: remove [--prog ID]\n".into(),
        _ => format!("Usage: {bin} [-h|--help] {{export,import,load,remove,{tail}}} [ARGS...]\n"),
    }
}

// Slim command dispatch for `bpftimetool`, unified with `bpftime` error/help style.
#[cfg(feature = "cli")]
fn tool_cmd(bin: &str, args: &[impl AsRef<OsStr>]) -> Result<i32> {
    use std::io::Write;
    let lvl = bpftime_standalone::bpftime_setup_cli_logging();
    let mut rem: VecDeque<_> = args.iter().map(AsRef::as_ref).collect();
    let help = |raw: &OsStr, sub| {
        let bytes = raw.as_bytes();
        let hit = matches!(bytes, b"-h" | b"--help") || bytes.starts_with(b"--help=");
        hit.then(|| print!("{}", tool_usage(bin, sub))).is_some()
    };
    let first = rem.pop_front().ok_or("a command is required")?;
    return_if!(help(first, ""), Ok(0));
    let cmd = first.to_str().unwrap_or_default();
    let ok = matches!(cmd, "export" | "import" | "load" | "remove" | "run")
        || (cfg!(all(feature = "cuda", target_os = "linux")) && cmd == "run-on-cuda");
    ensure!(ok, "Unknown command: {cmd}");
    let (mut pos, mut fd, mut rep, mut mode) = (Vec::new(), None, None, None);
    while let Some(raw) = rem.pop_front() {
        return_if!(help(raw, cmd), Ok(0));
        if !is_option(raw) && (cmd != "run" || pos.len() < 2) {
            pos.push(raw);
            continue;
        }
        let key = split_long(raw, &mut rem);
        let next = rem.pop_front_if(|arg| !is_option(arg));
        let it = next.ok_or("Too few arguments");
        match (cmd, key.to_str().unwrap_or_default()) {
            ("remove", "--prog") if fd.is_none() => fd = Some(range(it?, 0, "prog")?),
            ("run", "--repeat" | "repeat") if rep.is_none() => rep = Some(range(it?, 1, "repeat")?),
            ("run", "--type" | "type") if mode.is_none() => mode = Some(it?.to_string_lossy()),
            _ => return Err(format!("Unknown argument: {}", raw.to_string_lossy()).into()),
        }
    }
    let shm = |cr, func: &dyn Fn() -> Result<()>| -> Result<i32> {
        open_shm(cr)?;
        let Err(err) = func() else { return Ok(0) };
        log(lvl, LOG_ERR, format_args!("{cmd}: {err}"));
        Ok(255)
    };
    let info = |msg: std::fmt::Arguments<'_>| log(lvl, LOG_INFO, msg);
    match (cmd, pos.as_slice()) {
        ("export", [fh]) => shm(false, &|| shm_json::export(fh, info)),
        ("import", [fh]) => shm(true, &|| shm_json::import_file(fh)),
        ("load", [fd, js]) => {
            let (fd, js) = (range(fd, 0, "id")?, js.to_str().ok_or("invalid JSON")?);
            shm(true, &|| shm_json::import(js, Some(fd)))
        }
        ("remove", []) => {
            let Some(fd) = fd else {
                remove_global_shm();
                return Ok(0);
            };
            open_shm(false)?;
            let up = |pid| ffi::kill_pid(pid, 0) != -3;
            let busy = with_pid_slots(true, |slots| live_pids(slots).any(up)).unwrap_or(false);
            ensure!(!busy, "loader running");
            ensure!(is_program(fd), "{fd} is not a program id");
            unpublish(fd, true, None);
            Ok(0)
        }
        ("run", [id, data]) => {
            let (id, path, rep) = (range(id, 0, "id")?, Path::new(*data), rep.unwrap_or(1));
            let mode = mode.as_deref().unwrap_or("JIT");
            let ok = matches!(mode, "JIT" | "AOT" | "INTERPRET");
            ensure!(ok, "invalid run type '{mode}'");
            let mut out = io::stdout().lock();
            write!(out, "Running eBPF program with id {id} and data in file ")?;
            out.write_all(path.as_os_str().as_bytes())?;
            writeln!(out, "\nRepeat N: {rep} with run type {mode}")?;
            ensure!(!path.is_dir(), "Data in file is a directory");
            let mut buf = std::fs::read(path).map_err(|_| "Unable to open data in file")?;
            open_shm(false)?;
            ensure!(id < bpftime_capacity() as i32, "Invalid id {id} not exist");
            let dev = u8::from(cfg!(feature = "cuda")) * 4 + u8::from(cfg!(feature = "rocm")) * 8;
            let flags = u8::from(mode == "JIT") + 2 * u8::from(mode == "AOT") + dev;
            let (val, ns) =
                ffi::run_prog(id, &mut buf, rep as u32, flags).map_err(|rc| match rc {
                    -9 => format!("Invalid id {id} not a bpf program"),
                    -14 => "bad insns".into(),
                    -2 => "AOT instructions not found".into(),
                    INVALID => format!("Failed to load eBPF program in {mode} mode"),
                    _ => "Failed to execute eBPF program".into(),
                })?;
            println!("Time taken: {ns} ns\nReturn value: {val}");
            Ok(0)
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        ("run-on-cuda", [prog, vals @ ..]) if matches!(vals.len(), 0 | 1 | 7) => {
            let mut dims = [1; 7];
            for (dim, val) in dims.iter_mut().zip(vals) {
                *dim = range(val, 1, "dimension")?;
            }
            open_shm(false)?;
            let name = std::ffi::CString::new(prog.as_bytes())?;
            let status = bpftime_nv_attach_impl::bpftime_cuda_run(&name, &dims, |words, sm| {
                cuda_patch::compile_direct(words, sm).ok()
            });
            Ok(status)
        }
        _ => Err("Too few or extra arguments".into()),
    }
}

#[cfg(feature = "cli")]
pub fn run_tool(prog: &OsStr, args: &[impl AsRef<OsStr>]) -> i32 {
    let bin = prog.to_string_lossy();
    tool_cmd(&bin, args).unwrap_or_else(|err| {
        eprint!("Error: {err}\n{}", tool_usage(&bin, ""));
        1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, process};

    struct Session;
    impl Drop for Session {
        fn drop(&mut self) {
            ffi::shm_ctl(-2);
            remove_global_shm();
        }
    }

    fn run_isolated(case: &str, tag: &str, body: impl FnOnce(&str) -> Result<()>) -> Result<()> {
        // macOS `shm_open` limits names to 31 bytes (PSHMNAMLEN).
        let name = format!("bpftime-{tag}-{}", process::id());
        if env::var("BPFTIME_TEST_CHILD").as_deref() != Ok(case) {
            let st = process::Command::new(env::current_exe()?)
                .args(["--exact", &format!("tests::{case}")])
                .env("BPFTIME_TEST_CHILD", case)
                .env("BPFTIME_GLOBAL_SHM_NAME", &name)
                .env("BPFTIME_SHM_MEMORY_MB", "4")
                .env("BPFTIME_MAX_FD_COUNT", "128")
                .status()?;
            assert!(st.success());
            return Ok(());
        }
        ffi::shm_ctl(4);
        assert!(is_shm_initialized());
        let _sess = Session;
        body(&name)
    }

    #[cfg(feature = "cli")]
    #[test]
    fn remove_prog_ignores_dead_loader_pid() -> Result<()> {
        run_isolated("remove_prog_ignores_dead_loader_pid", "rm", |_| {
            let insns = [0x95, 0, 0, 0, 0, 0, 0, 0];
            assert_eq!(publish_program(8, &insns, b"demo", 1, &[]), 8);
            assert_eq!(publish_program(9, &insns, b"live", 1, &[]), 9);
            let mut dead = process::Command::new("/bin/sh")
                .args(["-c", "exit 0"])
                .spawn()?;
            let dead_pid = dead.id() as i32;
            assert!(dead.wait()?.success());
            with_pid_slots(true, |slots| {
                slots[0].store(dead_pid, std::sync::atomic::Ordering::Release);
            })
            .ok_or("missing server pid slots")?;
            errno_slot().set(0);
            assert_eq!(tool_cmd("bpftimetool", &["remove", "--prog", "8"])?, 0);
            assert!(!is_program(8));
            with_pid_slots(true, |slots| {
                slots[0].store(process::id() as i32, std::sync::atomic::Ordering::Release);
            })
            .ok_or("missing server pid slots")?;
            assert!(tool_cmd("bpftimetool", &["remove", "--prog", "9"]).is_err());
            assert!(is_program(9));
            Ok(())
        })
    }

    #[cfg(feature = "verifier")]
    #[test]
    fn array_transactions() -> Result<()> {
        use bpftime_verifier::{maps, MapDescriptor};
        use std::fs;
        run_isolated("array_transactions", "json", |name| {
            let array = concat!(
                r#"{"type":"bpf_map_handler","name":"ordinary-array","#,
                r#""attr":{"map_type":2,"key_size":4,"value_size":8,"max_entries":2}}"#,
            );
            shm_json::import(array, Some(8))?;
            let orig = MapDescriptor::from([8, 2, 4, 8, 2]);
            assert_eq!(maps(), [orig]);
            let dir = env::temp_dir().join(name);
            fs::create_dir(&dir)?;
            let path = dir.join("input.json");
            let batch = |last: &str| format!(r#"{{"40":{array},"41":{last}}}"#);
            fs::write(
                &path,
                batch(&array.replace("entries\":2", "entries\":524289")),
            )?;
            assert!(shm_json::import(&fs::read_to_string(&path)?, None).is_err());
            assert_eq!(maps(), [orig]);
            assert!(!bpftime_runtime::has_handler(40, 0) && !bpftime_runtime::has_handler(41, 0));
            fs::write(&path, batch(array))?;
            shm_json::import(&fs::read_to_string(&path)?, None)?;
            fs::remove_file(path)?;
            fs::remove_dir(dir)?;
            assert_eq!(
                maps(),
                [
                    orig,
                    MapDescriptor { fd: 40, ..orig },
                    MapDescriptor { fd: 41, ..orig }
                ]
            );
            Ok(())
        })
    }
}
