// SPDX-License-Identifier: MIT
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

pub mod ffi;
#[forbid(unsafe_code)]
mod json;
#[forbid(unsafe_code)]
mod shm_json;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub use bpftime_runtime::bpftime_unpublish;
use bpftime_runtime::{
    attach_link, bpftime_global_shm_is_initialized, return_if, set_event_enabled,
};
use std::collections::VecDeque;
use std::ffi::OsStr;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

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
        [b'-', b'0', b'0'..=b'9', r @ ..] if r.iter().all(u8::is_ascii_digit) => true,
        [b'-', b'0'..=b'9' | b'.', ..] => arg.to_string_lossy().parse::<f64>().is_err(),
        [b'-', _, ..] => true,
        _ => false,
    }
}

pub fn is_help(b: &[u8]) -> bool {
    b == b"-h" || b == b"--help" || b.starts_with(b"--help=")
}

// Split `--flag=value`, pushing `value` back onto the front of `args`.
pub fn split_long<'a>(raw: &'a OsStr, args: &mut VecDeque<&'a OsStr>) -> &'a OsStr {
    let b = raw.as_bytes();
    let Some(i) = b.iter().position(|&c| c == b'=') else {
        return raw;
    };
    args.push_front(OsStr::from_bytes(&b[i + 1..]));
    OsStr::from_bytes(&b[..i])
}

// Parse C-style decimal, 0x hex, 0b binary, or 0 octal signed 32-bit integers.
pub fn parse_int(v: &OsStr) -> std::result::Result<i32, String> {
    let s = v.to_string_lossy();
    let (r, d) = match s.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16, &s[2..]),
        [b'0', b'b' | b'B', ..] => (2, &s[2..]),
        [b'0', ..] => (8, &*s),
        _ => (10, &*s),
    };
    let head = d.strip_prefix('-').unwrap_or(d);
    let ok = head.chars().next().is_some_and(|c| c.is_digit(r));
    let n = ok.then(|| i32::from_str_radix(d, r).ok()).flatten();
    n.ok_or_else(|| format!("invalid '{s}'"))
}

pub fn shm_path() -> std::result::Result<PathBuf, &'static str> {
    let raw = ffi::shm_name();
    let n = OsStr::from_bytes(raw.strip_prefix(b"/").unwrap_or(&raw));
    return_if!(
        Path::new(n).file_name() != Some(n),
        Err("trace: invalid SHM name")
    );
    Ok(Path::new("/dev/shm").join(n))
}

pub fn open_shm(create: bool) -> Result<()> {
    ffi::shm_ctl(if create { 3 } else { 1 });
    return_if!(bpftime_global_shm_is_initialized(), Ok(()));
    let p = shm_path().unwrap_or_else(|_| PathBuf::from("/dev/shm"));
    let d = p.display();
    Err(format!("Failed to access {d}. Ensure the server is running.").into())
}

pub(crate) fn publish(plan: &shm_json::Plan) -> Result<()> {
    use shm_json::Definition::{Event, Link};
    #[cfg(feature = "verifier")]
    let maps = {
        let mut rows = Vec::new();
        for (&fd, d) in plan {
            if let shm_json::Definition::Map(_, a) = d {
                rows.push([fd as u32, a.ty as u32, a.key_size, a.value_size, a.max_ents]);
            }
        }
        let s = (!rows.is_empty()).then(|| bpftime_verifier::snapshot_maps(&rows));
        s.transpose()
            .map_err(|_| io::Error::from_raw_os_error(12))?
    };
    // Publish links last so endpoint handlers exist first; stable fd order lets rollback replay.
    let link = |(_, d): &(_, &shm_json::Definition)| matches!(d, Link(..));
    let ord = plan
        .iter()
        .filter(|r| !link(r))
        .chain(plan.iter().filter(link));
    for (i, (&fd, def)) in ord.clone().enumerate() {
        let rc = match def {
            Link(p, t) if *p >= 3 && *t >= 3 => attach_link(fd, *t, *p, None, 0),
            Link(..) => -22,
            _ => ffi::publish_raw(fd, def),
        };
        if let (true, Event(.., en)) = (rc == fd, def) {
            set_event_enabled(fd, *en);
        }
        if rc != fd {
            // Undo only earlier publications from this import batch.
            ord.take(i).for_each(|(&id, _)| bpftime_unpublish(id));
            return Err(io::Error::from_raw_os_error(-rc).into());
        }
    }
    #[cfg(feature = "verifier")]
    if let Some(s) = maps {
        bpftime_verifier::set_maps(s);
    }
    Ok(())
}

#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn preserve_fs_base(pid: i32, regs: Option<&mut [usize; 27]>) {
    let mut cur = [0usize; 27];
    if let Some(t) = regs.filter(|r| r[21] == 0) {
        if ffi::pt(pid, 12, 0, cur.as_mut_ptr() as usize) && cur[21] != 0 {
            t[21] = cur[21];
        }
    }
}

#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn ptrace_peek_req(req: i32, pid: i32, a: usize) -> i64 {
    let mut w = 0i64;
    if ffi::pt(pid, req, a, &raw mut w as usize) {
        w
    } else {
        -1
    }
}

#[cfg(feature = "cli")]
#[forbid(unsafe_code)]
pub mod cli {
    //! Slim command dispatch for `bpftimetool`, unified with `bpftime` error/help style.
    use super::*;
    use bpftime_runtime::{bpftime_capacity, bpftime_close, is_program};
    use std::ffi::OsString;
    use std::io::Write;

    fn range(v: &OsStr, min: u32, name: &str) -> Result<i32> {
        let s = v.to_string_lossy();
        let n = s.trim_ascii_start().parse::<u32>().ok();
        let ok = n.filter(|n| (min..=i32::MAX as u32).contains(n));
        ok.map(|n| n as i32)
            .ok_or_else(|| format!("invalid {name} '{s}'").into())
    }

    fn usage(p: &str, sub: &str) -> String {
        let c = if cfg!(feature = "cuda") {
            ",run-on-cuda"
        } else {
            ""
        };
        match sub {
            "run" => "Usage: run [--repeat N] [--type JIT|AOT|INTERPRET] ID DATA\n".into(),
            "remove" => "Usage: remove [--prog ID]\n".into(),
            _ => format!("Usage: {p} [-h|--help] {{export,import,load,remove,run{c}}} [ARGS...]\n"),
        }
    }

    pub fn main(#[cfg(feature = "cuda")] cuda: fn(&std::ffi::CStr, &[i32; 7]) -> i32) -> i32 {
        let mut args = std::env::args_os();
        let prog = args.next().unwrap_or_else(|| "bpftimetool".into());
        let (p, rest): (_, Vec<_>) = (prog.to_string_lossy(), args.collect());
        let go = || -> Result<i32> {
            let prog = &*p;
            let mut q: VecDeque<_> = rest.iter().map(OsString::as_os_str).collect();
            let first = q.pop_front().ok_or("a command is required")?;
            if is_help(first.as_bytes()) {
                print!("{}", usage(prog, ""));
                return Ok(0);
            }
            let cmd = first.to_str().unwrap_or_default();
            let ok = matches!(cmd, "export" | "import" | "load" | "remove" | "run")
                || (cfg!(feature = "cuda") && cmd == "run-on-cuda");
            ensure!(ok, "Unknown command: {cmd}");
            let (mut pos, mut prog_fd, mut rep, mut mode) = (Vec::new(), None, None, None);
            while let Some(raw) = q.pop_front() {
                if is_help(raw.as_bytes()) {
                    print!("{}", usage(prog, cmd));
                    return Ok(0);
                }
                let opt = is_option(raw);
                if !opt && (cmd != "run" || pos.len() < 2) {
                    pos.push(raw);
                    continue;
                }
                let long = raw.as_bytes().starts_with(b"--");
                let k = if long { split_long(raw, &mut q) } else { raw };
                let mut val = || q.pop_front_if(|a| !is_option(a)).ok_or("Too few arguments");
                match (cmd, opt, k.to_str().unwrap_or_default()) {
                    ("remove", true, "--prog") if prog_fd.is_none() => {
                        prog_fd = Some(range(val()?, 0, "prog")?);
                    }
                    ("run", true, "--repeat") | ("run", false, "repeat") if rep.is_none() => {
                        rep = Some(range(val()?, 1, "repeat")?);
                    }
                    ("run", true, "--type") | ("run", false, "type") if mode.is_none() => {
                        mode = Some(val()?.to_string_lossy());
                    }
                    _ => return Err(format!("Unknown argument: {}", raw.to_string_lossy()).into()),
                }
            }
            let lvl = bpftime_standalone::bpftime_setup_cli_logging();
            let shm = |cr, f: &dyn Fn() -> Result<()>| -> Result<i32> {
                open_shm(cr)?;
                let Err(e) = f() else { return Ok(0) };
                log(lvl, LOG_ERR, format_args!("{cmd}: {e}"));
                Ok(255)
            };
            match (cmd, pos.as_slice()) {
                ("export", [f]) => shm(false, &|| {
                    shm_json::export(Path::new(*f), |m| log(lvl, LOG_INFO, m))
                }),
                ("import", [f]) => shm(true, &|| shm_json::import_file(f)),
                ("load", [fd, j]) => {
                    let fd = range(fd, 0, "id")?;
                    shm(true, &|| shm_json::import_one(fd, j))
                }
                ("remove", []) => {
                    let Some(fd) = prog_fd else {
                        ffi::shm_ctl(-1);
                        return Ok(0);
                    };
                    open_shm(false)?;
                    let up = |p| {
                        ffi::kill_pid(p, 0) == 0
                            || io::Error::last_os_error().raw_os_error() != Some(3)
                    };
                    ensure!(
                        !ffi::shm_pids(true).into_iter().flatten().any(up),
                        "loader running"
                    );
                    ensure!(is_program(fd), "{fd} is not a program id");
                    bpftime_close(fd);
                    Ok(0)
                }
                ("run", [id, data]) => {
                    let (id, path, n) = (range(id, 0, "id")?, Path::new(*data), rep.unwrap_or(1));
                    let mode = mode.as_deref().unwrap_or("JIT");
                    ensure!(
                        matches!(mode, "JIT" | "AOT" | "INTERPRET"),
                        "invalid run type '{mode}'"
                    );
                    let mut out = io::stdout().lock();
                    write!(out, "Running eBPF program with id {id} and data in file ")?;
                    out.write_all(path.as_os_str().as_bytes())?;
                    writeln!(out, "\nRepeat N: {n} with run type {mode}")?;
                    drop(out);
                    ensure!(!path.is_dir(), "Data in file is a directory");
                    let mut buf = std::fs::read(path).map_err(|_| "Unable to open data in file")?;
                    open_shm(false)?;
                    ensure!(id < bpftime_capacity() as i32, "Invalid id {id} not exist");
                    let miss = format!("Invalid id {id} not a bpf program");
                    let (h, mut w, _) = ffi::snapshot(id, 3, &miss)?;
                    let t0 = std::time::Instant::now();
                    let (ld, ok, val) = ffi::exec(&h, &mut w, &mut buf, id, n, mode);
                    ensure!(ld.is_some(), "AOT instructions not found");
                    ensure!(
                        matches!(ld, Some(0..)),
                        "Failed to load eBPF program in {mode} mode"
                    );
                    ensure!(ok, "Failed to execute eBPF program");
                    let ns = t0.elapsed().as_nanos() / n as u128;
                    println!("Time taken: {ns} ns\nReturn value: {val}");
                    Ok(0)
                }
                #[cfg(feature = "cuda")]
                ("run-on-cuda", [p, vals @ ..]) if matches!(vals.len(), 0 | 1 | 7) => {
                    let mut dims = [1; 7];
                    for (i, v) in vals.iter().enumerate() {
                        dims[i] = range(v, 1, "dimension")?;
                    }
                    open_shm(false)?;
                    Ok(cuda(&std::ffi::CString::new(p.as_bytes())?, &dims))
                }
                _ => Err("Too few or extra arguments".into()),
            }
        };
        go().unwrap_or_else(|e| {
            eprint!("Error: {e}\n{}", usage(&p, ""));
            1
        })
    }
}

#[cfg(all(test, feature = "verifier"))]
mod tests {
    use super::*;
    use bpftime_verifier::{maps, MapDescriptor};
    use std::{env, fs, process};

    #[test]
    fn array_transactions() -> Result<()> {
        let name = format!("bpftime-json-{}", process::id());
        if env::var("BPFTIME_TEST_CHILD").as_deref() != Ok("array_transactions") {
            let st = process::Command::new(env::current_exe()?)
                .args(["--exact", "tests::array_transactions"])
                .env("BPFTIME_TEST_CHILD", "array_transactions")
                .env("BPFTIME_GLOBAL_SHM_NAME", name)
                .env("BPFTIME_SHM_MEMORY_MB", "4")
                .env("BPFTIME_MAX_FD_COUNT", "128")
                .status()?;
            assert!(st.success());
            return Ok(());
        }
        struct Session;
        impl Drop for Session {
            fn drop(&mut self) {
                ffi::shm_ctl(-2);
                ffi::shm_ctl(-1);
            }
        }
        ffi::shm_ctl(4);
        assert!(bpftime_global_shm_is_initialized());
        let _s = Session;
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
    }
}
