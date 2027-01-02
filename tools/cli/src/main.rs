// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), forbid(unsafe_code))]
#![cfg_attr(not(test), deny(clippy::expect_used))]
//! Command-line launcher for `bpftime` (load, start, attach, detach, trace).

use bpftime_runtime::{log_threshold, return_if};
#[cfg(test)]
use bpftime_standalone::LogFile;
use bpftimetool::ffi::{kill_pid, set_signal, spawn_setup};
use bpftimetool::{is_option as option, parse_int as number, *};
use std::collections::{HashSet, VecDeque};
use std::os::unix::prelude::*;
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use std::{env, env::var_os, ffi::*, fs, io, io::Write, mem::DropGuard, path::*};

static MIN_LOG: AtomicI32 = AtomicI32::new(6);
static CHILD: AtomicI32 = AtomicI32::new(0);

// Route launcher diagnostics through the shared standalone logger.
macro_rules! log {
    ($level:expr, $($args:tt)*) => {
        bpftimetool::log(MIN_LOG.load(Relaxed), $level, format_args!($($args)*))
    };
}

#[cfg(frida)]
mod frida;
mod trace;
#[cfg(frida)]
use frida::attach;

type CliResult<T> = std::result::Result<T, String>;
type Exit = CliResult<i32>;
type Vars = Vec<(&'static str, OsString)>;
type Guard = DropGuard<Child, fn(Child)>;

const PIPE: i32 = 13;
// Data-driven `load` option table: (flag, env_var, kind: 0=flag, 1=str, 2=int).
const LOAD_OPTS: &[(&str, &str, u8)] = &[
    ("--no-jit", "BPFTIME_DISABLE_JIT", 0),
    ("--allow-external-maps", "BPFTIME_ALLOW_EXTERNAL_MAPS", 0),
    ("--fuzzy-backtracer", "BPFTIME_FRIDA_FUZZY_BACKTRACER", 0),
    ("--run-with-kernel-verifier", "BPFTIME_RUN_WITH_KERNEL", 0),
    ("--spdlog-level", "SPDLOG_LEVEL", 1),
    ("--bpftime-log-output", "BPFTIME_LOG_OUTPUT", 1),
    ("--bpftime-not-load-pattern", "BPFTIME_NOT_LOAD_PATTERN", 1),
    ("--memory-size", "BPFTIME_SHM_MEMORY_MB", 2),
];

fn dir_entries(dir: &Path) -> impl Iterator<Item = fs::DirEntry> {
    fs::read_dir(dir).into_iter().flatten().flatten()
}

fn proc_ids(dir: impl AsRef<Path>, field: &str) -> impl Iterator<Item = (i32, Vec<u8>)> + '_ {
    dir_entries(dir.as_ref()).filter_map(move |ent| {
        let id = ent.file_name().to_str()?.parse().ok()?;
        Some((id, fs::read(ent.path().join(field)).ok()?))
    })
}

fn exit_code(st: ExitStatus) -> i32 {
    st.code().unwrap_or(128 + st.signal().unwrap_or(0))
}

extern "C" fn forward(sig: i32) {
    if let pid @ 1.. = CHILD.load(Relaxed) {
        _ = kill_pid(pid, sig);
    } else if sig == 15 {
        _ = set_signal(15, false, None);
        kill_pid(std::process::id() as i32, 15);
    }
}

// Resolve paired libraries from the build tree when both exist there, else from `install`.
fn resolve_lib(install: &Path, name: &str) -> CliResult<PathBuf> {
    let suf = env::consts::DLL_SUFFIX;
    let dir = match name {
        "agent-transformer" => "attach/text_segment_transformer",
        _ => name,
    };
    let file = format!("libbpftime-{name}{suf}");
    if let Some(Ok(exe)) = cfg!(target_os = "linux").then(env::current_exe) {
        for base in exe.ancestors().skip(1).take(6) {
            let lib = base.join(dir).join(&file);
            let has = |rel| base.join(format!("{rel}{suf}")).exists();
            let ok = lib.exists() && has("agent/libbpftime-agent");
            if ok && has("syscall-server/libbpftime-syscall-server") {
                log!(LOG_INFO, "Using {name} from build tree: {}", lib.display());
                return Ok(lib);
            }
        }
    }
    let lib = install.join(file);
    return_if!(lib.exists(), Ok(lib));
    Err(format!("Library not found for {name}"))
}

#[cfg(not(frida))]
fn attach(_: i32, _: &Path, _: impl AsRef<OsStr>) -> CliResult<()> {
    Err("This build supports preload and resident refresh only".into())
}

fn spawn_error(cmd: &Command, err: io::Error) -> i32 {
    use io::ErrorKind::*;
    if matches!(err.kind(), WouldBlock | OutOfMemory) {
        log!(LOG_ERR, "fork failed: {err}");
        return 1;
    }
    let bin = cmd.get_program().to_string_lossy();
    log!(LOG_ERR, "exec failed for {bin}: {err}");
    126 + i32::from(err.kind() == NotFound)
}

// Snapshot raw inherited envp on Linux so duplicate keys and non-`=` entries survive.
fn inherited() -> Vec<CString> {
    #[cfg(target_os = "linux")]
    if let Ok(raw) = fs::read("/proc/self/environ") {
        let to_c = |it: &[u8]| (!it.is_empty()).then(|| CString::new(it).ok()).flatten();
        return raw.split(|&ch| ch == 0).filter_map(to_c).collect();
    }
    env::vars_os()
        .filter_map(|(key, val)| CString::new([key.as_bytes(), b"=", val.as_bytes()].concat()).ok())
        .collect()
}

fn merge_env(mut entries: Vec<CString>, vars: &[(&str, OsString)]) -> Vec<CString> {
    for (key, value) in vars {
        let pfx = format!("{key}=");
        let mut next = CString::new([pfx.as_bytes(), value.as_bytes()].concat()).ok();
        if next.is_some() {
            // Keep the first position, replacing that entry and dropping later copies.
            entries.retain_mut(|ent| {
                return_if!(!ent.as_bytes().starts_with(pfx.as_bytes()), true);
                next.take().map(|val| *ent = val).is_some()
            });
            entries.extend(next);
        }
    }
    entries
}

fn child_command(program: &OsStr) -> io::Result<(Command, bool)> {
    let keep = set_signal(PIPE, true, None)?;
    (!keep).then(|| set_signal(PIPE, false, None)).transpose()?;
    Ok((Command::new(program), keep))
}

#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
fn resolve_program(program: &OsStr) -> Option<PathBuf> {
    let is_exec = |path: &Path| {
        fs::metadata(path)
            .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
    };
    let path = Path::new(program);
    if program.as_bytes().contains(&b'/') {
        return is_exec(path).then(|| path.to_path_buf());
    }
    env::split_paths(&env::var_os("PATH")?)
        .filter(|dir| !dir.as_os_str().is_empty())
        .map(|dir| dir.join(program))
        .find(|candidate| is_exec(candidate))
}

fn spawn(cmd: &mut Command) -> io::Result<Guard> {
    let child = cmd.spawn()?;
    CHILD.store(child.id() as i32, Relaxed);
    Ok(DropGuard::new(child, |_| CHILD.store(0, Relaxed)))
}

fn default_install(mut home: OsString) -> PathBuf {
    home.push("/.bpftime");
    home.into()
}

fn usage(sub: &str) -> &'static str {
    match sub {
        "attach" => "Usage: attach [-s] PID\n",
        "detach" => "Usage: detach\n",
        "trace" => "Usage: trace [--pid PID | --pidof COMM] COMMAND...\n",
        "start" => "Usage: start [-s] [--rocm] COMMAND...\n",
        "load" => concat!(
            "Usage: load [--no-jit] [--spdlog-level L] ",
            "[--bpftime-log-output O] [--memory-size MB] COMMAND...\n",
        ),
        _ => "Usage: bpftime [-i DIR] [-v] [-h] {attach,detach,load,start,trace,tool} [ARGS...]\n",
    }
}

#[derive(Default)]
struct Options<'a> {
    sub: &'a str,
    install: Option<PathBuf>,
    pid: Option<i32>,
    comm: &'a OsStr,
    syscall: bool,
    rocm: bool,
    vars: Vars,
    args: VecDeque<&'a OsStr>,
    output: Option<&'static str>,
}

fn parse(input: &[OsString]) -> CliResult<Options<'_>> {
    let (mut opt, mut seen, mut short) = (Options::default(), HashSet::new(), &b""[..]);
    let mut args: VecDeque<_> = input.iter().map(OsString::as_os_str).collect();
    let no_home = var_os("HOME").is_none();
    while let Some(raw) = args.pop_front() {
        let (sub, raw_b, txt) = (opt.sub, raw.as_bytes(), raw.to_string_lossy());
        let unk = || format!("Unknown argument: {txt}");
        let key = if raw_b.starts_with(b"--") {
            split_long(raw, &mut args).to_str().ok_or_else(unk)?
        } else if option(raw) {
            let cur = if short.is_empty() { &raw_b[1..] } else { short };
            let (&ch, rest) = cur.split_first().ok_or_else(unk)?;
            short = rest;
            if !short.is_empty() {
                args.push_front(raw);
            }
            match ch {
                b'h' => "--help",
                b'v' => "--version",
                b's' => "--enable-syscall-trace",
                b'i' => "--install-location",
                _ => return Err(unk()),
            }
        } else if sub.is_empty() {
            opt.sub = match raw.to_str() {
                #[cfg(any(test, frida))]
                Some("attach") => "attach",
                Some(cmd @ ("detach" | "load" | "start" | "trace")) => cmd,
                _ => return Err(format!("Unknown command: {txt}")),
            };
            continue;
        } else if sub == "attach" {
            let dup = format!("Too many arguments: '{txt}'");
            return_if!(opt.pid.is_some(), Err(dup));
            opt.pid = Some(number(raw)?);
            continue;
        } else {
            args.push_front(raw);
            break;
        };
        if key == "--help" || (key == "--version" && !raw_b.starts_with(b"--version=")) {
            opt.output = Some(if key == "--help" { usage(sub) } else { "1.0\n" });
            return Ok(opt);
        }
        return_if!(!seen.insert(key), Err(format!("Duplicate argument: {key}")));
        let (end, mut val) = (args.is_empty(), || args.pop_front_if(|it| !option(it)));
        let mut req = || val().ok_or_else(|| format!("Too few arguments for '{key}'"));
        match (sub, key) {
            ("load", _) => {
                let &(_, env_k, kind) = LOAD_OPTS.iter().find(|it| it.0 == key).ok_or_else(unk)?;
                let env_v = match kind {
                    0 => "true".into(),
                    1 => req()?.into(),
                    _ => number(req()?)?.to_string().into(),
                };
                opt.vars.push((env_k, env_v));
            }
            ("", "--install-location") if no_home || end => opt.install = Some(req()?.into()),
            ("", "--install-location") => opt.install = val().map(Into::into),
            ("start" | "attach", "--enable-syscall-trace") => opt.syscall = true,
            ("start", "--rocm") => opt.rocm = true,
            ("trace", "--pid") => opt.pid = val().map(number).transpose()?,
            ("trace", "--pidof") => opt.comm = val().unwrap_or_default(),
            _ => return Err(unk()),
        }
    }
    Ok(Options { args, ..opt })
}

fn run(mut opt: Options<'_>, had_input: bool) -> Exit {
    let sub = opt.sub;
    // Apply any `--spdlog-level` override to launcher logs without mutating parent env.
    let mut lvl = bpftime_standalone::bpftime_setup_cli_logging();
    if let Some((_, val)) = opt.vars.iter().find(|it| lvl < 6 && it.0 == "SPDLOG_LEVEL") {
        let con = var_os("BPFTIME_LOG_OUTPUT").as_deref() == Some(OsStr::new("console"));
        lvl = log_threshold::<true>(val.as_bytes(), con);
    }
    MIN_LOG.store(lvl, Relaxed);
    if let Some(txt) = opt.output {
        _ = io::stdout().write_all(txt.as_bytes());
        return Ok(0);
    }
    let err = match (sub, opt.pid, opt.args.is_empty()) {
        ("attach", None, _) => "PID: missing argument",
        ("detach", _, false) => "Extra arguments",
        _ if opt.rocm && opt.syscall => "--rocm and --enable-syscall-trace conflict",
        _ if opt.rocm && !cfg!(feature = "rocm") => "--rocm needs BPFTIME_ENABLE_ROCM_ATTACH=ON",
        _ => "",
    };
    return_if!(!err.is_empty(), Err(err.into()));
    let home = var_os("HOME").map(default_install);
    let install = opt.install.or(home).ok_or("-i: required")?;
    let lib = |nm| resolve_lib(&install, nm);
    let mut pid = opt.pid.unwrap_or(-1);
    let (path, arg) = match sub {
        "" if had_input => return Ok(0),
        "" => Default::default(),
        "detach" => return Ok(trace::detach(&lib("agent")?)),
        "load" => (lib("syscall-server")?, PathBuf::new()),
        "trace" => {
            pid = trace::target(pid, opt.comm)?;
            (lib("syscall-server")?, lib("agent")?)
        }
        _ if opt.syscall => (lib("agent-transformer")?, lib("agent")?),
        _ => (lib("agent")?, PathBuf::new()),
    };
    return_if!(sub == "attach", attach(pid, &path, &arg).map(|_| 0));
    let Some(prog) = opt.args.pop_front() else {
        _ = io::stderr().write_all(usage(sub).as_bytes());
        return Ok(1);
    };
    let (mut cmd, keep) = child_command(prog).map_err(|err| format!("SIGPIPE: {err}"))?;
    cmd.args(opt.args);
    return_if!(sub == "trace", trace::run(pid, keep, &arg, path, cmd));
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let _cuda_ptx_dir = (sub == "start"
        && env::var_os("BPFTIME_CUDA_LATE_PTX_DIR").is_none()
        && env::var_os("BPFTIME_CUDA_DISABLE_CUOBJDUMP").as_deref() != Some(OsStr::new("1")))
    .then(|| resolve_program(prog).and_then(|exe| trace::cuda::extract_executable(&exe)))
    .flatten()
    .inspect(|dir| {
        opt.vars
            .push(("BPFTIME_CUDA_LATE_PTX_DIR", dir.as_os_str().to_owned()))
    });
    #[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
    if sub == "load" {
        if let Some(srv) = frida::static_loader::images(&cmd, &path) {
            return Ok(frida::static_loader::run(cmd, keep, srv, opt.vars));
        }
    }
    if opt.rocm {
        let abs = std::path::absolute(&path).map_err(|err| err.to_string())?;
        let bad = abs.as_os_str().as_bytes().contains(&b':');
        return_if!(bad, Err("ROCm path cannot contain ':'".into()));
        let mut libs = var_os("ROCP_TOOL_LIBRARIES").unwrap_or_default();
        if !libs.is_empty() && !libs.as_bytes().ends_with(b":") {
            libs.push(":");
        }
        if !env::split_paths(&libs).any(|ent| ent == abs) {
            libs.push(abs);
            libs.push(":");
        }
        opt.vars.push(("ROCP_TOOL_LIBRARIES", libs));
        opt.vars.push(("BPFTIME_ROCM_ATTACH", "1".into()));
    } else {
        opt.vars.push(("LD_PRELOAD", path.into()));
        opt.vars.push(("AGENT_SO", arg.into()));
    }
    let env = merge_env(inherited(), &opt.vars);
    spawn_setup(&mut cmd, env, keep, u8::from(sub == "start"));
    let st = match spawn(&mut cmd) {
        Ok(mut child) => child.wait().map_err(|err| format!("wait: {err}"))?,
        Err(err) => return Ok(spawn_error(&cmd, err)),
    };
    match (st.signal(), st.code()) {
        (Some(sig), _) => log!(LOG_ERR, "Program exited by signal {sig}"),
        (_, Some(code)) if code != 0 => log!(LOG_ERR, "Program exited abnormally, code={code}"),
        _ => {}
    }
    Ok(exit_code(st))
}

fn main() {
    let mut raw = env::args_os();
    let prog = raw.next().unwrap_or_else(|| "bpftime".into());
    let args: Vec<_> = raw.collect();
    let first = args.first().and_then(|arg| arg.to_str());
    #[cfg(feature = "verifier")]
    if first == Some("verify") {
        std::process::exit(bpftimetool::verify::run(&args[1..]));
    }
    if first == Some("cuda-patch") {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        std::process::exit(bpftimetool::cuda_patch::main());
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            eprintln!("cuda-patch requires the cuda feature");
            std::process::exit(1);
        }
    }
    let alias = Path::new(&prog).file_stem() == Some(OsStr::new("bpftimetool"));
    let tools = ["export", "import", "remove", "run", "run-on-cuda", "tool"];
    if alias || first.is_some_and(|sub| tools.contains(&sub)) {
        let rest = &args[usize::from(first == Some("tool"))..];
        std::process::exit(bpftimetool::run_tool(&prog, rest));
    }
    let tstp = if cfg!(target_os = "macos") { 18 } else { 20 };
    for sig in [2, 15, tstp] {
        let _ = set_signal(sig, false, Some(forward));
    }
    let res = parse(&args).and_then(|opt| run(opt, !args.is_empty()));
    std::process::exit(res.unwrap_or_else(|err| {
        log!(LOG_ERR, "{err}");
        eprint!("Error: {err}\n{}", usage(""));
        1
    }));
}

#[cfg(test)]
mod tests;
