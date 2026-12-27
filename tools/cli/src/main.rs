// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), forbid(unsafe_code))]
//! Command-line launcher for `bpftime` (load, start, attach, detach, trace).

use bpftime_runtime::{log_threshold, return_if};
#[cfg(test)]
use bpftime_standalone::LogFile;
use bpftimetool::ffi::{kill_pid, set_signal, spawn_setup};
use bpftimetool::{
    is_help, is_option as option, parse_int as number, split_long, LOG_ERR, LOG_INFO, LOG_WARN,
};
use std::collections::{HashSet, VecDeque};
use std::env::{self, var_os};
use std::io::{self, Write};
use std::os::unix::prelude::*;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use std::{ffi::*, fs};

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
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
use frida::static_loader;

#[cfg(test)]
fn configured(v: Option<OsString>, d: impl Into<OsString>) -> OsString {
    v.filter(|t| !t.is_empty()).unwrap_or_else(|| d.into())
}

type CliResult<T> = Result<T, String>;
type Exit = CliResult<i32>;
type Vars = Vec<(&'static str, OsString)>;

const PIPE: i32 = 13;
const SIG_IGN: usize = 1;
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

fn proc_ids(dir: impl AsRef<Path>, field: &str) -> impl Iterator<Item = (i32, Vec<u8>)> + '_ {
    let f = move |e: fs::DirEntry| {
        let id = e.file_name().to_str()?.parse().ok()?;
        Some((id, fs::read(e.path().join(field)).ok()?))
    };
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(f)
}

fn exit_code(s: ExitStatus) -> i32 {
    s.code().unwrap_or(128 + s.signal().unwrap_or(0))
}

extern "C" fn forward(sig: i32) {
    match CHILD.load(Relaxed) {
        pid if pid > 0 => _ = kill_pid(pid, sig),
        _ if sig == 15 => {
            _ = set_signal(15, 0);
            kill_pid(std::process::id() as i32, 15);
        }
        _ => {}
    }
}

// Resolve paired libraries from the build tree when both exist there, else from `install`.
fn resolve_lib(install: &Path, name: &str) -> CliResult<PathBuf> {
    let suf = env::consts::DLL_SUFFIX;
    let dir = if name == "agent-transformer" {
        "attach/text_segment_transformer"
    } else {
        name
    };
    let file = format!("libbpftime-{name}{suf}");
    if cfg!(target_os = "linux") {
        if let Ok(exe) = env::current_exe() {
            for b in exe.ancestors().skip(1).take(6) {
                let p = b.join(dir).join(&file);
                let has = |r| b.join(format!("{r}{suf}")).exists();
                let both = has("agent/libbpftime-agent")
                    && has("syscall-server/libbpftime-syscall-server");
                if both && p.exists() {
                    log!(LOG_INFO, "Using {name} from build tree: {}", p.display());
                    return Ok(p);
                }
            }
        }
    }
    let p = install.join(file);
    p.exists()
        .then_some(p)
        .ok_or_else(|| format!("Library not found for {name}"))
}

#[cfg(not(frida))]
fn attach(_: i32, _: &Path, _: &OsStr) -> CliResult<()> {
    Err("This build supports preload and resident refresh only".into())
}

fn spawn_error(cmd: &Command, err: io::Error) -> i32 {
    let k = err.kind();
    if matches!(k, io::ErrorKind::WouldBlock | io::ErrorKind::OutOfMemory) {
        log!(LOG_ERR, "fork failed: {err}");
        return 1;
    }
    let p = cmd.get_program().to_string_lossy();
    log!(LOG_ERR, "exec failed for {p}: {err}");
    if k == io::ErrorKind::NotFound {
        127
    } else {
        126
    }
}

// Snapshot raw inherited envp on Linux so duplicate keys and non-`=` entries survive.
fn inherited() -> Vec<CString> {
    #[cfg(target_os = "linux")]
    if let Ok(raw) = fs::read("/proc/self/environ") {
        let f = |i: &[u8]| (!i.is_empty()).then(|| CString::new(i).ok()).flatten();
        return raw.split(|&b| b == 0).filter_map(f).collect();
    }
    let f = |(k, v): (OsString, OsString)| {
        CString::new([k.as_bytes(), b"=", v.as_bytes()].concat()).ok()
    };
    env::vars_os().filter_map(f).collect()
}

fn merge_env(mut entries: Vec<CString>, vars: &[(&str, OsString)]) -> Vec<CString> {
    for (key, value) in vars {
        let pfx = format!("{key}=");
        let mut next = Some(CString::new([pfx.as_bytes(), value.as_bytes()].concat()).unwrap());
        // Keep the first position, replacing that entry and dropping later copies.
        let keep = |e: &mut CString| {
            !e.as_bytes().starts_with(pfx.as_bytes())
                || next.take().inspect(|v| *e = v.clone()).is_some()
        };
        entries.retain_mut(keep);
        entries.extend(next);
    }
    entries
}

fn child_command(program: &OsStr) -> io::Result<(Command, bool)> {
    let keep = set_signal(PIPE, SIG_IGN)? == SIG_IGN;
    if !keep {
        set_signal(PIPE, 0)?;
    }
    Ok((Command::new(program), keep))
}

fn child_env(cmd: &mut Command, keep_pipe: bool, entries: Vec<CString>, vars: &[(&str, OsString)]) {
    spawn_setup(cmd, keep_pipe, merge_env(entries, vars), false, false);
}

struct Forwarding;
impl Drop for Forwarding {
    fn drop(&mut self) {
        CHILD.store(0, Relaxed);
    }
}

fn spawn(cmd: &mut Command) -> io::Result<(Child, Forwarding)> {
    let c = cmd.spawn()?;
    CHILD.store(c.id() as i32, Relaxed);
    Ok((c, Forwarding))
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
    let (mut o, mut seen, mut sh) = (Options::default(), HashSet::new(), &b""[..]);
    let mut args: VecDeque<_> = input.iter().map(OsString::as_os_str).collect();
    let emit = |output| {
        Ok(Options {
            output: Some(output),
            ..Default::default()
        })
    };
    while let Some(raw) = args.pop_front() {
        let (sub, b, txt) = (o.sub, raw.as_bytes(), raw.to_string_lossy());
        let unk = || format!("Unknown argument: {txt}");
        let key = if is_help(b) {
            return emit(usage(sub));
        } else if b == b"--version" {
            return emit("1.0\n");
        } else if b.starts_with(b"--") {
            split_long(raw, &mut args).to_str().ok_or_else(unk)?
        } else if option(raw) {
            if sh.is_empty() {
                sh = &b[1..];
            }
            let &c = sh.split_off_first().ok_or_else(unk)?;
            if !sh.is_empty() {
                args.push_front(raw);
            }
            match c {
                b'h' => return emit(usage(sub)),
                b'v' => return emit("1.0\n"),
                b's' => "--enable-syscall-trace",
                b'i' => "--install-location",
                _ => return Err(unk()),
            }
        } else if sub.is_empty() {
            o.sub = match raw.to_str() {
                #[cfg(any(test, frida))]
                Some("attach") => "attach",
                Some(c @ ("detach" | "load" | "start" | "trace")) => c,
                _ => return Err(format!("Unknown command: {txt}")),
            };
            continue;
        } else if sub == "attach" {
            return_if!(o.pid.is_some(), Err(format!("Too many arguments: '{txt}'")));
            o.pid = Some(number(raw)?);
            continue;
        } else {
            args.push_front(raw);
            break;
        };
        return_if!(!seen.insert(key), Err(format!("Duplicate argument: {key}")));
        let (end, mut val) = (args.is_empty(), || args.pop_front_if(|a| !option(a)));
        let mut req = || val().ok_or_else(|| format!("Too few arguments for '{key}'"));
        match (sub, key) {
            ("load", _) => {
                let &(_, k, kind) = LOAD_OPTS.iter().find(|r| r.0 == key).ok_or_else(unk)?;
                let v: OsString = match kind {
                    0 => "true".into(),
                    1 => req()?.into(),
                    _ => number(req()?)?.to_string().into(),
                };
                o.vars.push((k, v));
            }
            ("", "--install-location") if var_os("HOME").is_none() => {
                o.install = Some(req()?.into())
            }
            ("", "--install-location") if end => return Err(format!("Too few arguments: {key}")),
            ("", "--install-location") => o.install = val().map(Into::into),
            ("start" | "attach", "--enable-syscall-trace") => o.syscall = true,
            ("start", "--rocm") => o.rocm = true,
            ("trace", "--pid") => o.pid = val().map(number).transpose()?,
            ("trace", "--pidof") => o.comm = val().unwrap_or_default(),
            _ => return Err(unk()),
        }
    }
    Ok(Options { args, ..o })
}

fn run(mut o: Options<'_>, had_input: bool) -> Exit {
    let sub = o.sub;
    // Apply any `--spdlog-level` override to launcher logs without mutating parent env.
    let mut lvl = bpftime_standalone::bpftime_setup_cli_logging();
    if lvl < 6 {
        if let Some((_, val)) = o.vars.iter().find(|(k, _)| *k == "SPDLOG_LEVEL") {
            let con = var_os("BPFTIME_LOG_OUTPUT").as_deref() == Some(OsStr::new("console"));
            lvl = log_threshold::<true>(val.as_bytes(), con);
        }
    }
    MIN_LOG.store(lvl, Relaxed);
    if let Some(t) = o.output {
        _ = io::stdout().write_all(t.as_bytes());
        return Ok(0);
    }
    return_if!(
        sub == "attach" && o.pid.is_none(),
        Err("PID: missing argument".into())
    );
    return_if!(
        sub == "detach" && !o.args.is_empty(),
        Err("Extra arguments".into())
    );
    let home = var_os("HOME").map(default_install);
    let install = o.install.or(home).ok_or("-i: required")?;
    let lib = |n| resolve_lib(&install, n);
    let mut pid = o.pid.unwrap_or(-1);
    let (path, arg) = match sub {
        "" if had_input => return Ok(0),
        "" => Default::default(),
        "detach" => return Ok(trace::detach(&lib("agent")?)),
        "load" => (lib("syscall-server")?, PathBuf::new()),
        "trace" => {
            pid = trace::target(pid, o.comm)?;
            (lib("syscall-server")?, lib("agent")?)
        }
        _ if o.rocm && o.syscall => return Err("--rocm and --enable-syscall-trace conflict".into()),
        _ if o.rocm && !cfg!(rocm) => {
            return Err("--rocm needs BPFTIME_ENABLE_ROCM_ATTACH=ON".into())
        }
        _ if o.syscall => (lib("agent-transformer")?, lib("agent")?),
        _ => (lib("agent")?, PathBuf::new()),
    };
    let a = arg.as_os_str();
    return_if!(sub == "attach", attach(pid, &path, a).map(|_| 0));
    let Some(prog) = o.args.pop_front() else {
        _ = io::stderr().write_all(usage(sub).as_bytes());
        return Ok(1);
    };
    let (mut cmd, keep) = child_command(prog).map_err(|e| format!("SIGPIPE: {e}"))?;
    cmd.args(o.args);
    return_if!(sub == "trace", trace::run(pid, keep, &arg, path, cmd));
    #[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
    if sub == "load" {
        if let Some(srv) = static_loader::images(&cmd, &path) {
            return Ok(static_loader::run(cmd, keep, srv, o.vars));
        }
    }
    if o.rocm {
        let abs = std::path::absolute(&path).map_err(|e| e.to_string())?;
        let has_colon = abs.as_os_str().as_bytes().contains(&b':');
        return_if!(has_colon, Err("ROCm path cannot contain ':'".into()));
        let mut libs = var_os("ROCP_TOOL_LIBRARIES").unwrap_or_default();
        if !libs.is_empty() && !libs.as_bytes().ends_with(b":") {
            libs.push(":");
        }
        if !env::split_paths(&libs).any(|e| e == abs) {
            libs.push(abs);
            libs.push(":");
        }
        o.vars.push(("ROCP_TOOL_LIBRARIES", libs));
        o.vars.push(("BPFTIME_ROCM_ATTACH", "1".into()));
    } else {
        o.vars.push(("LD_PRELOAD", path.into()));
        o.vars.push(("AGENT_SO", arg.into()));
    }
    spawn_setup(
        &mut cmd,
        keep,
        merge_env(inherited(), &o.vars),
        false,
        sub == "start",
    );
    let st = match spawn(&mut cmd) {
        Ok((mut child, _g)) => child.wait().map_err(|e| format!("wait: {e}"))?,
        Err(err) => return Ok(spawn_error(&cmd, err)),
    };
    match (st.signal(), st.code()) {
        (Some(s), _) => log!(LOG_ERR, "Program exited by signal {s}"),
        (_, Some(c)) if c != 0 => log!(LOG_ERR, "Program exited abnormally, code={c}"),
        _ => {}
    }
    Ok(exit_code(st))
}

fn main() {
    let mut raw = env::args_os();
    let prog = raw.next().unwrap_or_else(|| "bpftime".into());
    let args: Vec<_> = raw.collect();
    let first = args.first().and_then(|a| a.to_str());
    let is_tool = matches!(
        first,
        Some("export" | "import" | "remove" | "run" | "run-on-cuda" | "tool")
    ) || Path::new(&prog).file_stem() == Some(OsStr::new("bpftimetool"));
    if is_tool {
        let rest = &args[usize::from(first == Some("tool"))..];
        let lvl = bpftime_standalone::bpftime_setup_cli_logging();
        #[cfg(feature = "cuda")]
        let code =
            bpftimetool::cli::main(&prog, rest, lvl, bpftime_nv_attach_impl::bpftime_cuda_run);
        #[cfg(not(feature = "cuda"))]
        let code = bpftimetool::cli::main(&prog, rest, lvl);
        std::process::exit(code);
    }
    for sig in [2, 15, if cfg!(target_os = "macos") { 18 } else { 20 }] {
        _ = set_signal(sig, forward as *const () as usize);
    }
    let res = parse(&args).and_then(|o| run(o, !args.is_empty()));
    std::process::exit(res.unwrap_or_else(|e| {
        log!(LOG_ERR, "{e}");
        eprint!("Error: {e}\n{}", usage(""));
        1
    }));
}

#[cfg(test)]
mod tests;
