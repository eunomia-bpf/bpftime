// SPDX-License-Identifier: MIT
use bpftime_runtime::{log_threshold, return_if, LOG_LEVELS};
use bpftime_standalone::LogFile;
use std::sync::{Mutex, OnceLock};
use std::{
    collections::{HashSet, VecDeque},
    env::{self, var_os},
    ffi::*,
    fs,
    io::{self, Write},
    os::unix::prelude::*,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus},
    sync::atomic::{AtomicI32, Ordering::Relaxed},
};

static FILE: Mutex<Option<LogFile>> = Mutex::new(None);
static LEVEL: OnceLock<OsString> = OnceLock::new();

fn configured(value: Option<OsString>, default: impl Into<OsString>) -> OsString {
    value
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.into())
}

fn output() -> OsString {
    let default = option_env!("DEFAULT_LOGGER_OUTPUT_PATH").unwrap_or_default();
    configured(var_os("BPFTIME_LOG_OUTPUT"), default)
}

macro_rules! log {
    ($level:literal, $($arg:tt)*) => {
        emit($level, format_args!($($arg)*))
    };
}
fn emit(level: &str, msg: impl std::fmt::Display) {
    let spec = LEVEL.get().map_or(&[][..], |s| s.as_bytes());
    let console = output() == "console";
    let minimum = log_threshold::<true>(spec, console);
    return_if!(!LOG_LEVELS[minimum as usize..].contains(&level));
    let line = format_args!("[{level}] {msg}\n");
    if console {
        let _ = io::stderr().write_fmt(line);
    } else {
        let mut slot = FILE.lock().unwrap_or_else(|e| e.into_inner());
        slot.take_if(|out| out.write_file(line.to_string().as_bytes()).is_none());
    }
}

#[cfg(frida)]
mod frida;
#[cfg(frida)]
use frida::attach;
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
use frida::static_loader;
mod trace;

type CliResult<T> = Result<T, String>;
type Exit = CliResult<i32>;
type Vars = Vec<(&'static str, OsString)>;
static CHILD: AtomicI32 = AtomicI32::new(0);

fn proc_ids(dir: impl AsRef<Path>, field: &str) -> impl Iterator<Item = (i32, Vec<u8>)> + '_ {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    entries.filter_map(move |e| {
        let id = e.file_name().to_str()?.parse().ok()?;
        Some((id, fs::read(e.path().join(field)).ok()?))
    })
}

const INT: i32 = 2;
const PIPE: i32 = 13;
const SIG_IGN: usize = 1;
const TERM: i32 = 15;
const TSTP: i32 = if cfg!(target_os = "macos") { 18 } else { 20 };

type EnvPtr = *mut *mut c_char;

#[allow(unsafe_code)]
unsafe extern "C" {
    #[cfg(target_os = "macos")]
    #[link_name = "_NSGetEnviron"]
    safe fn env_slot() -> *mut EnvPtr;
    #[cfg(target_os = "linux")]
    static mut environ: EnvPtr;
    fn signal(sig: i32, handler: usize) -> usize;
    safe fn kill(pid: i32, sig: i32) -> i32;
    safe fn raise(sig: i32) -> i32;
}

#[allow(unsafe_code)]
fn handle(signals: &[i32], handler: Option<extern "C" fn(i32)>) {
    for &sig in signals {
        unsafe { signal(sig, handler.map_or(0, |f| f as *const () as usize)) };
    }
}

extern "C" fn forward(sig: i32) {
    let pid = CHILD.load(Relaxed);
    if pid > 0 {
        kill(pid, sig);
    } else if sig == TERM {
        handle(&[TERM], None);
        raise(TERM);
    }
}

fn libraries(install: PathBuf) -> impl Fn(&str) -> CliResult<PathBuf> {
    let file = |n: &str| format!("libbpftime-{n}{}", env::consts::DLL_SUFFIX);
    // Resolve both libraries against the same build tree for paired launches.
    let exe = env::current_exe().unwrap_or_default();
    let built = |root: &&Path| {
        let has = |n: &str| root.join(n).join(file(n)).exists();
        cfg!(target_os = "linux") && has("agent") && has("syscall-server")
    };
    let mut roots = exe.ancestors().skip(1).take(6);
    let root = roots.find(built).map(Path::to_owned);

    move |name| {
        let filename = file(name);
        if let Some(root) = &root {
            let dir = match name {
                "agent-transformer" => "attach/text_segment_transformer",
                _ => name,
            };
            let path = root.join(dir).join(&filename);
            if path.exists() {
                log!("info", "Using {name} from build tree: {}", path.display());
                return Ok(path);
            }
        }
        let path = install.join(filename);
        return_if!(path.exists(), Ok(path));
        Err(format!("Library not found for {name}: {}", path.display()))
    }
}

#[cfg(not(frida))]
fn attach(_: i32, _: &Path, _: &OsStr) -> CliResult<()> {
    Err("This build supports preload and resident refresh only".into())
}

fn spawn_error(cmd: &Command, e: io::Error) -> i32 {
    use io::ErrorKind::{NotFound, OutOfMemory, WouldBlock};
    if matches!(e.kind(), WouldBlock | OutOfMemory) {
        log!("error", "fork failed: {e}");
        return 1;
    }
    let name = cmd.get_program().to_string_lossy();
    log!("error", "exec failed for {name}: {e}");
    return_if!(e.kind() == NotFound, 127);
    126
}

#[cfg(target_os = "linux")]
fn env_slot() -> *mut EnvPtr {
    &raw mut environ
}

#[allow(unsafe_code)]
fn inherited() -> Vec<CString> {
    // Snapshot before starting any worker threads. Even entries without '=' survive.
    unsafe {
        let mut p = *env_slot();
        let mut entries = Vec::new();
        while let Some(&entry) = p.as_ref().filter(|s| !s.is_null()) {
            entries.push(CStr::from_ptr(entry).to_owned());
            p = p.add(1);
        }
        entries
    }
}

#[allow(unsafe_code)]
fn child_command(exe: &OsStr) -> io::Result<Command> {
    let mut cmd = Command::new(exe);
    // Command resets SIGPIPE before pre_exec. Preserve an inherited SIG_IGN.
    let set = |handler| match unsafe { signal(PIPE, handler) } {
        usize::MAX => Err(io::Error::last_os_error()),
        old => Ok(old),
    };
    let saved = set(SIG_IGN)?;
    set(saved)?;
    if saved == SIG_IGN {
        unsafe { cmd.pre_exec(move || set(SIG_IGN).map(drop)) };
    }
    Ok(cmd)
}

fn preload(path: PathBuf, arg: PathBuf) -> [(&'static str, OsString); 2] {
    [("LD_PRELOAD", path.into()), ("AGENT_SO", arg.into())]
}

#[allow(unsafe_code)]
fn child_env(cmd: &mut Command, mut entries: Vec<CString>, vars: &[(&str, OsString)]) -> usize {
    for (key, value) in vars {
        let prefix = format!("{key}=");
        let pair = CString::new([prefix.as_bytes(), value.as_bytes()].concat()).unwrap();
        // Keep the first position, replacing that entry and dropping later copies.
        let mut replacement = Some(pair);
        entries.retain_mut(|e| {
            !e.as_bytes().starts_with(prefix.as_bytes())
                || replacement.take().map(|v| *e = v).is_some()
        });
        entries.extend(replacement);
    }
    let len = entries.len();
    let mut envp: Vec<_> = entries.iter().map(|e| e.as_ptr() as usize).collect();
    envp.push(0);
    // Only the child changes environ. Keep both allocations live through execvp.
    unsafe {
        cmd.pre_exec(move || {
            let _keep_alive = &entries;
            *env_slot() = envp.as_mut_ptr().cast();
            Ok(())
        });
    }
    len
}

fn clear_forwarding() {
    CHILD.store(0, Relaxed);
}

struct Forwarding;
impl Drop for Forwarding {
    fn drop(&mut self) {
        clear_forwarding();
    }
}

fn spawn(cmd: &mut Command) -> io::Result<(Child, Forwarding)> {
    let child = cmd.spawn()?;
    CHILD.store(child.id() as i32, Relaxed);
    Ok((child, Forwarding))
}

fn exit_code(status: ExitStatus) -> i32 {
    status.code().unwrap_or(128 + status.signal().unwrap_or(0))
}

fn run(mut cmd: Command, vars: Vars) -> Exit {
    child_env(&mut cmd, inherited(), &vars);
    // Drop the forwarding guard as soon as wait returns, before reporting the status.
    let status = match spawn(&mut cmd) {
        Ok((mut child, _forward)) => child.wait().map_err(|e| format!("wait: {e}"))?,
        Err(e) => return Ok(spawn_error(&cmd, e)),
    };
    match (status.signal(), status.code()) {
        (Some(sig), _) => log!("error", "Program exited by signal {sig}"),
        (_, Some(code)) if code != 0 => log!("error", "Program exited abnormally, code={code}"),
        _ => (),
    }
    Ok(exit_code(status))
}

fn default_install(mut home: OsString) -> PathBuf {
    home.push("/.bpftime");
    home.into()
}

const LOAD: &[(&str, &str, bool, &str)] = &[
    ("--no-jit", "BPFTIME_DISABLE_JIT", false, "disable JIT and use interpreter"),
    ("--spdlog-level", "SPDLOG_LEVEL", true, "control the log level dynamically. Available levels: trace, debug, info, warn, err, critical, off."),
    ("--bpftime-log-output", "BPFTIME_LOG_OUTPUT", true, "control the log output destination, for example 'console' or a file path."),
    ("--allow-external-maps", "BPFTIME_ALLOW_EXTERNAL_MAPS", false, "allow loading unsupported external maps with the bpftime syscall-server library."),
    ("--fuzzy-backtracer", "BPFTIME_FRIDA_FUZZY_BACKTRACER", false, "Use Frida's fuzzy backtracer for user stack collection; accurate unwinding remains the default."),
    ("--memory-size", "BPFTIME_SHM_MEMORY_MB", true, "set the shared memory size for bpftime maps in MB."),
    ("--run-with-kernel-verifier", "BPFTIME_RUN_WITH_KERNEL", false, "load the eBPF application with the kernel eBPF loader and kernel verifier."),
    ("--bpftime-not-load-pattern", "BPFTIME_NOT_LOAD_PATTERN", true, "a regular expression used with BPFTIME_RUN_WITH_KERNEL to skip loading unsupported programs into the kernel."),
];

const COMMANDS: &[(&str, &str)] = &[
    #[cfg(any(test, frida))]
    ("attach", "Inject bpftime-agent to a certain pid"),
    ("detach", "Detach all attached agents"),
    ("load", "Start an application with bpftime-server injected"),
    ("start", "Start an application with bpftime-agent injected"),
    (
        "trace",
        "Run a loader with bpftime-server injected, then attach bpftime-agent to a running process",
    ),
];

fn usage(sub: &str) -> OsString {
    let flags = "[--help] [--version]";
    let width = match sub {
        "" => 24,
        "detach" | "trace" => 15,
        _ => 28,
    };
    let mut common = format!(
        "\n\nOptional arguments:
  {:width$}shows help message and exits\x20
  {:width$}prints version information and exits \n",
        "-h, --help", "-v, --version"
    );
    if sub.is_empty() {
        let mut text = OsString::from("Usage: ");
        text.extend(env::args_os().take(1));
        let names: Vec<_> = COMMANDS.iter().map(|row| row.0).collect();
        let names = names.join(",");
        text.push(format!(
            " {flags} --install-location VAR {{{names}}}\
            {common}  -i, --install-location  Installing location of bpftime "
        ));
        if let Some(home) = var_os("HOME") {
            text.push("[nargs=0..1] [default: \"");
            text.push(default_install(home));
            text.push("\"]");
        } else {
            text.push("[required]")
        }
        text.push("\n\nSubcommands:\n");
        for &(name, desc) in COMMANDS {
            text.push(format!("  {name:23}{desc}\n"))
        }
        return text;
    }
    let desc = COMMANDS.iter().find(|row| row.0 == sub).unwrap().1;
    let syscall = "  -s, --enable-syscall-trace  Whether to enable syscall trace \n";
    let position = "\n\nPositional arguments:\n  ";
    let command = "COMMAND                     Command to run [nargs: 0 or more] ";
    let more = "\nFor more information and options, please see https://eunomia.dev/bpftime\n\n";
    let mut intro = format!("Usage: {sub} {flags}");
    match sub {
        "attach" => format!("{intro} [--enable-syscall-trace] PID\n\n{desc}\
            {position}PID                         {common}{syscall}{more}"),
        "detach" => format!("{intro}\n\n{desc}{common}{more}"),
        "trace" => format!("{intro} [--pid VAR] [--pidof VAR] COMMAND\n\n{desc}\
            {position}COMMAND        Loader command to run (will be injected with bpftime-server) [nargs: 0 or more] \
            {common}  --pid          Target PID to attach bpftime-agent [nargs=0..1] [default: -1]
  --pidof        Resolve PID by /proc/<pid>/comm name (Linux only); must match exactly and be unique [nargs=0..1] [default: \"\"]\n"),
        "start" => format!("{intro} [--enable-syscall-trace] [--rocm] COMMAND\n\n{desc}\
            {position}{command}{common}{syscall}  --rocm                      Load bpftime-agent as a ROCprofiler SDK tool for ROCm kernel interception \n{more}"),
        _ => {
            use std::fmt::Write;
            for &(key, var, value, doc) in LOAD {
                let suffix = if value { " VAR" } else { "" };
                write!(intro, " [{key}{suffix}]").unwrap();
                write!(common, "  {key:28}").unwrap();
                if key != "--fuzzy-backtracer" {
                    write!(common, "Same as {var}, ").unwrap();
                }
                writeln!(common, "{doc} ").unwrap();
            }
            format!("{intro} COMMAND\n\n{desc}{position}{command}{common}{more}")
        }
    }.into()
}

fn number(value: &OsStr) -> Exit {
    let s = value.to_string_lossy();
    let (radix, kind, digits) = match s.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16, "hexadecimal", &s[2..]),
        [b'0', b'b' | b'B', ..] => (2, "binary", &s[2..]),
        [b'0', ..] => (8, "octal", s.as_ref()),
        _ => (10, "decimal integer", s.as_ref()),
    };
    let invalid = |reason| format!("Failed to parse '{s}' as {kind}: {reason}\n");
    let first = digits.strip_prefix('-').unwrap_or(digits).chars().next();
    if !first.is_some_and(|c| c.is_digit(radix)) {
        return Err(invalid(format!("pattern '{digits}' not found")));
    }
    i32::from_str_radix(digits, radix).map_err(|e| {
        use std::num::IntErrorKind::{NegOverflow, PosOverflow};
        invalid(match e.kind() {
            PosOverflow | NegOverflow => format!("'{digits}' not representable"),
            _ => format!("pattern '{digits}' does not match to the end"),
        })
    })
}

fn option(arg: &OsStr) -> bool {
    match arg.as_bytes() {
        [b'-', b'0', b'0'..=b'9', tail @ ..] if tail.iter().all(u8::is_ascii_digit) => true,
        [b'-', b'0'..=b'9' | b'.', ..] => arg.to_string_lossy().parse::<f64>().is_err(),
        [b'-', _, ..] => true,
        _ => false,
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
    output: Option<OsString>,
}

fn parse(input: &[OsString]) -> CliResult<Options<'_>> {
    let mut opts = Options::default();
    let mut seen = HashSet::new();
    let mut args: VecDeque<_> = input.iter().map(OsString::as_os_str).collect();
    let mut short: &[u8] = &[];

    while let Some(arg) = args.pop_front() {
        let text = arg.to_string_lossy();
        let sub = opts.sub;
        let unknown = || format!("Unknown argument: {text}\n");
        // Expand short flags and assignments only before COMMAND.
        let key = if text.starts_with("--") {
            let mut parts = arg.as_bytes().splitn(2, |&c| c == b'=');
            let key = parts.next().unwrap();
            if let Some(raw) = parts.next() {
                args.push_front(OsStr::from_bytes(raw))
            }
            std::str::from_utf8(key).map_err(|_| unknown())?
        } else if option(arg) {
            if short.is_empty() {
                short = &arg.as_bytes()[1..];
            }
            let flag = short.split_off_first().ok_or_else(unknown)?;
            if !short.is_empty() {
                args.push_front(arg);
            }
            match flag {
                b's' => "--enable-syscall-trace",
                b'i' => "--install-location",
                b'h' => "--help",
                b'v' => "--version",
                _ => return Err(unknown()),
            }
        } else if sub.is_empty() {
            let cmd = COMMANDS.iter().find(|row| arg == row.0);
            opts.sub = cmd.ok_or_else(|| format!("Unknown command: {text}\n"))?.0;
            continue;
        } else if sub == "attach" {
            if opts.pid.is_some() {
                let msg = "Maximum number of positional arguments exceeded";
                return Err(format!("{msg}, failed to parse '{text}'\n"));
            }
            opts.pid = Some(number(arg)?);
            continue;
        } else {
            args.push_front(arg);
            break;
        };
        return_if!(!seen.insert(key), Err("Duplicate argument\n".to_owned()));
        let end = args.is_empty();
        let mut value = || args.pop_front_if(|arg| !option(arg));
        let mut required = |key: &str| match value() {
            Some(arg) => Ok(arg),
            None if end => Err(format!("Too few arguments for '{key}'.\n")),
            None => Err("Too few arguments\n".to_owned()),
        };
        match (sub, key) {
            (_, "--help") => opts.output = Some(usage(sub)),
            (_, "--version") => opts.output = Some("1.0\n".into()),
            ("", "--install-location") => {
                opts.install = match var_os("HOME") {
                    None => Some(required(&text)?.into()),
                    Some(_) if end => return Err(format!("{text}: no value provided.\n")),
                    _ => value().map(Into::into),
                };
            }
            ("start" | "attach", "--enable-syscall-trace") => opts.syscall = true,
            ("start", "--rocm") => opts.rocm = true,
            ("trace", "--pid") => opts.pid = value().map(number).transpose()?,
            ("trace", "--pidof") => opts.comm = value().unwrap_or_default(),
            ("load", _) => {
                let &(_, var, takes_value, _) =
                    LOAD.iter().find(|row| row.0 == key).ok_or_else(unknown)?;
                let data = match key {
                    "--memory-size" => number(required(key)?)?.to_string().into(),
                    _ if takes_value => required(key)?.into(),
                    _ => "true".into(),
                };
                opts.vars.push((var, data))
            }
            _ => return Err(unknown()),
        }
        return_if!(opts.output.is_some(), Ok(opts));
    }
    Ok(Options { args, ..opts })
}

fn launch(input: &[OsString]) -> Exit {
    let mut opts = parse(input)?;
    let sub = opts.sub;
    // Use the same override as the child without changing the process environment.
    LEVEL.get_or_init(|| {
        let spd = opts.vars.iter().find(|(k, _)| *k == "SPDLOG_LEVEL");
        let value = spd.map_or_else(|| var_os("SPDLOG_LEVEL"), |(_, v)| Some(v.clone()));
        configured(value, var_os("BPFTIME_LOG_LEVEL").unwrap_or_default())
    });
    let mut log = LogFile::EMPTY;
    if log.setup(output().as_bytes()).is_some() {
        *FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some(log);
    }

    if let Some(text) = opts.output {
        let _ = io::stdout().write_all(text.as_bytes());
        return Ok(0);
    }
    let missing = "PID: 1 argument(s) expected. 0 provided.\n";
    return_if!(sub == "attach" && opts.pid.is_none(), Err(missing.into()));
    let home = || var_os("HOME").map(default_install);
    let install = opts.install.or_else(home).ok_or("-i: required.\n")?;
    let lib = libraries(install);

    let mut target = opts.pid.unwrap_or(-1);
    let pair = |name| lib("agent").and_then(|arg| lib(name).map(|path| (path, arg)));
    let (path, arg) = match sub {
        "" if !input.is_empty() => return Ok(0),
        "" => Default::default(),
        "detach" if opts.args.is_empty() => return Ok(trace::detach()),
        "detach" => return Err("Zero positional arguments expected\n".into()),
        "load" => (lib("syscall-server")?, PathBuf::new()),
        "trace" => {
            target = trace::target(target, opts.comm)?;
            pair("syscall-server")?
        }
        _ if opts.rocm && opts.syscall => {
            return Err("--rocm and --enable-syscall-trace cannot be combined".into())
        }
        _ if opts.rocm && !cfg!(rocm) => {
            return Err("--rocm requires a build with BPFTIME_ENABLE_ROCM_ATTACH=ON".into())
        }
        _ if opts.syscall => pair("agent-transformer")?,
        _ => (lib("agent")?, PathBuf::new()),
    };
    if sub == "attach" {
        return attach(target, &path, arg.as_os_str()).map(|_| 0);
    }

    let Some(exe) = opts.args.pop_front() else {
        let _ = io::stderr().write_all(usage(sub).as_bytes());
        return Ok(1);
    };
    let mut cmd = child_command(exe).map_err(|e| format!("SIGPIPE: {e}"))?;
    cmd.args(opts.args);
    return_if!(sub == "trace", trace::run(target, &arg, path, cmd));
    #[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
    if sub == "load" {
        if let Some(images) = static_loader::images(&cmd, &path) {
            return Ok(static_loader::run(cmd, images, opts.vars));
        }
    }
    if opts.rocm {
        let path = std::path::absolute(&path).map_err(|e| e.to_string())?;
        if path.as_os_str().as_bytes().contains(&b':') {
            return Err("ROCm agent path cannot contain ':'".into());
        }
        let mut list = var_os("ROCP_TOOL_LIBRARIES").unwrap_or_default();
        if !list.is_empty() && !list.as_bytes().ends_with(b":") {
            list.push(":")
        }
        if !env::split_paths(&list).any(|p| p == path) {
            list.push(path);
            list.push(":")
        }
        opts.vars.push(("ROCP_TOOL_LIBRARIES", list));
        opts.vars.push(("BPFTIME_ROCM_ATTACH", "1".into()));
    } else {
        #[cfg(target_os = "linux")]
        if sub == "start" && var_os("BPFTIME_ENABLE_AGENT_IPC").is_none() {
            opts.vars.push(("BPFTIME_ENABLE_AGENT_IPC", "1".into()));
        }
        opts.vars.extend(preload(path, arg));
    }
    run(cmd, opts.vars)
}

fn main() {
    handle(&[INT, TERM, TSTP], Some(forward));
    let args: Vec<_> = env::args_os().skip(1).collect();
    let status = launch(&args).unwrap_or_else(|e| {
        if e.ends_with('\n') {
            eprint!("{e}");
            let _ = io::stderr().write_all(usage("").as_bytes());
        } else if e.starts_with("--rocm") || e.starts_with("ROCm ") {
            eprintln!("{e}")
        } else {
            log!("error", "{e}")
        }
        1
    });
    std::process::exit(status);
}

#[cfg(test)]
mod tests;
