// SPDX-License-Identifier: MIT
use std::{
    collections::{HashSet, VecDeque},
    env::{self, var_os},
    ffi::*,
    fs,
    io::{self, Write},
    os::unix::prelude::*,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus},
    sync::atomic::{Ordering::*, *},
};

#[macro_use]
mod log;
#[cfg(frida)]
mod frida;
#[cfg(frida)]
use frida::attach;
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
mod static_loader;
mod trace;

type CliResult<T> = Result<T, String>;
type Exit = CliResult<i32>;
static CHILD: AtomicI32 = AtomicI32::new(0);

fn entries(dir: impl AsRef<Path>) -> impl Iterator<Item = fs::DirEntry> {
    fs::read_dir(dir).into_iter().flatten().flatten()
}

const INT: i32 = 2;
const PIPE: i32 = 13;
const SIG_IGN: usize = 1;
const TERM: i32 = 15;
const TSTP: i32 = if cfg!(target_os = "macos") { 18 } else { 20 };

extern "C" {
    fn signal(sig: i32, handler: usize) -> usize;
    fn kill(pid: i32, sig: i32) -> i32;
    fn raise(sig: i32) -> i32;
}

extern "C" fn forward(sig: i32) {
    let pid = CHILD.load(Relaxed);
    unsafe {
        if pid > 0 {
            kill(pid, sig);
        } else if sig == TERM {
            signal(TERM, 0);
            raise(TERM);
        }
    }
}

fn library(install: &Path, name: &str) -> CliResult<PathBuf> {
    let file = |n: &str| format!("libbpftime-{n}{}", env::consts::DLL_SUFFIX);
    #[cfg(target_os = "linux")]
    if let Ok(exe) = env::current_exe() {
        for root in exe.ancestors().skip(1).take(6) {
            let built = |n: &str| root.join(n).join(file(n)).exists();
            if !built("agent") || !built("syscall-server") {
                continue;
            }
            let dir = match name {
                "agent-transformer" => "attach/text_segment_transformer",
                _ => name,
            };
            let path = root.join(dir).join(file(name));
            if path.exists() {
                log!("info", "Using {name} from build tree: {}", path.display());
                return Ok(path);
            }
            break;
        }
    }
    let path = install.join(file(name));
    if !path.exists() {
        return Err(format!("Library not found for {name}: {}", path.display()));
    }
    Ok(path)
}

#[cfg(not(frida))]
fn attach(_: i32, _: &Path, _: &OsStr) -> CliResult<()> {
    Err("This build supports preload and resident refresh only".into())
}

fn spawn_error(cmd: &Command, e: io::Error) -> i32 {
    use io::ErrorKind::*;
    if matches!(e.kind(), WouldBlock | OutOfMemory) {
        log!("error", "fork failed: {e}");
        return 1;
    }
    let name = cmd.get_program().to_string_lossy();
    log!("error", "exec failed for {name}: {e}");
    if e.kind() == NotFound {
        127
    } else {
        126
    }
}

unsafe fn environ() -> *mut *mut *mut c_char {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            static mut environ: *mut *mut c_char;
        }
        &raw mut environ
    }
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn _NSGetEnviron() -> *mut *mut *mut c_char;
        }
        _NSGetEnviron()
    }
}

fn inherited() -> Vec<CString> {
    // Snapshot before starting any worker threads. Even entries without '=' survive.
    let mut entries = Vec::new();
    unsafe {
        let mut p = *environ();
        while !p.is_null() && !(*p).is_null() {
            entries.push(CStr::from_ptr(*p).to_owned());
            p = p.add(1);
        }
    }
    entries
}

fn child_command(exe: &OsStr) -> io::Result<Command> {
    let mut cmd = Command::new(exe);
    // This library exports main directly, bypassing the usual SIGPIPE startup
    // change. Only Command resets it, just before running pre_exec callbacks.
    unsafe {
        let saved = signal(PIPE, SIG_IGN);
        if saved == usize::MAX || signal(PIPE, saved) == usize::MAX {
            return Err(io::Error::last_os_error());
        }
        if saved == SIG_IGN {
            cmd.pre_exec(|| {
                if signal(PIPE, SIG_IGN) == usize::MAX {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    Ok(cmd)
}

fn child_env(cmd: &mut Command, mut entries: Vec<CString>, vars: &[(&str, OsString)]) -> usize {
    for (key, value) in vars {
        let prefix = format!("{key}=");
        let mut pair = OsString::from(&prefix);
        pair.push(value);
        // Keys are constants and values come from argv or the environment.
        let mut replacement = Some(CString::new(pair.into_vec()).unwrap());
        entries.retain_mut(|entry| {
            if !entry.as_bytes().starts_with(prefix.as_bytes()) {
                return true;
            }
            let Some(value) = replacement.take() else {
                return false;
            };
            *entry = value;
            true
        });
        entries.extend(replacement);
    }
    let len = entries.len();
    let mut envp: Vec<_> = entries.iter().map(|e| e.as_ptr() as usize).collect();
    envp.push(0);
    unsafe {
        cmd.pre_exec(move || {
            // Only the child changes environ. Keep both allocations live through execvp.
            let _keep_alive = &entries;
            *environ() = envp.as_mut_ptr().cast();
            Ok(())
        });
    }
    len
}

fn spawn(cmd: &mut Command) -> Result<Child, i32> {
    cmd.spawn()
        .inspect(|child| CHILD.store(child.id() as i32, Relaxed))
        .map_err(|e| spawn_error(cmd, e))
}

fn exit_code(status: ExitStatus) -> i32 {
    status
        .code()
        .unwrap_or_else(|| 128 + status.signal().unwrap_or(0))
}

fn run(mut cmd: Command) -> Exit {
    let mut child = match spawn(&mut cmd) {
        Ok(c) => c,
        Err(code) => return Ok(code),
    };
    let result = child.wait();
    CHILD.store(0, Relaxed);
    let status = result.map_err(|e| format!("wait: {e}"))?;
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
    let common = format!(
        "\n\nOptional arguments:
  {:width$}shows help message and exits\x20
  {:width$}prints version information and exits \n",
        "-h, --help", "-v, --version"
    );
    if sub.is_empty() {
        let mut text = OsString::from("Usage: ");
        text.push(env::args_os().next().unwrap_or_default());
        let extra = if cfg!(frida) { "attach," } else { "" };
        text.push(format!(
            " {flags} --install-location VAR {{{extra}detach,load,start,trace}}\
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
            if name != "attach" || cfg!(frida) {
                text.push(format!("  {name:23}{desc}\n"))
            }
        }
        return text;
    }
    let desc = COMMANDS.iter().find(|row| row.0 == sub).unwrap().1;
    let syscall = "  -s, --enable-syscall-trace  Whether to enable syscall trace \n";
    let position = "\n\nPositional arguments:\n  ";
    let command = "COMMAND                     Command to run [nargs: 0 or more] ";
    let more = "\nFor more information and options, please see https://eunomia.dev/bpftime\n\n";
    let intro = format!("Usage: {sub} {flags}");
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
            let mut usage = intro;
            let mut options = common;
            for &(key, var, value, doc) in LOAD {
                let suffix = if value { " VAR" } else { "" };
                usage += &format!(" [{key}{suffix}]");
                options += &format!("  {key:28}");
                if key != "--fuzzy-backtracer" {
                    options += &format!("Same as {var}, ");
                }
                options += &format!("{doc} \n");
            }
            format!("{usage} COMMAND\n\n{desc}{position}{command}{options}{more}")
        }
    }.into()
}

fn parse_error(message: impl std::fmt::Display) -> String {
    format!("{message}\n")
}

fn number(value: &OsStr) -> Exit {
    let s = value.to_string_lossy();
    let (radix, kind, digits) = match s.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16, "hexadecimal", &s[2..]),
        [b'0', b'b' | b'B', ..] => (2, "binary", &s[2..]),
        [b'0', ..] => (8, "octal", s.as_ref()),
        _ => (10, "decimal integer", s.as_ref()),
    };
    let invalid = |reason| parse_error(format!("Failed to parse '{s}' as {kind}: {reason}"));
    let first = digits.strip_prefix('-').unwrap_or(digits).chars().next();
    if !first.is_some_and(|c| c.is_digit(radix)) {
        return Err(invalid(format!("pattern '{digits}' not found")));
    }
    i32::from_str_radix(digits, radix).map_err(|e| {
        use std::num::IntErrorKind::*;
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
    comm: OsString,
    syscall: bool,
    rocm: bool,
    vars: Vec<(&'static str, OsString)>,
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
        let unknown = || parse_error(format!("Unknown argument: {text}"));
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
            let flag = short[0];
            short = &short[1..];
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
            let known = COMMANDS.iter().any(|&(name, _)| arg == name);
            if !known || arg == "attach" && !cfg!(any(test, frida)) {
                return Err(parse_error(format!("Unknown command: {text}")));
            }
            opts.sub = arg.to_str().unwrap();
            continue;
        } else if sub == "attach" {
            if opts.pid.is_some() {
                return Err(parse_error(format!(
                    "Maximum number of positional arguments exceeded, failed to parse '{text}'"
                )));
            }
            opts.pid = Some(number(arg)?);
            continue;
        } else {
            args.push_front(arg);
            break;
        };
        if !seen.insert(key) {
            return Err(parse_error("Duplicate argument"));
        }
        let end = args.is_empty();
        let mut value = || args.pop_front_if(|arg| !option(arg));
        let missing = |key: &str| {
            if end {
                parse_error(format!("Too few arguments for '{key}'."))
            } else {
                parse_error("Too few arguments")
            }
        };
        match (sub, key) {
            (_, "--help") => opts.output = Some(usage(sub)),
            (_, "--version") => opts.output = Some("1.0\n".into()),
            ("", "--install-location") if var_os("HOME").is_none() => {
                opts.install = Some(value().ok_or_else(|| missing(&text))?.into())
            }
            ("", "--install-location") if end => {
                return Err(parse_error(format!("{text}: no value provided.")))
            }
            ("", "--install-location") => opts.install = value().map(Into::into),
            ("start" | "attach", "--enable-syscall-trace") => opts.syscall = true,
            ("start", "--rocm") => opts.rocm = true,
            ("trace", "--pid") => opts.pid = value().map(number).transpose()?,
            ("trace", "--pidof") => opts.comm = value().unwrap_or_default().into(),
            ("load", _) => {
                let &(_, var, takes_value, _) =
                    LOAD.iter().find(|row| row.0 == key).ok_or_else(unknown)?;
                let raw = if takes_value {
                    value().ok_or_else(|| missing(key))?
                } else {
                    OsStr::new("true")
                };
                let data = if key == "--memory-size" {
                    number(raw)?.to_string().into()
                } else {
                    raw.into()
                };
                opts.vars.push((var, data))
            }
            _ => return Err(unknown()),
        }
        if opts.output.is_some() {
            return Ok(opts);
        }
    }
    opts.args = args;
    Ok(opts)
}

fn launch(input: &[OsString]) -> Exit {
    let Options {
        sub,
        syscall,
        rocm,
        mut args,
        mut vars,
        output,
        pid,
        install,
        comm,
    } = parse(input)?;
    log::setup(&vars);
    if let Some(text) = output {
        let _ = io::stdout().write_all(text.as_bytes());
        return Ok(0);
    }
    if sub == "attach" && pid.is_none() {
        return Err(parse_error("PID: 1 argument(s) expected. 0 provided."));
    }
    let install = install
        .or_else(|| var_os("HOME").map(default_install))
        .ok_or_else(|| parse_error("-i: required."))?;
    let lib = |name| library(&install, name);
    let mut target = pid.unwrap_or(-1);
    let primary = match sub {
        "" if !input.is_empty() => return Ok(0),
        "" => PathBuf::new(),
        "detach" if args.is_empty() => return Ok(trace::detach()),
        "detach" => return Err(parse_error("Zero positional arguments expected")),
        "load" => lib("syscall-server")?,
        "trace" => {
            target = trace::target(target, &comm)?;
            lib("agent")?
        }
        _ if rocm && syscall => {
            return Err("--rocm and --enable-syscall-trace cannot be combined".into())
        }
        _ if rocm && !cfg!(rocm) => {
            return Err("--rocm requires a build with BPFTIME_ENABLE_ROCM_ATTACH=ON".into())
        }
        _ => lib("agent")?,
    };
    let (path, arg) = match (sub, syscall) {
        ("trace", _) => (lib("syscall-server")?, primary),
        (_, true) => (lib("agent-transformer")?, primary),
        _ => (primary, PathBuf::new()),
    };
    if sub == "attach" {
        return attach(target, &path, arg.as_os_str()).map(|_| 0);
    }
    let Some(exe) = args.pop_front() else {
        let _ = io::stderr().write_all(usage(sub).as_bytes());
        return Ok(1);
    };
    let mut cmd = child_command(exe).map_err(|e| format!("SIGPIPE: {e}"))?;
    cmd.args(args);
    match sub {
        #[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
        "load" => {
            if let Some(code) = static_loader::run(&mut cmd, &path, &mut vars) {
                return Ok(code);
            }
        }
        "trace" => return trace::run(target, &arg, &path, cmd),
        _ if rocm => {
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
            vars.push(("ROCP_TOOL_LIBRARIES", list));
            vars.push(("BPFTIME_ROCM_ATTACH", "1".into()));
        }
        #[cfg(target_os = "linux")]
        "start" if var_os("BPFTIME_ENABLE_AGENT_IPC").is_none() => {
            vars.push(("BPFTIME_ENABLE_AGENT_IPC", "1".into()));
        }
        _ => (),
    }
    if !rocm {
        vars.push(("LD_PRELOAD", path.into_os_string()));
        vars.push(("AGENT_SO", arg.into_os_string()));
    }
    child_env(&mut cmd, inherited(), &vars);
    run(cmd)
}

#[cfg_attr(not(test), export_name = "main")]
pub extern "C" fn entry() -> i32 {
    for sig in [INT, TERM, TSTP] {
        unsafe {
            signal(sig, forward as *const () as usize);
        }
    }
    launch(&env::args_os().skip(1).collect::<Vec<_>>()).unwrap_or_else(|e| {
        if e.ends_with('\n') {
            eprint!("{e}");
            let _ = io::stderr().write_all(usage("").as_bytes());
        } else if e.starts_with("--rocm") || e.starts_with("ROCm ") {
            eprintln!("{e}")
        } else {
            log!("error", "{e}")
        }
        1
    })
}

#[cfg(test)]
mod tests;
