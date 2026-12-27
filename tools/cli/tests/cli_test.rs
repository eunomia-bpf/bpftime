// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use std::{
    env, fs,
    os::unix::{fs::MetadataExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{self, Command},
    thread::sleep,
    time::{Duration, Instant},
};

extern "C" {
    fn kill(pid: i32, signal: i32) -> i32;
    fn geteuid() -> u32;
    #[cfg(target_os = "linux")]
    fn prctl(option: i32, arg: usize, ...) -> i32;
}

struct Run {
    root: PathBuf,
    name: String,
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
        for entry in fs::read_dir("/dev/shm").into_iter().flatten().flatten() {
            if entry
                .file_name()
                .as_encoded_bytes()
                .starts_with(self.name.as_bytes())
            {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

impl Run {
    fn new(case: &str) -> Self {
        let name = format!("bpftime-cli-{}-{case}-", process::id());
        let root = env::temp_dir().join(&name);
        fs::create_dir(&root).unwrap();
        Self { root, name }
    }

    fn check(&self, cmd: &mut Command, signal: Option<(&str, i32)>, code: Option<i32>) -> String {
        let log = self.root.join("log");
        let file = fs::File::create(&log).unwrap();
        let mut child = cmd
            .process_group(0)
            .env("BPFTIME_GLOBAL_SHM_NAME", &self.name)
            .env("BPFTIME_SHM_MEMORY_MB", "8")
            .env_remove("BPFTIME_GO_SECCOMP")
            .stdout(file.try_clone().unwrap())
            .stderr(file)
            .spawn()
            .unwrap();
        let start = Instant::now();
        let mut pending = signal;
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                let output = fs::read_to_string(log).unwrap();
                assert!(
                    pending.is_none() && status.code().is_some(),
                    "{cmd:?} {status}: {output}"
                );
                if let Some(expected) = code {
                    assert_eq!(status.code(), Some(expected), "{cmd:?}: {output}");
                }
                return output;
            }
            if let Some((marker, sig)) = pending {
                if fs::read_to_string(&log).unwrap().contains(marker) {
                    assert_eq!(unsafe { kill(child.id() as i32, sig) }, 0);
                    pending = None;
                }
            }
            if start.elapsed() > Duration::from_secs(if code.is_some() { 30 } else { 10 }) {
                unsafe { kill(-(child.id() as i32), 9) };
                child.wait().unwrap();
                panic!("timeout: {cmd:?}: {}", fs::read_to_string(log).unwrap());
            }
            sleep(Duration::from_millis(20));
        }
    }
}

fn command(path: impl AsRef<Path>) -> Command {
    let mut cmd = Command::new(path.as_ref());
    cmd.env_remove("LD_PRELOAD")
        .env("BPFTIME_LOG_OUTPUT", "console");
    cmd
}

fn load(cli: &Path, dir: &Path) -> Command {
    let mut cmd = command(cli);
    cmd.arg("-i").arg(dir).arg("load");
    cmd
}

fn discovery(cli: &Path, server: &Path) {
    let run = Run::new("discovery");
    let hidden = run.root.join("private");
    let leaf = hidden.join("cli/bin");
    fs::create_dir_all(&leaf).unwrap();
    fs::copy(cli, leaf.join("bpftime")).unwrap();
    let lib = server.metadata().unwrap();
    // Enter before losing search permission on an ancestor.
    let cwd = env::current_dir().unwrap();
    env::set_current_dir(&leaf).unwrap();
    for valid in [true, false] {
        let dir = if valid {
            server.parent().unwrap()
        } else {
            &hidden
        };
        let mut cmd = load(Path::new("./bpftime"), dir);
        cmd.args(["/bin/sh", "-c", "printf LIBRARY_DISCOVERY_PASS; exit 37"]);
        if unsafe { geteuid() } == 0 {
            chmod(&hidden, 0o700);
            let (uid, gid) = if lib.uid() == 0 {
                (65534, 65534)
            } else {
                (lib.uid(), lib.gid())
            };
            cmd.gid(gid).uid(uid);
        } else {
            chmod(&hidden, 0);
        }
        let output = run.check(&mut cmd, None, Some(if valid { 37 } else { 1 }));
        chmod(&hidden, 0o700);
        assert!(
            output.contains(if valid {
                "LIBRARY_DISCOVERY_PASS"
            } else {
                "Library not found"
            }),
            "{output}"
        );
    }
    env::set_current_dir(cwd).unwrap();
}

fn chmod(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

fn attach(cli: &Path, server: &Path, library: &Path) {
    let run = Run::new("attach");
    let log = run.root.join("out");
    let mut cmd = command("/bin/bash");
    cmd.env("LD_PRELOAD", server).arg("-c").arg(
        r#"set -o pipefail; exec 3</dev/null; unset LD_PRELOAD; (sleep 3 & exec "$0" -i "$1" attach "$!") 2>&1 | cat > "$2""#
    ).arg(cli).arg(library.parent().unwrap()).arg(&log);
    let output = run.check(&mut cmd, None, Some(0));
    assert!(
        output.contains("bpftime-syscall-server started") && output.contains("Attach successfully"),
        "{output}"
    );
    assert!(fs::read_to_string(&log)
        .unwrap()
        .contains("Successfully injected"));
    // Verify injected bootstrap writes zero bytes to target stdout/stderr.
    let target_out = run.root.join("target_stdio");
    let mut silent = command("/bin/bash");
    silent
        .env("LD_PRELOAD", server)
        .env("BPFTIME_LOG_OUTPUT", "/dev/null")
        .arg("-c")
        .arg(r#"sleep 3 > "$2" 2>&1 & pid=$!; unset LD_PRELOAD; "$0" -i "$1" attach "$pid" >/dev/null 2>&1; rc=$?; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; exit "$rc""#)
        .arg(cli)
        .arg(library.parent().unwrap())
        .arg(&target_out);
    run.check(&mut silent, None, Some(0));
    assert_eq!(fs::read(&target_out).unwrap(), b"");
    let exe = env::current_exe().unwrap();
    let artifacts: Vec<_> = exe
        .ancestors()
        .flat_map(|p| {
            [
                p.to_path_buf(),
                p.join("deps"),
                p.join("build").join("bpftime_runtime"),
            ]
        })
        .chain(cli.parent().map(Path::to_path_buf))
        .chain(server.parent().map(Path::to_path_buf))
        .filter_map(|d| fs::read_dir(d).ok())
        .flatten()
        .filter_map(Result::ok)
        .flat_map(|e| {
            let p = e.path();
            if p.is_dir() {
                fs::read_dir(p.join("out"))
                    .ok()
                    .into_iter()
                    .flatten()
                    .filter_map(Result::ok)
                    .map(|x| x.path())
                    .collect()
            } else {
                vec![p]
            }
        })
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n == "libbpftime_runtime.a"
                    || (n.starts_with("libbpftime_runtime-") && n.ends_with(".rlib"))
            })
        })
        .collect();
    assert!(!artifacts.is_empty(), "bpftime_runtime archive/rlib");
    for art in artifacts {
        let syms = String::from_utf8_lossy(
            &process::Command::new("nm")
                .args(["-u"])
                .arg(&art)
                .output()
                .unwrap()
                .stdout,
        )
        .into_owned();
        for banned in [
            "dprintf",
            "printf",
            "fprintf",
            "vprintf",
            "vfprintf",
            "vdprintf",
            "puts",
            "fputs",
            "fwrite",
            "putchar",
            "write",
            "stderr",
            "stdout",
            "exit",
            "_exit",
            "_Exit",
            "abort",
            "__assert_fail",
            "__assert_rtn",
        ] {
            assert!(
                !syms.lines().any(|l| l
                    .split_whitespace()
                    .last()
                    .is_some_and(|s| s == banned || s.starts_with(&format!("{banned}@")))),
                "{} must not import {banned}",
                art.display()
            );
        }
    }

    // #860: keep the main thread allocating while a worker sleeps.
    let launcher = run.root.join("bpftime");
    fs::copy(cli, &launcher).unwrap();
    fs::write(run.root.join("libbpftime-agent.so"), []).unwrap();
    let mut target = command(env::current_exe().unwrap())
        .arg("churn")
        .spawn()
        .unwrap();
    sleep(Duration::from_millis(200));
    let mut cmd = command(launcher);
    cmd.arg("-i")
        .arg(&run.root)
        .arg("attach")
        .arg(target.id().to_string());
    run.check(&mut cmd, None, None);
    assert_eq!(target.try_wait().unwrap(), None, "churn target exited");
    target.kill().unwrap();
    target.wait().unwrap();
}

fn static_loader(cli: &Path, srv: &Path, client: &Path) {
    let run = Run::new("loader");
    let installed = run.root.join("installed/".repeat(7));
    let launcher = installed.join("bpftime");
    let malformed = run.root.join("malformed");
    let special = run.root.join("special");
    let fault = PathBuf::from(env::var_os("BPFTIME_STATIC_LOADER_FAULT").unwrap());
    let lib = "libbpftime-syscall-server.so";
    for dir in [&installed, &malformed, &special] {
        fs::create_dir_all(dir).unwrap();
    }
    fs::copy(cli, &launcher).unwrap();
    fs::write(malformed.join(lib), "invalid ELF\n").unwrap();
    assert!(Command::new("mkfifo")
        .arg(special.join(lib))
        .status()
        .unwrap()
        .success());
    let fallback = "using ordinary startup";
    for (name, dir, mode, code, diag) in [
        ("static", srv, "map", 37, ""),
        (
            "fault",
            &fault,
            "plain",
            37,
            "static loader entry did not return normally",
        ),
        ("malformed", &malformed, "plain", 37, fallback),
        ("special", &special, "plain", 37, fallback),
        ("silent", srv, "plain", 37, ""),
        ("term", srv, "term", 143, ""),
        ("interrupt", srv, "wait", 130, ""),
        ("dynamic", srv, "", 37, ""),
    ] {
        let mut cmd = load(&launcher, dir);
        let marker = if mode.is_empty() {
            cmd.args(["/bin/sh", "-c", "printf DYNAMIC_CLIENT_PASS; exit 37"]);
            "DYNAMIC_CLIENT_PASS"
        } else {
            cmd.arg(client).arg(mode);
            "STATIC_CLIENT_PASS"
        };
        if name == "silent" {
            cmd.env_remove("BPFTIME_LOG_OUTPUT");
        }
        if unsafe { geteuid() } == 0 {
            cmd.gid(1001).uid(1001);
        }
        let output = Run::new(name).check(
            &mut cmd,
            (mode == "wait").then_some((marker, 2)),
            Some(code),
        );
        assert!(
            output.contains(marker) && output.contains(diag),
            "{name}: {output}"
        );
        if name == "silent" {
            assert_eq!(output, "STATIC_CLIENT_PASS\n");
        }
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    if env::args().nth(1).as_deref() == Some("churn") {
        unsafe {
            const PR_SET_PTRACER: i32 = 0x59616d61;
            prctl(PR_SET_PTRACER, usize::MAX, 0, 0, 0);
        }
        std::thread::spawn(|| {
            sleep(Duration::from_secs(30));
            process::exit(1)
        });
        loop {
            std::hint::black_box(Box::new([0u8; 64]));
        }
    }
    let Some(cli) = env::var_os("BPFTIME_CLI_BINARY") else {
        eprintln!("Run bpftime_cli_tool_tests with the built fixtures");
        return;
    };
    let cli = Path::new(&cli);
    let server = PathBuf::from(env::var_os("BPFTIME_SYSCALL_SERVER_LIBRARY").unwrap());
    let srv = server.parent().unwrap();
    for (trap, code) in [("", 143), ("trap 'exit 37' TERM; ", 37)] {
        let mut cmd = load(cli, srv);
        cmd.env("SPDLOG_LEVEL", "off")
            .args(["/bin/sh", "-c"])
            .arg(format!("{trap}printf 'TERM_READY\\n'; while :; do :; done"));
        Run::new("term").check(&mut cmd, Some(("TERM_READY", 15)), Some(code));
    }
    let output = Run::new("log").check(
        load(cli, srv)
            .env_remove("SPDLOG_LEVEL")
            .env("BPFTIME_LOG_LEVEL", "debug")
            .args(["--spdlog-level", "off", "/bin/true"]),
        None,
        Some(0),
    );
    assert!(output.is_empty(), "{output}");
    let output = Run::new("env").check(
        load(cli, srv).args(["--no-jit", "--memory-size", "64", "/usr/bin/env"]),
        None,
        Some(0),
    );
    assert!(
        output.contains("BPFTIME_DISABLE_JIT=true") && output.contains("BPFTIME_SHM_MEMORY_MB=64")
    );
    discovery(cli, &server);
    if let Some(lib) = env::var_os("BPFTIME_AGENT_LIBRARY") {
        attach(cli, &server, Path::new(&lib));
    }
    if let Some(client) = env::var_os("BPFTIME_STATIC_LOADER_CLIENT") {
        static_loader(cli, srv, Path::new(&client));
    }
}
