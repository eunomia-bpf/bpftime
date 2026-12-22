// SPDX-License-Identifier: MIT
//! Real preload boundaries. Each case inherits a private SHM name from in_segment.
#![allow(clippy::unwrap_used)]
use super::*;
use std::{
    fs,
    os::unix::prelude::*,
    path::PathBuf,
    process::{Child, Output, Stdio},
    string::String,
};

const LOG: &str = "BPFTIME_LOG_OUTPUT";
const LEVEL: &str = "SPDLOG_LEVEL";
const START: &str = "Starting syscall server";
const STARTED: &str = "bpftime-syscall-server started";
const CONSOLE: bool = matches!(env!("DEFAULT_LOGGER_OUTPUT_PATH").as_bytes(), b"console");
const AGENT: &str = env!("AGENT");

fn dir() -> PathBuf {
    env::temp_dir().join(format!("bpftime-test-{}", process::id()))
}
fn session(run: impl FnOnce()) {
    in_segment(SMALL, || {
        fs::create_dir(dir()).unwrap();
        run();
        fs::remove_dir_all(dir()).unwrap();
    });
}
fn clear() {
    unsafe {
        bpftime_destroy_global_shm();
        bpftime_remove_global_shm();
    }
}
fn exists() -> bool {
    unsafe { bpftime_rs_shm_exists(shm_name()) }
}
fn helper(path: &str, mode: &str, lib: &str) -> Command {
    let mut cmd = Command::new(path);
    cmd.arg(mode)
        .env("LD_PRELOAD", lib)
        .env("HOME", dir())
        .env("TMPDIR", dir())
        .env_remove(LOG)
        .env_remove(LEVEL)
        .env_remove("BPFTIME_LOG_LEVEL")
        .env_remove("BPFTIME_USED")
        .env_remove("BPFTIME_GO_SECCOMP")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(|| {
            alarm(10);
            Ok(())
        });
    }
    cmd
}
fn server(mode: &str) -> Command {
    helper(env!("SHM_HELPER"), mode, env!("SERVER"))
}
fn check(result: Output, code: i32) -> String {
    assert_eq!(result.status.code(), Some(code), "{result:?}");
    String::from_utf8([result.stdout, result.stderr].concat()).unwrap()
}
fn run(cmd: &mut Command, code: i32) -> String {
    let out = check(cmd.output().unwrap(), code);
    assert!(!out.contains("cannot be preloaded"), "{cmd:?} {out}");
    out
}
fn logging(out: String, msg: &str, visible: bool) {
    if visible {
        assert_eq!(out.matches(msg).count(), 1, "{out}");
    } else {
        assert!(out.is_empty(), "{out}");
    }
}

#[test]
fn map_syscall() {
    session(|| {
        for mode in [
            "array-mmap",
            "first-updates",
            "socket-owner",
            "perf-set-bpf",
            "null-attr",
            "lookup-errno",
            "lookup-and-delete",
            "queue-pop",
            "map-held-by-prog",
            "inner-map-held-by-prog",
            "batch",
            "map-flags-all",
            "map-in-map-dup-close",
            "kprobe-verifier",
        ] {
            if mode == "kprobe-verifier" && env!("VERIFIER") != "1" {
                continue;
            }
            let mut cmd = helper(env!("MAP_HELPER"), mode, env!("SERVER"));
            cmd.env("BPFTIME_SHM_MEMORY_MB", "16").env(LOG, "/dev/null");
            if mode == "kprobe-verifier" {
                cmd.env("BPFTIME_VERIFIER_LEVEL", "STRICT");
            }
            clear();
            run(&mut cmd, 0);
            if matches!(mode, "null-attr" | "map-in-map-dup-close") {
                clear();
                run(cmd.env("BPFTIME_GO_SECCOMP", "1"), 0);
            }
        }
    });
}

#[test]
fn startup_failure_and_log_sinks() {
    session(|| {
        for (sink, level, visible) in [
            (Some("console"), None, true),
            (None, None, CONSOLE),
            (None, Some("info"), CONSOLE),
            (Some(""), Some("info"), CONSOLE),
            (Some("/dev/full"), None, false),
            (Some("console"), Some("stderr=off"), false),
        ] {
            clear();
            let mut cmd = server("startup");
            cmd.env("BPFTIME_SHM_MEMORY_MB", "64")
                .env("BPFTIME_MAX_FD_COUNT", "1048576");
            cmd.envs(sink.map(|v| (LOG, v)))
                .envs(level.map(|v| (LEVEL, v)));
            logging(run(&mut cmd, 100), START, visible);
        }
        for (level, fallback, visible) in [
            (Some("Off"), "", false),
            (None, "off", false),
            (Some("warn"), "INFO", false),
            (Some("info"), "off", true),
            (Some("off"), "debug", false),
            (Some(""), "stderr=off", false),
            (Some("invalid"), "off", true),
            (Some(""), "", true),
        ] {
            clear();
            let mut cmd = server("startup-ok");
            cmd.env(LOG, "console").env("BPFTIME_LOG_LEVEL", fallback);
            cmd.envs(level.map(|v| (LEVEL, v)));
            logging(run(&mut cmd, 0), START, visible);
            assert!(!exists());
        }
    });
}

#[test]
fn perf_exhaustion_rotation_and_cleanup() {
    session(|| {
        clear();
        for mode in ["perf-mmap", "perf-dummy", "startup-ok", "synthetic-fs"] {
            let out = run(&mut server(mode), 0);
            if mode == "synthetic-fs" {
                logging(out, STARTED, CONSOLE);
            }
            assert!(!exists(), "{mode}");
        }
        assert!(!fs::read_dir(dir()).unwrap().any(|e| e
            .unwrap()
            .file_name()
            .as_encoded_bytes()
            .starts_with(b"bpftime-synthetic-fs-")));
        let log = dir().join("runtime.log");
        let cap = 5 << 20;
        for mode in ["perf-mmap", "startup-ok", "startup-ok"] {
            fs::File::create(&log).unwrap().set_len(cap).unwrap();
            assert!(run(server(mode).env(LOG, &log).env(LEVEL, "debug"), 0).is_empty());
            let text = fs::read_to_string(&log).unwrap();
            for msg in [START, STARTED, "[debug]"] {
                assert!(text.contains(msg), "{text}");
            }
            assert!(!exists());
        }
        for n in [1, 2] {
            let rotated = log.with_added_extension(format!("{n}"));
            assert_eq!(rotated.metadata().unwrap().len(), cap);
        }
        assert!(!dir().join("runtime.log.3").exists());
    });
}

#[test]
fn unpublished_and_borrowed_segments() {
    session(|| unsafe {
        clear();
        let name = env::var("BPFTIME_GLOBAL_SHM_NAME").unwrap();
        let path = format!("/dev/shm/{name}");
        let file = fs::File::create_new(&path).unwrap();
        for (len, magic) in [(0, ""), (4096, ""), (4096, "legacy")] {
            file.set_len(len).unwrap();
            file.write_all_at(magic.as_bytes(), 0).unwrap();
            for mode in [1, 3] {
                bpftime_initialize_global_shm(mode);
                assert!(!bpftime_global_shm_is_initialized());
                assert!(exists());
            }
        }
        clear();
        bpftime_initialize_global_shm(4);
        assert!(bpftime_created());
        bpftime_initialize_global_shm(3);
        assert!(!bpftime_created() && bpftime_capacity() > 0);
        bpftime_destroy_global_shm();
        run(&mut server("startup-ok"), 0);
        assert!(exists());
    });
}

#[test]
fn agent_signals_and_ipc() {
    session(|| {
        for option in [None, Some(""), Some("0"), Some("1"), Some("frida")] {
            for host in [false, true] {
                let mut cmd = helper(env!("SHM_HELPER"), "agent-policy", AGENT);
                cmd.env_remove("BPFTIME_TEST_HOST_SIGNAL")
                    .env_remove("BPFTIME_ENABLE_AGENT_IPC")
                    .env_remove("BPFTIME_TEST_FRIDA");
                if host {
                    cmd.env("BPFTIME_TEST_HOST_SIGNAL", "1");
                }
                cmd.envs(option.map(|v| match v {
                    "frida" => ("BPFTIME_TEST_FRIDA", "1"),
                    _ => ("BPFTIME_ENABLE_AGENT_IPC", v),
                }));
                run(&mut cmd, 0);
            }
        }
    });
}

fn agent() {
    let mut cmd = helper(env!("SHM_HELPER"), "check-sigusr1", AGENT);
    let start = Instant::now();
    assert!(run(cmd.env("HOME", "/proc/bpftime-unwritable-home"), 100).is_empty());
    assert!(start.elapsed() < Duration::from_millis(500));
}
#[test]
fn missing_and_locked_segments() {
    session(|| {
        clear();
        agent();
        let mut cmd = helper(env!("SHM_HELPER"), "agent-dlopen", "");
        cmd.env_remove("LD_PRELOAD")
            .env("BPFTIME_TEST_AGENT_LIBRARY", AGENT);
        assert!(run(&mut cmd, 100).is_empty());
        let name = env::var("BPFTIME_GLOBAL_SHM_NAME").unwrap();
        let path = format!("/tmp/bpftime-shm-{name}.lock");
        let lock = fs::File::create(&path).unwrap();
        lock.lock().unwrap();
        agent();
        fs::remove_file(path).unwrap();
    });
}

#[test]
fn dead_allocator_owner() {
    session(|| unsafe {
        let epoch = bpftime_epoch(true);
        assert!(epoch > 0);
        run_child(9, || {
            assert!(bpftime_shm_lock_try_acquire(bpftime_segment_lock()));
            raise(9);
        });
        run_child(0, || {
            alarm(5);
            bpftime_initialize_global_shm(1);
            assert!(bpftime_capacity() > 0);
            assert_eq!(bpftime_epoch(false), epoch);
            let pid = process::id() as i32;
            assert!(bpftime_agent_pid(pid, true));
            bpftime_agent_pid(pid, false);
        });
        agent();
        create(FD, attr(ARRAY, 4, 8, 8));
        bpftime_close(FD);
    });
}

fn waiting() -> Child {
    let ready = dir().join("ready");
    let mut srv = server("startup-wait")
        .env("BPFTIME_HELPER_READY_FILE", &ready)
        .env("BPFTIME_HELPER_RELEASE_FILE", dir().join("release"))
        .spawn()
        .unwrap();
    while !ready.exists() {
        assert_eq!(srv.try_wait().unwrap(), None, "server exited before ready");
        thread::sleep(Duration::from_millis(10));
    }
    fs::remove_file(ready).unwrap();
    unsafe {
        bpftime_initialize_global_shm(1);
    }
    assert!(bpftime_global_shm_is_initialized());
    srv
}
fn release(srv: Child) {
    let path = dir().join("release");
    fs::write(&path, []).unwrap();
    logging(check(srv.wait_with_output().unwrap(), 0), STARTED, CONSOLE);
    fs::remove_file(path).unwrap();
}
fn live(server: bool, add: bool) {
    unsafe {
        let slots = bpftime_pid_slots(server).cast();
        assert!(bpftime_rs_pid_update(
            slots,
            1024,
            process::id() as i32,
            add
        ));
    }
}
#[test]
fn live_peers_keep_segment() {
    session(|| {
        for server in [false, true] {
            clear();
            let srv = waiting();
            live(server, true);
            release(srv);
            live(server, false);
            assert!(exists());
        }
    });
}

#[test]
fn live_cursor_and_crashed_server() {
    use super::ring::*;
    session(|| unsafe {
        live(true, true);
        ring();
        for i in 0u64..3 {
            reserve(8).submit(&i.to_ne_bytes());
        }
        assert_eq!(poll(), [0u64, 1, 2].map(u64::to_ne_bytes));
        run(&mut server("startup-ok"), 0);
        assert!(poll().is_empty());
        reserve(8).submit(&3u64.to_ne_bytes());
        assert_eq!(poll(), [3u64.to_ne_bytes()]);
        live(true, false);
        clear();
        let mut first = waiting();
        ring();
        bpftime_destroy_global_shm();
        first.kill().unwrap();
        assert_eq!(first.wait().unwrap().signal(), Some(9));
        let second = waiting();
        assert_eq!(bpftime_is_ringbuf_map(FD), 0);
        bpftime_destroy_global_shm();
        release(second);
    });
}
