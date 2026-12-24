// SPDX-License-Identifier: MIT
//! Real preload boundaries. Each case inherits a private SHM name from in_segment.
#![allow(clippy::unwrap_used)]
use super::*;
use std::{
    env, fs,
    io::{Read, Write},
    os::unix::prelude::*,
    path::PathBuf,
    process::Command,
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
    unsafe { bpftime_rs_shm_status(shm_name()) == 0 }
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

fixture!(session, map_syscall, || {
    for mode in [
        "gpu-maps",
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
        if mode == "gpu-maps" && option_env!("CUDA_ATTACH") != Some("1") {
            continue;
        }
        let mut cmd = helper(env!("MAP_HELPER"), mode, env!("SERVER"));
        if mode == "gpu-maps" {
            cmd.env("BPFTIME_MAP_GPU_THREAD_COUNT", "2");
        }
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

fixture!(session, startup_failure_and_log_sinks, || {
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

fixture!(session, perf_exhaustion_rotation_and_cleanup, || {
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

fixture!(session, unpublished_and_borrowed_segments, || unsafe {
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

fixture!(session, agent_signals_and_ipc, || {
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

fn agent() {
    let mut cmd = helper(env!("SHM_HELPER"), "check-sigusr1", AGENT);
    let start = Instant::now();
    assert!(run(cmd.env("HOME", "/proc/bpftime-unwritable-home"), 100).is_empty());
    assert!(start.elapsed() < Duration::from_millis(500));
}
fixture!(session, missing_and_locked_segments, || {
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

fixture!(session, dead_allocator_owner, || unsafe {
    let epoch = bpftime_epoch(true);
    assert!(epoch > 0);
    run_child(9, || {
        let h = crate::shm::segment::mapped().unwrap();
        assert!(bpftime_shm_lock_try_acquire(&h.lock));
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
        assert!(update_pid(
            pid_slots(server).unwrap(),
            process::id() as i32,
            add
        ));
    }
}
fixture!(session, live_peers_keep_segment, || {
    for server in [false, true] {
        clear();
        let srv = waiting();
        live(server, true);
        release(srv);
        live(server, false);
        assert!(exists());
    }
});

fn server_exits_first() -> Child {
    clear();
    let srv = waiting();
    // An echoed byte proves the preloaded child has reached main. EOF lets it exit.
    let mut peer = helper("/bin/cat", "-", AGENT)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    peer.stdin.as_mut().unwrap().write_all(b"x").unwrap();
    release_with_peer(srv, peer, &mut [0])
}
fn release_with_peer(srv: Child, mut peer: Child, ready: &mut [u8]) -> Child {
    peer.stdout.as_mut().unwrap().read_exact(ready).unwrap();
    assert!(unsafe { pid_slots(false) }
        .unwrap()
        .iter()
        .any(|slot| slot.load(Relaxed) == peer.id() as i32));
    release(srv);
    assert!(exists());
    peer
}
fixture!(session, last_peer_exit, || {
    check(server_exits_first().wait_with_output().unwrap(), 0);
    assert!(!exists());
});
fixture!(session, last_peer_preserves_replacement, || {
    let peer = server_exits_first();
    clear();
    let replacement = waiting();
    check(peer.wait_with_output().unwrap(), 0);
    assert!(exists());
    release(replacement);
    assert!(!exists());
});
fn shm_path() -> String {
    format!("/dev/shm/{}", env::var("BPFTIME_GLOBAL_SHM_NAME").unwrap())
}
fn waiting_peer(mode: &str, ready: &mut [u8]) -> Child {
    clear();
    let srv = waiting();
    let peer = helper(env!("SHM_HELPER"), mode, AGENT)
        // The IPC worker makes fork-wait a multi-threaded parent.
        .env("BPFTIME_ENABLE_AGENT_IPC", "1")
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    release_with_peer(srv, peer, ready)
}
fixture!(session, last_peer_detached, || {
    for restart in [false, true] {
        let mut peer = waiting_peer("detach-wait", &mut [0]);
        let old = fs::File::open(shm_path()).unwrap();
        let next = restart.then(waiting);
        if restart {
            peer.stdin.as_mut().unwrap().write_all(b"r").unwrap();
        }
        check(peer.wait_with_output().unwrap(), 0);
        if let Some(srv) = next {
            let same = old.metadata().unwrap().ino() == fs::metadata(shm_path()).unwrap().ino();
            release(srv);
            assert!(same);
        }
        assert!(!exists());
    }
});
fixture!(session, last_peer_fork, || {
    let mut pid = [0; 4];
    let mut peer = waiting_peer("fork-wait", &mut pid);
    let pid = i32::from_ne_bytes(pid);
    let mut input = peer.stdin.take().unwrap();
    input.write_all(b"p").unwrap();
    assert!(peer.wait().unwrap().success());
    // Check the child's mappings while it is still alive, then require its reply.
    let maps = fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();
    input.write_all(b"c").unwrap();
    assert_eq!(check(peer.wait_with_output().unwrap(), 0), "c");
    assert!(!maps.contains(&shm_path()));
    assert!(!exists());
});
fixture!(session, last_peer_killed, || {
    let mut peer = server_exits_first();
    peer.kill().unwrap();
    assert_eq!(peer.wait().unwrap().signal(), Some(9));
    assert!(exists());
    let path = shm_path();
    let old = fs::File::open(&path).unwrap();
    let srv = waiting();
    assert_ne!(
        old.metadata().unwrap().ino(),
        fs::metadata(path).unwrap().ino()
    );
    release(srv);
    assert!(!exists());
});

fixture!(session, live_cursor_and_crashed_server, || unsafe {
    use super::ring::*;
    live(true, true);
    ring();
    for i in 0u64..3 {
        reserve(8).submit(&i.to_ne_bytes());
    }
    assert_eq!(poll(), [0u64, 1, 2].map(u64::to_ne_bytes));
    let vm = (*bpftime_config()).vm_name;
    run(server("startup-ok").env("BPFTIME_VM_NAME", "reattach"), 0);
    assert_eq!((*bpftime_config()).vm_name, vm);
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
    assert_ne!(map_type(FD), RINGBUF);
    bpftime_destroy_global_shm();
    release(second);
});
