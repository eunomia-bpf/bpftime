// SPDX-License-Identifier: MIT
//! Real preload boundaries. Each case inherits a private SHM name from in_segment.
use super::*;
use crate::shm::session as pid_set;
use std::{
    env, fs,
    io::{Read, Write},
    os::unix::prelude::*,
    path::PathBuf,
    process::{Child, Command, Output, Stdio},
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
        fs::create_dir(dir()).expect("create");
        run();
        fs::remove_dir_all(dir()).expect("rm");
    });
}
fn send(child: &mut Child, data: &[u8]) {
    let stdin = child.stdin.as_mut().expect("stdin");
    stdin.write_all(data).expect("write");
}
fn recv(child: &mut Child, buf: &mut [u8]) {
    let stdout = child.stdout.as_mut().expect("stdout");
    stdout.read_exact(buf).expect("read");
}
fn edit_pid(server: bool, op: fn(&[core::sync::atomic::AtomicI32], i32) -> bool) -> bool {
    with_pid_slots(server, |slots| op(slots, process::id() as i32)).expect("slots")
}
fn has_pid(pid: i32) -> bool {
    with_pid_slots(false, |s| s.iter().any(|slot| slot.load(Relaxed) == pid)).expect("slots")
}
fn clear() {
    unsafe {
        bpftime_destroy_global_shm();
        bpftime_remove_global_shm();
    }
}
fn exists() -> bool {
    with_shm_name(shm_status) == 0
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
    String::from_utf8([result.stdout, result.stderr].concat()).expect("utf8")
}
fn run(cmd: &mut Command, code: i32) -> String {
    let out = check(cmd.output().expect("out"), code);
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
        assert!(exists());
    }
});

fixture!(session, perf_exhaustion_rotation_and_cleanup, || {
    clear();
    for mode in ["perf-mmap", "perf-dummy", "startup-ok", "synthetic-fs"] {
        let out = run(&mut server(mode), 0);
        if mode == "synthetic-fs" {
            logging(out, STARTED, CONSOLE);
        }
        assert!(exists(), "{mode}");
    }
    assert!(!fs::read_dir(dir()).expect("dir").any(|e| e
        .expect("ok")
        .file_name()
        .as_encoded_bytes()
        .starts_with(b"bpftime-synthetic-fs-")));
    let log = dir().join("runtime.log");
    let cap = 5 << 20;
    for mode in ["perf-mmap", "startup-ok", "startup-ok"] {
        let file = fs::File::create(&log).expect("create");
        file.set_len(cap).expect("set_len");
        assert!(run(server(mode).env(LOG, &log).env(LEVEL, "debug"), 0).is_empty());
        let text = fs::read_to_string(&log).expect("utf8");
        for msg in [START, STARTED, "[debug]"] {
            assert!(text.contains(msg), "{text}");
        }
        assert!(exists());
    }
    for n in [1, 2] {
        let rotated = log.with_added_extension(format!("{n}"));
        assert_eq!(rotated.metadata().expect("stat").len(), cap);
    }
    assert!(!dir().join("runtime.log.3").exists());
});

fixture!(session, unpublished_and_borrowed_segments, || unsafe {
    clear();
    let file = fs::File::create_new(shm_path()).expect("create");
    for (len, magic) in [(0, ""), (4096, ""), (4096, "legacy")] {
        file.set_len(len).expect("ok");
        file.write_all_at(magic.as_bytes(), 0).expect("write");
        for mode in [1, 3] {
            bpftime_initialize_global_shm(mode);
            assert!(!bpftime_global_shm_is_initialized());
            assert!(exists());
        }
    }
    clear();
    bpftime_initialize_global_shm(4);
    assert!(segment::mapped().is_some_and(|seg| seg.created));
    bpftime_initialize_global_shm(3);
    assert!(!segment::mapped().is_some_and(|seg| seg.created) && bpftime_capacity() > 0);
    bpftime_destroy_global_shm();
    run(&mut server("startup-ok"), 0);
    assert!(exists());
});

fixture!(session, agent_signals_and_ipc, || {
    let frida = "BPFTIME_TEST_FRIDA";
    let signal = "BPFTIME_TEST_HOST_SIGNAL";
    for option in [None, Some((frida, "1"))] {
        let mut cmd = helper(env!("SHM_HELPER"), "agent-policy", AGENT);
        cmd.env_remove(frida).env_remove(signal);
        run(cmd.envs(option), 0);
        run(cmd.env(signal, "1"), 0);
    }
});

fn agent() {
    let mut cmd = helper(env!("SHM_HELPER"), "check-sigusr1", AGENT);
    let start = Instant::now();
    assert!(run(cmd.env("HOME", "/proc/bpftime-unwritable-home"), 100).is_empty());
    assert!(start.elapsed() < Duration::from_millis(500));
}
fixture!(session, missing_segments, || {
    clear();
    agent();
    let mut cmd = helper(env!("SHM_HELPER"), "agent-dlopen", "");
    cmd.env_remove("LD_PRELOAD")
        .env("BPFTIME_TEST_AGENT_LIBRARY", AGENT);
    assert!(run(&mut cmd, 100).is_empty());
});

fixture!(session, dead_allocator_owner, || unsafe {
    let epoch = bpftime_epoch(true);
    assert!(epoch > 0);
    run_child(9, || {
        let h = crate::shm::segment::mapped().expect("shm");
        let _held = h.lock.take().expect("lock");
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
    waiting_for("startup-wait", None)
}
fn waiting_for(mode: &str, expected_fd: Option<&str>) -> Child {
    let ready = dir().join("ready");
    let mut command = server(mode);
    if let Some(fd) = expected_fd {
        command.env("BPFTIME_TEST_EXPECT_FD", fd);
    }
    let mut srv = command
        .env("BPFTIME_HELPER_READY_FILE", &ready)
        .env("BPFTIME_HELPER_RELEASE_FILE", dir().join("release"))
        .spawn()
        .expect("ok");
    while !ready.exists() {
        assert_eq!(srv.try_wait().expect("wait"), None, "server exited");
        thread::sleep(Duration::from_millis(10));
    }
    fs::remove_file(ready).expect("rm");
    unsafe {
        bpftime_initialize_global_shm(1);
    }
    assert!(bpftime_global_shm_is_initialized());
    srv
}
fn release(srv: Child) {
    let path = dir().join("release");
    fs::write(&path, []).expect("write");
    let out = check(srv.wait_with_output().expect("out"), 0);
    logging(out, STARTED, CONSOLE);
    fs::remove_file(path).expect("rm");
}
fixture!(session, live_peers_keep_segment, || {
    for server in [false, true] {
        clear();
        let srv = waiting();
        assert!(edit_pid(server, pid_set::add_pid));
        release(srv);
        assert!(edit_pid(server, pid_set::remove_pid));
        assert!(exists());
    }
});

fn server_exits_first() -> Child {
    // An echoed byte proves the preloaded child has reached main. EOF lets it exit.
    waiting_peer("-", &mut [0])
}
fn waiting_peer(mode: &str, ready: &mut [u8]) -> Child {
    clear();
    let srv = waiting();
    let echo = mode == "-";
    let path = if echo { "/bin/cat" } else { env!("SHM_HELPER") };
    let mut cmd = helper(path, mode, AGENT);
    let mut peer = cmd.stdin(Stdio::piped()).spawn().expect("pipe");
    if echo {
        send(&mut peer, b"x");
    }
    recv(&mut peer, ready);
    assert!(has_pid(peer.id() as i32));
    release(srv);
    assert!(exists());
    peer
}
fixture!(session, last_peer_exit, || {
    check(server_exits_first().wait_with_output().expect("out"), 0);
    assert!(exists());
    let old = fs::File::open(shm_path()).expect("open");
    let srv = waiting();
    assert!(!same_segment(&old));
    release(srv);
    assert!(exists());
    clear();
    assert!(!exists());
});
fn shm_path() -> String {
    let name = env::var("BPFTIME_GLOBAL_SHM_NAME").expect("env");
    format!("/dev/shm/{name}")
}
fn same_segment(old: &fs::File) -> bool {
    old.metadata().expect("stat").ino() == fs::metadata(shm_path()).expect("stat").ino()
}
fixture!(session, last_peer_detached, || {
    for restart in [false, true] {
        let mut peer = waiting_peer("detach-wait", &mut [0]);
        let old = fs::File::open(shm_path()).expect("open");
        let next = restart.then(waiting);
        if restart {
            send(&mut peer, b"r");
        }
        check(peer.wait_with_output().expect("out"), 0);
        if let Some(srv) = next {
            let same = same_segment(&old);
            release(srv);
            assert!(same);
        }
        assert!(exists());
    }
});
fixture!(session, last_peer_fork, || {
    let mut pid = [0; 4];
    let mut peer = waiting_peer("fork-wait", &mut pid);
    let pid = i32::from_ne_bytes(pid);
    let mut input = peer.stdin.take().expect("ok");
    input.write_all(b"p").expect("write");
    assert!(peer.wait().expect("wait").success());
    // Check the child's mappings while it is still alive, then require its reply.
    let maps = fs::read_to_string(format!("/proc/{pid}/maps")).expect("utf8");
    input.write_all(b"c").expect("write");
    assert_eq!(check(peer.wait_with_output().expect("out"), 0), "c");
    assert!(!maps.contains(&shm_path()));
    assert!(exists());
});
fn kill_peer(mut peer: Child) {
    peer.kill().expect("ok");
    assert_eq!(peer.wait().expect("wait").signal(), Some(9));
}
fixture!(session, last_peer_killed, || {
    kill_peer(server_exits_first());
    assert!(exists());
    let old = fs::File::open(shm_path()).expect("open");
    let srv = waiting();
    assert!(!same_segment(&old));
    release(srv);
    assert!(exists());
});

fixture!(
    session,
    restart_with_live_client_reuses_next_free_slot,
    || {
        let server0 = waiting_for("load-wait", Some("3"));
        let mut peer = helper("/bin/cat", "-", AGENT)
            .stdin(Stdio::piped())
            .spawn()
            .expect("ok");
        send(&mut peer, b"x");
        recv(&mut peer, &mut [0]);
        let client = peer.id() as i32;
        assert!(has_pid(client));
        release(server0);
        assert!(handler_fields(3, 3, |_| ()).is_some());
        assert!(!crate::sys::shm::dead(client));
        assert!(!segment::mapped().expect("ok").idle());

        let old = fs::File::open(shm_path()).expect("open");
        run(server("load-prog").env("BPFTIME_TEST_EXPECT_FD", "4"), 0);
        assert!(same_segment(&old));

        send(&mut peer, b"y");
        recv(&mut peer, &mut [0]);
        drop(peer.stdin.take());
        check(peer.wait_with_output().expect("out"), 0);
    }
);

fixture!(session, live_cursor_and_crashed_server, || unsafe {
    use super::ring::*;
    assert!(edit_pid(true, pid_set::add_pid));
    ring();
    let initial = [0u64, 1, 2].map(u64::to_ne_bytes);
    for v in &initial {
        reserve(8).submit(v);
    }
    assert_eq!(poll(), initial);
    let vm = with_config(|cfg| cfg.vm_name);
    run(server("startup-ok").env("BPFTIME_VM_NAME", "reattach"), 0);
    assert_eq!(with_config(|cfg| cfg.vm_name), vm);
    assert!(poll().is_empty());
    reserve(8).submit(&3u64.to_ne_bytes());
    assert_eq!(poll(), [3u64.to_ne_bytes()]);
    assert!(edit_pid(true, pid_set::remove_pid));
    clear();
    let first = waiting();
    ring();
    bpftime_destroy_global_shm();
    kill_peer(first);
    let second = waiting();
    assert_ne!(map_type(FD), RINGBUF);
    bpftime_destroy_global_shm();
    release(second);
});
