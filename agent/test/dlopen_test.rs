// SPDX-License-Identifier: MIT
// Copyright (c) 2026, eunomia-bpf org
use super::*;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

const HELPER: &str = env!("agent_dlopen_helper");
const TARGET: &str = env!("agent_dlopen_target");

// Uprobes use file offsets. A load segment's virtual address can differ
// from its file offset, in particular for the test executable itself.
fn module(addr: Ptr) -> (CString, u64) {
    let maps = fs::read("/proc/self/maps").expect("read");
    let (v, path) = bpftime_runtime::maps::find(&maps, addr as usize).expect("find");
    let file = CString::new(path).expect("cstr");
    (file, v.offset + (addr as u64 - v.lo))
}

#[derive(Clone, Copy)]
struct Counter(i32);
const A: Counter = Counter(1200);
const B: Counter = Counter(1202);

impl Counter {
    fn create(self, kind: i32) {
        let attr = MapAttr {
            ty: 2,
            key_size: 4,
            value_size: 8,
            max_ents: 1,
            gpu_thread_count: 1024,
            ..Default::default()
        };
        let name = CString::new(format!("hits_{}", self.0)).expect("cstr");
        // Load the array, look up key zero on the stack and increment the value if present.
        let code = [
            0x1118 | (self.0 as u64) << 32,
            0,                     // r1 = map fd
            0xa2bf,                // r2 = r10
            0xffff_fffc_0000_0207, // r2 -= 4
            0x0262,                // *(u32 *)r2 = 0
            0x1_0000_0085,         // map_lookup_elem
            0x0003_0015,           // if r0 == 0 skip the increment
            0x0179,                // r1 = *(u64 *)r0
            0x1_0000_0107,         // r1 += 1
            0x107b,                // *(u64 *)r0 = r1
            0xb7,
            0x95, // return 0
        ];
        let prog = self.0 + 1;
        let map = unsafe { bpftime_maps_create(self.0, name.as_ptr(), attr) };
        assert_eq!(map, self.0);
        let insns = code.as_ptr().cast();
        let fd = unsafe { bpftime_progs_create(prog, insns, code.len(), name.as_ptr(), kind) };
        assert_eq!(fd, prog);
    }

    fn link(self, perf: i32) {
        assert!(perf >= 0);
        // BPF_PERF_EVENT with zero flags and cookie.
        assert!(attach_link(-1, perf, self.0 + 1, Some(0), 0) >= 0);
    }

    fn probe(self, path: &CStr, offset: u64) {
        self.link(unsafe { bpftime_uprobe_create(-1, -1, path.as_ptr(), offset, false, 0) });
    }

    fn attach(self, path: &str, name: &CStr) {
        self.create(2); // BPF_PROG_TYPE_KPROBE
        with_symbol(path, name, |addr| {
            let (path, offset) = module(addr);
            self.probe(&path, offset);
        });
    }

    fn target(self) {
        self.attach(TARGET, c"bpftime_dlopen_target_func");
    }

    fn hits(self) -> u64 {
        let mut value = [0; 8];
        let rc = unsafe { map_lookup_copy(self.0, [0; 4].as_ptr(), value.as_mut_ptr(), 8) };
        assert_eq!(rc, 0);
        u64::from_ne_bytes(value)
    }
}

fn reader(stream: UnixStream, seconds: u64) -> BufReader<UnixStream> {
    let timeout = Duration::from_secs(seconds);
    stream.set_read_timeout(Some(timeout)).expect("time");
    BufReader::new(stream)
}

fn reply(socket: &mut BufReader<UnixStream>) -> String {
    let mut line = String::new();
    socket.read_line(&mut line).expect("ok");
    line
}

struct Helper(process::Child, BufReader<UnixStream>);

impl Helper {
    fn launch() -> Self {
        Self::start(preloaded(HELPER, PRELOAD), TARGET)
    }

    fn start(mut cmd: Command, path: impl AsRef<OsStr>) -> Self {
        // Keep the child's input open across the original parent's exit.
        let (local, remote) = UnixStream::pair().expect("sock");
        let remote = OwnedFd::from(remote);
        cmd.stdin(remote.try_clone().expect("clone")).stdout(remote);
        let process = cmd.arg(path).spawn().expect("spawn");
        let mut child = Self(process, reader(local, 10));
        assert_eq!(reply(&mut child.1), "ready\n");
        child
    }

    fn command(&mut self, byte: u8) -> String {
        self.1.get_mut().write_all(&[byte]).expect("write");
        reply(&mut self.1)
    }

    fn step(&mut self, command: u8) {
        assert_eq!(self.command(command), "done\n");
    }

    fn wait(&mut self) {
        let status = self.0.wait().expect("status");
        assert!(status.success(), "{status}");
    }

    fn finish(mut self) {
        assert!(self.command(b'q').is_empty());
        self.wait();
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn refresh_after_missing_segment() {
    drop(session());
    let mut child = Helper::launch();
    child.step(b'l');
    child.step(b'd');
    assert_eq!(child.command(b'u'), "unset\n");

    let _session = session();
    A.target();
    child.step(b'r');
    // Post-startup control refresh must not mutate process env via setenv.
    assert_eq!(child.command(b'u'), "unset\n");
    assert_eq!(A.hits(), 0);
    child.step(b'c');
    assert_eq!(A.hits(), 1);
    child.finish();
}

#[test]
fn forked_probes() {
    let pid = process::id() as i32;
    let path = named_session("fork");
    assert_eq!(unsafe { open_server_shm(pid, false) }, Ok(true));
    A.attach("libc.so.6", c"getpgid");
    B.target();
    let mut child = Helper::launch();
    assert_eq!((A.hits(), B.hits()), (1, 0));

    child.step(b'f');
    child.wait();
    leave_shm(pid, true);

    let peers = || with_pid_slots(false, |slots| live_pids(slots).count()).expect("ok");
    assert_eq!(peers(), 1);
    assert!(path.exists());
    assert_eq!(A.hits(), 2);
    child.step(b'n');
    assert_eq!((A.hits(), B.hits()), (3, 1));
    child.finish();
    assert_eq!(peers(), 0);
    assert!(path.exists());
}

#[test]
fn unmapped_probe_preserves_active_links() {
    let _session = session();
    A.attach("libc.so.6", c"getpgid");
    B.target();
    let mut child = Helper::launch();
    assert_eq!((A.hits(), B.hits()), (1, 0));
    child.step(b'l');
    assert_eq!((A.hits(), B.hits()), (2, 1));
    child.step(b'c');
    assert_eq!((A.hits(), B.hits()), (3, 2));
    child.finish();
}

#[test]
fn pid_scoped_probes() {
    let _session = session();
    let mut first = Helper::launch();
    let mut second = Helper::launch();
    first.step(b'l');
    second.step(b'l');
    for (counter, pid) in [(A, first.0.id()), (B, second.0.id())] {
        counter.create(2);
        with_symbol(TARGET, c"bpftime_dlopen_target_func", |addr| {
            let (path, offset) = module(addr);
            counter.link(unsafe {
                bpftime_uprobe_create(-1, pid as i32, path.as_ptr(), offset, false, 0)
            });
        });
    }
    first.step(b'r');
    second.step(b'r');
    first.step(b'c');
    assert_eq!((A.hits(), B.hits()), (1, 0));
    second.step(b'c');
    assert_eq!((A.hits(), B.hits()), (1, 1));
    first.step(b't');
    assert_eq!((A.hits(), B.hits()), (2, 1));
    second.step(b't');
    assert_eq!((A.hits(), B.hits()), (2, 2));
    first.finish();
    second.finish();
}

#[test]
fn link_registered_after_startup() {
    let _session = session();
    A.attach("libc.so.6", c"getpgid");
    let mut child = Helper::launch();
    assert_eq!(A.hits(), 1);
    B.target();
    child.step(b'r');
    child.step(b'l');
    assert_eq!((A.hits(), B.hits()), (2, 1));
    child.finish();
}

fn alias(path: &str) -> impl Deref<Target = PathBuf> {
    let link = env::temp_dir().join(format!("bpftime-alias-{}.so", process::id()));
    std::os::unix::fs::symlink(path, &link).expect("link");
    DropGuard::new(link, |path| {
        let _ = fs::remove_file(path);
    })
}

#[test]
fn canonical_links_through_symlink() {
    let _session = session();
    let alias = alias(TARGET);
    A.target();
    let mut child = Helper::start(preloaded(HELPER, PRELOAD), &*alias);
    assert_eq!(A.hits(), 0);
    child.step(b'l');
    assert_eq!(A.hits(), 1);
    child.step(b'c');
    assert_eq!(A.hits(), 2);
    B.target();
    child.step(b'l');
    assert_eq!((A.hits(), B.hits()), (3, 1));
    child.finish();
}

#[test]
fn pending_main_program_probe() {
    #[inline(never)]
    extern "C" fn target(value: i32) -> i32 {
        std::hint::black_box(value) + 1
    }

    extern "C" {
        fn fork() -> i32;
        fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
        fn _exit(rc: i32) -> !;
    }

    let _session = session();
    A.create(2);
    let off = module(target as Ptr).1;
    // Fork a single-threaded child so default inline hooks patch without RT-signal quiesce.
    let pid = unsafe { fork() };
    if pid == 0 {
        let ctx = bpftime_attach_ctx_create();
        assert!(!ctx.is_null());
        #[cfg(uprobe = "frida")]
        assert!(bpftime_frida::register(ctx) >= 0);
        #[cfg(uprobe = "inline")]
        assert!(bpftime_inline_hook::register(ctx) >= 0);
        #[cfg(uprobe = "trap")]
        assert!(bpftime_trap::register(ctx) >= 0);
        assert_eq!(ctx_run(ctx, 0, -1), 0);
        A.probe(c"", off);
        assert_eq!(ctx_run(ctx, 1, -1), 0);
        assert_eq!(target(1), 2);
        assert_eq!(ctx_run(ctx, 4, -1), 0);
        assert_eq!(ctx_run(ctx, 5, -1), 0);
        close_context(ctx);
        unsafe { _exit(0) };
    }
    let mut status = 0;
    assert!(pid > 0 && unsafe { waitpid(pid, &mut status, 0) } == pid && status == 0);
    assert_eq!(A.hits(), 1);
}

#[test]
fn origin_is_relative_to_caller_even_when_filtered() {
    let _session = session();
    let preload = alias(PRELOAD);
    A.target();
    let name = Path::new(TARGET).file_name().expect("name");
    for origin in ["$ORIGIN", "${ORIGIN}"] {
        let mut cmd = preloaded(HELPER, &*preload);
        cmd.env_remove("LD_LIBRARY_PATH");
        if origin == "${ORIGIN}" {
            cmd.env(DENY, Path::new(HELPER).file_name().expect("name"));
        }
        let mut child = Helper::start(cmd, Path::new(origin).join(name));
        child.step(b'l');
        child.finish();
        assert_eq!(A.hits(), 1);
    }
}

#[test]
fn bare_name_uses_caller_runpath_twice() {
    let _session = session();
    B.target();
    let mut cmd = preloaded(HELPER, PRELOAD);
    cmd.env_remove("LD_LIBRARY_PATH");
    let mut child = Helper::start(cmd, TARGET);
    for hits in 1..=2 {
        child.step(b'n');
        assert_eq!(B.hits(), hits);
    }
    child.finish();
}

#[cfg(target_arch = "x86_64")]
mod transformer {
    use super::*;
    use std::os::unix::process::CommandExt;

    fn transform(exe: &str) -> Command {
        let mut cmd = preloaded(exe, env!("TRANSFORMER"));
        cmd.env("AGENT_SO", PRELOAD)
            .env_remove("BPFTIME_AGENT_USE_DLOPEN");
        cmd
    }

    #[test]
    fn preserves_host_pthread_keys() {
        let _session = session();
        let mut cmd = transform(env!("transformer_pthread_key_helper"));
        cmd.env("BPFTIME_SKIP_TEXT_SEGMENT_TRACER", "1");
        assert!(cmd.status().expect("status").success());
    }

    #[test]
    fn low_trampoline_traces_getpgid() {
        extern "C" {
            fn prctl(option: i32, ...) -> i32;
        }
        let _session = session();
        A.create(5); // BPF_PROG_TYPE_TRACEPOINT
        const SYS_GETPGID: u64 = 121;
        let enter = 0x40000000 + 2 * (SYS_GETPGID + 1);
        A.link(probe_event(-1, -1, &[], enter, 2, 0));
        let mut cmd = transform(HELPER);
        cmd.env_remove("BPFTIME_SKIP_TEXT_SEGMENT_TRACER");
        unsafe {
            cmd.pre_exec(|| {
                // Drop CAP_SYS_RAWIO if privileged to force the low trampoline.
                prctl(24, 17usize, 0usize, 0usize, 0usize);
                Ok(())
            });
        }
        let child = Helper::start(cmd, TARGET);
        assert!(A.hits() >= 1);
        child.finish();
    }
}

#[test]
fn dso_origin_runpath_dlopen() {
    let _session = session();
    let dir = env::temp_dir().join(format!("bpftime-origin-{}", process::id()));
    let sub = dir.join("sub");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&sub).expect("create");
    let _cleanup = DropGuard::new(dir.clone(), |d| {
        let _ = fs::remove_dir_all(d);
    });
    let leaf = sub.join("libbpftime_origin_leaf.so");
    fs::copy(TARGET, &leaf).expect("copy");
    let caller_c = dir.join("caller.c");
    let caller_so = dir.join("libbpftime_origin_caller.so");
    fs::write(
        &caller_c,
        r#"#define _GNU_SOURCE
    #include <dlfcn.h>
    __attribute__((constructor)) static void init_caller(void) {
    (void)dlsym(RTLD_DEFAULT, "malloc");
    (void)dlopen("libbpftime_nonexistent_origin_probe.so", RTLD_NOW | RTLD_LOCAL);
    }
    int bpftime_open_relative_target(void) {
    void *h = dlopen("libbpftime_origin_leaf.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) return -1;
    int (*fn)(int) = (int (*)(int))dlsym(h, "bpftime_dlopen_target_func");
    return fn ? fn(10) : -2;
    }
    "#,
    )
    .expect("ok");
    let status = process::Command::new("cc")
        .args(["-shared", "-fPIC", "-Wl,-rpath,$ORIGIN/sub", "-o"])
        .arg(&caller_so)
        .arg(&caller_c)
        .arg("-ldl")
        .status()
        .expect("ok");
    assert!(status.success(), "cc failed building $ORIGIN caller DSO");

    A.attach(leaf.to_str().expect("utf8"), c"bpftime_dlopen_target_func");
    let mut child = Helper::start(preloaded(HELPER, PRELOAD), &caller_so);
    assert_eq!(A.hits(), 0);
    child.step(b'o');
    assert_eq!(A.hits(), 1);
    child.finish();
}
