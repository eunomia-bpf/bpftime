// SPDX-License-Identifier: MIT
// Copyright (c) 2026, eunomia-bpf org
use super::*;
// Supply the callback suppression flag normally provided by the preload library.
use bpftime_attach_base as _;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::linux::net::SocketAddrExt;
use std::os::unix::{
    fs::symlink,
    net::{SocketAddr, UnixStream},
};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::Duration;

const HELPER: &str = env!("HELPER");
const TARGET: &str = env!("TARGET_LIB");
const IPC: &str = "BPFTIME_ENABLE_AGENT_IPC";

extern "C" {}

// Uprobes use file offsets. A load segment's virtual address can differ
// from its file offset, in particular for the test executable itself.
fn module(addr: Ptr) -> (CString, u64) {
    let addr = addr as u64;
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let (lo, hi) = fields.next().unwrap().split_once('-').unwrap();
        let hex = |s| u64::from_str_radix(s, 16).unwrap();
        if (hex(lo)..hex(hi)).contains(&addr) {
            let offset = hex(fields.nth(1).unwrap()) + addr - hex(lo);
            let path = CString::new(&line[line.find('/').unwrap()..]).unwrap();
            return (path, offset);
        }
    }
    panic!("unmapped address {addr:#x}");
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
        let name = CString::new(format!("hits_{}", self.0)).unwrap();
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
        unsafe {
            assert_eq!(bpftime_maps_create(self.0, name.as_ptr(), attr), self.0);
            assert_eq!(
                bpftime_progs_create(prog, code.as_ptr().cast(), code.len(), name.as_ptr(), kind),
                prog
            );
        }
    }

    fn link(self, perf: i32) {
        assert!(perf >= 0);
        // BPF_PERF_EVENT with zero flags and cookie.
        let args = [(self.0 + 1) as u32, perf as u32, 41, 0, 0, 0];
        assert!(unsafe { bpftime_link_create(-1, args.as_ptr().cast_mut().cast()) } >= 0);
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
        let zero = 0u32;
        let value =
            unsafe { bpftime_map_lookup_elem(self.0, (&raw const zero).cast()).cast::<u64>() };
        assert!(!value.is_null());
        unsafe { value.read_volatile() }
    }
}

struct Helper(Child, BufReader<UnixStream>);

impl Helper {
    fn start(cmd: &mut Command, path: impl AsRef<std::ffi::OsStr>) -> Self {
        let (reader, writer) = UnixStream::pair().unwrap();
        reader
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let child = cmd
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(std::os::fd::OwnedFd::from(writer))
            .spawn()
            .unwrap();
        let mut helper = Self(child, BufReader::new(reader));
        helper.expect("ready");
        helper
    }

    fn expect(&mut self, expected: &str) {
        let mut line = String::new();
        self.1.read_line(&mut line).unwrap();
        assert_eq!(line.trim_end_matches('\n'), expected);
    }

    fn send(&mut self, command: u8) {
        self.0
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&[command])
            .unwrap();
    }

    fn step(&mut self, command: u8) {
        self.send(command);
        self.expect("done");
    }

    fn fork(&mut self) -> i32 {
        self.send(b'f');
        let mut pid = String::new();
        self.1.read_line(&mut pid).unwrap();
        pid.trim().parse().unwrap()
    }

    fn finish(mut self) {
        self.send(b'q');
        assert!(self.0.wait().unwrap().success());
    }

    fn connect(&self) -> std::io::Result<UnixStream> {
        let name = format!("bpftime-agent-{}", self.0.id());
        UnixStream::connect_addr(&SocketAddr::from_abstract_name(name)?)
    }

    fn request(&self, command: &[u8]) {
        let mut stream = self.connect().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream.write_all(command).unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
        assert_eq!(
            BufReader::new(stream).lines().next().unwrap().unwrap(),
            "ok"
        );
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
    drop(Session::new());
    let mut child = Helper::start(preloaded(HELPER).env(IPC, "1"), TARGET);
    child.step(b'l');
    child.request(b"detach");
    child.send(b'u');
    child.expect("unset");

    let _session = Session::new();
    A.target();
    child.request(b"refresh ");
    child.send(b'u');
    child.expect("1");
    assert_eq!(A.hits(), 0);
    child.step(b'c');
    assert_eq!(A.hits(), 1);
    child.finish();
}

#[test]
fn truncated_segment_has_no_listener() {
    let _session = Session::new();
    unsafe { bpftime_destroy_global_shm() };
    let path = Path::new("/dev/shm").join(env::var("BPFTIME_GLOBAL_SHM_NAME").unwrap());
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(1)
        .unwrap();
    let child = Helper::start(preloaded(HELPER).env(IPC, "1"), TARGET);
    assert_eq!(
        child.connect().unwrap_err().kind(),
        std::io::ErrorKind::ConnectionRefused
    );
    child.finish();
}

#[test]
fn unmapped_probe_preserves_active_links() {
    let _session = Session::new();
    A.attach("libc.so.6", c"getpgid");
    B.target();
    let mut child = Helper::start(&mut preloaded(HELPER), TARGET);
    assert_eq!((A.hits(), B.hits()), (1, 0));
    child.step(b'l');
    assert_eq!((A.hits(), B.hits()), (2, 1));
    child.step(b'c');
    assert_eq!((A.hits(), B.hits()), (3, 2));
    child.finish();
}

#[test]
fn first_load_after_fork() {
    let _session = Session::new();
    A.attach("libc.so.6", c"getpgid");
    B.target();
    let clients = unsafe { pid_slots(false) }.unwrap();
    let registered = || {
        clients
            .iter()
            .map(|p| p.load(std::sync::atomic::Ordering::Acquire))
            .filter(|&p| p > 0)
    };
    let mut parent = Helper::start(&mut preloaded(HELPER), TARGET);
    let pid = parent.0.id() as i32;
    let child = parent.fork();
    assert!(registered().eq([pid, child]));
    assert_eq!((A.hits(), B.hits()), (2, 1));
    let grandchild = parent.fork();
    assert!(registered().eq([pid, child, grandchild]));
    assert_eq!((A.hits(), B.hits()), (3, 2));
    parent.step(b'q'); // Grandchild exits.
    assert!(registered().eq([pid, child]));
    parent.step(b'q'); // Child exits.
    assert!(registered().eq([pid]));
    parent.step(b'n');
    assert_eq!((A.hits(), B.hits()), (4, 3));
    parent.finish();
    assert!(registered().next().is_none());

    // With a listener thread, only the parent's startup getpgid should count.
    let mut parent = Helper::start(preloaded(HELPER).env(IPC, "1"), TARGET);
    let pid = parent.0.id() as i32;
    let startup = (A.hits(), B.hits());
    assert_eq!(startup, (5, 3));
    parent.fork();
    assert!(registered().eq([pid]));
    assert_eq!((A.hits(), B.hits()), startup);
    parent.step(b'q');
    parent.request(b"try_detach");
    parent.finish();
    assert!(registered().next().is_none());
}

#[test]
fn link_registered_after_startup() {
    let _session = Session::new();
    A.attach("libc.so.6", c"getpgid");
    let mut child = Helper::start(&mut preloaded(HELPER), TARGET);
    assert_eq!(A.hits(), 1);
    B.target();
    child.step(b'l');
    assert_eq!((A.hits(), B.hits()), (2, 1));
    child.finish();
}

struct Alias(PathBuf);

impl Alias {
    fn new(path: &str) -> Self {
        let link = env::temp_dir().join(format!("bpftime-alias-{}.so", process::id()));
        symlink(path, &link).unwrap();
        Self(link)
    }
}

impl Drop for Alias {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn canonical_links_through_symlink() {
    let _session = Session::new();
    let alias = Alias::new(TARGET);
    A.target();
    let mut child = Helper::start(&mut preloaded(HELPER), &alias.0);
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

    let _session = Session::new();
    A.create(2);
    unsafe {
        let ctx = bpftime_attach_ctx_create();
        assert!(!ctx.is_null());
        assert!(bpftime_frida::register(ctx) >= 0);
        assert_eq!(
            bpftime_attach_ctx_init_from_handlers(ctx, std::ptr::null_mut()),
            0
        );
        A.probe(c"", module(target as Ptr).1);
        assert_eq!(bpftime_attach_ctx_attach_uninstantiated(ctx), 0);
        assert_eq!(target(1), 2);
        assert_eq!(A.hits(), 1);
        assert_eq!(bpftime_attach_ctx_detach_all(ctx), 0);
        assert_eq!(bpftime_attach_ctx_destroy_all(ctx), 0);
        bpftime_ctx_destroy(ctx);
    }
}

#[test]
fn origin_is_relative_to_caller_even_when_filtered() {
    let _session = Session::new();
    let preload = Alias::new(PRELOAD);
    A.target();
    let name = Path::new(TARGET).file_name().unwrap().to_str().unwrap();
    for origin in ["$ORIGIN", "${ORIGIN}"] {
        let mut cmd = preloaded(HELPER);
        cmd.env_remove("LD_LIBRARY_PATH")
            .env("LD_PRELOAD", &preload.0);
        if origin == "${ORIGIN}" {
            cmd.env(DENY, Path::new(HELPER).file_name().unwrap());
        }
        let mut child = Helper::start(&mut cmd, format!("{origin}/{name}"));
        child.step(b'l');
        child.finish();
        assert_eq!(A.hits(), 1);
    }
}

#[test]
fn bare_name_uses_caller_runpath_twice() {
    let _session = Session::new();
    B.target();
    let mut child = Helper::start(preloaded(HELPER).env_remove("LD_LIBRARY_PATH"), TARGET);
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
        let mut cmd = preloaded(exe);
        cmd.env("LD_PRELOAD", env!("TRANSFORMER"))
            .env("AGENT_SO", PRELOAD)
            .env_remove("BPFTIME_AGENT_USE_DLOPEN");
        cmd
    }

    #[test]
    fn preserves_host_pthread_keys() {
        let _session = Session::new();
        let status = transform(env!("PTHREAD_HELPER"))
            .env("BPFTIME_SKIP_TEXT_SEGMENT_TRACER", "1")
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    fn low_trampoline_traces_getpgid() {
        extern "C" {
            fn prctl(option: i32, ...) -> i32;
        }
        let _session = Session::new();
        A.create(5); // BPF_PROG_TYPE_TRACEPOINT
        const SYS_GETPGID: i32 = 121;
        let enter = 0x40000000 + 2 * (SYS_GETPGID + 1);
        A.link(unsafe { probe_event(-1, -1, core::ptr::null(), enter as u64, 2, 0) });
        let mut cmd = transform(HELPER);
        cmd.env_remove("BPFTIME_SKIP_TEXT_SEGMENT_TRACER");
        unsafe {
            cmd.pre_exec(|| {
                // Drop CAP_SYS_RAWIO if privileged to force the low trampoline.
                prctl(24, 17usize, 0usize, 0usize, 0usize);
                Ok(())
            });
        }
        let child = Helper::start(&mut cmd, TARGET);
        assert!(A.hits() >= 1);
        child.finish();
    }
}
