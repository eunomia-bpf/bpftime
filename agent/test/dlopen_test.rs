// SPDX-License-Identifier: MIT
// Copyright (c) 2026, eunomia-bpf org
use super::*;
// Supply the callback suppression flag normally provided by the preload library.
use bpftime_attach_base as _;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::fd::OwnedFd;
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixStream};
use std::path::Path;
use std::ptr::null_mut;
use std::sync::atomic::Ordering::Acquire;
use std::time::Duration;

const HELPER: &str = env!("HELPER");
const TARGET: &str = env!("TARGET_LIB");

// Uprobes use file offsets. A load segment's virtual address can differ
// from its file offset, in particular for the test executable itself.
fn module(addr: Ptr) -> (CString, u64) {
    let maps = fs::read("/proc/self/maps").unwrap();
    let (v, path) = bpftime_attach_common::maps::find(&maps, addr as usize).unwrap();
    (CString::new(path).unwrap(), v.offset + (addr as u64 - v.lo))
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
        let map = unsafe { bpftime_maps_create(self.0, name.as_ptr(), attr) };
        assert_eq!(map, self.0);
        let insns = code.as_ptr().cast();
        let fd = unsafe { bpftime_progs_create(prog, insns, code.len(), name.as_ptr(), kind) };
        assert_eq!(fd, prog);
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
        let mut value = [0; 8];
        let rc = unsafe { map_lookup_copy(self.0, [0; 4].as_ptr(), value.as_mut_ptr(), 8) };
        assert_eq!(rc, 0);
        u64::from_ne_bytes(value)
    }
}

fn reader(stream: UnixStream, seconds: u64) -> BufReader<UnixStream> {
    let timeout = Duration::from_secs(seconds);
    stream.set_read_timeout(Some(timeout)).unwrap();
    BufReader::new(stream)
}

fn reply(socket: &mut BufReader<UnixStream>) -> String {
    let mut line = String::new();
    socket.read_line(&mut line).unwrap();
    line
}

struct Helper(process::Child, BufReader<UnixStream>);

impl Helper {
    fn launch(ipc: Option<&str>) -> Self {
        let mut cmd = preloaded(HELPER, PRELOAD);
        cmd.envs(ipc.map(|enabled| (IPC, enabled)));
        Self::start(cmd, TARGET)
    }

    fn start(mut cmd: Command, path: impl AsRef<OsStr>) -> Self {
        // Keep the child's input open across the original parent's exit.
        let (local, remote) = UnixStream::pair().unwrap();
        let remote = OwnedFd::from(remote);
        cmd.stdin(remote.try_clone().unwrap()).stdout(remote);
        let process = cmd.arg(path).spawn().unwrap();
        let mut child = Self(process, reader(local, 10));
        assert_eq!(reply(&mut child.1), "ready\n");
        child
    }

    fn command(&mut self, byte: u8) -> String {
        self.1.get_mut().write_all(&[byte]).unwrap();
        reply(&mut self.1)
    }

    fn step(&mut self, command: u8) {
        assert_eq!(self.command(command), "done\n");
    }

    fn wait(&mut self) {
        let status = self.0.wait().unwrap();
        assert!(status.success(), "{status}");
    }

    fn finish(mut self) {
        assert!(self.command(b'q').is_empty());
        self.wait();
    }

    fn connect(&self) -> io::Result<UnixStream> {
        let name = format!("bpftime-agent-{}", self.0.id());
        UnixStream::connect_addr(&SocketAddr::from_abstract_name(name)?)
    }

    fn request(&self, command: &[u8]) {
        let mut stream = self.connect().unwrap();
        stream.write_all(command).unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
        assert_eq!(reply(&mut reader(stream, 2)), "ok\n");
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
    let mut child = Helper::launch(Some("1"));
    child.step(b'l');
    child.request(b"detach");
    assert_eq!(child.command(b'u'), "unset\n");

    let _session = session();
    A.target();
    child.request(b"refresh ");
    assert_eq!(child.command(b'u'), "1\n");
    assert_eq!(A.hits(), 0);
    child.step(b'c');
    assert_eq!(A.hits(), 1);
    child.finish();
}

#[test]
fn truncated_segment_has_no_listener() {
    let path = session();
    unsafe { bpftime_destroy_global_shm() };
    let shm = fs::File::options().write(true).open(&*path).unwrap();
    shm.set_len(1).unwrap();
    drop(shm);
    let child = Helper::launch(Some("1"));
    let error = child.connect().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::ConnectionRefused);
    child.finish();
}

#[test]
fn forked_probes() {
    let pid = process::id() as i32;
    for (ipc, active) in [("0", true), ("1", false)] {
        let path = named_session("fork");
        assert_eq!(unsafe { open_server_shm(pid, false) }, Ok(true));
        A.attach("libc.so.6", c"getpgid");
        B.target();
        let mut child = Helper::launch(Some(ipc));
        assert_eq!((A.hits(), B.hits()), (1, 0));

        child.step(b'f');
        child.wait();
        assert!(child.connect().is_err(), "inherited IPC listener");
        leave_shm(pid, true);

        let clients = unsafe { pid_slots(false) }.unwrap();
        let peers = || clients.iter().filter(|s| s.load(Acquire) > 0).count();
        assert_eq!(peers(), usize::from(active));
        assert_eq!(path.exists(), active);
        assert_eq!(A.hits(), if active { 2 } else { 1 });
        child.step(b'n');
        assert_eq!((A.hits(), B.hits()), if active { (3, 1) } else { (1, 0) });
        child.finish();
        assert_eq!(peers(), 0);
        assert!(!path.exists());
    }
}

#[test]
fn unmapped_probe_preserves_active_links() {
    let _session = session();
    A.attach("libc.so.6", c"getpgid");
    B.target();
    let mut child = Helper::launch(None);
    assert_eq!((A.hits(), B.hits()), (1, 0));
    child.step(b'l');
    assert_eq!((A.hits(), B.hits()), (2, 1));
    child.step(b'c');
    assert_eq!((A.hits(), B.hits()), (3, 2));
    child.finish();
}

#[test]
fn link_registered_after_startup() {
    let _session = session();
    A.attach("libc.so.6", c"getpgid");
    let mut child = Helper::launch(None);
    assert_eq!(A.hits(), 1);
    B.target();
    child.step(b'l');
    assert_eq!((A.hits(), B.hits()), (2, 1));
    child.finish();
}

fn alias(path: &str) -> impl Deref<Target = PathBuf> {
    let link = env::temp_dir().join(format!("bpftime-alias-{}.so", process::id()));
    std::os::unix::fs::symlink(path, &link).unwrap();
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

    let _session = session();
    A.create(2);
    let ctx = bpftime_attach_ctx_create();
    assert!(!ctx.is_null());
    assert!(unsafe { bpftime_frida::register(ctx) } >= 0);
    let rc = unsafe { bpftime_attach_ctx_init_from_handlers(ctx, null_mut()) };
    assert_eq!(rc, 0);
    A.probe(c"", module(target as Ptr).1);
    assert_eq!(bpftime_attach_ctx_attach_uninstantiated(ctx), 0);
    assert_eq!(target(1), 2);
    assert_eq!(A.hits(), 1);
    assert_eq!(bpftime_attach_ctx_detach_all(ctx), 0);
    assert_eq!(bpftime_attach_ctx_destroy_all(ctx), 0);
    bpftime_ctx_destroy(ctx);
}

#[test]
fn origin_is_relative_to_caller_even_when_filtered() {
    let _session = session();
    let preload = alias(PRELOAD);
    A.target();
    let name = Path::new(TARGET).file_name().unwrap();
    for origin in ["$ORIGIN", "${ORIGIN}"] {
        let mut cmd = preloaded(HELPER, &*preload);
        cmd.env_remove("LD_LIBRARY_PATH");
        if origin == "${ORIGIN}" {
            cmd.env(DENY, Path::new(HELPER).file_name().unwrap());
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
    use std::{os::unix::process::CommandExt, ptr::null};

    fn transform(exe: &str) -> Command {
        let mut cmd = preloaded(exe, env!("TRANSFORMER"));
        cmd.env("AGENT_SO", PRELOAD)
            .env_remove("BPFTIME_AGENT_USE_DLOPEN");
        cmd
    }

    #[test]
    fn preserves_host_pthread_keys() {
        let _session = session();
        let mut cmd = transform(env!("PTHREAD_HELPER"));
        cmd.env("BPFTIME_SKIP_TEXT_SEGMENT_TRACER", "1");
        assert!(cmd.status().unwrap().success());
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
        A.link(unsafe { probe_event(-1, -1, null(), enter, 2, 0) });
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
