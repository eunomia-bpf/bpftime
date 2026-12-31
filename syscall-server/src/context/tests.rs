// SPDX-License-Identifier: MIT
use super::*;
use bpftime_runtime::sys::abi::{
    self, O_CLOEXEC as CLOEXEC, SYS_DUP3 as DUP3, SYS_EPOLL_CREATE1 as EPOLL_CREATE1,
    SYS_EPOLL_CTL as EPOLL_CTL, SYS_EPOLL_PWAIT as EPOLL_PWAIT, SYS_FACCESSAT as ACCESS,
    SYS_MEMFD_CREATE as MEMFD, SYS_MMAP as MMAP, SYS_MUNMAP as MUNMAP, SYS_OPENAT as OPENAT,
    SYS_PRCTL as PRCTL, SYS_READ as READ, SYS_READLINKAT as READLINKAT, SYS_STATX as STATX,
};
const AT_FDCWD: i64 = abi::AT_FDCWD as i64;
pub(crate) const X86: bool = cfg!(target_arch = "x86_64");
use std::{
    env,
    ffi::CString,
    format,
    fs::{self, File},
    io::{Read, Seek, Write},
    os::unix::{
        fs::{FileExt, MetadataExt},
        io::{AsRawFd, FromRawFd, IntoRawFd},
        process::ExitStatusExt,
    },
    process::Command,
    string::{String, ToString},
    thread, vec,
    vec::Vec,
};

unsafe extern "C" {
    safe fn getpagesize() -> i32;
    pub(crate) fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    pub(crate) fn dup2(old: i32, new: i32) -> i32;
    pub(crate) fn signal(sig: i32, handler: usize) -> usize;
    pub(crate) fn setrlimit(resource: i32, limit: &[u64; 2]) -> i32;
    fn raise(sig: i32) -> i32;
    pub(crate) fn alarm(n: u32) -> u32;
    fn epoll_wait(fd: i32, event: *mut Event, n: i32, t: i32) -> i32;
    fn __real_dlsym(h: Ptr, s: Name) -> Ptr;
    pub(crate) fn __errno_location() -> *mut i32;
}

// Re-exec just this test for process-wide effects (startup, signals, stdio,
// descriptor limits and shared memory). A signal must reach the real child.
pub(crate) fn isolated(modes: &[&str], run: impl FnOnce(&str)) {
    const CASE: &str = "BPFTIME_TEST_CASE";
    if let Ok(mode) = env::var(CASE) {
        run(&mode);
        return;
    }
    let cur = thread::current();
    let test_name = cur.name().expect("name");
    let name = format!("syscall-{}-{:?}", getpid(), cur.id());
    for mode in modes {
        let result = Command::new(env::current_exe().expect("exe"))
            .args(["--exact", test_name, "--nocapture"])
            .env(CASE, mode)
            .env("BPFTIME_GLOBAL_SHM_NAME", &name)
            .env_remove("BPFTIME_RUN_WITH_KERNEL")
            .env_remove("BPFTIME_LOG_OUTPUT")
            .output()
            .expect("ok");
        let _ = fs::remove_file(format!("/dev/shm/{name}"));
        if *mode == "default-term" {
            assert_eq!(result.status.signal(), Some(15), "{result:?}");
        } else {
            assert!(result.status.success(), "{mode}: {result:?}");
            if *mode == "directory" {
                let stderr = String::from_utf8(result.stderr).expect("utf8");
                let dir = stderr
                    .lines()
                    .find(|s| s.contains("bpftime-synthetic-fs-"))
                    .expect("ok");
                assert!(!std::path::Path::new(dir).exists(), "{dir}");
            }
        }
    }
}
pub(crate) fn session(run: impl FnOnce()) {
    isolated(&["server"], |_| {
        assert!(active());
        run()
    })
}
pub(crate) fn check(fd: i32) -> i32 {
    assert!(fd >= 0, "fd {fd}: {}", std::io::Error::last_os_error());
    fd
}
pub(crate) fn fail(rc: i32, error: i32) {
    let errno = std::io::Error::last_os_error().raw_os_error();
    assert_eq!((rc, errno), (-1, Some(error)));
}
pub(super) unsafe fn call(n: i64, args: [i64; 6]) -> i32 {
    edge(unsafe { hooks::dispatch(n, args, 0) }) as i32
}
pub(crate) fn release(fd: i32) {
    let rc = unsafe { call(SYS_CLOSE, [fd.into(), 0, 0, 0, 0, 0]) };
    assert_eq!(rc, 0, "fd {fd}")
}
pub(crate) fn array(n: u32) -> MapAttr {
    MapAttr {
        ty: 2,
        key_size: 4,
        value_size: 8,
        max_ents: n,
        ..MapAttr::default()
    }
}
fn make_map(attr: MapAttr) -> i32 {
    check(unsafe { bpftime_maps_create(-1, c"map".as_ptr(), attr) })
}
pub(crate) fn ring() -> i32 {
    make_map(MapAttr {
        ty: 27,
        max_ents: getpagesize() as u32,
        ..MapAttr::default()
    })
}
pub(crate) fn fd_count() -> usize {
    fs::read_dir("/proc/self/fd").expect("dir").count()
}
pub(crate) fn deny_syscall(nr: i64) {
    let eq = (nr as u64) << 32 | 0x100_0015;
    let prog = [0x20, eq, 0x5_0001_0000_0006, 0x7fff_0000_0000_0006];
    let spec = [4, prog.as_ptr() as u64];
    let arg = spec.as_ptr() as i64;
    assert_eq!(unsafe { raw(PRCTL, 38, 1, 0, 0, 0, 0) }, 0);
    assert_eq!(unsafe { raw(PRCTL, 22, 2, arg, 0, 0, 0) }, 0);
}
pub(super) fn backing(fd: i32) -> String {
    fs::read_link(format!("/proc/self/fd/{fd}"))
        .expect("ok")
        .into_os_string()
        .into_string()
        .expect("ok")
}
pub(crate) fn reserved(fd: i32) {
    assert!(fd >= 3);
    assert_eq!(linux::fcntl(fd, abi::F_GETFD as usize, 0), 1);
    assert_eq!(backing(fd), "/dev/null");
    for f in fs::read_dir("/proc/self/fd").expect("dir").flatten() {
        if let Ok(path) = fs::read_link(f.path()) {
            assert!(!path.to_string_lossy().contains("bpftime-mock."))
        }
    }
}
pub(crate) fn uprobe(path: &CStr, pid: i32) -> i32 {
    let mut event = [0u64; 16];
    event[0] = utils::UPROBE.read() as u64;
    event[7] = path.as_ptr() as u64;
    event[8] = 16;
    let attr = event.as_mut_ptr() as i64;
    let cpu = if pid < 0 { 0 } else { -1 };
    unsafe { call(SYS_PERF_EVENT_OPEN, [attr, pid.into(), cpu, -1, 0, 0]) }
}

pub(crate) static PROBE: AtomicI32 = AtomicI32::new(-2);
pub(crate) unsafe fn probe_syscall(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    let fd = PROBE.load(Relaxed);
    if fd != -2
        && n == SYS_OPENAT
        && unsafe { CStr::from_ptr(b as Name) }
            .to_bytes()
            .starts_with(b"/sys/kernel/")
    {
        return if fd < 0 {
            -2
        } else {
            unsafe { crate::sys::raw_syscall(SYS_DUP, fd.into(), 0, 0, 0, 0, 0) }
        };
    }
    unsafe { crate::sys::raw_syscall(n, a, b, c, d, e, f) }
}
static INTERRUPT: AtomicI32 = AtomicI32::new(0);
static MAP_FD: AtomicI32 = AtomicI32::new(-1);

// Use a real local map for the kernel's info response in the isolated child.
unsafe extern "C" fn map_syscall(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    if n != SYS_BPF {
        return unsafe { probe_syscall(n, a, b, c, d, e, f) };
    }
    KERNEL.store(false, Relaxed);
    let rc = unsafe { hooks::dispatch(SYS_BPF, [a, b, c, 0, 0, 0], 0) };
    KERNEL.store(true, Relaxed);
    if a == 0 {
        MAP_FD.store(rc as i32, Relaxed);
    }
    rc
}

#[no_mangle]
unsafe extern "C" fn __wrap_dlsym(h: Ptr, s: Name) -> Ptr {
    unsafe extern "C" fn poll(fd: i32, event: *mut Event, n: i32, t: i32) -> i32 {
        let sig = INTERRUPT.swap(0, Relaxed);
        if sig != 0 {
            unsafe { raise(sig) };
        }
        unsafe { epoll_wait(fd, event, n, t) }
    }
    if h == NEXT && unsafe { CStr::from_ptr(s) } == c"epoll_wait" {
        poll as *const () as Ptr
    } else if h == NEXT
        && unsafe { CStr::from_ptr(s) } == c"syscall"
        && env::var("BPFTIME_TEST_CASE").as_deref() == Ok("kernel-map")
    {
        map_syscall as *const () as Ptr
    } else {
        unsafe { __real_dlsym(h, s) }
    }
}

#[test]
fn existing_map_returns_host_fd() {
    isolated(&["kernel-map"], |_| {
        assert!(active());
        KERNEL.store(true, Relaxed);
        let mut attr = [2u32, 4, 8, 1];
        let args = [
            0,
            attr.as_mut_ptr() as i64,
            size_of_val(&attr) as i64,
            0,
            0,
            0,
        ];
        let fd = unsafe { hooks::dispatch(SYS_BPF, args, 0) as i32 };
        let host = MAP_FD.load(Relaxed);
        assert!(host >= 3 && is_map(host));
        assert_eq!(fd, host);
        release(fd);
    });
}

#[test]
fn handle_slots() {
    session(|| unsafe {
        let fd = make_map(array(1));
        let ep = check(bpftime_epoll_create());
        for slot in [fd, ep] {
            reserved(slot);
            let live = || {
                if slot == fd {
                    is_map(slot) as i32
                } else {
                    local_epoll::is_epoll(slot)
                }
            };
            assert_eq!(live(), 1);
            let plain = check(fcntl(2, 1030, slot));
            assert_ne!(plain, slot);
            release(plain);
            assert_eq!(live(), 1);
            reserved(slot);
            release(slot);
            assert_eq!(live(), 0);
            assert_eq!(fcntl(slot, 1), -1);
            assert_eq!(fcntl(2, 1030, slot), slot);
            release(slot);
        }
        let before = fd_count();
        assert!(bpftime_maps_create(-1, c"bad".as_ptr(), MapAttr { ty: 12, ..array(1) }) < 0);
        assert_eq!(fd_count(), before);
        release(make_map(array(1)));
        assert_eq!(fd_count(), before);
    })
}

pub(crate) mod epoll;
mod files;
mod preload;
