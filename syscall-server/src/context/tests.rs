// SPDX-License-Identifier: MIT
use super::*;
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
    pub(crate) fn bpftime_initialize_global_shm(mode: i32);
    pub(crate) fn bpftime_destroy_global_shm();
    pub(crate) fn bpftime_remove_global_shm();
    pub(crate) fn bpftime_handler_name(fd: i32) -> Name;
    fn getpagesize() -> i32;
    pub(crate) fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    pub(crate) fn dup2(old: i32, new: i32) -> i32;
    pub(crate) fn signal(sig: i32, handler: usize) -> usize;
    pub(crate) fn pthread_sigmask(how: i32, mask: *const Mask, old: *mut Mask) -> i32;
    pub(crate) fn setrlimit(resource: i32, limit: &[u64; 2]) -> i32;
    fn __real_dlsym(h: Ptr, s: Name) -> Ptr;
    fn __real_bpftime_perf_event_raw(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64)
        -> i64;
}

// Re-exec just this test for process-wide effects (startup, signals, stdio,
// descriptor limits and shared memory). A signal must reach the real child.
pub(crate) fn isolated(modes: &[&str], run: impl FnOnce(&str)) {
    const CASE: &str = "BPFTIME_TEST_CASE";
    if let Ok(mode) = env::var(CASE) {
        run(&mode);
        return;
    }
    let name = format!("syscall-{}-{:?}", getpid(), thread::current().id());
    for mode in modes {
        let result = Command::new(env::current_exe().unwrap())
            .args(["--exact", thread::current().name().unwrap(), "--nocapture"])
            .env(CASE, mode)
            .env("BPFTIME_GLOBAL_SHM_NAME", &name)
            .env_remove("BPFTIME_RUN_WITH_KERNEL")
            .env_remove("BPFTIME_LOG_OUTPUT")
            .output()
            .unwrap();
        let _ = fs::remove_file(format!("/dev/shm/{name}"));
        if *mode == "default-term" {
            assert_eq!(result.status.signal(), Some(15), "{result:?}");
        } else {
            assert!(result.status.success(), "{mode}: {result:?}");
            if *mode == "directory" {
                let stderr = String::from_utf8(result.stderr).unwrap();
                let dir = stderr
                    .lines()
                    .find(|s| s.contains("bpftime-synthetic-fs-"))
                    .unwrap();
                assert!(!std::path::Path::new(dir).exists(), "{dir}");
            }
        }
    }
}
pub(crate) fn session(run: impl FnOnce()) {
    isolated(&["server"], |_| {
        assert!(unsafe { active() });
        run()
    })
}
pub(crate) fn check(fd: i32) -> i32 {
    assert!(fd >= 0, "fd {fd}: {}", std::io::Error::last_os_error());
    fd
}
pub(crate) fn fail(rc: i32, error: i32) {
    assert_eq!((rc, unsafe { *__errno_location() }), (-1, error));
}
pub(super) unsafe fn call(n: i64, args: [i64; 6]) -> i32 {
    edge(hooks::dispatch(n, args)) as i32
}
pub(crate) fn release(fd: i32) {
    assert_eq!(
        unsafe { call(CLOSE, [fd.into(), 0, 0, 0, 0, 0]) },
        0,
        "fd {fd}"
    )
}
pub(crate) fn array(n: u32) -> MapAttr {
    MapAttr {
        ty: 2,
        key_size: 4,
        value_size: 8,
        max_ents: n,
        ..unsafe { zeroed() }
    }
}
fn make_map(attr: MapAttr) -> i32 {
    check(unsafe { bpftime_maps_create(-1, c"map".as_ptr(), attr) })
}
pub(crate) fn ring() -> i32 {
    make_map(MapAttr {
        ty: 27,
        max_ents: unsafe { getpagesize() } as u32,
        ..unsafe { zeroed() }
    })
}
pub(crate) fn fd_count() -> usize {
    fs::read_dir("/proc/self/fd").unwrap().count()
}
pub(super) fn backing(fd: i32) -> String {
    fs::read_link(format!("/proc/self/fd/{fd}"))
        .unwrap()
        .into_os_string()
        .into_string()
        .unwrap()
}
pub(crate) fn reserved(fd: i32) {
    assert!(fd >= 3);
    assert_eq!(unsafe { fcntl(fd, 1) }, 1);
    assert_eq!(backing(fd), "/dev/null");
    for f in fs::read_dir("/proc/self/fd").unwrap().flatten() {
        if let Ok(path) = fs::read_link(f.path()) {
            assert!(!path.to_string_lossy().contains("bpftime-mock."))
        }
    }
}
pub(crate) fn uprobe(path: &CStr, pid: i32) -> i32 {
    let mut event = [0u64; 16];
    event[0] = utils::determine_uprobe_perf_type() as u64;
    event[7] = path.as_ptr() as u64;
    event[8] = 16;
    let attr = event.as_mut_ptr() as i64;
    let cpu = if pid < 0 { 0 } else { -1 };
    unsafe { call(PERF_EVENT_OPEN, [attr, pid.into(), cpu, -1, 0, 0]) }
}

pub(crate) static PROBE: AtomicI32 = AtomicI32::new(-2);
#[no_mangle]
unsafe extern "C" fn __wrap_bpftime_perf_event_raw(
    n: i64,
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    e: i64,
    f: i64,
) -> i64 {
    let fd = PROBE.load(Relaxed);
    if fd != -2
        && n == OPENAT
        && CStr::from_ptr(b as Name)
            .to_bytes()
            .starts_with(b"/sys/kernel/")
    {
        return if fd < 0 {
            -2
        } else {
            __real_bpftime_perf_event_raw(if X86 { 32 } else { 23 }, fd.into(), 0, 0, 0, 0, 0)
        };
    }
    __real_bpftime_perf_event_raw(n, a, b, c, d, e, f)
}
static INTERRUPT: AtomicI32 = AtomicI32::new(0);
#[no_mangle]
unsafe extern "C" fn __wrap_dlsym(h: Ptr, s: Name) -> Ptr {
    unsafe extern "C" fn poll(fd: i32, event: *mut Event, n: i32, t: i32) -> i32 {
        unsafe extern "C" {
            fn raise(sig: i32) -> i32;
            fn epoll_wait(fd: i32, event: *mut Event, n: i32, t: i32) -> i32;
        }
        let sig = INTERRUPT.swap(0, Relaxed);
        if sig != 0 {
            raise(sig);
        }
        epoll_wait(fd, event, n, t)
    }
    if h == NEXT && CStr::from_ptr(s) == c"epoll_wait" {
        poll as *const () as Ptr
    } else {
        __real_dlsym(h, s)
    }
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
                    bpftime_is_map_fd(slot)
                } else {
                    bpftime_is_epoll_handler(slot)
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

mod epoll;
mod files;
mod preload;
