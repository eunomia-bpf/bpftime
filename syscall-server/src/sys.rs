// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Direct kernel calls used without going through libc interception.
use super::*;
#[cfg(target_os = "linux")]
use core::mem::MaybeUninit;
use core::sync::atomic::AtomicBool;
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
use core::sync::atomic::AtomicU32;

#[cfg(native_tests)]
pub(super) use crate::context::tests::probe_syscall as raw;
#[cfg(target_os = "macos")]
use bpftime_perf_event as _;
#[cfg(all(not(target_os = "macos"), not(native_tests)))]
pub(super) use bpftime_perf_event::raw;

#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub(super) static LISTENER: AtomicU32 = AtomicU32::new(0);

// POSIX dlsym returns a nullable code address. Only the caller knows the
// symbol's ABI, so conversion still requires an unsafe context at the call.
#[cfg(all(target_os = "linux", feature = "context"))]
macro_rules! symbol {
    ($p:expr, ($($ty:ty),*) -> $ret:ty) => {
        core::mem::transmute::<Ptr, Option<unsafe extern "C" fn($($ty),*) -> $ret>>($p)
    };
}

// Nested log writes skip the batch. Only the winner borrows the buffer.
pub(super) fn with_output(f: impl FnOnce(&mut log_output::Output<64>)) {
    static BUSY: AtomicBool = AtomicBool::new(false);
    static OUTPUT: Bss<log_output::Output<64>> = Bss::new(log_output::Output::EMPTY);
    try_with(&BUSY, || f(unsafe { &mut *OUTPUT.0.get() }))
}

// The runtime accepts arbitrary descriptor numbers. Returned addresses
// serve only as opaque identities, never as Rust references.
#[cfg(target_os = "linux")]
pub(super) type Mask = [u64; 16];
unsafe extern "C" {
    pub(super) safe fn getpid() -> i32;
    pub(super) safe fn atexit(f: extern "C" fn()) -> i32;
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    pub(super) fn __errno_location() -> *mut i32;
    #[cfg(target_os = "linux")]
    pub(super) safe fn pthread_sigmask(how: i32, s: Option<&Mask>, o: Option<&mut Mask>) -> i32;
    #[cfg(target_os = "linux")]
    fn pselect(n: i32, r: Ptr, w: Ptr, e: Ptr, t: &[i64; 2], mask: Option<&Mask>) -> i32;
    #[cfg(all(target_os = "linux", feature = "context"))]
    pub(super) safe fn pthread_self() -> usize;
}

pub(super) fn set_errno(err: i32) {
    unsafe { *__errno_location() = err };
}
pub(super) fn posix(rc: i32) -> i32 {
    return_if!(rc >= 0, rc);
    set_errno(rc.wrapping_neg());
    -1
}
pub(super) fn emit_log(level: i32, bytes: &[u8]) {
    unsafe { log_emit(level, bytes) }
}
// The compiled logger probes stdout before accepting the configured sink.
// Only references within the preload library bind here. The host keeps its
// own isatty, including normal errno reporting.
#[export_name = "__wrap_isatty"]
pub(super) extern "C" fn terminal(fd: i32) -> i32 {
    i32::from(io(Io::Terminal(fd, &mut [0; 8])) == 0)
}
#[no_mangle]
pub(super) extern "C" fn bpftime_epoll_create() -> i32 {
    // The allocator must see the local epoll slots before choosing a descriptor.
    unsafe { bpftime_epoll_hook(Some(local_epoll::is_epoll)) };
    let fd = bpftime_reserve_fd();
    return_if!(fd < 0, posix(if fd == -ENOSPC { fd } else { -EINVAL }));
    return_if!(local_epoll::create(fd) >= 0, fd);
    unsafe { bpftime_release_fd(fd) };
    posix(-ENOSPC)
}
#[no_mangle]
pub(super) extern "C" fn bpftime_add_ringbuf_fd_to_epoll(fd: i32, ep: i32, data: u64) -> i32 {
    posix(local_epoll::add(fd, ep, || data, true))
}
#[cfg(target_os = "linux")]
fn wait_events(ep: u64, out: &mut [MaybeUninit<Event>], ms: i32, host: impl Fn() -> i32) -> i32 {
    let deadline = (ms > 0).then(|| clock(1) + ms as u64 * 1_000_000);
    // Block SIGINT and SIGTERM between scans. pselect temporarily restores
    // the original signal mask and reports a pending stop as EINTR.
    let (mut stop, mut old) = ([0; 16], [0; 16]);
    stop[0] = (1 << 1) | (1 << 14);
    let mask = (ms != 0 && pthread_sigmask(0, Some(&stop), Some(&mut old)) == 0).then_some(&old);
    let rc = (|| loop {
        return_if!(!local_epoll::live(ep), -EBADF);
        let rc = host();
        return_if!(!local_epoll::live(ep), -EBADF);
        return_if!(rc != 0, rc);
        let n = local_epoll::poll(ep, out.len() as i32, |i, data| {
            out[i].write(Event { events: 1, data });
        });
        let expired = deadline.is_some_and(|end| clock(1) >= end);
        return_if!(n != 0 || ms == 0 || expired, n);
        let rc = unsafe { pselect(0, null_mut(), null_mut(), null_mut(), &[0, 1_000_000], mask) };
        return_if!(rc < 0, native(rc));
    })();
    let _ = mask.map(|m| pthread_sigmask(2, Some(m), None));
    rc
}
#[cfg(target_os = "linux")]
pub(super) unsafe fn wait_local(e: u64, p: *mut Event, n: i32, t: i32, f: impl Fn() -> i32) -> i32 {
    return_if!(n <= 0, -EINVAL);
    return_if!(p.is_null(), -14);
    let out = unsafe { core::slice::from_raw_parts_mut(p.cast(), n as usize) };
    wait_events(e, out, t, f)
}
#[cfg(target_os = "linux")]
#[no_mangle]
pub(super) unsafe extern "C" fn bpftime_epoll_wait(fd: i32, p: *mut Event, n: i32, t: i32) -> i32 {
    return_if!(t < -1 || n <= 0, posix(-EINVAL));
    let ep = some_or_return!(local_epoll::owner(fd), posix(-EBADF));
    posix(unsafe { wait_local(ep, p, n, t, || 0) })
}

pub(super) const AT_FDCWD: i64 = -100;
pub(super) const CLOEXEC: i32 = 0o2000000;
const DARWIN: bool = cfg!(target_os = "macos");
pub(super) const X86: bool = cfg!(target_arch = "x86_64");
const ARM64: bool = cfg!(target_arch = "aarch64");
#[cfg(feature = "context")]
pub(super) const DIRECTORY: i64 = if ARM64 { 0o40000 } else { 0o200000 };
pub(super) const NOFOLLOW: i64 = if ARM64 { 0o100000 } else { 0o400000 };

#[repr(C)]
#[derive(Default)]
pub(super) struct Stat(pub [u64; 18]);
impl Stat {
    pub(crate) fn kind(&self) -> u32 {
        let linux = self.0[if X86 { 3 } else { 2 }];
        (if DARWIN { self.0[0] >> 32 } else { linux }) as u32 & 0o170000
    }
    pub(crate) fn size(&self) -> usize {
        self.0[if DARWIN { 12 } else { 6 }] as usize
    }
    pub(crate) fn same(&self, other: &Self) -> bool {
        let mask = if DARWIN { 0xffffffff } else { u64::MAX };
        self.0[0] & mask == other.0[0] & mask && self.0[1] == other.0[1]
    }
    pub fn fd(fd: i64) -> Option<Self> {
        let mut s = Self::default();
        (io(Io::Stat(fd, &mut s)) == 0).then_some(s)
    }
    pub fn path(name: &CStr, flags: i64) -> Result<Self, i32> {
        let mut s = Self::default();
        let rc = io(Io::StatAt(name, &mut s, flags));
        (rc == 0).then_some(s).ok_or(rc as i32)
    }
}
#[repr(C)]
pub(super) struct PollFd(pub i32, pub i16, pub i16);

macro_rules! numbers {
    ($($name:ident: $x86:literal, $generic:literal;)*) => {
        $(pub(crate) const $name: i64 = if X86 { $x86 } else { $generic };)*
    };
}
macro_rules! file_ops {
    ($($op:ident($($arg:ident: $ty:ty),*) => $nr:ident $(($x:literal, $g:literal))? [$($e:expr),*];)*) => {
        numbers! { $($($nr: $x, $g;)?)* }
        #[allow(dead_code)]
        pub(super) enum Io<'a> { $($op($($ty),*)),* }
        #[cfg(not(target_os = "macos"))]
        #[inline]
        pub(super) fn io(op: Io<'_>) -> i64 {
            let (nr, [a, b, c, d]) = match op { $(Io::$op($($arg),*) => ($nr, [$($e),*])),* };
            unsafe { raw(nr, a, b, c, d, 0, 0) }
        }
    };
}
file_ops! {
    Open(p: &'a CStr, f: i64, m: i64) => OPENAT(257, 56) [AT_FDCWD, p.as_ptr() as i64, f, m];
    Close(fd: i64) => CLOSE(3, 57) [fd, 0, 0, 0];
    Stat(fd: i64, st: &'a mut Stat) => FSTAT(5, 80) [fd, &raw mut *st as i64, 0, 0];
    StatAt(p: &'a CStr, st: &'a mut Stat, f: i64) => FSTATAT(262, 79)
        [AT_FDCWD, p.as_ptr() as i64, &raw mut *st as i64, f];
    Read(fd: i64, s: &'a mut [u8]) => READ(0, 63) [fd, s.as_mut_ptr() as i64, s.len() as i64, 0];
    Link(p: &'a CStr, s: &'a mut [u8]) => READLINKAT(267, 78)
        [AT_FDCWD, p.as_ptr() as i64, s.as_mut_ptr() as i64, s.len() as i64];
    Random(n: &'a mut u32) => GETRANDOM(318, 278) [&raw mut *n as i64, 4, 0, 0];
    Write(fd: i64, s: &'a [u8]) => WRITE(1, 64) [fd, s.as_ptr() as i64, s.len() as i64, 0];
    Send(fd: i64, s: &'a [u8]) => SENDTO(44, 206) [fd, s.as_ptr() as i64, s.len() as i64, 0x4040];
    Mkdir(p: &'a CStr, m: i64) => MKDIRAT(258, 34) [AT_FDCWD, p.as_ptr() as i64, m, 0];
    Unlink(fd: i64, p: &'a CStr, f: i64) => UNLINKAT(263, 35) [fd, p.as_ptr() as i64, f, 0];
    Rename(p: &'a CStr, q: &'a CStr) => RENAMEAT(264, 38)
        [AT_FDCWD, p.as_ptr() as i64, AT_FDCWD, q.as_ptr() as i64];
    Lock(fd: i64) => FLOCK(73, 32) [fd, 2 | 4, 0, 0];
    Fcntl(fd: i32, c: i32, a: i64) => FCNTL(72, 25) [fd.into(), c.into(), a, 0];
    Truncate(fd: i64) => FTRUNCATE(77, 46) [fd, 0, 0, 0];
    Rewind(fd: i64) => LSEEK(8, 62) [fd, 0, 0, 0];
    ReadOnly(fd: i64) => FCHMOD(91, 52) [fd, 0o400, 0, 0];
    Terminal(fd: i32, b: &'a mut [u64; 8]) => IOCTL(16, 29) [fd.into(), 0x5401, b.as_mut_ptr() as _, 0];
    Poll(p: &'a mut PollFd, t: &'a mut [i64; 2]) => PPOLL(271, 73)
        [&raw mut *p as i64, 1, t.as_mut_ptr() as i64, 0];
    Memfd(p: &'a CStr, f: i64) => MEMFD(319, 279) [p.as_ptr() as i64, f, 0, 0];
    Dup1(fd: i32) => DUP(32, 23) [fd.into(), 0, 0, 0];
    Dup3(fd: i32, to: i32, f: i32) => DUP3(292, 24) [fd.into(), to.into(), f.into(), 0];
}
pub(super) struct Fd(pub i64);
impl Fd {
    pub(crate) fn new(fd: i64) -> Result<Self, i64> {
        (fd >= 0).then(|| Self(fd)).ok_or(fd)
    }
    #[cfg(feature = "context")]
    pub fn read(&self, buf: &mut [u8]) -> Option<usize> {
        usize::try_from(retry(|| io(Io::Read(self.0, buf)))).ok()
    }
}
#[cfg(feature = "context")]
pub(super) fn retry(mut op: impl FnMut() -> i64) -> i64 {
    loop {
        let n = op();
        return_if!(n != -4, n);
    }
}
impl Drop for Fd {
    fn drop(&mut self) {
        io(Io::Close(self.0));
    }
}
pub(super) fn cstr(bytes: &[u8]) -> Option<&CStr> {
    CStr::from_bytes_until_nul(bytes).ok()
}
pub(super) fn open_cstr(path: &CStr, flags: i64, mode: i64) -> Result<Fd, i64> {
    Fd::new(io(Io::Open(path, flags | i64::from(CLOEXEC), mode)))
}
pub(super) fn join(buf: &mut [u8], parts: &[&[u8]]) -> Option<usize> {
    parts.iter().try_fold(0, |at, part| append(buf, at, part))
}
pub(super) fn append(buf: &mut [u8], at: usize, bytes: &[u8]) -> Option<usize> {
    let end = at.checked_add(bytes.len())?;
    *buf.get_mut(end)? = 0;
    buf.get_mut(at..end)?.copy_from_slice(bytes);
    Some(end)
}

#[cfg(target_os = "macos")]
pub(super) fn io(op: Io<'_>) -> i64 {
    type Name = *const core::ffi::c_char;
    unsafe extern "C" {
        fn open(path: Name, flags: i32, ...) -> i32;
        safe fn close(fd: i32) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, len: usize) -> isize;
        fn mkdir(path: Name, mode: u16) -> i32;
        fn rename(from: Name, to: Name) -> i32;
        safe fn flock(fd: i32, flags: i32) -> i32;
        #[cfg_attr(target_arch = "x86_64", link_name = "fstat$INODE64")]
        safe fn fstat(fd: i32, st: &mut Stat) -> i32;
        #[cfg_attr(target_arch = "x86_64", link_name = "lstat$INODE64")]
        fn lstat(path: Name, st: *mut Stat) -> i32;
    }
    const LOG: i32 = 1 | 0x200 | 8 | 4 | 0x100 | 0x1000000;
    let rc = match op {
        Io::Open(p, f, m) if f & 0o2000 != 0 => unsafe { open(p.as_ptr(), LOG, m as i32) }.into(),
        Io::Close(fd) => close(fd as i32).into(),
        Io::Write(fd, s) => (unsafe { write(fd as i32, s.as_ptr().cast(), s.len()) }) as i64,
        Io::Mkdir(p, m) => unsafe { mkdir(p.as_ptr(), m as u16) }.into(),
        Io::Rename(p, q) => unsafe { rename(p.as_ptr(), q.as_ptr()) }.into(),
        Io::Lock(fd) => flock(fd as i32, 2 | 4).into(),
        Io::Stat(fd, st) => fstat(fd as i32, st).into(),
        Io::StatAt(p, st, _) => unsafe { lstat(p.as_ptr(), st) }.into(),
        _ => return -78,
    };
    return_if!(rc < 0, -i64::from(host_errno()));
    rc
}
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
numbers! {
    STATFS: 137, 43; STATX: 332, 291; ACCESS: 269, 48; PERF_EVENT_OPEN: 298, 241;
    BPF: 321, 280; MMAP: 9, 222; MUNMAP: 11, 215; PRLIMIT64: 302, 261;
    SETRLIMIT: 160, 164; EPOLL_CREATE1: 291, 20; EPOLL_CTL: 233, 21;
    EPOLL_PWAIT: 281, 22; EVENTFD2: 290, 19; ACCESS2: 439, 439;
}

#[cfg(all(target_os = "linux", feature = "context"))]
mod backend {
    use super::*;
    use bpftime_attach_common::linux::{getenv, MappedRegion};
    use core::ptr::{copy_nonoverlapping, null};

    unsafe extern "C" {
        fn setenv(key: Name, value: Name, overwrite: i32) -> i32;
        fn unsetenv(key: Name) -> i32;
        fn regcomp(re: Ptr, pattern: Name, flags: i32) -> i32;
        fn regexec(re: Ptr, text: Name, n: usize, m: &mut [i32; 2], flags: i32) -> i32;
        fn regfree(re: Ptr);
        #[cfg(feature = "cuda")]
        safe fn cuInit(flags: u32) -> i32;
    }
    pub(crate) fn set_env(key: &CStr, value: Option<&CStr>) {
        match value {
            Some(v) => unsafe { setenv(key.as_ptr(), v.as_ptr(), 0) },
            None => unsafe { unsetenv(key.as_ptr()) },
        };
    }
    pub(crate) fn init_session(pid: i32, external_btf: bool) -> Option<bool> {
        bootstrap(unsafe { &mut *agent_config().cast_mut() });
        let reset = unsafe { open_server_shm(pid, external_btf) }.ok()?;
        #[cfg(feature = "cuda")]
        return_if!(cuInit(0) != 0, None);
        Some(reset)
    }
    // Only the owner of LOCK accesses the synthetic directory path and creator PID.
    pub(crate) fn synth_dir<T>(f: impl FnOnce(&mut Path, &mut i32, i32) -> T) -> T {
        static LOCK: AtomicU32 = AtomicU32::new(0);
        static DIR: Bss<(Path, i32)> = Bss::new(([0; 4096], 0));
        let pid = getpid();
        let _guard = lock(&LOCK, pid as u32);
        let (path, owner) = unsafe { &mut *DIR.0.get() };
        f(path, owner, pid)
    }

    // Optional providers live beside the preload library. Resolve them only when
    // a request actually needs a compiler or a verifier.
    #[cfg(any(feature = "llvm-aot", feature = "verifier"))]
    fn provider(name: &CStr) -> Ptr {
        use bpftime_attach_common::linux::{dlsym, DlHandle};
        use core::sync::atomic::{AtomicPtr, Ordering::*};
        static MODULE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
        // SAFETY: the winning dlopen reference lives for the process. Only
        // the redundant reference from a concurrent open is released.
        let mut handle = MODULE.load(Acquire);
        if handle.is_null() {
            let so = c"$ORIGIN/libbpftime-syscall-backends.so";
            let module = some_or_return!(unsafe { DlHandle::open(so, 2) }, null_mut());
            handle = module.as_raw();
            match MODULE.compare_exchange(null_mut(), handle, AcqRel, Acquire) {
                Ok(_) => core::mem::forget(module),
                Err(old) => handle = old,
            }
        }
        unsafe { dlsym(handle, name.as_ptr()) }
    }
    #[cfg(feature = "verifier")]
    pub(crate) fn verify_program(kind: i32, code: &[u8]) -> Result<(), i32> {
        let sec = match kind {
            1 => c"uprobe",
            2 => c"kprobe/",
            5 => c"tracepoint",
            _ => return Ok(()),
        };
        let mode = unsafe { (*bpftime_config()).verifier_mode };
        return_if!(mode == 2, Ok(()));
        type H = unsafe extern "C" fn(u32, usize, *mut i32) -> Name;
        type M = unsafe extern "C" fn(i32, *mut [u32; 4]) -> bool;
        type R = unsafe extern "C" fn(*const u8, usize);
        unsafe extern "C" fn helper(group: u32, i: usize, id: *mut i32) -> Name {
            let cfg = unsafe { &*bpftime_config() };
            let h = match group {
                1 if cfg.enable_kernel_helper_group => helper_entries(1),
                2 if cfg.enable_shm_maps_helper_group => helper_entries(2),
                3 if cfg.enable_ufunc_helper_group => helper_entries(3),
                _ => return null(),
            };
            let h = some_or_return!(h.get(i), null());
            unsafe { id.write(h.id as i32) };
            h.name
        }
        unsafe extern "C" fn map(fd: i32, out: *mut [u32; 4]) -> bool {
            let a = some_or_return!(handler_fields(fd, 1, |h| h.attr), false);
            unsafe { out.write([a.ty as u32, a.key_size, a.value_size, a.max_ents]) };
            true
        }
        unsafe extern "C" fn report(p: *const u8, n: usize) {
            let lvl = 3 + i32::from(unsafe { (*bpftime_config()).verifier_mode } == 1);
            log_output::message(lvl, unsafe { core::slice::from_raw_parts(p, n) });
        }
        let p = provider(c"bpftime_verify_program");
        let f = unsafe { symbol!(p, (*const u64, usize, Name, H, M, R) -> bool) };
        let Some(f) = f else {
            log_output::message(4, b"Verifier unavailable");
            return Err(-38);
        };
        let (ptr, n) = (code.as_ptr().cast(), code.len() / 8);
        let ok = unsafe { f(ptr, n, sec.as_ptr(), helper, map, report) };
        (ok || mode != 1).then_some(()).ok_or(-EINVAL)
    }
    // Match the complete program name. The regex storage stays on the stack;
    // libc owns its compiled representation until regfree.
    pub(crate) fn matches_not_load(name: &CStr) -> bool {
        let pat = unsafe { getenv(c"BPFTIME_NOT_LOAD_PATTERN".as_ptr()) };
        return_if!(pat.is_null() || unsafe { *pat } == 0, false);
        let (mut storage, mut m) = ([0u64; 32], [0; 2]);
        let re = storage.as_mut_ptr().cast();
        return_if!(unsafe { regcomp(re, pat, 1) } != 0, false);
        let rc = unsafe { regexec(re, name.as_ptr(), 1, &mut m, 0) };
        unsafe { regfree(re) };
        rc == 0 && m == [0, name.count_bytes() as i32]
    }
    pub(crate) fn publish_prog(fd: i32, code: &[u8], name: &CStr, ty: i32) -> i32 {
        let (ptr, n) = (code.as_ptr(), code.len() / 8);
        #[cfg(feature = "llvm-aot")]
        if n != 0 && unsafe { (*bpftime_config()).jit_enabled } {
            let (cuda, rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
            let host = bpftime_attach_common::device_program(name.to_bytes(), cuda, rocm);
            if host == (false, false) {
                type P =
                    unsafe extern "C" fn(i32, *const u8, usize, Name, i32, *const u8, usize) -> i32;
                let p = provider(c"bpftime_compile_prog");
                let f = unsafe { symbol!(p, (i32, *const u8, usize, Name, i32, P) -> i32) };
                let f = some_or_return!(f, -38);
                return unsafe { f(fd, ptr, n, name.as_ptr(), ty, bpftime_publish_prog) };
            }
        }
        unsafe { bpftime_progs_create(fd, ptr, n, name.as_ptr(), ty) }
    }
    // Return the program result and the average execution time in nanoseconds.
    pub(crate) fn execute(fd: i32, mem: Option<&mut [u8]>, repeat: u32) -> Result<(u32, u32), i32> {
        let h = handler_fields(fd, 3, Handler::snapshot).ok_or(-EINVAL)?;
        let insns = h.data();
        let bad = insns.is_null() || h.aux == 0 || h.len / 8 != h.aux;
        return_if!(bad, Err(-EINVAL));
        let (cpu, tls) = (execution_tls().ok_or(-ENOSPC)?, helper_tls());
        return_if!(tls.is_null(), Err(-ENOSPC));
        // The VM may relocate instructions. Never modify the shared handler.
        let code = MappedRegion::writable(h.len)?;
        unsafe { copy_nonoverlapping(insns, code.as_ptr().cast(), h.len) };
        let mut prog: ProgState = unsafe { core::mem::zeroed() };
        (prog.owner, prog.fd) = ((&raw const prog).cast(), fd);
        (prog.name, prog.data, prog.count) = (h.name.as_ptr(), code.as_ptr(), h.aux);
        (prog.cuda, prog.rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
        unsafe { rs_prog_init(&mut prog, (*bpftime_config()).vm_name.as_ptr()) };
        let (ptr, len) = mem.map_or((null_mut(), 0), |s| (s.as_mut_ptr().cast(), s.len()));
        let result = if unsafe { load_program(&mut prog) } < 0 {
            Err(-EINVAL)
        } else {
            let (outer, mut head) = (cpu.enter(false), null());
            let prev = unsafe { core::ptr::replace(&raw mut (*tls).cache, &raw mut head) };
            let (mut rv, start) = (0, clock(1));
            let run = |_| unsafe { rs_exec(&prog, ptr, len, &mut rv, false, null_mut()) >= 0 };
            let ok = (0..repeat).all(run);
            let dt = (clock(1).wrapping_sub(start) / u64::from(repeat.max(1))).min(u32::MAX as u64);
            unsafe {
                (*tls).cache = prev;
                drop_targets(head.cast());
            }
            outer.then(|| cpu.leave());
            ok.then_some((rv as u32, dt as u32)).ok_or(-EINVAL)
        };
        unsafe { rs_prog_unload(&mut prog, true) };
        result
    }
}
#[cfg(all(target_os = "linux", feature = "context"))]
pub(super) use backend::*;
