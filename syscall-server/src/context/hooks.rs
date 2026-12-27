// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Preload symbol interposition and safe syscall routing over validated `Call` frames.
//! Only the C symbol shims and narrow kernel-forwarding helpers remain `unsafe`.
use super::*;
use bpftime_attach_common::linux::dlsym;
use core::ptr::{copy_nonoverlapping, null};
use core::sync::atomic::AtomicPtr;

const TRACEFS_STAT: [i64; 15] = [0x74726163, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

// POSIX dlsym returns a nullable code address. Only the caller knows the
// symbol's ABI, so conversion still requires an unsafe context at the call.
macro_rules! symbol {
    ($p:expr, ($($ty:ty),*) -> $ret:ty) => {
        core::mem::transmute::<Ptr, Option<unsafe extern "C" fn($($ty),*) -> $ret>>($p)
    };
}

unsafe extern "C" {
    pub(super) safe fn pthread_self() -> usize;
    fn unsetenv(key: Name) -> i32;
    fn setenv(key: Name, value: Name, overwrite: i32) -> i32;
    #[cfg(feature = "cuda")]
    safe fn cuInit(flags: u32) -> i32;
}

pub(super) fn init_process(on_exit: extern "C" fn()) -> bool {
    return_if!(!resolve_all() || atexit(on_exit) != 0, false);
    unsafe { unsetenv(c"LD_PRELOAD".as_ptr()) };
    KERNEL.store(utils::with_kernel(), Relaxed);
    log_output::setup_from_env(false);
    let (r, f, e) = (fd::reserve, fd::release, local_epoll::is_epoll);
    unsafe { bpftime_fd_hooks(Some(r), Some(f), Some(e)) };
    true
}
pub(super) fn initialize(pid: i32) -> Option<()> {
    message(2, b"Starting syscall server..");
    message(2, b"Initialize syscall server");
    // Startup owns the bootstrap configuration until the session is published.
    // Rejoining an active session must preserve its live handlers.
    bootstrap(unsafe { &mut *agent_config().cast_mut() });
    let btf = utils::with_kernel() || env(c"BPFTIME_BTF_PATH", |p| p.is_some());
    let reset = unsafe { open_server_shm(pid, btf) }.ok()?;
    #[cfg(feature = "cuda")]
    return_if!(cuInit(0) != 0, None);
    let msg = b"start_up: attaching to active syscall-server session; preserving live handlers";
    reset.then(|| bpftime_epoch(true));
    (!reset).then(|| message(1, msg));
    unsafe { setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0) };
    message(1, b"Set environment variable BPFTIME_USED");
    message(2, b"bpftime-syscall-server started");
    Some(())
}
// Safe boundary wrappers for perf event registration and ABI buffer reads.
pub(super) fn add_probe(fd: i32, p: i32, s: Option<&CStr>, v: u64, ty: i32, n: usize) -> i32 {
    unsafe { probe_event(fd, p, s.map_or(null(), CStr::as_ptr), v, ty, n) }
}
/// # Safety
/// Non-null `p` must remain a valid C string for the borrow.
pub(super) unsafe fn opt_cstr<'a>(p: Name) -> Option<&'a CStr> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })
}
/// # Safety
/// The caller supplies readable ABI bytes and a zeroed, plain-data destination.
/// Short inputs keep their zero tail. The source need not be aligned.
pub(super) unsafe fn copy_attr<T>(p: Ptr, n: usize, dst: &mut T) {
    let len = n.min(size_of::<T>());
    return_if!(len == 0);
    unsafe { copy_nonoverlapping(p, core::ptr::from_mut(dst).cast(), len) };
}
// Linux perf_event_attr prefix; `name` stays private so safe callers cannot forge pointers.
syscall_attrs! { pub(super) PerfAttr {
    pub(super) ty: i32, size: u32, pub(super) config: u64, pub(super) rate: u64,
    pub(super) sample: u64, fmt: u64, pub(super) bits: u64,
    pad: u64, name: Name, pub(super) offset: u64, tail: [u64; 9],
} }
impl PerfAttr {
    // Expose the validated probe target string without leaking the raw pointer.
    pub(super) fn name(&self) -> Option<&CStr> {
        unsafe { opt_cstr(self.name) }
    }
    // Forward a modified copy of the attribute for kernel-mirrored CUDA kprobes.
    pub(super) fn fwd_as(&self, call: Call, name: &'static CStr, off: u64) -> i32 {
        let (mut a, [_, b, c, d, e, _]) = (*self, call.1);
        (a.name, a.offset) = (name.as_ptr(), off);
        unsafe { original(PERF_EVENT_OPEN, [&raw mut a as i64, b, c, d, e, 0]) as i32 }
    }
}
/// Syscall call frame validated at an `unsafe` OS/FFI boundary.
/// Private fields ensure safe dispatch logic cannot forge raw pointers.
#[derive(Clone, Copy)]
pub(super) struct Call(i64, [i64; 6]);
impl Call {
    /// # Safety
    /// `args` must satisfy the Linux syscall ABI for syscall number `n`.
    #[cfg(all(test, native_tests))]
    pub(super) const unsafe fn new(n: i64, args: [i64; 6]) -> Self {
        Self(n, args)
    }
    pub(super) const fn parts(self) -> (i64, [i64; 6]) {
        (self.0, self.1)
    }
    pub(super) fn forward(self) -> i64 {
        unsafe { original(self.0, self.1) }
    }
    // Write a u64 result for PERF_EVENT_IOC_ID into the validated ioctl output slot.
    pub(super) fn ioctl_u64(self, v: u64) -> i32 {
        let ok = self.0 == IOCTL && self.1[1] as u64 == 0x80082407 && self.1[2] != 0;
        return_if!(!ok, -EFAULT);
        unsafe { (self.1[2] as *mut u64).write_unaligned(v) };
        0
    }
    pub(super) fn perf_raw(self) -> i32 {
        return_if!(self.0 != PERF_EVENT_OPEN, -EINVAL);
        unsafe { bpftime_runtime::sys::raw(PERF_EVENT_OPEN as _, self.1.map(|v| v as _)) as i32 }
    }
    // Copy a caller-supplied perf_event_attr from the validated perf_event_open frame.
    pub(super) fn perf_open(self) -> Option<(PerfAttr, usize)> {
        let p = self.1[0] as Ptr;
        return_if!(self.0 != PERF_EVENT_OPEN || p.is_null(), None);
        let mut a = PerfAttr::default();
        let sz = unsafe { p.cast::<u32>().add(1).read_unaligned() } as usize;
        let base = core::mem::offset_of!(PerfAttr, tail);
        unsafe { copy_attr(p, if sz == 0 { base } else { sz }, &mut a) };
        Some((a, sz))
    }
}

fn resolve_next(slot: &AtomicPtr<c_void>, raw: &str) -> Ptr {
    let mut p = slot.load(Acquire);
    return_if!(!p.is_null(), p);
    p = unsafe { dlsym(NEXT, raw.as_ptr().cast()) };
    (p.is_null() && raw == "fopen\0").then(|| p = unsafe { dlsym(NEXT, c"fopen64".as_ptr()) });
    slot.store(p, Release);
    p
}
// Each libc symbol has one typed call path, whether pre-resolved or lazy.
macro_rules! original {
    ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $fail:expr) => {
        pub(crate) mod $name {
            use super::*;
            pub(crate) fn address() -> Ptr {
                static SLOT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
                resolve_next(&SLOT, concat!(stringify!($name), "\0"))
            }
            /// # Safety
            /// Arguments must satisfy the native libc ABI of the resolved symbol.
            pub(crate) unsafe fn call($($arg: $ty),*) -> $ret {
                let f = unsafe { symbol!(address(), ($($ty),*) -> $ret) };
                f.map_or_else(|| { posix(-ENOSYS); $fail }, |call| unsafe { call($($arg),*) })
            }
        }
    };
}
/// # Safety
/// Arguments must satisfy the Linux syscall ABI for syscall number `n`.
pub(super) unsafe fn original(n: i64, [a, b, c, d, e, f]: [i64; 6]) -> i64 {
    // Keep internal forwards inside the server once its own threads are filtered.
    return_if!(LISTENER.load(Acquire) >= 3, unsafe {
        raw(n, a, b, c, d, e, f)
    });
    native(unsafe { syscall::call(n, a, b, c, d, e, f) })
}
pub(super) fn host_close(fd: i32) -> i32 {
    native(unsafe { close::call(fd) })
}
pub(super) fn eventfd2() -> i32 {
    let fl = (CLOEXEC | abi::O_NONBLOCK).into();
    unsafe { original(EVENTFD2, [0, fl, 0, 0, 0, 0]) as i32 }
}

// Delay inspecting the caller's path until emulation or a permission failure.
fn open_with<'a, T>(
    at: i32,
    name: impl Fn() -> Option<&'a CStr>,
    write: impl FnOnce() -> bool,
    open: impl Fn(i32, Option<&CStr>) -> Result<T, T>,
    denied: impl FnOnce() -> T,
) -> T {
    let mut buf = [[0; 4096]; 2];
    let go = |d, p| open(d, p).unwrap_or_else(|e| e);
    let hit = active()
        && name().is_some_and(|s| utils::redirect_at(at, s, write(), &mut buf[0]).is_some());
    return_if!(hit, go(AT_FDCWD as i32, cstr(&buf[0])));
    let res = match open(at, None) {
        Ok(v) => return v,
        Err(e) => e,
    };
    return_if!(!matches!(host_errno(), 1 | 13), res);
    let link = some_or_return!(name().and_then(|s| maps::link(s.to_bytes())), res);
    // fdopen assumes ownership only on success. Reopening through fopen
    // keeps descriptor ownership entirely within libc.
    let (_, path) = some_or_return!(rootless_map_files::resolve(link, &mut buf), denied());
    go(AT_FDCWD as i32, Some(path))
}
// A hook either finishes locally or leaves the original syscall intact.
// Only the preload boundary needs libc's errno and cancellation semantics.
fn mapping(fd: i32, prot: i32, len: usize) -> Option<i64> {
    return_if!(fd < 0 || !active() || kernel(), None);
    let ptr = match (map_type(fd), prot) {
        (RINGBUF, 3) => ring_view(fd).tail.cast(),
        (RINGBUF, 1) => ring_view(fd).head.cast(),
        (ARRAY_MAP, _) => bpftime_get_array_map_raw_data(fd),
        _ => {
            let ev = core::ptr::NonNull::new(bpftime_perf_data(fd))?;
            let view = unsafe { perf_mapping(ev.as_ptr(), len) };
            return Some(view.map_or_else(i64::from, |p| p as i64));
        }
    };
    (!ptr.is_null()).then_some(ptr as i64)
}
fn dispatch_call(call: Call, tid: u32) -> i64 {
    let (n, [a, b, c, d, e, f]) = call.parts();
    let (fd, worker) = (a as i32, tid != 0);
    let host = || call.forward();
    let tracefs = |p: &CStr| p == c"/sys/kernel/tracing" || p == c"/sys/kernel/debug/tracing";
    if worker && n == STATFS && b != 0 && unsafe { opt_cstr(a as Name) }.is_some_and(tracefs) {
        // Linux statfs on both supported LP64 targets.
        unsafe { (b as *mut [i64; 15]).write_unaligned(TRACEFS_STAT) };
        return 0;
    }
    let map_file = worker && matches!(n, OPENAT | FSTATAT | STATX | READLINKAT);
    if map_file || matches!(n, FSTATAT | STATX | ACCESS | ACCESS2) {
        let (mut out, name) = ([[0; 4096]; 2], unsafe { opt_cstr(b as Name) });
        let link = name
            .filter(|_| map_file)
            .and_then(|p| maps::link(p.to_bytes()));
        if let Some(link) = link {
            let (name, path) = some_or_return!(rootless_map_files::resolve(link, &mut out), -1);
            if n == READLINKAT {
                let len = name.count_bytes().min(d as usize);
                return_if!(c == 0, -EFAULT as i64);
                unsafe { copy_nonoverlapping(name.as_ptr().cast(), c as *mut u8, len) };
                return len as i64;
            }
            return unsafe { original(n, [a, path.as_ptr() as i64, c, d, e, f]) };
        }
        let wr = n == OPENAT && utils::writable(c as i32);
        let redir = n != READLINKAT
            && name.is_some_and(|s| utils::redirect_at(fd, s, wr, &mut out[0]).is_some());
        if redir {
            return unsafe { original(n, [AT_FDCWD, out[0].as_ptr() as i64, c, d, e, f]) };
        }
    }
    let fd_op = matches!(n, CLOSE | DUP | DUP3 | FCNTL) || (n >= 0 && n == DUP2);
    #[cfg(all(test, native_tests, linux_sampler, feature = "notifier"))]
    return_if!(worker && !fd_op && n != BPF, -i64::from(ENOSYS));
    return_if!(!fd_op && !init(), host());
    // Forward pointer arguments according to the syscall ABI.
    match n {
        PRLIMIT64 | SETRLIMIT if n >= 0 => {
            let (pid, res, new, old) = match n {
                PRLIMIT64 => (a, b, c, d),
                _ => (0, a, b, 0),
            };
            let go = |v| unsafe { original(PRLIMIT64, [pid, res, v, old, 0, 0]) };
            let rc = go(new);
            return_if!(rc != -1 || res != 8 || new == 0 || kernel(), rc);
            return_if!(pid == 0 || pid == i64::from(getpid()), go(0));
            return rc;
        }
        CLOSE => fd::close_handle(fd, worker),
        EPOLL_CREATE1 if active() && !kernel() => {
            let ep = host() as i32;
            local_epoll::create(ep);
            ep
        }
        DUP => return fd::dup(fd, None).map_or_else(host, i64::from),
        FCNTL => return fd::dup(fd, Some((b as i32, c))).map_or_else(host, i64::from),
        DUP2 if n >= 0 => fd::dup2(fd, b as i32),
        DUP3 => fd::dup3(fd, b as i32, c as i32),
        MEMFD if active() => fd::relocate(host() as i32, 3, b & 1 != 0),
        BPF => bpf::handle_call(call, tid),
        PERF_EVENT_OPEN => perf::open(call),
        OPENAT if !worker => unsafe { open_file(Some(fd), b as Name, c as i32, d as u32) },
        IOCTL => perf::control(call),
        EPOLL_CTL if active() && !kernel() && b == 1 && d != 0 => {
            let rc = local_epoll::add(c as i32, fd, || unsafe { (*(d as *mut Event)).data }, false);
            return_if!(rc != 0 && rc != -EBADF, host());
            rc
        }
        EPOLL_WAIT | EPOLL_PWAIT if n >= 0 && (n == EPOLL_WAIT || e == 0) => {
            let (ev, max, timeout) = (b as *mut Event, c as i32, d as i32);
            let wait = |t| {
                let direct = worker || LISTENER.load(Acquire) >= 3;
                return_if!(direct, unsafe { raw(n, a, b, c, t as i64, e, f) as i32 });
                native(unsafe { epoll_wait::call(fd, ev, max, t) })
            };
            return_if!(!active() || kernel(), wait(timeout).into());
            let id = some_or_return!(local_epoll::owner(fd), wait(timeout).into());
            unsafe { wait_local(id, ev, max, timeout, || (perf::perf_poll(false), wait(0)).1) }
        }
        MMAP => {
            let (addr, len, prot, flags, fd) = (a as Ptr, b as usize, c as i32, d as i32, e as i32);
            let go = || native(unsafe { mmap::call(addr, len, prot, flags, fd, f) } as i64);
            return mapping(fd, prot, len).unwrap_or_else(|| if worker { host() } else { go() });
        }
        MUNMAP if b != 0 && in_shm(a as Ptr) => 0,
        MUNMAP if !worker => native(unsafe { munmap::call(a as Ptr, b as usize) }),
        _ => return host(),
    }
    .into()
}
/// # Safety
/// Pointer arguments must satisfy the ABI of the selected syscall.
/// Like the preload entry points, workers must enter the kernel unlocked.
/// The kernel supplies the arguments using the native syscall ABI.
pub(crate) unsafe fn dispatch(n: i64, args: [i64; 6], tid: u32) -> i64 {
    dispatch_call(Call(n, args), tid)
}
/// # Safety
/// `file` must be a valid C string when non-null and emulated or denied.
pub(super) unsafe fn open_file(dir: Option<i32>, file: Name, flags: i32, mode: u32) -> i32 {
    let open = |d, p: Option<&CStr>| {
        let fd = native(unsafe { openat::call(d, p.map_or(file, CStr::as_ptr), flags, mode) });
        (fd >= 0).then_some(fd).ok_or(fd)
    };
    let at = dir.unwrap_or(AT_FDCWD as i32);
    let (name, wr) = (|| unsafe { opt_cstr(file) }, || utils::writable(flags));
    open_with(at, name, wr, open, || rootless_map_files::EACCES)
}
/// # Safety
/// `file` and `flags` must be valid C strings when non-null and emulated or denied.
#[allow(dead_code)]
pub(super) unsafe fn bpftime_fopen(file: Name, flags: Name) -> Ptr {
    let open = |_, p: Option<&CStr>| {
        let f = unsafe { fopen::call(p.map_or(file, CStr::as_ptr), flags) };
        (!f.is_null()).then_some(f).ok_or(f)
    };
    // Leave O_CREAT, O_TRUNC, O_APPEND, O_RDWR and CLOEXEC to libc.
    let mode = || unsafe { opt_cstr(flags) }.map(CStr::to_bytes);
    let wr = || mode().is_some_and(|m| m.iter().any(|b| matches!(b, b'w' | b'a' | b'+')));
    let err = || (posix(rootless_map_files::EACCES), null_mut()).1;
    open_with(AT_FDCWD as i32, || unsafe { opt_cstr(file) }, wr, open, err)
}
bpftime_attach_common::syscall_entry! {
    #[no_mangle] bpftime_syscall_server__dispatch_raw_syscall(call) {
        let [n, a, b, c, d, e, f, ..] = call;
        unsafe { dispatch(n, [a, b, c, d, e, f], 0) }
    }
}
// Bind each eagerly resolved libc signature to all of its preload names.
macro_rules! originals {
    ($([$name:ident $(, $alias:ident)*] $args:tt -> $ret:ty = $fail:expr $(=> $body:expr)?;)*) => {
        $(original!($name $args -> $ret = $fail);)*
        fn resolve_all() -> bool { true $(&& !$name::address().is_null())* }
        $(alias!([$name $(, $alias)*] $args -> $ret $(= $body)?);)*
    };
}
macro_rules! alias {
    ($names:tt $args:tt -> $ret:ty) => {};
    ($([$($name:ident),+] $args:tt -> $ret:ty = $body:expr);+ $(;)?) => { $($(
        #[cfg(all(feature = "preload", not(test)))] #[no_mangle]
        unsafe extern "C" fn $name $args -> $ret { $body }
    )+)+ };
}
#[cfg(all(feature = "preload", not(test)))]
macro_rules! fwd {
    ($n:expr $(, $x:expr)*) => {{
        let (mut a, s) = ([0i64; 6], [$($x as i64),*]);
        a[..s.len()].copy_from_slice(&s);
        edge(unsafe { dispatch($n, a, 0) }) as _
    }};
}
// Linux LP64 places integer varargs in the same slots as fixed arguments.
originals! {
    [syscall](n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 = -1 =>
        edge(unsafe { dispatch(n, [a, b, c, d, e, f], 0) });
    [close](fd: i32) -> i32 = -1 => posix(fd::close_handle(fd, false));
    [epoll_wait](ep: i32, ev: *mut Event, n: i32, t: i32) -> i32 = -1 => fwd!(EPOLL_PWAIT, ep, ev, n, t);
    [mmap, mmap64](a: Ptr, n: usize, p: i32, f: i32, fd: i32, o: i64) -> Ptr = MAP_FAILED => fwd!(MMAP, a, n, p, f, fd, o);
    [munmap](a: Ptr, n: usize) -> i32 = -1 => fwd!(MUNMAP, a, n);
    [fopen, fopen64, _IO_new_fopen](p: Name, m: Name) -> Ptr = null_mut() =>
        unsafe { bpftime_fopen(p, m) };
    [openat](fd: i32, path: Name, flags: i32, mode: u32) -> i32 = -1;
}
#[cfg(all(feature = "preload", not(test)))]
original!(fcntl(fd: i32, cmd: i32, arg: i64) -> i32 = -1);
alias! {
    [epoll_create1](flags: i32) -> i32 = fwd!(EPOLL_CREATE1, flags);
    [epoll_ctl](ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 = fwd!(EPOLL_CTL, ep, op, fd, ev);
    [ioctl](fd: i32, req: u64, arg: u64) -> i32 =
        posix(perf::control(Call(IOCTL, [fd.into(), req as i64, arg as i64, 0, 0, 0])));
    [epoll_create](size: i32) -> i32 = if size > 0 { fwd!(EPOLL_CREATE1, 0) } else { posix(-EINVAL) };
    [dup2](fd: i32, to: i32) -> i32 = posix(fd::dup2(fd, to));
    [dup3](fd: i32, to: i32, f: i32) -> i32 = posix(fd::dup3(fd, to, f));
    [bpf](cmd: i32, p: Ptr, n: usize) -> i32 = fwd!(BPF, cmd, p, n);
    [perf_event_open](p: Ptr, pid: i32, cpu: i32, grp: i32, fl: u64) -> i32 = fwd!(PERF_EVENT_OPEN, p, pid, cpu, grp, fl);
    [dup](fd: i32) -> i32 = fwd!(DUP, fd);
    // Preserve libc cancellation points and return values (including
    // negative F_GETOWN results) unless duplicating a map or iterator link.
    [fcntl, fcntl64](fd: i32, cmd: i32, arg: i64) -> i32 =
        fd::dup(fd, Some((cmd, arg))).map_or_else(|| unsafe { fcntl::call(fd, cmd, arg) }, posix);
}
macro_rules! open_hook {
    ($names:tt $(, $dir:ident)?) => {
        alias! { $names($($dir: i32,)? path: Name, flags: i32, mut args: ...) -> i32 = {
            const TMPFILE: i32 = 0o20000000 | DIRECTORY as i32;
            let create = flags & 0o100 != 0 || flags & TMPFILE == TMPFILE;
            let mode = if create { unsafe { args.next_arg::<u32>() } } else { 0 };
            posix(unsafe { open_file(None$(.or(Some($dir)))?, path, flags, mode) })
        }; }
    };
}
open_hook!([open, open64]);
open_hook!([openat, openat64], dir);
#[cfg(feature = "cuda")]
alias! {
    [bpftime_syscall_server__poll_gpu_ringbuf_map](fd: i32, ctx: Ptr,
        cb: unsafe extern "C" fn(*const u8, u64, *mut ())) -> i32 = {
        if !init() { return posix(-ENOSYS); }
        posix(bpftime_nv_attach_impl::poll_ringbuf(fd, |rec| unsafe {
            cb(rec.as_ptr(), rec.len() as u64, ctx.cast())
        }))
    };
}
#[cfg(all(feature = "preload", not(test), linux_sampler))]
mod rootless {
    //! Preload-only entry points. Neither the constructor nor the libc
    //! interposer belongs in executables that only use the log consumer.
    use super::*;
    fn arm(refresh: bool) {
        return_if!(!bpftime_runtime::env(c"BPFTIME_GO_SECCOMP", |v| v.is_some()));
        // A single install claim protects both the config refresh and startup.
        let claim = LISTENER.compare_exchange(0, seccomp_notifier::STARTING, AcqRel, Acquire);
        return_if!(claim.is_err());
        refresh.then(|| bootstrap(unsafe { &mut *agent_config().cast_mut() }));
        // Complete SHM startup before any worker can re-enter dispatch.
        return_if!(active().then(seccomp_notifier::install).is_some());
        LISTENER.store(1, Release);
        let msg = b"rootless: syscall server prewarm failed; skipping seccomp";
        message(4, msg);
    }
    #[used]
    #[link_section = ".init_array"]
    static INIT: extern "C" fn() = constructor;
    extern "C" fn constructor() {
        arm(false)
    }
    /// # Safety
    /// `resident`, when non-null, must be writable as an `i32`.
    #[no_mangle]
    unsafe extern "C" fn bpftime_syscall_server_main(_: Name, resident: *mut i32) {
        (!resident.is_null()).then(|| unsafe { *resident = 1 });
        arm(true)
    }
    bpftime_attach_common::preload_main!(dlsym, before = constructor());
}
