// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Preload symbol interposition and safe syscall routing over validated `Call` frames.
//! Only C symbol shims, narrow `Call` ABI accessors, and runtime lifecycle hooks stay `unsafe`.
use super::*;
#[cfg(all(feature = "preload", not(test), linux_sampler))]
use bpftime_attach_common::linux::dlsym;
use bpftime_attach_common::raw::dlsym_scope;
use bpftime_runtime::sys::os::{setenv, unsetenv};
use core::ptr::{copy_nonoverlapping as copy_raw, NonNull};
use core::sync::atomic::AtomicPtr;

const TRACEFS_STAT: [i64; 15] = [0x74726163, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
#[cfg(all(test, native_tests))]
pub(super) const NEXT: Ptr = (-1isize) as Ptr;
pub(super) const MAP_FAILED: Ptr = (-1isize) as Ptr;

// POSIX dlsym returns a nullable code address. Only the caller knows the
// symbol's ABI, so conversion still requires an unsafe context at the call.
macro_rules! symbol {
    ($ptr:expr, ($($ty:ty),*) -> $ret:ty) => {
        core::mem::transmute::<Ptr, Option<unsafe extern "C" fn($($ty),*) -> $ret>>($ptr)
    };
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    safe fn cuInit(flags: u32) -> i32;
}

pub(super) fn init_process(on_exit: extern "C" fn()) -> bool {
    return_if!(!resolve_all() || atexit(on_exit) != 0, false);
    unsafe { unsetenv(c"LD_PRELOAD".as_ptr()) };
    KERNEL.store(utils::with_kernel(), Relaxed);
    log_output::setup_from_env(false);
    let (res, rel, ep) = (fd::reserve, fd::release, local_epoll::is_epoll);
    bpftime_fd_hooks(Some(res), Some(rel), Some(ep));
    true
}
fn load_config() {
    bootstrap(unsafe { &mut *agent_config().cast_mut() });
}
pub(super) fn initialize(pid: i32) -> Option<()> {
    message(2, b"Starting syscall server..");
    message(2, b"Initialize syscall server");
    // Startup owns the bootstrap configuration until the session is published.
    // Rejoining an active session must preserve its live handlers.
    load_config();
    let btf = utils::with_kernel() || env(c"BPFTIME_BTF_PATH", |val| val.is_some());
    let reset = unsafe { open_server_shm(pid, btf) }.ok()?;
    #[cfg(feature = "cuda")]
    return_if!(cuInit(0) != 0, None);
    let msg = b"start_up: attaching to active syscall-server session; preserving live handlers";
    if reset {
        bpftime_epoch(true);
    }
    if !reset {
        message(1, msg);
    }
    unsafe { setenv(c"BPFTIME_USED".as_ptr(), c"1".as_ptr(), 0) };
    message(1, b"Set environment variable BPFTIME_USED");
    message(2, b"bpftime-syscall-server started");
    Some(())
}
// Linux perf_event_attr prefix; `name` stays private so safe callers cannot forge addresses.
syscall_attrs! { pub(super) PerfAttr {
    pub(super) ty: i32, size: u32, pub(super) config: u64, pub(super) rate: u64,
    pub(super) sample: u64, fmt: u64, pub(super) bits: u64,
    pad: u64, name: u64, pub(super) offset: u64, tail: [u64; 9],
} }
impl PerfAttr {
    // Expose the validated probe target string with lifetime bound to this attribute copy.
    pub(super) fn name(&self) -> Option<&CStr> {
        (self.name != 0).then(|| unsafe { CStr::from_ptr(self.name as Name) })
    }
    // Forward a modified copy of the attribute for kernel-mirrored CUDA kprobes.
    pub(super) fn fwd_as(&self, call: Call, name: &'static CStr, off: u64) -> i32 {
        let (mut copy, [_, pid, cpu, grp, fl, _]) = (*self, call.1);
        (copy.name, copy.offset) = (name.as_ptr() as u64, off);
        let args = [from_mut(&mut copy) as i64, pid, cpu, grp, fl, 0];
        Call(SYS_PERF_EVENT_OPEN, args).forward(false) as i32
    }
}
/// # Safety
/// `attr` must be a `#[repr(C)]` kernel UAPI record matching `cmd` for `len` bytes.
pub(super) unsafe fn bpf_attr<T>(cmd: i32, attr: &mut T, len: usize) -> i32 {
    let (ptr, cap) = (from_mut(attr) as i64, len.min(size_of::<T>()) as i64);
    Call(SYS_BPF, [cmd.into(), ptr, cap, 0, 0, 0]).forward(false) as i32
}
/// Syscall call frame validated at an `unsafe` OS/FFI boundary.
/// Private fields ensure safe dispatch logic cannot forge raw pointers.
#[derive(Clone, Copy)]
pub(super) struct Call(i64, [i64; 6]);
impl Call {
    pub(super) const fn parts(self) -> (i64, [i64; 6]) {
        (self.0, self.1)
    }
    // Keep internal forwards inside the server when `direct` is set or threads are filtered;
    // otherwise forward through the resolved libc syscall symbol.
    pub(super) fn forward(self, direct: bool) -> i64 {
        let [a0, a1, a2, a3, a4, a5] = self.1;
        let bypass = direct || LISTENER.load(Acquire) >= 3;
        return_if!(bypass, unsafe { raw(self.0, a0, a1, a2, a3, a4, a5) });
        native(unsafe { syscall::call(self.0, a0, a1, a2, a3, a4, a5) })
    }
    // Borrow the validated path string from path-bearing syscalls (STATFS / *at).
    fn path(&self) -> Option<&CStr> {
        let addr = match self.0 {
            SYS_STATFS => self.1[0],
            SYS_OPENAT | SYS_NEWFSTATAT | SYS_STATX | SYS_READLINKAT | SYS_FACCESSAT
            | SYS_FACCESSAT2 => self.1[1],
            _ => 0,
        };
        (addr != 0).then(|| unsafe { CStr::from_ptr(addr as Name) })
    }
    // Write a u64 result for PERF_EVENT_IOC_ID into the validated ioctl output slot.
    pub(super) fn write_perf_id(&self, val: u64) -> i32 {
        let ok = self.0 == SYS_IOCTL && self.1[1] as usize == PERF_EVENT_IOC_ID && self.1[2] != 0;
        return_if!(!ok, -EFAULT);
        // SAFETY: `self` validated an ioctl PERF_EVENT_IOC_ID call with non-null u64 output.
        unsafe { (self.1[2] as *mut u64).write_unaligned(val) };
        0
    }
    // Copy a caller-supplied perf_event_attr from the validated perf_event_open frame.
    // Short inputs keep their zero tail; unaligned sources are allowed.
    pub(super) fn perf_open(&self) -> Option<(PerfAttr, usize)> {
        let addr = self.1[0] as u64;
        return_if!(self.0 != SYS_PERF_EVENT_OPEN || addr == 0, None);
        let sz = unsafe { (addr.wrapping_add(4) as *const u32).read_unaligned() } as usize;
        let (mut attr, base) = (PerfAttr::default(), core::mem::offset_of!(PerfAttr, tail));
        let take = if sz == 0 { base } else { sz }.min(size_of::<PerfAttr>());
        unsafe { copy_raw(addr as _, from_mut(&mut attr).cast::<u8>(), take) };
        Some((attr, sz))
    }
}
// Cache RTLD_NEXT lookups once per symbol; fall back from fopen to fopen64.
fn resolve_next(slot: &AtomicPtr<c_void>, raw: &[u8]) -> Ptr {
    let ptr = slot.load(Acquire);
    return_if!(!ptr.is_null(), ptr);
    let name = some_or_return!(cstr(raw), null_mut());
    let mut sym = dlsym_scope(true, name);
    if sym.is_none() && name == c"fopen" {
        sym = dlsym_scope(true, c"fopen64");
    }
    let ptr = sym.map_or(null_mut(), NonNull::as_ptr);
    slot.store(ptr, Release);
    ptr
}
// Each libc symbol has one typed call path, whether pre-resolved or lazy.
macro_rules! original {
    ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $fail:expr) => {
        pub(crate) mod $name {
            use super::*;
            pub(crate) fn address() -> Ptr {
                static SLOT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
                resolve_next(&SLOT, concat!(stringify!($name), "\0").as_bytes())
            }
            /// # Safety
            /// Arguments must satisfy the native libc ABI of the resolved symbol.
            pub(crate) unsafe fn call($($arg: $ty),*) -> $ret {
                let func = unsafe { symbol!(address(), ($($ty),*) -> $ret) };
                func.map_or_else(|| { posix(-ENOSYS); $fail }, |cb| unsafe { cb($($arg),*) })
            }
        }
    };
}
pub(super) fn host_close(fd: i32) -> i32 {
    native(unsafe { close::call(fd) })
}

// Delay inspecting the caller's path until emulation or a permission failure.
// Returns `None` when a rootless `/proc/<pid>/map_files/` fallback is denied.
fn open_with<'a, T>(
    at: i32,
    name: impl Fn() -> Option<&'a CStr>,
    wr: bool,
    ok: impl Fn(&T) -> bool,
    run: impl Fn(i32, Option<&CStr>) -> T,
) -> Option<T> {
    let mut buf = [[0; 4096]; 2];
    let hit =
        active() && name().is_some_and(|tx| utils::redirect_at(at, tx, wr, &mut buf[0]).is_some());
    return_if!(hit, Some(run(AT_FDCWD as i32, cstr(&buf[0]))));
    let res = run(at, None);
    return_if!(ok(&res) || !matches!(host_errno(), 1 | 13), Some(res));
    let link = some_or_return!(name().and_then(|tx| maps::link(tx.to_bytes())), Some(res));
    // fdopen assumes ownership only on success. Reopening through fopen
    // keeps descriptor ownership entirely within libc.
    let (_, path) = rootless_map_files::resolve(link, &mut buf)?;
    Some(run(AT_FDCWD as i32, Some(path)))
}
// Forward a validated openat frame through libc while honoring synthetic redirects.
fn open_at(call: Call) -> i32 {
    let [at, file, fl, md, ..] = call.1;
    let run = |dir, path: Option<&CStr>| {
        let ptr = path.map_or(file as Name, CStr::as_ptr);
        native(unsafe { openat::call(dir, ptr, fl as i32, md as u32) })
    };
    let wr = utils::writable(fl as i32);
    let res = open_with(at as i32, || call.path(), wr, |&fd| fd >= 0, run);
    res.unwrap_or(rootless_map_files::EACCES)
}
// Forward validated fopen C strings through libc while honoring synthetic redirects.
// Leave O_CREAT, O_TRUNC, O_APPEND, O_RDWR and CLOEXEC to libc.
#[cfg_attr(test, allow(dead_code))]
fn open_stream(file: Option<&CStr>, mode: Option<&CStr>) -> Ptr {
    let raw_ptr = |opt: Option<&CStr>| opt.map_or(core::ptr::null(), CStr::as_ptr);
    let run = |_, pt: Option<&CStr>| unsafe { fopen::call(raw_ptr(pt.or(file)), raw_ptr(mode)) };
    let is_wr = |ch: &u8| matches!(ch, b'w' | b'a' | b'+');
    let wr = mode.is_some_and(|st| st.to_bytes().iter().any(is_wr));
    let deny = || {
        posix(rootless_map_files::EACCES);
        null_mut()
    };
    open_with(AT_FDCWD as i32, || file, wr, |st| !st.is_null(), run).unwrap_or_else(deny)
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
            let view = perf_data(fd)?.ensure_mapping(len);
            return Some(view.map_or_else(i64::from, |addr| addr as i64));
        }
    };
    (!ptr.is_null()).then_some(ptr as i64)
}
fn dispatch_call(call: Call, tid: u32) -> i64 {
    let (nr, [a0, a1, a2, a3, a4, a5]) = call.parts();
    let (fd, worker) = (a0 as i32, tid != 0);
    let host = || call.forward(false);
    let tracefs = |pt: &CStr| pt == c"/sys/kernel/tracing" || pt == c"/sys/kernel/debug/tracing";
    if worker && nr == SYS_STATFS && a1 != 0 && call.path().is_some_and(tracefs) {
        // Linux statfs on both supported LP64 targets.
        unsafe { (a1 as *mut [i64; 15]).write_unaligned(TRACEFS_STAT) };
        return 0;
    }
    let map_file = worker && matches!(nr, SYS_OPENAT | SYS_NEWFSTATAT | SYS_STATX | SYS_READLINKAT);
    if map_file
        || matches!(
            nr,
            SYS_NEWFSTATAT | SYS_STATX | SYS_FACCESSAT | SYS_FACCESSAT2
        )
    {
        let (mut out, name) = ([[0; 4096]; 2], call.path());
        let link = name.and_then(|pt| map_file.then(|| maps::link(pt.to_bytes())).flatten());
        if let Some(link) = link {
            let (nm, path) = some_or_return!(rootless_map_files::resolve(link, &mut out), -1);
            if nr == SYS_READLINKAT {
                let len = nm.count_bytes().min(a3 as usize);
                return_if!(a2 == 0, -EFAULT as i64);
                if len != 0 {
                    unsafe { copy_raw(nm.to_bytes().as_ptr(), a2 as _, len) };
                }
                return len as i64;
            }
            return Call(nr, [a0, path.as_ptr() as i64, a2, a3, a4, a5]).forward(false);
        }
        let wr = nr == SYS_OPENAT && utils::writable(a2 as i32);
        let redir = |tx| utils::redirect_at(fd, tx, wr, &mut out[0]).is_some();
        if nr != SYS_READLINKAT && name.is_some_and(redir) {
            let args = [AT_FDCWD as i64, out[0].as_ptr() as i64, a2, a3, a4, a5];
            return Call(nr, args).forward(false);
        }
    }
    let fd_op =
        matches!(nr, SYS_CLOSE | SYS_DUP | SYS_DUP3 | SYS_FCNTL) || (nr >= 0 && nr == SYS_DUP2);
    #[cfg(all(test, native_tests, linux_sampler, feature = "notifier"))]
    return_if!(worker && !fd_op && nr != SYS_BPF, -i64::from(ENOSYS));
    return_if!(!fd_op && !init(), host());
    // Forward pointer arguments according to the syscall ABI.
    match nr {
        SYS_PRLIMIT64 | SYS_SETRLIMIT if nr >= 0 => {
            let (pid, res, lim, old) = if nr == SYS_PRLIMIT64 {
                (a0, a1, a2, a3)
            } else {
                (0, a0, a1, 0)
            };
            let go = |val| Call(SYS_PRLIMIT64, [pid, res, val, old, 0, 0]).forward(false);
            let rc = go(lim);
            return_if!(rc != -1 || res != 8 || lim == 0 || kernel(), rc);
            return_if!(pid == 0 || pid == i64::from(getpid()), go(0));
            return rc;
        }
        SYS_CLOSE => fd::close_handle(fd, worker),
        SYS_EPOLL_CREATE1 if active() && !kernel() => {
            let ep = host() as i32;
            local_epoll::create(ep);
            ep
        }
        SYS_DUP => return fd::dup(fd, None).map_or_else(host, i64::from),
        SYS_FCNTL => return fd::dup(fd, Some((a1 as i32, a2))).map_or_else(host, i64::from),
        SYS_DUP2 if nr >= 0 => fd::dup2(fd, a1 as i32),
        SYS_DUP3 => fd::dup3(fd, a1 as i32, a2 as i32),
        SYS_MEMFD_CREATE if active() => fd::relocate(host() as i32, 3, a1 & 1 != 0),
        SYS_BPF => bpf::handle_call(call, tid),
        SYS_PERF_EVENT_OPEN => perf::open(call),
        SYS_OPENAT if !worker => open_at(call),
        SYS_IOCTL => perf::control(call),
        SYS_EPOLL_CTL if active() && !kernel() && a1 == 1 && a3 != 0 => {
            // SAFETY: `a3` is the caller's validated `epoll_event *` for `EPOLL_CTL_ADD`.
            let ev = || unsafe { (*(a3 as *mut Event)).data };
            let rc = local_epoll::add(a2 as i32, fd, ev, false);
            return_if!(rc != 0 && rc != -EBADF, host());
            rc
        }
        SYS_EPOLL_WAIT | SYS_EPOLL_PWAIT if nr >= 0 && (nr == SYS_EPOLL_WAIT || a4 == 0) => {
            let (ev, max, timeout) = (a1 as *mut Event, a2 as i32, a3 as i32);
            let wait = |ms| {
                let req = Call(nr, [a0, a1, a2, ms as i64, a4, a5]);
                let direct = worker || LISTENER.load(Acquire) >= 3;
                return_if!(direct, req.forward(true) as i32);
                // SAFETY: `ev` and `max` come directly from the caller's epoll_wait frame.
                native(unsafe { epoll_wait::call(fd, ev, max, ms) })
            };
            return_if!(!active() || kernel(), wait(timeout).into());
            let id = some_or_return!(local_epoll::owner(fd), wait(timeout).into());
            return_if!(max <= 0, -i64::from(EINVAL));
            return_if!(ev.is_null(), -i64::from(EFAULT));
            // SAFETY: `ev` is non-null and writable for `max` events for the duration of the wait.
            let dst = unsafe { core::slice::from_raw_parts_mut(ev.cast(), max as usize) };
            wait_events(id, dst, timeout, || {
                perf::perf_poll(false);
                wait(0)
            })
        }
        SYS_MMAP => {
            let (ad, ln, pr, fl, mfd) = (a0 as Ptr, a1 as usize, a2 as i32, a3 as i32, a4 as i32);
            let go = || native(unsafe { mmap::call(ad, ln, pr, fl, mfd, a5) } as i64);
            return mapping(mfd, pr, ln).unwrap_or_else(|| if worker { host() } else { go() });
        }
        SYS_MUNMAP if a1 != 0 && in_shm(a0 as Ptr) => 0,
        SYS_MUNMAP if !worker => native(unsafe { munmap::call(a0 as Ptr, a1 as usize) }),
        _ => return host(),
    }
    .into()
}
/// # Safety
/// Pointer arguments must satisfy the ABI of the selected syscall.
/// Like the preload entry points, workers must enter the kernel unlocked.
/// The kernel supplies the arguments using the native syscall ABI.
#[cfg_attr(test, allow(dead_code))]
pub(crate) unsafe fn dispatch(nr: i64, args: [i64; 6], tid: u32) -> i64 {
    dispatch_call(Call(nr, args), tid)
}
// Preload test helper forwarding a validated CStr pair into `open_stream`.
#[cfg(all(test, native_tests))]
pub(super) fn test_fopen(file: &CStr, mode: &CStr) -> Ptr {
    open_stream(Some(file), Some(mode))
}
bpftime_attach_common::syscall_entry! {
    #[no_mangle] bpftime_syscall_server__dispatch_raw_syscall(call) {
        dispatch_call(Call(call[0], [call[1], call[2], call[3], call[4], call[5], call[6]]), 0)
    }
}
// Bind each eagerly resolved libc signature to all of its preload names.
macro_rules! originals {
    ($([$name:ident $(, $al:ident)*] $args:tt -> $ret:ty = $fail:expr $(=> $body:expr)?;)*) => {
        $(original!($name $args -> $ret = $fail);)*
        fn resolve_all() -> bool { true $(&& !$name::address().is_null())* }
        $(alias!([$name $(, $al)*] $args -> $ret $(= $body)?);)*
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
    ($nr:expr $(, $val:expr)*) => {{
        let (mut args, slice) = ([0i64; 6], [$($val as i64),*]);
        args[..slice.len()].copy_from_slice(&slice);
        edge(dispatch_call(Call($nr, args), 0)) as _
    }};
}
// Linux LP64 places integer varargs in the same slots as fixed arguments.
originals! {
    [syscall](nr: i64, a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64) -> i64 = -1 =>
        edge(dispatch_call(Call(nr, [a0, a1, a2, a3, a4, a5]), 0));
    [close](fd: i32) -> i32 = -1 => posix(fd::close_handle(fd, false));
    [epoll_wait](ep: i32, ev: *mut Event, max: i32, ms: i32) -> i32 = -1 =>
        fwd!(SYS_EPOLL_PWAIT, ep, ev, max, ms);
    [mmap, mmap64](ad: Ptr, ln: usize, pr: i32, fl: i32, fd: i32, of: i64) -> Ptr = MAP_FAILED =>
        fwd!(SYS_MMAP, ad, ln, pr, fl, fd, of);
    [munmap](ad: Ptr, ln: usize) -> i32 = -1 => fwd!(SYS_MUNMAP, ad, ln);
    [fopen, fopen64, _IO_new_fopen](path: Name, mode: Name) -> Ptr = null_mut() => {
        let cstr = |ptr: Name| (!ptr.is_null()).then(|| unsafe { CStr::from_ptr(ptr) });
        open_stream(cstr(path), cstr(mode))
    };
    [openat](fd: i32, path: Name, flags: i32, mode: u32) -> i32 = -1;
}
#[cfg(all(feature = "preload", not(test)))]
original!(fcntl(fd: i32, cmd: i32, arg: i64) -> i32 = -1);
alias! {
    [epoll_create1](flags: i32) -> i32 = fwd!(SYS_EPOLL_CREATE1, flags);
    [epoll_ctl](ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 = fwd!(SYS_EPOLL_CTL, ep, op, fd, ev);
    [ioctl](fd: i32, req: u64, arg: u64) -> i32 =
        posix(perf::control(Call(SYS_IOCTL, [fd.into(), req as i64, arg as i64, 0, 0, 0])));
    [epoll_create](sz: i32) -> i32 = if sz > 0 { fwd!(SYS_EPOLL_CREATE1, 0) } else { posix(-EINVAL) };
    [dup2](fd: i32, to: i32) -> i32 = posix(fd::dup2(fd, to));
    [dup3](fd: i32, to: i32, fl: i32) -> i32 = posix(fd::dup3(fd, to, fl));
    [bpf](cmd: i32, attr: Ptr, size: usize) -> i32 = fwd!(SYS_BPF, cmd, attr, size);
    [perf_event_open](attr: Ptr, pid: i32, cpu: i32, grp: i32, fl: u64) -> i32 =
        fwd!(SYS_PERF_EVENT_OPEN, attr, pid, cpu, grp, fl);
    [dup](fd: i32) -> i32 = fwd!(SYS_DUP, fd);
    // Preserve libc cancellation points and return values (including
    // negative F_GETOWN results) unless duplicating a map or iterator link.
    [fcntl, fcntl64](fd: i32, cmd: i32, arg: i64) -> i32 =
        fd::dup(fd, Some((cmd, arg))).map_or_else(|| unsafe { fcntl::call(fd, cmd, arg) }, posix);
}
macro_rules! open_hook {
    ($names:tt $(, $dir:ident)?) => {
        alias! { $names($($dir: i32,)? path: Name, fl: i32, mut args: ...) -> i32 = {
            const TMPFILE: i32 = O_TMPFILE | O_DIRECTORY;
            let create = fl & O_CREAT != 0 || fl & TMPFILE == TMPFILE;
            let md = if create { unsafe { args.next_arg::<u32>() } } else { 0 };
            let at = None$(.or(Some($dir)))?.unwrap_or(AT_FDCWD as i32);
            posix(open_at(Call(SYS_OPENAT, [at.into(), path as i64, fl.into(), md.into(), 0, 0])))
        }; }
    };
}
open_hook!([open, open64]);
open_hook!([openat, openat64], dir);
#[cfg(all(feature = "cuda", feature = "preload", not(test)))]
type GpuCb = unsafe extern "C" fn(*const u8, u64, *mut ());
#[cfg(feature = "cuda")]
alias! {
    [bpftime_syscall_server__poll_gpu_ringbuf_map](fd: i32, ctx: Ptr, cb: GpuCb) -> i32 = {
        if !init() { return posix(-ENOSYS); }
        let poll = |rec: &[u8]| unsafe { cb(rec.as_ptr(), rec.len() as u64, ctx.cast()) };
        posix(bpftime_nv_attach_impl::poll_ringbuf(fd, poll))
    };
}
#[cfg(all(feature = "preload", not(test), linux_sampler))]
mod rootless {
    //! Preload-only entry points. Neither the constructor nor the libc
    //! interposer belongs in executables that only use the log consumer.
    use super::*;
    fn arm(refresh: bool) {
        return_if!(!bpftime_runtime::env(c"BPFTIME_GO_SECCOMP", |val| val.is_some()));
        // A single install claim protects both the config refresh and startup.
        let claim = LISTENER.compare_exchange(0, seccomp_notifier::STARTING, AcqRel, Acquire);
        return_if!(claim.is_err());
        if refresh {
            load_config();
        }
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
    /// `resident`, when non-null, must be writable as an `i32` (marked resident before arming).
    #[no_mangle]
    extern "C" fn bpftime_syscall_server_main(_: Name, resident: Option<&mut MaybeUninit<i32>>) {
        if let Some(slot) = resident {
            slot.write(1);
        }
        arm(true)
    }
    bpftime_attach_common::preload_main!(dlsym, before = constructor());
}
