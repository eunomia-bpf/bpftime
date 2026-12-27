// SPDX-License-Identifier: MIT
use super::*;
const EPOLL_WAIT: i64 = if X86 { 232 } else { -1 };

// Delay inspecting the caller's path until emulation or a permission failure.
fn denied<'a>(failed: bool, file: impl FnOnce() -> Option<&'a CStr>) -> Option<maps::Link> {
    return_if!(!failed || !matches!(host_errno(), 1 | 13), None);
    maps::parse(file()?.to_bytes())
}
/// # Safety
/// `file` must be a valid C string when non-null and emulated or denied.
pub(super) unsafe fn open_file(dir: Option<i32>, file: Name, flags: i32, mode: u32) -> i32 {
    let at = dir.unwrap_or(AT_FDCWD as i32);
    let mut path = [0; 4096];
    let name = || unsafe { optional_cstr(file) };
    let open = |d, p| unsafe { openat::call(d, p, flags, mode) };
    if active() && utils::redirect_at(at, name(), utils::writable(flags), &mut path).is_some() {
        return native(open(AT_FDCWD as i32, path.as_ptr().cast()));
    }
    let fd = open(at, file);
    let link = some_or_return!(denied(fd < 0, name), native(fd));
    rootless_map_files::open_backing(link, flags, mode)
}
#[cfg_attr(
    not(any(all(feature = "preload", not(test)), all(test, native_tests))),
    allow(dead_code, reason = "fopen needs preload or linked tests")
)]
/// # Safety
/// `file` and `flags` must be valid C strings when non-null.
pub(super) unsafe fn bpftime_fopen(file: Name, flags: Name) -> Ptr {
    let mut buf = [[0; 4096]; 2];
    let name = || unsafe { optional_cstr(file) };
    // Leave O_CREAT, O_TRUNC, O_APPEND, O_RDWR and CLOEXEC to libc.
    let mode = unsafe { optional_cstr(flags) };
    let write = mode.is_some_and(|m| m.to_bytes().iter().any(|b| matches!(b, b'w' | b'a' | b'+')));
    let open = |path| unsafe { fopen::call(path, flags) };
    if active() && name().is_some_and(|s| utils::redirect(s, write, &mut buf[0]).is_some()) {
        return open(buf[0].as_ptr().cast());
    }
    let stream = open(file);
    let link = some_or_return!(denied(stream.is_null(), name), stream);
    // fdopen assumes ownership only on success. Reopening through fopen
    // keeps descriptor ownership entirely within libc.
    let Some((_, path)) = rootless_map_files::resolve(link, &mut buf) else {
        posix(rootless_map_files::EACCES);
        return null_mut();
    };
    open(path.as_ptr())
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
            let event = core::ptr::NonNull::new(bpftime_perf_data(fd))?;
            let view = unsafe { perf_mapping(event.as_ptr(), len) };
            return Some(view.map_or_else(i64::from, |p| p as i64));
        }
    };
    (!ptr.is_null()).then_some(ptr as i64)
}
/// # Safety
/// Pointer arguments must satisfy the ABI of the selected syscall.
/// Like the preload entry points, workers must enter the kernel unlocked.
/// The kernel supplies the arguments using the native syscall ABI.
pub(crate) unsafe fn dispatch(n: i64, args: [i64; 6], tid: u32) -> i64 {
    let [a, b, c, d, e, f] = args;
    let fd = a as i32;
    let worker = tid != 0;
    let host = || unsafe { original(n, args) };
    let tracefs = |p: &CStr| p == c"/sys/kernel/tracing" || p == c"/sys/kernel/debug/tracing";
    if worker && n == STATFS && b != 0 && unsafe { optional_cstr(a as Name) }.is_some_and(tracefs) {
        // Linux statfs on both supported LP64 targets.
        let mut stat = [0i64; 15];
        stat[0] = 0x74726163;
        unsafe { (b as *mut [i64; 15]).write_unaligned(stat) };
        return 0;
    }
    let map_file = worker && matches!(n, OPENAT | FSTATAT | STATX | READLINKAT);
    if map_file || matches!(n, FSTATAT | STATX | ACCESS | ACCESS2) {
        let mut out = [[0; 4096]; 2];
        let write = n == OPENAT && utils::writable(c as i32);
        let name = unsafe { optional_cstr(b as Name) };
        let path = name.filter(|_| map_file);
        if let Some(link) = path.and_then(|p| maps::parse(p.to_bytes())) {
            let (name, path) = some_or_return!(rootless_map_files::resolve(link, &mut out), -1);
            if n == READLINKAT {
                let len = name.count_bytes().min(d as usize);
                return_if!(c == 0, -14);
                unsafe { copy_nonoverlapping(name.as_ptr().cast(), c as *mut u8, len) };
                return len as i64;
            }
            return unsafe { original(n, [a, path.as_ptr() as i64, c, d, e, f]) };
        }
        if n != READLINKAT && utils::redirect_at(fd, name, write, &mut out[0]).is_some() {
            return unsafe { original(n, [AT_FDCWD, out[0].as_ptr() as i64, c, d, e, f]) };
        }
    }
    let fd_op = matches!(n, CLOSE | DUP | DUP3 | FCNTL) || (X86 && n == 33);
    #[cfg(all(test, native_tests, linux_sampler, feature = "notifier"))]
    return_if!(worker && !fd_op && n != BPF, -i64::from(ENOSYS));
    return_if!(!fd_op && !init(), host());
    let limit = |pid, resource, new, old| {
        let call = |value| unsafe { original(PRLIMIT64, [pid, resource, value, old, 0, 0]) };
        let rc = call(new);
        return_if!(rc != -1 || resource != 8 || new == 0 || kernel(), rc);
        return_if!(pid == 0 || pid == i64::from(getpid()), call(0));
        rc
    };
    match n {
        PRLIMIT64 => return limit(a, b, c, d),
        SETRLIMIT => return limit(0, a, b, 0),
        CLOSE => fd::close_handle(fd, worker),
        EPOLL_CREATE1 if active() && !kernel() => {
            let ep = host() as i32;
            local_epoll::create(ep);
            ep
        }
        DUP => return fd::dup(fd, None).map_or_else(host, i64::from),
        FCNTL => return fd::dup(fd, Some((b as i32, c))).map_or_else(host, i64::from),
        33 if X86 => fd::dup2(fd, b as i32),
        DUP3 => fd::dup3(fd, b as i32, c as i32),
        fd::MEMFD if active() => fd::relocate(host() as i32, 3, b & 1 != 0),
        // Forward pointer arguments according to the syscall ABI.
        BPF => unsafe { bpf::handle(fd, b as Ptr, c as usize, tid) },
        PERF_EVENT_OPEN => unsafe { perf::event(a as Ptr, b as i32, c as i32, d as i32, e as u64) },
        OPENAT if !worker => unsafe { open_file(Some(fd), b as Name, c as i32, d as u32) },
        IOCTL => unsafe { perf::control(fd, b as u64, c as u64) },
        EPOLL_CTL if active() && !kernel() && b == 1 && d != 0 => {
            let rc = local_epoll::add(c as i32, fd, || unsafe { (*(d as *mut Event)).data }, false);
            return_if!(rc != 0 && rc != -EBADF, host());
            rc
        }
        EPOLL_WAIT | EPOLL_PWAIT if n >= 0 && (n == EPOLL_WAIT || e == 0) => {
            let (ev, max, timeout) = (b as *mut Event, c as i32, d as i32);
            let wait = |t| {
                let raw_wait = worker || LISTENER.load(Acquire) >= 3;
                return_if!(raw_wait, unsafe { raw(n, a, b, c, t as i64, e, f) as i32 });
                native(unsafe { epoll_wait::call(fd, ev, max, t) })
            };
            return_if!(!active() || kernel(), wait(timeout).into());
            let id = some_or_return!(local_epoll::owner(fd), wait(timeout).into());
            let poll = || {
                perf::poll(false);
                wait(0)
            };
            unsafe { wait_local(id, ev, max, timeout, poll) }
        }
        MMAP => {
            let (addr, len, prot, flags, fd) = (a as Ptr, b as usize, c as i32, d as i32, e as i32);
            let call = || native(unsafe { mmap::call(addr, len, prot, flags, fd, f) } as i64);
            return mapping(fd, prot, len).unwrap_or_else(|| if worker { host() } else { call() });
        }
        MUNMAP if b != 0 && in_shm(a as Ptr) => 0,
        MUNMAP if !worker => native(unsafe { munmap::call(a as Ptr, b as usize) }),
        _ => return host(),
    }
    .into()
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
        pub(super) fn resolve_all() -> bool { true $(&& !$name::address().is_null())* }
        $(alias!([$name $(, $alias)*] $args -> $ret $(= $body)?);)*
    };
}
macro_rules! alias {
    ($names:tt $args:tt -> $ret:ty) => {};
    ($([$($name:ident),+] $args:tt -> $ret:ty = $body:expr);+ $(;)?) => { $($(
        #[cfg(all(feature = "preload", not(test)))]
        #[no_mangle]
        unsafe extern "C" fn $name $args -> $ret { $body }
    )+)+ };
}
originals! {
    // Linux LP64 places integer varargs in the same slots as fixed arguments.
    [syscall](n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 = -1 =>
        edge(unsafe { dispatch(n, [a, b, c, d, e, f], 0) });
    [close](fd: i32) -> i32 = -1 => posix(fd::close_handle(fd, false));
    [epoll_wait](ep: i32, ev: *mut Event, n: i32, t: i32) -> i32 = -1 =>
        unsafe { syscall(EPOLL_PWAIT, ep.into(), ev as i64, n.into(), t.into(), 0, 0) as i32 };
    [mmap, mmap64](a: Ptr, n: usize, p: i32, f: i32, fd: i32, o: i64) -> Ptr = MAP_FAILED =>
        unsafe { syscall(MMAP, a as i64, n as i64, p.into(), f.into(), fd.into(), o) as Ptr };
    [munmap](a: Ptr, n: usize) -> i32 = -1 =>
        unsafe { syscall(MUNMAP, a as i64, n as i64, 0, 0, 0, 0) as i32 };
    [fopen, fopen64, _IO_new_fopen](p: Name, m: Name) -> Ptr = null_mut() =>
        unsafe { bpftime_fopen(p, m) };
    [openat](fd: i32, path: Name, flags: i32, mode: u32) -> i32 = -1;
}
#[cfg(all(feature = "preload", not(test)))]
mod exports {
    use super::*;
    original!(fcntl(fd: i32, cmd: i32, arg: i64) -> i32 = -1);
    alias! {
        [epoll_create1](flags: i32) -> i32 =
            unsafe { syscall(EPOLL_CREATE1, flags.into(), 0, 0, 0, 0, 0) as i32 };
        [epoll_ctl](ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 =
            unsafe { syscall(EPOLL_CTL, ep.into(), op.into(), fd.into(), ev as i64, 0, 0) as i32 };
        [ioctl](fd: i32, req: u64, arg: u64) -> i32 = posix(unsafe { perf::control(fd, req, arg) });
        [epoll_create](size: i32) -> i32 =
            if size > 0 { unsafe { epoll_create1(0) } } else { posix(-EINVAL) };
        [dup2](fd: i32, to: i32) -> i32 = posix(fd::dup2(fd, to));
        [dup3](fd: i32, to: i32, f: i32) -> i32 = posix(fd::dup3(fd, to, f));
        [bpf](cmd: i32, p: Ptr, n: usize) -> i32 = posix(unsafe { bpf::handle(cmd, p, n, 0) });
        [perf_event_open](p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 =
            posix(unsafe { perf::event(p, pid, cpu, group, flags) });

        // Preserve libc cancellation points and return values (including
        // negative F_GETOWN results) unless duplicating a map or iterator link.
        [dup](fd: i32) -> i32 = unsafe { syscall(DUP, fd.into(), 0, 0, 0, 0, 0) as i32 };
        [fcntl, fcntl64](fd: i32, cmd: i32, arg: i64) -> i32 = fd::dup(fd, Some((cmd, arg)))
            .map_or_else(|| unsafe { fcntl::call(fd, cmd, arg) }, posix);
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
}
