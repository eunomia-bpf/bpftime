// SPDX-License-Identifier: MIT
use super::*;
const EPOLL_WAIT: i64 = if X86 { 232 } else { -1 };

// Delay inspecting the caller's path until emulation or a permission failure.
fn denied<'a>(failed: bool, file: impl FnOnce() -> Option<&'a CStr>) -> Option<maps::Link> {
    return_if!(!failed || !matches!(host_errno(), 1 | 13), None);
    maps::parse(file()?.to_bytes())
}
pub(super) unsafe fn open_file(dir: Option<i32>, file: Name, flags: i32, mode: u32) -> i32 {
    let mut path = [0; 4096];
    let name = || unsafe { optional_cstr(file) };
    let cwd = AT_FDCWD as i32;
    let open = |dir, name| match dir {
        Some(d) => unsafe { openat::call(d, name, flags, mode) },
        None => unsafe { open::call(name, flags, mode) },
    };
    let at = dir.unwrap_or(cwd);
    if active() && utils::redirect_at(at, name(), utils::writable(flags), &mut path).is_some() {
        return native(open(dir.map(|_| cwd), path.as_ptr().cast()));
    }
    let fd = open(dir, file);
    let link = some_or_return!(denied(fd < 0, name), native(fd));
    rootless_map_files::open_backing(link, flags, mode)
}
#[cfg_attr(
    not(any(all(feature = "preload", not(test)), all(test, native_tests))),
    allow(dead_code, reason = "fopen needs preload or linked tests")
)]
pub(super) unsafe fn bpftime_fopen(file: Name, flags: Name) -> Ptr {
    let mut path = [0; 4096];
    let name = || unsafe { optional_cstr(file) };
    // Leave O_CREAT, O_TRUNC, O_APPEND, O_RDWR and CLOEXEC to libc.
    let mode = unsafe { optional_cstr(flags) };
    let write = mode.is_some_and(|m| m.to_bytes().iter().any(|b| matches!(b, b'w' | b'a' | b'+')));
    let open = |path| unsafe { fopen::call(path, flags) };
    if active() && utils::redirect_at(AT_FDCWD as i32, name(), write, &mut path).is_some() {
        return open(path.as_ptr().cast());
    }
    let stream = open(file);
    let link = some_or_return!(denied(stream.is_null(), name), stream);
    // fdopen assumes ownership only on success. Reopening through fopen
    // keeps descriptor ownership entirely within libc.
    let mut buf = [[0; 4096]; 2];
    let Some((_, path)) = rootless_map_files::resolve(link, &mut buf) else {
        posix(rootless_map_files::EACCES);
        return null_mut();
    };
    open(path.as_ptr())
}
unsafe fn mapping(addr: Ptr, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> i64 {
    if active() && !kernel() && fd >= 0 {
        let ptr = match (map_type(fd), prot) {
            (RINGBUF, 3) => ring_view(fd).tail.cast(),
            (RINGBUF, 1) => ring_view(fd).head.cast(),
            (ARRAY_MAP, _) => bpftime_get_array_map_raw_data(fd),
            _ => match core::ptr::NonNull::new(bpftime_perf_data(fd)) {
                Some(event) => or_return!(unsafe { perf_mapping(event.as_ptr(), len) }),
                None => null_mut(),
            },
        };
        return_if!(!ptr.is_null(), ptr as i64);
    }
    native(unsafe { mmap::call(addr, len, prot, flags, fd, offset) } as i64)
}
unsafe fn unmap(addr: Ptr, len: usize) -> i32 {
    return_if!(init() && len != 0 && in_shm(addr), 0);
    native(unsafe { munmap::call(addr, len) })
}
fn create(flags: i32) -> i32 {
    let local = active() && !kernel();
    let fd = native(unsafe { epoll_create1::call(flags) });
    return_if!(!local || fd < 0, fd);
    local_epoll::create(fd);
    fd
}
unsafe fn ctl(ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 {
    if active() && !kernel() && op == 1 && !ev.is_null() {
        let rc = local_epoll::add(fd, ep, || unsafe { (*ev).data }, false);
        return_if!(rc == 0 || rc == -EBADF, rc);
    }
    native(unsafe { epoll_ctl::call(ep, op, fd, ev) })
}
unsafe fn wait(ep: i32, ev: *mut Event, max: i32, timeout: i32) -> i32 {
    let host = |t| native(unsafe { epoll_wait::call(ep, ev, max, t) });
    return_if!(!active() || kernel(), host(timeout));
    let id = some_or_return!(local_epoll::owner(ep), host(timeout));
    let poll = || {
        perf::poll(false);
        host(0)
    };
    unsafe { wait_local(id, ev, max, timeout, poll) }
}
/// # Safety
/// Pointer arguments must satisfy the ABI of the selected syscall.
/// Like the preload entry points, workers must enter the kernel unlocked.
/// The kernel supplies the arguments using the native syscall ABI.
pub(crate) unsafe fn dispatch(n: i64, args: [i64; 6], tid: u32) -> i64 {
    let [a, b, c, d, e, f] = args;
    let host = || unsafe { original(n, args) };
    let fd = a as i32;
    let worker = tid != 0;
    if matches!(n, OPENAT | FSTATAT | STATX | ACCESS | ACCESS2) {
        let mut path = [0; 4096];
        let write = n == OPENAT && utils::writable(c as i32);
        let name = unsafe { optional_cstr(b as Name) };
        if name.is_some_and(|p| utils::redirect(p, write, &mut path).is_some()) {
            let name = path.as_ptr() as i64;
            return_if!(worker, unsafe { raw(n, AT_FDCWD, name, c, d, e, f) });
            return unsafe { original(n, [AT_FDCWD, name, c, d, e, f]) };
        }
    }
    let fd_op = matches!(n, CLOSE | DUP | DUP3 | FCNTL) || (X86 && n == 33);
    #[cfg(all(test, native_tests, linux_sampler, feature = "notifier"))]
    return_if!(worker && !fd_op && n != BPF, -i64::from(ENOSYS));
    return_if!(fd_op && !worker && STATE.load(Acquire) != 2, host());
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
        EPOLL_CREATE1 => create(fd),
        DUP => return fd::dup(fd, None, worker).map_or_else(host, i64::from),
        33 if X86 => fd::dup2(fd, b as i32, worker),
        DUP3 => fd::dup3(fd, b as i32, c as i32, worker),
        FCNTL => return fd::dup(fd, Some((b as i32, c)), worker).map_or_else(host, i64::from),
        fd::MEMFD if active() => fd::relocate(host() as i32, 3, b & 1 != 0),
        // Forward pointer arguments according to the syscall ABI.
        BPF => unsafe { bpf::handle(fd, b as Ptr, c as usize, tid) },
        PERF_EVENT_OPEN => unsafe { perf::event(a as Ptr, b as i32, c as i32, d as i32, e as u64) },
        OPENAT => unsafe { open_file(Some(fd), b as Name, c as i32, d as u32) },
        IOCTL => unsafe { perf::control(fd, b as u64, c as u64) },
        EPOLL_CTL => unsafe { ctl(fd, b as i32, c as i32, d as *mut Event) },
        EPOLL_WAIT | EPOLL_PWAIT if n >= 0 && (n == EPOLL_WAIT || e == 0) => unsafe {
            wait(fd, b as *mut Event, c as i32, d as i32)
        },
        MMAP => return unsafe { mapping(a as Ptr, b as usize, c as i32, d as i32, e as i32, f) },
        MUNMAP => unsafe { unmap(a as Ptr, b as usize) },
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
    [epoll_create1](f: i32) -> i32 = -1 => posix(create(f));
    [epoll_ctl](ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 = -1 =>
        posix(unsafe { ctl(ep, op, fd, ev) });
    [epoll_wait](ep: i32, ev: *mut Event, n: i32, t: i32) -> i32 = -1 =>
        posix(unsafe { wait(ep, ev, n, t) });
    [ioctl](fd: i32, req: u64, arg: u64) -> i32 = -1 =>
        posix(unsafe { perf::control(fd, req, arg) });
    [mmap, mmap64](a: Ptr, n: usize, p: i32, f: i32, fd: i32, o: i64) -> Ptr = MAP_FAILED =>
        edge(unsafe { mapping(a, n, p, f, fd, o) }) as Ptr;
    [munmap](a: Ptr, n: usize) -> i32 = -1 => posix(unsafe { unmap(a, n) });
    [fopen, fopen64, _IO_new_fopen](p: Name, m: Name) -> Ptr = null_mut() =>
        unsafe { bpftime_fopen(p, m) };
    [open](path: Name, flags: i32, mode: u32) -> i32 = -1;
    [openat](fd: i32, path: Name, flags: i32, mode: u32) -> i32 = -1;
}
#[cfg(all(feature = "preload", not(test)))]
mod exports {
    use super::*;
    original!(dup(fd: i32) -> i32 = -1);
    original!(fcntl(fd: i32, cmd: i32, arg: i64) -> i32 = -1);
    original!(fcntl64(fd: i32, cmd: i32, arg: i64) -> i32 = -1);
    alias! {
        [epoll_create](size: i32) -> i32 = posix(if size > 0 {create(0)} else {-EINVAL});
        [dup2](fd: i32, to: i32) -> i32 = posix(fd::dup2(fd, to, false));
        [dup3](fd: i32, to: i32, f: i32) -> i32 = posix(fd::dup3(fd, to, f, false));
        [bpf](cmd: i32, p: Ptr, n: usize) -> i32 = posix(unsafe { bpf::handle(cmd, p, n, 0) });
        [perf_event_open](p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 =
            posix(unsafe { perf::event(p, pid, cpu, group, flags) });

        // Preserve libc cancellation points and return values (including
        // negative F_GETOWN results) unless duplicating a map or iterator link.
        [dup](fd: i32) -> i32 = fd::dup(fd, None, false).map_or_else(|| unsafe { dup::call(fd) }, posix);
        [fcntl](fd: i32, cmd: i32, arg: i64) -> i32 = fd::dup(fd, Some((cmd, arg)), false)
            .map_or_else(|| unsafe { fcntl::call(fd, cmd, arg) }, posix);
        [fcntl64](fd: i32, cmd: i32, arg: i64) -> i32 = fd::dup(fd, Some((cmd, arg)), false)
            .map_or_else(|| unsafe { fcntl64::call(fd, cmd, arg) }, posix);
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
            posix(unsafe { bpftime_nv_attach_impl::bpftime_gpu_poll_ringbuf(fd, ctx, cb) })
        };
    }
}
