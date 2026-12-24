// SPDX-License-Identifier: MIT
use super::*;
const EPOLL_WAIT: i64 = if X86 { 232 } else { -1 };

// Delay inspecting the caller's path until emulation or a permission failure.
fn denied<'a>(failed: bool, file: impl FnOnce() -> Option<&'a CStr>) -> Option<maps::Link> {
    return_if!(!failed || !matches!(errno(), 1 | 13), None);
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
    let mode = unsafe { optional_cstr(flags) }.map(rootless_map_files::fopen_mode);
    let write = mode.is_some_and(|(_, flags)| utils::writable(flags));
    let open = |path| unsafe { fopen::call(path, flags) };
    if active() && utils::redirect_at(AT_FDCWD as i32, name(), write, &mut path).is_some() {
        return open(path.as_ptr().cast());
    }
    let stream = open(file);
    let link = some_or_return!(denied(stream.is_null(), name), stream);
    rootless_map_files::fopen_map_files(link, mode)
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
pub(crate) unsafe fn dispatch(n: i64, args: [i64; 6]) -> i64 {
    let [a, b, c, d, e, f] = args;
    if matches!(n, OPENAT | FSTATAT | STATX | ACCESS | ACCESS2) {
        let mut path = [0; 4096];
        let write = n == OPENAT && utils::writable(c as i32);
        let name = unsafe { optional_cstr(b as Name) };
        if utils::redirect_at(AT_FDCWD as i32, name, write, &mut path).is_some() {
            return unsafe { original(n, [AT_FDCWD, path.as_ptr() as i64, c, d, e, f]) };
        }
    }
    let host = || unsafe { original(n, args) };
    let fd_op = matches!(n, CLOSE | DUP | DUP3 | FCNTL) || (X86 && n == 33);
    return_if!(fd_op && STATE.load(Acquire) != 2, host());
    return_if!(!fd_op && !init(), host());
    let fd = a as i32;
    let limit = |pid, resource, new, old| {
        let call = |value| unsafe { original(PRLIMIT64, [pid, resource, value, old, 0, 0]) };
        let rc = call(new);
        return_if!(rc != -1 || resource != 8 || new == 0 || kernel(), rc);
        return_if!(pid == 0 || pid == i64::from(getpid()), call(0));
        rc
    };
    // Forward pointer arguments according to the syscall ABI.
    unsafe {
        match n {
            PRLIMIT64 => return limit(a, b, c, d),
            SETRLIMIT => return limit(0, a, b, 0),
            CLOSE => fd::close_handle(fd),
            EPOLL_CREATE1 => create(fd),
            DUP => return fd::dup(fd, None).unwrap_or_else(host),
            33 if X86 => fd::dup2(fd, b as i32),
            DUP3 => fd::dup3(fd, b as i32, c as i32),
            FCNTL => return fd::dup(fd, Some((b as i32, c))).unwrap_or_else(host),
            fd::MEMFD if active() => fd::relocate(host() as i32, 3, b & 1 != 0),
            BPF => bpf::handle(fd, b as Ptr, c as usize, 0),
            PERF_EVENT_OPEN => perf::event(a as Ptr, b as i32, c as i32, d as i32, e as u64),
            OPENAT => open_file(Some(fd), b as Name, c as i32, d as u32),
            IOCTL => perf::control(fd, b as u64, c as u64),
            EPOLL_CTL => ctl(fd, b as i32, c as i32, d as *mut Event),
            EPOLL_WAIT | EPOLL_PWAIT if n >= 0 && (n == EPOLL_WAIT || e == 0) => {
                wait(fd, b as *mut Event, c as i32, d as i32)
            }
            MMAP => return mapping(a as Ptr, b as usize, c as i32, d as i32, e as i32, f),
            MUNMAP => unmap(a as Ptr, b as usize),
            _ => return host(),
        }
        .into()
    }
}
bpftime_attach_common::syscall_entry! {
    #[no_mangle] bpftime_syscall_server__dispatch_raw_syscall(call) {
        let [n, a, b, c, d, e, f, ..] = call;
        unsafe { dispatch(n, [a, b, c, d, e, f]) }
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
        edge(unsafe { dispatch(n, [a, b, c, d, e, f]) });
    [close](fd: i32) -> i32 = -1 => posix(fd::close_handle(fd));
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
    alias! {
        [epoll_create](size: i32) -> i32 = posix(if size > 0 {create(0)} else {-EINVAL});
        [dup2](fd: i32, to: i32) -> i32 = posix(fd::dup2(fd, to));
        [dup3](fd: i32, to: i32, f: i32) -> i32 = posix(fd::dup3(fd, to, f));
        [bpf](cmd: i32, p: Ptr, n: usize) -> i32 = posix(unsafe { bpf::handle(cmd, p, n, 0) });
        [perf_event_open](p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 =
            posix(unsafe { perf::event(p, pid, cpu, group, flags) });
    }

    // Preserve libc cancellation points and return values (including
    // negative F_GETOWN results) unless duplicating a map or iterator link.
    macro_rules! passthrough {
        ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty $(= $emulate:expr)?;)*) => {
            $(
                original!($name($($arg: $ty),*) -> $ret = -1);
                #[no_mangle]
                unsafe extern "C" fn $name($($arg: $ty),*) -> $ret {
                    $(if let Some(rc) = $emulate { return edge(rc) as $ret; })?
                    unsafe { $name::call($($arg),*) }
                }
            )*
        };
    }
    passthrough! {
        dup(fd: i32) -> i32 = fd::dup(fd, None);
        fcntl(fd: i32, cmd: i32, arg: i64) -> i32 = fd::dup(fd, Some((cmd, arg)));
        fcntl64(fd: i32, cmd: i32, arg: i64) -> i32 = fd::dup(fd, Some((cmd, arg)));
        read(fd: i32, buf: Ptr, n: usize) -> isize;
        write(fd: i32, buf: *const c_void, n: usize) -> isize;
        socket(domain: i32, ty: i32, protocol: i32) -> i32;
        prctl(op: i32, a: usize, b: usize, c: usize, d: usize) -> i32;
        fstat(fd: i32, out: Ptr) -> i32;
        stat(path: Name, out: Ptr) -> i32;
    }

    macro_rules! open_hook {
        ($name:ident $(, $dir:ident)?) => {
            #[no_mangle]
            unsafe extern "C" fn $name(
                $($dir: i32,)? path: Name, flags: i32, mut args: ...
            ) -> i32 {
                const TMPFILE: i32 = 0o20000000 | DIRECTORY as i32;
                let create = flags & 0o100 != 0 || flags & TMPFILE == TMPFILE;
                let mode = if create { unsafe { args.next_arg::<u32>() } } else { 0 };
                posix(unsafe { open_file(None$(.or(Some($dir)))?, path, flags, mode) })
            }
        };
    }
    open_hook!(open);
    open_hook!(open64);
    open_hook!(openat, dir);
    open_hook!(openat64, dir);
    #[cfg(feature = "cuda")]
    alias! {
        [bpftime_syscall_server__poll_gpu_ringbuf_map](fd: i32, ctx: Ptr,
            cb: unsafe extern "C" fn(*const u8, u64, *mut ())) -> i32 = {
            if !init() { return posix(-ENOSYS); }
            posix(unsafe { bpftime_nv_attach_impl::bpftime_gpu_poll_ringbuf(fd, ctx, cb) })
        };
    }
}
