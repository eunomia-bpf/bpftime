// SPDX-License-Identifier: MIT
use super::*;
const EPOLL_WAIT: i64 = if X86 { 232 } else { -1 };

fn denied<'a>(file: impl FnOnce() -> Option<&'a CStr>) -> Option<maps::Link> {
    match errno() {
        1 | 13 => maps::parse(file()?.to_bytes()),
        _ => None,
    }
}
pub(super) unsafe fn open_file(dir: Option<i32>, file: Name, flags: i32, mode: u32) -> i32 {
    let mut path = [0; 4096];
    let name = || unsafe { optional_cstr(file) };
    let cwd = AT_FDCWD as i32;
    let at = dir.unwrap_or(cwd);
    let write = utils::writable(flags);
    let open = |dir, name| match dir {
        Some(d) => unsafe { openat::call(d, name, flags, mode) },
        None => unsafe { open::call(name, flags, mode) },
    };
    if active() && utils::redirect_at(at, name(), write, &mut path).is_some() {
        return native(open(dir.map(|_| cwd), path.as_ptr().cast()));
    }
    let fd = open(dir, file);
    if fd < 0 {
        if let Some(link) = denied(name) {
            return rootless_map_files::open_backing(link, flags, mode);
        }
    }
    native(fd)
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
    if active() && utils::redirect_at(AT_FDCWD as i32, name(), write, &mut path).is_some() {
        return unsafe { fopen::call(path.as_ptr().cast(), flags) };
    }
    let stream = unsafe { fopen::call(file, flags) };
    if stream.is_null() {
        if let Some(link) = denied(name) {
            return rootless_map_files::fopen_map_files(link, mode);
        }
    }
    stream
}
unsafe fn mapping(addr: Ptr, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> i64 {
    if active() && !kernel() && fd >= 0 {
        let ty = map_type(fd);
        let ptr = if ty == RINGBUF {
            match prot {
                3 => ring_view(fd).tail.cast::<u8>(),
                1 => ring_view(fd).head.cast::<u8>(),
                _ => null_mut(),
            }
        } else if let Some(event) = core::ptr::NonNull::new(bpftime_perf_data(fd)) {
            or_return!(unsafe { perf_mapping(event.as_ptr(), len) })
        } else if ty == ARRAY_MAP {
            bpftime_get_array_map_raw_data(fd)
        } else {
            null_mut()
        };
        return_if!(!ptr.is_null(), ptr as i64);
    }
    native(unsafe { mmap::call(addr, len, prot, flags, fd, offset) } as i64)
}
unsafe fn unmap(addr: Ptr, len: usize) -> i32 {
    if init() && !addr.is_null() && len != 0 && bpftime_global_shm_is_initialized() && in_shm(addr)
    {
        0
    } else {
        native(unsafe { munmap::call(addr, len) })
    }
}
fn create(flags: i32) -> i32 {
    let local = active() && !kernel();
    let fd = native(unsafe { epoll_create1::call(flags) });
    if local && fd >= 0 {
        local_epoll::create(fd);
    }
    fd
}
unsafe fn ctl(ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 {
    if active() && !kernel() && op == 1 && !ev.is_null() {
        let ring = map_type(fd) == RINGBUF;
        if (ring || !bpftime_perf_data(fd).is_null())
            && local_epoll::add(fd, ep, unsafe { (*ev).data }, ring) == 0
        {
            return 0;
        }
    }
    native(unsafe { epoll_ctl::call(ep, op, fd, ev) })
}
unsafe fn wait(ep: i32, ev: *mut Event, max: i32, timeout: i32) -> i32 {
    if !active() || kernel() || local_epoll::owner(ep).is_none() {
        return native(unsafe { epoll_wait::call(ep, ev, max, timeout) });
    }
    with_stop_mask(timeout != 0, |mask| {
        let start = clock(1);
        loop {
            perf::poll(false);
            let rc = native(unsafe { epoll_wait::call(ep, ev, max, 0) });
            return_if!(rc != 0, rc);
            let expired =
                timeout >= 0 && clock(1).wrapping_sub(start) >= timeout as u64 * 1_000_000;
            let rc = unsafe { wait_masked(ep, ev, max, i32::from(!expired), mask) };
            return_if!(expired || rc != 0, rc);
        }
    })
}
unsafe fn limit(pid: i64, resource: i64, new: i64, old: i64) -> i64 {
    let rc = unsafe { original(PRLIMIT64, [pid, resource, new, old, 0, 0]) };
    if rc == -1 && resource == 8 && new != 0 && !kernel() && (pid == 0 || pid == getpid().into()) {
        return unsafe { original(PRLIMIT64, [pid, resource, 0, old, 0, 0]) };
    }
    rc
}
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
    if matches!(n, CLOSE | DUP | DUP3 | FCNTL) || (X86 && n == 33) {
        return_if!(STATE.load(Acquire) != 2, host());
    } else {
        return_if!(!init(), host());
    }
    let fd = a as i32;
    match n {
        BPF => unsafe { bpf::handle(fd, b as Ptr, c as usize, 0) }.into(),
        PERF_EVENT_OPEN => {
            unsafe { perf::event(a as Ptr, b as i32, c as i32, d as i32, e as u64) }.into()
        }
        PRLIMIT64 => unsafe { limit(a, b, c, d) },
        SETRLIMIT => unsafe { limit(0, a, b, 0) },
        CLOSE => fd::close_handle(fd).into(),
        OPENAT => unsafe { open_file(Some(fd), b as Name, c as i32, d as u32) }.into(),
        IOCTL => unsafe { perf::control(fd, b as u64, c as u64) }.into(),
        EPOLL_CREATE1 => create(fd).into(),
        EPOLL_CTL => unsafe { ctl(fd, b as i32, c as i32, d as *mut Event) }.into(),
        EPOLL_WAIT | EPOLL_PWAIT if n >= 0 && (n == EPOLL_WAIT || e == 0) => {
            unsafe { wait(fd, b as *mut Event, c as i32, d as i32) }.into()
        }
        MMAP => unsafe { mapping(a as Ptr, b as usize, c as i32, d as i32, e as i32, f) },
        MUNMAP => unsafe { unmap(a as Ptr, b as usize) }.into(),
        DUP => fd::dup(fd, None).unwrap_or_else(host),
        33 if X86 => fd::dup2(fd, b as i32).into(),
        DUP3 => fd::dup3(fd, b as i32, c as i32).into(),
        FCNTL => fd::dup(fd, Some((b as i32, c))).unwrap_or_else(host),
        fd::MEMFD if active() => fd::relocate(host() as i32, 3, b & 1 != 0).into(),
        _ => host(),
    }
}
macro_rules! alias {
    ($($name:ident($($arg:tt: $ty:ty),*) -> $ret:ty = $body:expr;)*) => {
        $(
            #[no_mangle]
            unsafe extern "C" fn $name($($arg: $ty),*) -> $ret { $body }
        )*
    };
}
alias! {
    bpftime_syscall_server__dispatch_raw_syscall(n: i64, a: i64, b: i64, c: i64, d: i64,
        e: i64, f: i64, _: i64, _: i64, _: i64) -> i64 = unsafe { dispatch(n, [a, b, c, d, e, f]) };
}
#[cfg(all(feature = "preload", not(test)))]
mod exports {
    use super::*;
    alias! {
        // Linux LP64 places integer varargs in the same slots as fixed arguments.
        syscall(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 =
            edge(unsafe { dispatch(n, [a, b, c, d, e, f]) });
        close(fd: i32) -> i32 = posix(fd::close_handle(fd));
        epoll_create1(f: i32) -> i32 = posix(create(f));
        epoll_create(size: i32) -> i32 = posix(if size > 0 {create(0)} else {-EINVAL});
        epoll_ctl(ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 = posix(unsafe { ctl(ep, op, fd, ev) });
        epoll_wait(ep: i32, ev: *mut Event, n: i32, t: i32) -> i32 = posix(unsafe { wait(ep, ev, n, t) });
        ioctl(fd: i32, req: u64, arg: u64) -> i32 = posix(unsafe { perf::control(fd, req, arg) });
        mmap(a: Ptr, n: usize, p: i32, f: i32, fd: i32, o: i64) -> Ptr = edge(unsafe { mapping(a, n, p, f, fd, o) }) as Ptr;
        mmap64(a: Ptr, n: usize, p: i32, f: i32, fd: i32, o: i64) -> Ptr = edge(unsafe { mapping(a, n, p, f, fd, o) }) as Ptr;
        munmap(a: Ptr, n: usize) -> i32 = posix(unsafe { unmap(a, n) });
        fopen(p: Name, m: Name) -> Ptr = unsafe { bpftime_fopen(p, m) };
        fopen64(p: Name, m: Name) -> Ptr = unsafe { bpftime_fopen(p, m) };
        _IO_new_fopen(p: Name, m: Name) -> Ptr = unsafe { bpftime_fopen(p, m) };
        dup2(fd: i32, to: i32) -> i32 = posix(fd::dup2(fd, to));
        dup3(fd: i32, to: i32, f: i32) -> i32 = posix(fd::dup3(fd, to, f));
        bpf(cmd: i32, p: Ptr, n: usize) -> i32 = posix(unsafe { super::bpf::handle(cmd, p, n, 0) });
        perf_event_open(p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 =
            posix(unsafe { perf::event(p, pid, cpu, group, flags) });
    }

    // Preserve libc cancellation points and return values (including
    // negative F_GETOWN results) unless duplicating a map or iterator link.
    macro_rules! passthrough {
        ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty $(= $emulate:expr)?;)*) => {
            alias! { $(
                $name($($arg: $ty),*) -> $ret = {
                    $(if let Some(rc) = $emulate { return edge(rc) as $ret; })?
                    let p = address!($name);
                    match unsafe { symbol!(p, ($($ty),*) -> $ret) } {
                        Some(call) => unsafe { call($($arg),*) },
                        None => posix(-ENOSYS) as $ret,
                    }
                };
            )* }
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
            unsafe extern "C" fn $name($($dir: i32,)? path: Name, flags: i32, mut args: ...) -> i32 {
                const TMPFILE: i32 = 0o20000000 | DIRECTORY as i32;
                let mode = if flags & 0o100 != 0 || flags & TMPFILE == TMPFILE {
                    unsafe { args.next_arg::<u32>() }
                } else {
                    0
                };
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
        bpftime_syscall_server__poll_gpu_ringbuf_map(fd: i32, ctx: Ptr,
            cb: unsafe extern "C" fn(*const u8, u64, *mut ())) -> i32 = {
            if !init() { return posix(-ENOSYS); }
            posix(unsafe { bpftime_nv_attach_impl::bpftime_gpu_poll_ringbuf(fd, ctx, cb) })
        };
    }
}
