// SPDX-License-Identifier: MIT
use super::*;
const DUP: i64 = if X86 { 32 } else { 23 };
const EPOLL_WAIT: i64 = if X86 { 232 } else { -1 };

#[forbid(unsafe_code)]
fn denied<'a>(file: impl FnOnce() -> Option<&'a CStr>) -> Option<maps::Link> {
    match errno() {
        1 | 13 => maps::parse(file()?.to_bytes()),
        _ => None,
    }
}
pub(super) unsafe fn open_file(dir: Option<i32>, file: Name, flags: i32, mode: u32) -> i32 {
    let mut path = [0; 4096];
    let name = || (!file.is_null()).then(|| CStr::from_ptr(file));
    let cwd = AT_FDCWD as i32;
    let at = dir.unwrap_or(cwd);
    let write = utils::writable(flags);
    let open = |dir, name| match dir {
        Some(d) => openat::call(d, name, flags, mode),
        None => open::call(name, flags, mode),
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
    all(test, not(native_tests)),
    allow(dead_code, reason = "fopen needs the linked runtime")
)]
pub(super) unsafe fn bpftime_fopen(file: Name, flags: Name) -> Ptr {
    let mut path = [0; 4096];
    let name = || (!file.is_null()).then(|| CStr::from_ptr(file));
    let mode = (!flags.is_null()).then(|| CStr::from_ptr(flags));
    let write = mode.is_some_and(|s| s.to_bytes().iter().any(|b| matches!(b, b'w' | b'a' | b'+')));
    if active() && utils::redirect_at(AT_FDCWD as i32, name(), write, &mut path).is_some() {
        return fopen::call(path.as_ptr().cast(), flags);
    }
    let stream = fopen::call(file, flags);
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
            or_return!(perf_mapping(event.as_ptr(), len))
        } else if ty == ARRAY_MAP {
            bpftime_get_array_map_raw_data(fd)
        } else {
            null_mut()
        };
        if !ptr.is_null() {
            return ptr as i64;
        }
    }
    native(mmap::call(addr, len, prot, flags, fd, offset) as i64)
}
unsafe fn unmap(addr: Ptr, len: usize) -> i32 {
    if init() && !addr.is_null() && len != 0 && bpftime_global_shm_is_initialized() && in_shm(addr)
    {
        0
    } else {
        native(munmap::call(addr, len))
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
            && local_epoll::add(fd, ep, (*ev).data, ring) == 0
        {
            return 0;
        }
    }
    native(epoll_ctl::call(ep, op, fd, ev))
}
unsafe fn wait(ep: i32, ev: *mut Event, max: i32, timeout: i32) -> i32 {
    if !active() || kernel() || local_epoll::owner(ep).is_none() {
        return native(epoll_wait::call(ep, ev, max, timeout));
    }
    with_stop_mask(timeout != 0, |mask| {
        let start = clock(1);
        loop {
            perf::poll(false);
            let rc = native(epoll_wait::call(ep, ev, max, 0));
            if rc != 0 {
                return rc;
            }
            let expired =
                timeout >= 0 && clock(1).wrapping_sub(start) >= timeout as u64 * 1_000_000;
            let rc = wait_masked(ep, ev, max, i32::from(!expired), mask);
            if expired || rc != 0 {
                return rc;
            }
        }
    })
}
unsafe fn limit(pid: i64, resource: i64, new: i64, old: i64) -> i64 {
    let rc = original(PRLIMIT64, [pid, resource, new, old, 0, 0]);
    if rc == -1 && resource == 8 && new != 0 && !kernel() && (pid == 0 || pid == getpid().into()) {
        return original(PRLIMIT64, [pid, resource, 0, old, 0, 0]);
    }
    rc
}
pub(crate) unsafe fn dispatch(n: i64, args: [i64; 6]) -> i64 {
    let [a, b, c, d, e, f] = args;
    if matches!(n, OPENAT | FSTATAT | STATX | ACCESS | ACCESS2) {
        let mut path = [0; 4096];
        let write = n == OPENAT && utils::writable(c as i32);
        let name = (b != 0).then(|| CStr::from_ptr(b as Name));
        if utils::redirect_at(AT_FDCWD as i32, name, write, &mut path).is_some() {
            return original(n, [AT_FDCWD, path.as_ptr() as i64, c, d, e, f]);
        }
    }
    let host = || original(n, args);
    if !init() {
        return host();
    }
    let fd = a as i32;
    match n {
        BPF => bpf::handle(fd, b as Ptr, c as usize, 0).into(),
        PERF_EVENT_OPEN => perf::event(a as Ptr, b as i32, c as i32, d as i32, e as u64).into(),
        PRLIMIT64 => limit(a, b, c, d),
        SETRLIMIT => limit(0, a, b, 0),
        CLOSE => fd::close_handle(fd).into(),
        OPENAT => open_file(Some(fd), b as Name, c as i32, d as u32).into(),
        IOCTL => perf::control(fd, b as u64, c as u64).into(),
        EPOLL_CREATE1 => create(fd).into(),
        EPOLL_CTL => ctl(fd, b as i32, c as i32, d as *mut Event).into(),
        EPOLL_WAIT | EPOLL_PWAIT if n >= 0 && (n == EPOLL_WAIT || e == 0) => {
            wait(fd, b as *mut Event, c as i32, d as i32).into()
        }
        MMAP => mapping(a as Ptr, b as usize, c as i32, d as i32, e as i32, f),
        MUNMAP => unmap(a as Ptr, b as usize).into(),
        DUP => fd::map_dup(fd, 0, 0).unwrap_or_else(host),
        33 if X86 => fd::dup2(fd, b as i32).into(),
        DUP3 => fd::dup3(fd, b as i32, c as i32).into(),
        FCNTL => fd::map_dup(fd, b as i32, c).unwrap_or_else(host),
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
        e: i64, f: i64, _: i64, _: i64, _: i64) -> i64 = dispatch(n, [a, b, c, d, e, f]);
}
#[cfg(all(feature = "preload", not(test)))]
mod exports {
    use super::*;
    alias! {
        // Linux LP64 places integer varargs in the same slots as fixed arguments.
        syscall(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 =
            edge(dispatch(n, [a, b, c, d, e, f]));
        close(fd: i32) -> i32 = posix(fd::close_handle(fd));
        epoll_create1(f: i32) -> i32 = posix(create(f));
        epoll_create(size: i32) -> i32 = posix(if size > 0 {create(0)} else {-EINVAL});
        epoll_ctl(ep: i32, op: i32, fd: i32, ev: *mut Event) -> i32 = posix(ctl(ep, op, fd, ev));
        epoll_wait(ep: i32, ev: *mut Event, n: i32, t: i32) -> i32 = posix(wait(ep, ev, n, t));
        ioctl(fd: i32, req: u64, arg: u64) -> i32 = posix(perf::control(fd, req, arg));
        mmap(a: Ptr, n: usize, p: i32, f: i32, fd: i32, o: i64) -> Ptr = edge(mapping(a, n, p, f, fd, o)) as Ptr;
        mmap64(a: Ptr, n: usize, p: i32, f: i32, fd: i32, o: i64) -> Ptr = edge(mapping(a, n, p, f, fd, o)) as Ptr;
        munmap(a: Ptr, n: usize) -> i32 = posix(unmap(a, n));
        fopen(p: Name, m: Name) -> Ptr = bpftime_fopen(p, m);
        fopen64(p: Name, m: Name) -> Ptr = bpftime_fopen(p, m);
        _IO_new_fopen(p: Name, m: Name) -> Ptr = bpftime_fopen(p, m);
        dup2(fd: i32, to: i32) -> i32 = posix(fd::dup2(fd, to));
        dup3(fd: i32, to: i32, f: i32) -> i32 = posix(fd::dup3(fd, to, f));
        bpf(cmd: i32, p: Ptr, n: usize) -> i32 = posix(super::bpf::handle(cmd, p, n, 0));
        perf_event_open(p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 =
            posix(perf::event(p, pid, cpu, group, flags));
    }

    // Preserve libc cancellation points and return values (including
    // negative F_GETOWN results) unless duplicating a map descriptor.
    macro_rules! passthrough {
        ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty $(= $emulate:expr)?;)*) => {
            alias! { $(
                $name($($arg: $ty),*) -> $ret = {
                    $(if let Some(rc) = $emulate { return edge(rc) as $ret; })?
                    match symbol!(address!($name), ($($ty),*) -> $ret) {
                        Some(call) => call($($arg),*),
                        None => posix(-ENOSYS) as $ret,
                    }
                };
            )* }
        };
    }
    passthrough! {
        dup(fd: i32) -> i32 = fd::map_dup(fd, 0, 0);
        fcntl(fd: i32, cmd: i32, arg: i64) -> i32 = fd::map_dup(fd, cmd, arg);
        fcntl64(fd: i32, cmd: i32, arg: i64) -> i32 = fd::map_dup(fd, cmd, arg);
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
                    args.next_arg::<u32>()
                } else {
                    0
                };
                posix(open_file(None$(.or(Some($dir)))?, path, flags, mode))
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
            posix(bpftime_nv_attach_impl::bpftime_gpu_poll_ringbuf(fd, ctx, cb))
        };
    }
}
