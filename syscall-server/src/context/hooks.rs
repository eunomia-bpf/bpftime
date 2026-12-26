// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_attach_common::linux::dlsym;
use core::ptr::{copy_nonoverlapping, null};
use core::sync::atomic::AtomicPtr;

const EPOLL_WAIT: i64 = if X86 { 232 } else { -1 };
const TRACEFS_STAT: [i64; 15] = [0x74726163, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

pub(super) fn init_process(on_exit: extern "C" fn()) -> bool {
    return_if!(!resolve_all() || atexit(on_exit) != 0, false);
    set_env(c"LD_PRELOAD", None);
    KERNEL.store(utils::with_kernel(), Relaxed);
    log_output::setup_from_env(false);
    let ep = Some(local_epoll::is_epoll as extern "C" fn(i32) -> i32);
    unsafe { bpftime_fd_hooks(Some(fd::reserve), Some(fd::release), ep) };
    true
}
pub(super) unsafe fn optional_cstr<'a>(p: Name) -> Option<&'a CStr> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })
}
pub(super) unsafe fn copy_attr<T>(p: Ptr, n: usize, dst: &mut T) {
    let len = n.min(size_of::<T>());
    return_if!(len == 0);
    unsafe { copy_nonoverlapping(p, core::ptr::from_mut(dst).cast(), len) };
}
fn resolve_next(slot: &AtomicPtr<c_void>, name: &CStr) -> Ptr {
    let p = slot.load(Acquire);
    return_if!(!p.is_null(), p);
    let mut p = unsafe { dlsym(NEXT, name.as_ptr()) };
    if p.is_null() && name == c"fopen" {
        p = unsafe { dlsym(NEXT, c"fopen64".as_ptr()) };
    }
    slot.store(p, Release);
    p
}
macro_rules! original {
    ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $fail:expr) => {
        pub(in crate::context) mod $name {
            use super::*;
            pub(in crate::context) fn address() -> Ptr {
                static SLOT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
                let raw = concat!(stringify!($name), "\0").as_bytes();
                resolve_next(&SLOT, CStr::from_bytes_with_nul(raw).unwrap())
            }
            pub(in crate::context) unsafe fn call($($arg: $ty),*) -> $ret {
                match unsafe { symbol!(address(), ($($ty),*) -> $ret) } {
                    Some(call) => unsafe { call($($arg),*) },
                    None => { posix(-ENOSYS); $fail }
                }
            }
        }
    };
}
pub(super) unsafe fn original(n: i64, [a, b, c, d, e, f]: [i64; 6]) -> i64 {
    return_if!(LISTENER.load(Acquire) >= 3, unsafe {
        raw(n, a, b, c, d, e, f)
    });
    native(unsafe { syscall::call(n, a, b, c, d, e, f) })
}
pub(super) fn host_close(fd: i32) -> i32 {
    native(unsafe { close::call(fd) })
}

// Perf event dispatch and software sampler polling.
#[cfg(not(linux_sampler))]
pub(super) fn perf_poll(_: bool) {}
#[cfg(linux_sampler)]
static CLOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
#[cfg(linux_sampler)]
pub(super) fn sampler(create: bool) -> Option<&'static bpftime_perf_event::Sampler> {
    static USED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
    static SLOT: bpftime_perf_event::Sampler = bpftime_perf_event::Sampler::empty();
    if create && !USED.load(Relaxed) {
        USED.store(true, Release);
    }
    USED.load(Acquire).then_some(&SLOT)
}
#[cfg(linux_sampler)]
pub(super) fn perf_poll(only_async: bool) {
    let running = || STATE.load(Acquire) == 2;
    return_if!(!running());
    let only_async = only_async || !CLOCK.load(Acquire);
    return_if!(only_async && bpftime_async_ring().is_null());
    let s = some_or_return!(sampler(true));
    unsafe { s.poll_if(only_async, running) };
    // Exit never waits for a poller. A busy poller completes teardown.
    return_if!(!running(), s.finish());
}
fn resolve_probe(name: &CStr, out: &mut [Path; 2]) -> Name {
    let (bytes, path) = (name.to_bytes(), name.as_ptr());
    let link = maps::parse(bytes);
    return_if!(link.is_none() && !bytes.starts_with(utils::PROC_FD), path);
    match io(Io::Link(name, &mut out[0][..4095])) {
        1.. if out[0][0] == b'/' => {}
        -1 | -13 if link.is_some_and(|l| rootless_map_files::resolve(l, out).is_some()) => {}
        _ => return path,
    }
    out[0].as_ptr().cast()
}
syscall_attrs! {
    PerfAttr {
        ty: i32, size: u32, config: u64, rate: u64, sample: u64, read_format: u64,
        bits: u64, wakeup: u32, bp_type: u32, name: Name, offset: u64, tail: [u64; 9],
    }
}
const PERF_BASE: usize = core::mem::offset_of!(PerfAttr, tail);
fn perf_open(a: &mut PerfAttr, s: Option<&CStr>, args: [i64; 5]) -> Option<i32> {
    let [pid, cpu, grp, flg, sz] = args;
    let (p32, c32) = (pid as i32, cpu as i32);
    let make = |fd, tgt, p, val, ty, aux| unsafe { probe_event(fd, tgt, p, val, ty, aux) };
    let uprobe = a.ty == utils::UPROBE.read();
    if let Some(s) = s {
        let cnt = (a.config >> 32) as usize;
        let bit = if uprobe { &utils::URET } else { &utils::KRET };
        let is_ret = a.config & 1u64.wrapping_shl(bit.read() as u32) != 0;
        if uprobe {
            let mut path = [[0; 4096]; 2];
            let p = resolve_probe(s, &mut path);
            return Some(unsafe { bpftime_uprobe_create(-1, p32, p, a.offset, is_ret, cnt) });
        }
        let bytes = s.to_bytes();
        #[cfg(feature = "rocm")]
        if let Some(symbol) = bytes.strip_prefix(b"rocm__") {
            let prefix = if is_ret { "rocm:exit:" } else { "rocm:entry:" };
            let mut buf = [0; 2048];
            let l = join(&mut buf, &[prefix.as_bytes(), symbol]).and_then(|_| cstr(&buf));
            return Some(l.map_or(-36, |l| custom_event(-1, 1018, l)));
        }
        let (off, ty) = (a.offset, 8 + i32::from(is_ret));
        let create = |fd, p| make(fd, 0, p, off, ty, cnt);
        return_if!(!kernel(), Some(create(-1, s.as_ptr())));
        let cuda = bytes.starts_with(b"cuda_") && sz as usize <= size_of::<PerfAttr>();
        return_if!(!cuda, None);
        let probe = s.as_ptr().wrapping_add(5);
        (a.name, a.offset) = (c"do_exit".as_ptr(), 0);
        let fwd = [core::ptr::from_mut(a) as i64, pid, cpu, grp, flg, 0];
        let fd = unsafe { original(PERF_EVENT_OPEN, fwd) } as i32;
        return Some(fd::create(fd, |fd| create(fd, probe)));
    }
    let enabled = a.bits & 1 == 0;
    if a.ty == 2 && !kernel() {
        let id = utils::tracepoint_id(a.config as u32);
        let fd = make(-1, p32, null(), id as i32 as u64, a.ty, 0);
        (fd >= 0 && id == utils::BPF_ENTRY && enabled).then(|| set_event_enabled(fd, true));
        return Some(fd);
    }
    return_if!(a.ty != 1 || !matches!(a.config, 0 | 1 | 9 | 10), None);
    let fd = unsafe { original(EVENTFD2, [0, (CLOEXEC | 0o4000).into(), 0, 0, 0, 0]) } as i32;
    let fd = fd::create(fd, |fd| {
        make(fd, c32, null(), a.config, a.ty, a.sample as i32 as usize)
    });
    return_if!(fd < 0, Some(fd));
    configure_perf(fd, a.rate, a.bits & (1 << 10) != 0, p32, enabled);
    #[cfg(linux_sampler)]
    (a.config <= 1).then(|| CLOCK.store(true, Release));
    Some(fd)
}
unsafe fn perf_event(p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 {
    let args = [
        p as i64,
        pid.into(),
        cpu.into(),
        group.into(),
        flags as i64,
        0,
    ];
    let forward = || (unsafe { original(PERF_EVENT_OPEN, args) }) as i32;
    return_if!(!active() || p.is_null(), forward());
    let mut a = PerfAttr::default();
    let sz = (unsafe { p.cast::<u32>().add(1).read_unaligned() }) as usize;
    unsafe { copy_attr(p, if sz == 0 { PERF_BASE } else { sz }, &mut a) };
    let uprobe = a.ty == utils::UPROBE.read();
    return_if!(uprobe && kernel(), forward());
    let name = (uprobe || a.ty == utils::KPROBE.read()).then(|| unsafe { optional_cstr(a.name) });
    return_if!(name == Some(None), -EFAULT);
    let name = name.flatten();
    if name.is_none() && a.ty == 1 && a.config == 9 {
        let r = args.map(|v| v as _);
        let fd = unsafe { bpftime_attach_common::sys::raw(PERF_EVENT_OPEN as _, r) } as i32;
        return_if!(kernel() || !matches!(fd, -1 | -13), fd);
    }
    if name.is_none() && matches!(a.ty, 1008 | 1009) {
        return unsafe { probe_event(-1, pid, a.name, a.offset, a.ty, 0) };
    }
    let req = [args[1], args[2], args[3], args[4], sz as i64];
    perf_open(&mut a, name, req).unwrap_or_else(forward)
}
unsafe fn perf_control(fd: i32, request: u64, arg: u64) -> i32 {
    if active() {
        let perf = is_perf_event(fd);
        match request {
            0x2400 | 0x2401 if !kernel() || perf => {
                let rc = set_event_enabled(fd, request == 0x2400);
                return_if!(rc >= 0, rc);
            }
            0x40042408 if perf => {
                return bpf::attach(attach_link(-1, fd, arg as i32, None, getpid())).min(0);
            }
            0x80082407 if !bpftime_perf_data(fd).is_null() => {
                return_if!(arg == 0, -EFAULT);
                unsafe { (arg as *mut u64).write_unaligned(fd as u64) };
                return 0;
            }
            _ => {}
        }
    }
    unsafe { original(IOCTL, [fd.into(), request as i64, arg as i64, 0, 0, 0]) as i32 }
}

fn denied<'a>(failed: bool, file: impl FnOnce() -> Option<&'a CStr>) -> Option<maps::Link> {
    return_if!(!failed || !matches!(host_errno(), 1 | 13), None);
    maps::parse(file()?.to_bytes())
}
pub(super) unsafe fn open_file(dir: Option<i32>, file: Name, flags: i32, mode: u32) -> i32 {
    let (at, mut path) = (dir.unwrap_or(AT_FDCWD as i32), [0; 4096]);
    let name = || unsafe { optional_cstr(file) };
    let open = |d, p| native(unsafe { openat::call(d, p, flags, mode) });
    if active() && utils::redirect_at(at, name(), utils::writable(flags), &mut path).is_some() {
        return open(AT_FDCWD as i32, path.as_ptr().cast());
    }
    let fd = open(at, file);
    denied(fd < 0, name).map_or(fd, |l| rootless_map_files::open_backing(l, flags, mode))
}
#[cfg_attr(
    not(any(all(feature = "preload", not(test)), all(test, native_tests))),
    allow(dead_code)
)]
pub(super) unsafe fn bpftime_fopen(file: Name, flags: Name) -> Ptr {
    let mut buf = [[0; 4096]; 2];
    let name = || unsafe { optional_cstr(file) };
    let mode = unsafe { optional_cstr(flags) };
    let write = mode.is_some_and(|m| m.to_bytes().iter().any(|b| matches!(b, b'w' | b'a' | b'+')));
    let open = |path| unsafe { fopen::call(path, flags) };
    if active() && utils::redirect_at(AT_FDCWD as i32, name(), write, &mut buf[0]).is_some() {
        return open(buf[0].as_ptr().cast());
    }
    let stream = open(file);
    let link = some_or_return!(denied(stream.is_null(), name), stream);
    let (_, path) = some_or_return!(rootless_map_files::resolve(link, &mut buf), {
        posix(rootless_map_files::EACCES);
        null_mut()
    });
    open(path.as_ptr())
}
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
pub(crate) unsafe fn dispatch(n: i64, args: [i64; 6], tid: u32) -> i64 {
    let [a, b, c, d, e, f] = args;
    let (fd, worker) = (a as i32, tid != 0);
    let host = || unsafe { original(n, args) };
    let tracefs = |p: &CStr| p == c"/sys/kernel/tracing" || p == c"/sys/kernel/debug/tracing";
    if worker && n == STATFS && b != 0 && unsafe { optional_cstr(a as Name) }.is_some_and(tracefs) {
        unsafe { (b as *mut [i64; 15]).write_unaligned(TRACEFS_STAT) };
        return 0;
    }
    let map_file = worker && matches!(n, OPENAT | FSTATAT | STATX | READLINKAT);
    if map_file || matches!(n, FSTATAT | STATX | ACCESS | ACCESS2) {
        let mut out = [[0; 4096]; 2];
        let write = n == OPENAT && utils::writable(c as i32);
        let name = unsafe { optional_cstr(b as Name) };
        if let Some(link) = name
            .filter(|_| map_file)
            .and_then(|p| maps::parse(p.to_bytes()))
        {
            let (name, path) = some_or_return!(rootless_map_files::resolve(link, &mut out), -1);
            if n == READLINKAT {
                let len = name.count_bytes().min(d as usize);
                return_if!(c == 0, -EFAULT as i64);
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
        BPF => unsafe { bpf::handle(fd, b as Ptr, c as usize, tid) },
        PERF_EVENT_OPEN => unsafe { perf_event(a as Ptr, b as i32, c as i32, d as i32, e as u64) },
        OPENAT if !worker => unsafe { open_file(Some(fd), b as Name, c as i32, d as u32) },
        IOCTL => unsafe { perf_control(fd, b as u64, c as u64) },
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
                perf_poll(false);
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
        fn resolve_all() -> bool { true $(&& !$name::address().is_null())* }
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
        [ioctl](fd: i32, req: u64, arg: u64) -> i32 = posix(unsafe { perf_control(fd, req, arg) });
        [epoll_create](size: i32) -> i32 =
            if size > 0 { unsafe { epoll_create1(0) } } else { posix(-EINVAL) };
        [dup2](fd: i32, to: i32) -> i32 = posix(fd::dup2(fd, to));
        [dup3](fd: i32, to: i32, f: i32) -> i32 = posix(fd::dup3(fd, to, f));
        [bpf](cmd: i32, p: Ptr, n: usize) -> i32 = posix(unsafe { bpf::handle(cmd, p, n, 0) });
        [perf_event_open](p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 =
            posix(unsafe { perf_event(p, pid, cpu, group, flags) });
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
            posix(unsafe { bpftime_nv_attach_impl::bpftime_gpu_poll_ringbuf(fd, ctx, cb) })
        };
    }
    #[cfg(linux_sampler)]
    mod rootless {
        use super::*;
        fn arm(refresh: bool) {
            return_if!(!bpftime_runtime::env(c"BPFTIME_GO_SECCOMP", |v| v.is_some()));
            let claim = LISTENER.compare_exchange(0, seccomp_notifier::STARTING, AcqRel, Acquire);
            return_if!(claim.is_err());
            refresh.then(|| bootstrap(unsafe { &mut *agent_config().cast_mut() }));
            return_if!(active().then(seccomp_notifier::install).is_some());
            LISTENER.store(1, Release);
            message(
                4,
                b"rootless: syscall server prewarm failed; skipping seccomp",
            );
        }
        #[used]
        #[link_section = ".init_array"]
        static INIT: extern "C" fn() = constructor;
        extern "C" fn constructor() {
            arm(false)
        }
        #[no_mangle]
        unsafe extern "C" fn bpftime_syscall_server_main(_: Name, resident: *mut i32) {
            if let Some(f) = unsafe { resident.as_mut() } {
                *f = 1;
            }
            arm(true)
        }
        bpftime_attach_common::preload_main!(dlsym, before = constructor());
    }
}
