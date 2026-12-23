// SPDX-License-Identifier: MIT
use super::*;
use rootless_map_files::Resolution;

// Only the Linux x86_64 and arm64 backends provide a software sampler.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(super) fn poll(_: bool) {}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static CLOCK: AtomicBool = AtomicBool::new(false);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) fn poll(only_async: bool) {
    static SAMPLER: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    extern "C" fn finish() {
        let sampler = SAMPLER.swap(MAP_FAILED, AcqRel);
        if sampler != MAP_FAILED && !sampler.is_null() {
            unsafe {
                bpftime_perf_event_drop(sampler.cast());
                bpftime_ctx_destroy(CTX.load(Acquire))
            }
        }
    }

    let only_async = only_async || !CLOCK.load(Acquire);
    if only_async && bpftime_async_ring().is_null() {
        return;
    }
    let mut sampler = SAMPLER.load(Acquire);
    if sampler.is_null()
        && SAMPLER
            .compare_exchange(null_mut(), MAP_FAILED, AcqRel, Acquire)
            .is_ok()
    {
        let ctx = bpftime_attach_ctx_create();
        sampler = bpftime_perf_event_new().cast();
        if ctx.is_null() || sampler.is_null() || atexit(finish) != 0 {
            unsafe {
                bpftime_perf_event_drop(sampler.cast());
                bpftime_ctx_destroy(ctx);
            }
            SAMPLER.store(null_mut(), Release);
            return;
        }
        CTX.store(ctx, Release);
        SAMPLER.store(sampler, Release);
    }
    if !sampler.is_null() && sampler != MAP_FAILED {
        unsafe { bpftime_perf_event_poll(sampler.cast(), CTX.load(Acquire).cast(), only_async) };
    }
}

#[forbid(unsafe_code)]
fn resolve(name: &CStr, out: &mut Resolution) -> Name {
    let bytes = name.to_bytes();
    let link = maps::parse(bytes);
    let path = name.as_ptr();
    if link.is_none() && !bytes.starts_with(b"/proc/self/fd/") {
        return path;
    }
    let rc = io(Io::Link(name, &mut out.logical[..4095]));
    if (rc > 0 && out.logical[0] == b'/')
        || (matches!(rc, -1 | -13)
            && link.is_some_and(|l| rootless_map_files::resolve(l, out).is_some()))
    {
        return out.logical.as_ptr().cast();
    }
    path
}
#[repr(C)]
struct Attr {
    ty: i32,
    size: u32,
    config: u64,
    rate: u64,
    sample: u64,
    read_format: u64,
    bits: u64,
    wakeup: u32,
    bp_type: u32,
    name: Name,
    offset: u64,
    tail: [u64; 9],
}
pub(super) unsafe fn event(p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 {
    let flags = flags as i64;
    let forward = |p: Ptr| {
        let args = [p as i64, pid.into(), cpu.into(), group.into(), flags, 0];
        original(PERF_EVENT_OPEN, args) as i32
    };
    if !active() || p.is_null() {
        return forward(p);
    }
    let mut a: Attr = zeroed();
    let size = p.cast::<u32>().add(1).read_unaligned() as usize;
    let base = core::mem::offset_of!(Attr, tail);
    let len = if size == 0 { base } else { size };
    copy_attr(p, len, &mut a);
    let counter = (a.config >> 32) as usize;
    let ret = |bit: i32| a.config & 1u64.wrapping_shl(bit as u32) != 0;
    let uprobe = a.ty == utils::UPROBE.read();
    if uprobe && kernel() {
        return forward(p);
    }
    if uprobe || a.ty == utils::KPROBE.read() {
        let Some(name) = optional_cstr(a.name) else {
            return -EFAULT;
        };
        if uprobe {
            let mut path = Resolution::EMPTY;
            let name = resolve(name, &mut path);
            return fd::with_fd(|fd| {
                let is_ret = ret(utils::URET.read());
                bpftime_uprobe_create(fd, pid, name, a.offset, is_ret, counter)
            });
        }
        let is_ret = ret(utils::KRET.read());
        let name = name.to_bytes();
        #[cfg(feature = "rocm")]
        if let Some(symbol) = name.strip_prefix(b"rocm__") {
            let prefix: &[u8] = if is_ret {
                b"rocm:exit:"
            } else {
                b"rocm:entry:"
            };
            let mut buf = [0u8; 2048];
            if symbol.len() >= buf.len() - prefix.len() {
                return -36;
            }
            for (out, b) in buf.iter_mut().zip(prefix.iter().chain(symbol)) {
                *out = *b;
            }
            return fd::with_fd(|fd| custom_event(fd, 1018, CStr::from_ptr(buf.as_ptr().cast())));
        }
        let offset = a.offset;
        let (fd, probe) = if kernel() {
            if !name.starts_with(b"cuda_") || size > size_of::<Attr>() {
                return forward(p);
            }
            let probe = a.name.add(5);
            a.name = c"do_exit".as_ptr();
            a.offset = 0;
            (forward((&raw mut a).cast()), probe)
        } else {
            (fd::reserve(3), a.name)
        };
        return fd::create(fd, |fd| {
            probe_event(fd, 0, probe, offset, 8 + is_ret as i32, counter)
        });
    }
    let enabled = a.bits & 1 == 0;
    match a.ty {
        2 if !kernel() => fd::with_fd(|fd| {
            let id = utils::tracepoint_id(a.config as u32);
            let rc = probe_event(fd, pid, core::ptr::null(), (id as i32) as u64, 2, 0);
            if rc >= 0 && id == utils::BPF_ENTRY && enabled {
                set_event_enabled(fd, true);
            }
            rc
        }),
        1 if matches!(a.config, 0 | 1 | 10) => {
            const EVENTFD2: i64 = if X86 { 290 } else { 19 };
            let reserved = original(EVENTFD2, [0, (CLOEXEC | 0o4000).into(), 0, 0, 0, 0]);
            let fd = fd::create(reserved as i32, |fd| {
                probe_event(fd, cpu, null(), a.config, 1, a.sample as i32 as usize)
            });
            if fd >= 0 {
                let freq = a.bits & (1 << 10) != 0;
                configure_perf(fd, a.rate, freq, pid, enabled);
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if a.config <= 1 {
                    CLOCK.store(true, Release)
                }
            }
            fd
        }
        1008 | 1009 => fd::with_fd(|fd| probe_event(fd, pid, a.name, a.offset, a.ty, 0)),
        _ => forward(p),
    }
}
pub(super) unsafe fn control(fd: i32, request: u64, arg: u64) -> i32 {
    if active() {
        let perf = is_perf_event(fd);
        match request {
            0x2400 | 0x2401 if !kernel() || perf => {
                let rc = set_event_enabled(fd, request == 0x2400);
                if rc >= 0 {
                    return rc;
                }
            }
            0x40042408 if perf => {
                let attach = |link| attach_link(link, fd, arg as i32, None, getpid());
                return bpf::attach(attach).min(0);
            }
            0x80082407 if !bpftime_perf_data(fd).is_null() => {
                if arg == 0 {
                    return -EFAULT;
                }
                (arg as *mut u64).write_unaligned(fd as u64);
                return 0;
            }
            _ => {}
        }
    }
    native(ioctl::call(fd, request, arg))
}
