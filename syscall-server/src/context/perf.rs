// SPDX-License-Identifier: MIT
use super::*;
use rootless_map_files::Resolution;

// Only the Linux x86_64 and arm64 backends provide a software sampler.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(super) fn poll(_: bool) {}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static CLOCK: AtomicBool = AtomicBool::new(false);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) unsafe fn poll(only_async: bool) {
    static SAMPLER: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    extern "C" fn finish() {
        let sampler = SAMPLER.swap(MAP_FAILED, AcqRel);
        if sampler != MAP_FAILED && !sampler.is_null() {
            unsafe {
                bpftime_perf_event_drop(sampler);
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
        sampler = bpftime_perf_event_new();
        if ctx.is_null() || sampler.is_null() || atexit(finish) != 0 {
            bpftime_perf_event_drop(sampler);
            bpftime_ctx_destroy(ctx);
            SAMPLER.store(null_mut(), Release);
            return;
        }
        CTX.store(ctx, Release);
        SAMPLER.store(sampler, Release);
    }
    if !sampler.is_null() && sampler != MAP_FAILED {
        bpftime_perf_event_poll(sampler, CTX.load(Acquire), only_async);
    }
}

fn resolve(name: &CStr, out: &mut Resolution) -> Name {
    let bytes = name.to_bytes();
    let link = maps::parse(bytes);
    let path = name.as_ptr();
    if link.is_none() && !bytes.starts_with(b"/proc/self/fd/") {
        return path;
    }
    let buf = out.logical.as_mut_ptr();
    let len = out.logical.len() as i64 - 1;
    let rc = unsafe { raw(READLINKAT, AT_FDCWD, path as i64, buf as i64, len, 0, 0) };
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
    let len = if size == 0 {
        core::mem::offset_of!(Attr, tail)
    } else {
        size.min(size_of::<Attr>())
    };
    copy_nonoverlapping(p, (&raw mut a).cast(), len);
    let counter = (a.config >> 32) as usize;
    let ret = |bit: i32| a.config & 1u64.wrapping_shl(bit as u32) != 0;
    if a.ty == utils::determine_uprobe_perf_type() {
        if kernel() {
            return forward(p);
        }
        if a.name.is_null() {
            return -EFAULT;
        }
        let mut path = zeroed();
        let name = resolve(CStr::from_ptr(a.name), &mut path);
        return fd::with_fd(|fd| {
            let is_ret = ret(utils::determine_uprobe_retprobe_bit());
            bpftime_uprobe_create(fd, pid, name, a.offset, is_ret, counter)
        });
    }
    if a.ty == utils::determine_kprobe_perf_type() {
        if a.name.is_null() {
            return -EFAULT;
        }
        let is_ret = ret(utils::determine_kprobe_retprobe_bit());
        let name = CStr::from_ptr(a.name).to_bytes();
        #[cfg(feature = "rocm")]
        if name.starts_with(b"rocm__") {
            return fd::with_fd(|fd| bpftime_rocm_attach_create(fd, a.name.add(6), is_ret));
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
            bpftime_kprobe_create(fd, probe, offset, is_ret, counter)
        });
    }
    let enabled = a.bits & 1 == 0;
    match a.ty {
        2 if !kernel() => fd::with_fd(|fd| {
            let id = utils::tracepoint_id(a.config as u32);
            let rc = bpftime_tracepoint_create(fd, pid, id as i32);
            if rc >= 0 && id == utils::BPF_ENTRY && enabled {
                bpftime_perf_event_enable(fd);
            }
            rc
        }),
        1 if matches!(a.config, 0 | 1 | 10) => {
            const EVENTFD2: i64 = if X86 { 290 } else { 19 };
            let reserved = original(EVENTFD2, [0, (CLOEXEC | 0o4000).into(), 0, 0, 0, 0]);
            let fd = fd::create(reserved as i32, |fd| {
                bpftime_add_software_perf_event_at(fd, cpu, a.sample as i32, a.config as i64)
            });
            if fd >= 0 {
                let freq = a.bits & (1 << 10) != 0;
                bpftime_configure_software_perf_event(fd, a.rate, freq, pid, enabled);
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if a.config <= 1 {
                    CLOCK.store(true, Release)
                }
            }
            fd
        }
        1008 | 1009 => fd::with_fd(|fd| {
            bpftime_add_ureplace_or_override(fd, pid, a.name, a.offset, a.ty == 1009)
        }),
        _ => forward(p),
    }
}
pub(super) unsafe fn control(fd: i32, request: u64, arg: u64) -> i32 {
    if active() {
        let perf = bpftime_is_perf_event_fd(fd) != 0;
        match request {
            0x2400 | 0x2401 if !kernel() || perf => {
                let rc = if request == 0x2400 {
                    bpftime_perf_event_enable(fd)
                } else {
                    bpftime_perf_event_disable(fd)
                };
                if rc >= 0 {
                    return rc;
                }
            }
            0x40042408 if perf => {
                let attach = |link| bpftime_rs_attach_link(link, fd, arg as i32, null(), getpid());
                return bpf::attach(attach).min(0);
            }
            0x80082407 if bpftime_is_software_perf_event(fd) != 0 => {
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
