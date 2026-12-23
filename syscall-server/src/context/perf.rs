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
    let only_async = only_async || !CLOCK.load(Acquire);
    return_if!(only_async && bpftime_async_ring().is_null());
    sampling::poll(only_async);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod sampling {
    use super::*;
    use bpftime_perf_event::{
        bpftime_perf_event_drop, bpftime_perf_event_new, bpftime_perf_event_poll, Sampler,
    };
    use core::sync::atomic::AtomicUsize;

    const INIT: *mut Sampler = core::ptr::dangling_mut();
    const CLOSED: *mut Sampler = MAP_FAILED.cast();
    static SAMPLER: AtomicPtr<Sampler> = AtomicPtr::new(null_mut());
    static CTX: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static POLLERS: AtomicUsize = AtomicUsize::new(0);

    struct Poller;
    impl Poller {
        fn enter() -> (Self, *mut Sampler) {
            // In the SeqCst order, a poll that sees a live sampler increments
            // before finish closes it and checks the count. Later polls see CLOSED.
            POLLERS.fetch_add(1, SeqCst);
            (Self, SAMPLER.load(SeqCst))
        }
    }
    impl Drop for Poller {
        fn drop(&mut self) {
            POLLERS.fetch_sub(1, Release);
        }
    }

    struct Sampling(*mut Sampler, Ptr);
    impl Sampling {
        fn publish(self) -> bool {
            CTX.store(self.1, Release);
            let published = SAMPLER.compare_exchange(INIT, self.0, SeqCst, SeqCst);
            return_if!(published.is_err(), false);
            core::mem::forget(self); // Only a successful publication transfers ownership.
            true
        }
    }
    #[cfg(test)]
    static DROPS: AtomicUsize = AtomicUsize::new(0);
    impl Drop for Sampling {
        fn drop(&mut self) {
            // Release even a partially constructed pair, sampler first.
            unsafe {
                bpftime_perf_event_drop(self.0);
                bpftime_ctx_destroy(self.1);
            }
            #[cfg(test)]
            DROPS.fetch_add(1, Relaxed);
        }
    }

    fn live(sampler: *mut Sampler) -> bool {
        !sampler.is_null() && sampler != INIT && sampler != CLOSED
    }

    extern "C" fn finish() {
        let sampler = SAMPLER.swap(CLOSED, SeqCst);
        // Never wait at exit. Leave an active pair to process reclamation.
        if live(sampler) && POLLERS.load(SeqCst) == 0 {
            drop(Sampling(sampler, CTX.load(Acquire)));
        }
    }

    pub(super) fn poll(only_async: bool) {
        let (_poller, mut sampler) = Poller::enter();
        if sampler.is_null() {
            let claim = SAMPLER.compare_exchange(null_mut(), INIT, SeqCst, SeqCst);
            return_if!(claim.is_err());
            let ctx = bpftime_attach_ctx_create();
            sampler = bpftime_perf_event_new();
            let pair = Sampling(sampler, ctx);
            if ctx.is_null() || sampler.is_null() || atexit(finish) != 0 {
                drop(pair);
                let _ = SAMPLER.compare_exchange(INIT, null_mut(), SeqCst, SeqCst);
                return;
            }
            return_if!(!pair.publish());
        }
        if live(sampler) {
            unsafe { bpftime_perf_event_poll(sampler, CTX.load(Acquire).cast(), only_async) };
        }
    }

    #[test]
    fn sampler_shutdown() {
        use std::{env, process::Command, thread};

        // Keep the sampler globals and atexit callbacks in a fresh process.
        const CASE: &str = "BPFTIME_TEST_CASE";
        let current = thread::current();
        let name = current.name().unwrap();
        if env::var(CASE).as_deref() != Ok(name) {
            let result = Command::new(env::current_exe().unwrap())
                .args(["--exact", name])
                .env(CASE, name)
                .output()
                .unwrap();
            assert!(result.status.success(), "{result:?}");
            return;
        }

        // Exit between registration and publication leaves ownership with the initializer.
        SAMPLER.store(INIT, SeqCst);
        let pair = Sampling(bpftime_perf_event_new(), bpftime_attach_ctx_create());
        assert!(live(pair.0) && !pair.1.is_null());
        finish();
        assert!(!pair.publish());
        assert_eq!(SAMPLER.load(SeqCst), CLOSED);
        assert_eq!(DROPS.load(Relaxed), 1);

        // An idle sampler is reclaimed exactly once and cannot be restarted.
        SAMPLER.store(null_mut(), SeqCst);
        poll(true);
        assert!(live(SAMPLER.load(SeqCst)));
        finish();
        finish();
        poll(true);
        assert_eq!(SAMPLER.load(SeqCst), CLOSED);
        assert_eq!(DROPS.load(Relaxed), 2);

        // Pause a poll just after it reads the pointer, then run the exit callback.
        SAMPLER.store(null_mut(), SeqCst);
        poll(true);
        let (poller, sampler) = Poller::enter();
        assert!(live(sampler));
        finish();
        assert_eq!(SAMPLER.load(SeqCst), CLOSED);
        assert_eq!(DROPS.load(Relaxed), 2);
        let ctx = CTX.load(Acquire);
        unsafe { bpftime_perf_event_poll(sampler, ctx.cast(), true) };
        drop(poller);
        drop(Sampling(sampler, ctx));
    }
}

fn resolve(name: &CStr, out: &mut Resolution) -> Name {
    let bytes = name.to_bytes();
    let link = maps::parse(bytes);
    let path = name.as_ptr();
    return_if!(link.is_none() && !bytes.starts_with(utils::PROC_FD), path);
    let rc = io(Io::Link(name, &mut out.logical[..4095]));
    if (rc > 0 && out.logical[0] == b'/')
        || (matches!(rc, -1 | -13)
            && link.is_some_and(|l| rootless_map_files::resolve(l, out).is_some()))
    {
        return out.logical.as_ptr().cast();
    }
    path
}
syscall_attrs! {
    Attr {
        ty: i32, size: u32, config: u64, rate: u64, sample: u64, read_format: u64,
        bits: u64, wakeup: u32, bp_type: u32, name: Name, offset: u64, tail: [u64; 9],
    }
}
pub(super) unsafe fn event(p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 {
    let flags = flags as i64;
    let forward = |p: Ptr| {
        let args = [p as i64, pid.into(), cpu.into(), group.into(), flags, 0];
        (unsafe { original(PERF_EVENT_OPEN, args) }) as i32
    };
    return_if!(!active() || p.is_null(), forward(p));
    let mut a = Attr::default();
    let size = (unsafe { p.cast::<u32>().add(1).read_unaligned() }) as usize;
    let base = core::mem::offset_of!(Attr, tail);
    let len = if size == 0 { base } else { size };
    unsafe { copy_attr(p, len, &mut a) };
    let counter = (a.config >> 32) as usize;
    let ret = |bit: i32| a.config & 1u64.wrapping_shl(bit as u32) != 0;
    let uprobe = a.ty == utils::UPROBE.read();
    return_if!(uprobe && kernel(), forward(p));
    if uprobe || a.ty == utils::KPROBE.read() {
        let name = some_or_return!(unsafe { optional_cstr(a.name) }, -EFAULT);
        if uprobe {
            let mut path = Resolution::EMPTY;
            let name = resolve(name, &mut path);
            return fd::with_fd(|fd| {
                let is_ret = ret(utils::URET.read());
                unsafe { bpftime_uprobe_create(fd, pid, name, a.offset, is_ret, counter) }
            });
        }
        let is_ret = ret(utils::KRET.read());
        let name = name.to_bytes();
        #[cfg(feature = "rocm")]
        if let Some(symbol) = name.strip_prefix(b"rocm__") {
            let prefix = if is_ret { "rocm:exit:" } else { "rocm:entry:" };
            let mut buf = [0; 2048];
            let len = join(&mut buf, &[prefix.as_bytes(), symbol]);
            let name = some_or_return!(len.and_then(|_| cstr(&buf)), -36);
            return fd::with_fd(|fd| custom_event(fd, 1018, name));
        }
        let offset = a.offset;
        let (fd, probe) = if kernel() {
            if !name.starts_with(b"cuda_") || size > size_of::<Attr>() {
                return forward(p);
            }
            let probe = a.name.wrapping_add(5);
            a.name = c"do_exit".as_ptr();
            a.offset = 0;
            (forward((&raw mut a).cast()), probe)
        } else {
            (fd::reserve(3), a.name)
        };
        return fd::create(fd, |fd| unsafe {
            probe_event(fd, 0, probe, offset, 8 + is_ret as i32, counter)
        });
    }
    let enabled = a.bits & 1 == 0;
    match a.ty {
        2 if !kernel() => fd::with_fd(|fd| {
            let id = utils::tracepoint_id(a.config as u32);
            let rc = unsafe { probe_event(fd, pid, core::ptr::null(), (id as i32) as u64, 2, 0) };
            if rc >= 0 && id == utils::BPF_ENTRY && enabled {
                unsafe { set_event_enabled(fd, true) };
            }
            rc
        }),
        1 if matches!(a.config, 0 | 1 | 10) => {
            const EVENTFD2: i64 = if X86 { 290 } else { 19 };
            let reserved =
                unsafe { original(EVENTFD2, [0, (CLOEXEC | 0o4000).into(), 0, 0, 0, 0]) };
            let fd = fd::create(reserved as i32, |fd| unsafe {
                probe_event(fd, cpu, null(), a.config, 1, a.sample as i32 as usize)
            });
            if fd >= 0 {
                let freq = a.bits & (1 << 10) != 0;
                unsafe { configure_perf(fd, a.rate, freq, pid, enabled) };
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if a.config <= 1 {
                    CLOCK.store(true, Release)
                }
            }
            fd
        }
        1008 | 1009 => fd::with_fd(|fd| unsafe { probe_event(fd, pid, a.name, a.offset, a.ty, 0) }),
        _ => forward(p),
    }
}
pub(super) unsafe fn control(fd: i32, request: u64, arg: u64) -> i32 {
    if active() {
        let perf = is_perf_event(fd);
        match request {
            0x2400 | 0x2401 if !kernel() || perf => {
                let rc = unsafe { set_event_enabled(fd, request == 0x2400) };
                return_if!(rc >= 0, rc);
            }
            0x40042408 if perf => {
                let attach = |link| attach_link(link, fd, arg as i32, None, getpid());
                return bpf::attach(attach).min(0);
            }
            0x80082407 if !bpftime_perf_data(fd).is_null() => {
                return_if!(arg == 0, -EFAULT);
                unsafe { (arg as *mut u64).write_unaligned(fd as u64) };
                return 0;
            }
            _ => {}
        }
    }
    native(unsafe { ioctl::call(fd, request, arg) })
}
