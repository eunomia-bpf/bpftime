// SPDX-License-Identifier: MIT
use super::*;
use bpftime_attach_common::sys::raw;

// Only the Linux x86_64 and arm64 backends provide a software sampler.
#[cfg(not(linux_sampler))]
pub(super) fn poll(_: bool) {}

#[cfg(linux_sampler)]
static CLOCK: AtomicBool = AtomicBool::new(false);

#[cfg(linux_sampler)]
pub(super) fn sampler(create: bool) -> Option<&'static bpftime_perf_event::Sampler> {
    use bpftime_perf_event::Sampler;
    static READY: AtomicU32 = AtomicU32::new(0);
    static mut SLOT: core::mem::MaybeUninit<Sampler> = core::mem::MaybeUninit::zeroed();
    #[inline(never)]
    fn init() -> bool {
        unsafe { (&raw mut SLOT).cast::<Sampler>().write(Sampler::empty()) };
        true
    }
    let ok = READY.load(Acquire) == 2 || (create && init_once(&READY, || false, init));
    let ptr = (&raw const SLOT).cast::<Sampler>();
    ok.then(|| unsafe { &*ptr })
}

#[cfg(linux_sampler)]
pub(super) fn poll(only_async: bool) {
    let running = || STATE.load(Acquire) == 2;
    return_if!(!running());
    let only_async = only_async || !CLOCK.load(Acquire);
    return_if!(only_async && bpftime_async_ring().is_null());
    let s = some_or_return!(sampler(true));
    unsafe { s.poll_if(only_async, running) };
    // Exit never waits for a poller. A busy poller completes teardown.
    return_if!(!running(), s.finish());
}

fn resolve(name: &CStr, out: &mut [Path; 2]) -> Name {
    let bytes = name.to_bytes();
    let link = maps::parse(bytes);
    let path = name.as_ptr();
    return_if!(link.is_none() && !bytes.starts_with(utils::PROC_FD), path);
    match io(Io::Link(name, &mut out[0][..4095])) {
        1.. if out[0][0] == b'/' => {}
        -1 | -13 if link.is_some_and(|l| rootless_map_files::resolve(l, out).is_some()) => {}
        _ => return path,
    }
    out[0].as_ptr().cast()
}
syscall_attrs! {
    Attr {
        ty: i32, size: u32, config: u64, rate: u64, sample: u64, read_format: u64,
        bits: u64, wakeup: u32, bp_type: u32, name: Name, offset: u64, tail: [u64; 9],
    }
}
const BASE: usize = core::mem::offset_of!(Attr, tail);
pub(super) unsafe fn event(p: Ptr, pid: i32, cpu: i32, group: i32, flags: u64) -> i32 {
    let f = flags as i64;
    let orig = |nr, a| (unsafe { original(nr, a) }) as i32;
    let args = |p: Ptr| [p as i64, pid.into(), cpu.into(), group.into(), f, 0];
    let forward = |p: Ptr| orig(PERF_EVENT_OPEN, args(p));
    return_if!(!active() || p.is_null(), forward(p));
    let mut a = Attr::default();
    let size = (unsafe { p.cast::<u32>().add(1).read_unaligned() }) as usize;
    let len = if size == 0 { BASE } else { size };
    unsafe { copy_attr(p, len, &mut a) };
    let counter = (a.config >> 32) as usize;
    let uprobe = a.ty == utils::UPROBE.read();
    return_if!(uprobe && kernel(), forward(p));
    let make = |fd, tgt, name, val, ty, aux| unsafe { probe_event(fd, tgt, name, val, ty, aux) };
    if uprobe || a.ty == utils::KPROBE.read() {
        let name = some_or_return!(unsafe { optional_cstr(a.name) }, -EFAULT);
        let bit = if uprobe { &utils::URET } else { &utils::KRET };
        let is_ret = a.config & 1u64.wrapping_shl(bit.read() as u32) != 0;
        if uprobe {
            let mut path = [[0; 4096]; 2];
            let name = resolve(name, &mut path);
            return unsafe { bpftime_uprobe_create(-1, pid, name, a.offset, is_ret, counter) };
        }
        let name = name.to_bytes();
        #[cfg(feature = "rocm")]
        if let Some(symbol) = name.strip_prefix(b"rocm__") {
            let prefix = if is_ret { "rocm:exit:" } else { "rocm:entry:" };
            let mut buf = [0; 2048];
            let len = join(&mut buf, &[prefix.as_bytes(), symbol]);
            let name = some_or_return!(len.and_then(|_| cstr(&buf)), -36);
            return custom_event(-1, 1018, name);
        }
        let (offset, ty) = (a.offset, 8 + i32::from(is_ret));
        let create = |fd, probe| make(fd, 0, probe, offset, ty, counter);
        return_if!(!kernel(), create(-1, a.name));
        let cuda = name.starts_with(b"cuda_") && size <= size_of::<Attr>();
        return_if!(!cuda, forward(p));
        let probe = a.name.wrapping_add(5);
        (a.name, a.offset) = (c"do_exit".as_ptr(), 0);
        return fd::create(forward((&raw mut a).cast()), |fd| create(fd, probe));
    }
    let enabled = a.bits & 1 == 0;
    match a.ty {
        2 if !kernel() => {
            let id = utils::tracepoint_id(a.config as u32);
            let fd = make(-1, pid, null(), id as i32 as u64, a.ty, 0);
            if fd >= 0 && id == utils::BPF_ENTRY && enabled {
                set_event_enabled(fd, true);
            }
            fd
        }
        1 if matches!(a.config, 0 | 1 | 9 | 10) => {
            if a.config == 9 {
                let fd = unsafe { raw(PERF_EVENT_OPEN as _, args(p).map(|v| v as _)) } as i32;
                return_if!(kernel() || !matches!(fd, -1 | -13), fd);
            }
            let fd = orig(EVENTFD2, [0, (CLOEXEC | 0o4000).into(), 0, 0, 0, 0]);
            let sample = a.sample as i32 as usize;
            let fd = fd::create(fd, |fd| make(fd, cpu, null(), a.config, a.ty, sample));
            return_if!(fd < 0, fd);
            configure_perf(fd, a.rate, a.bits & (1 << 10) != 0, pid, enabled);
            #[cfg(linux_sampler)]
            if a.config <= 1 {
                CLOCK.store(true, Release)
            }
            fd
        }
        1008 | 1009 => make(-1, pid, a.name, a.offset, a.ty, 0),
        _ => forward(p),
    }
}
/// # Safety
/// `arg` must satisfy the Linux `ioctl` ABI for `request`.
pub(super) unsafe fn control(fd: i32, request: u64, arg: u64) -> i32 {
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
