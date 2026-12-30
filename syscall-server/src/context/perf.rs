// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Perf event dispatch and software sampler lifecycle.
//! All ABI pointer reads stay behind `hooks::Call` and `hooks::PerfAttr`.
use super::*;

// Only the Linux x86_64 and arm64 backends provide a software sampler.
#[cfg(not(linux_sampler))]
pub(super) fn perf_poll(_: bool) {}
#[cfg(linux_sampler)]
static CLOCK: AtomicBool = AtomicBool::new(false);
#[cfg(linux_sampler)]
pub(super) fn sampler(create: bool) -> Option<&'static bpftime_perf_event::Sampler> {
    static USED: AtomicBool = AtomicBool::new(false);
    static SLOT: bpftime_perf_event::Sampler = bpftime_perf_event::Sampler::empty();
    if create && !USED.load(Relaxed) {
        USED.store(true, Release);
    }
    USED.load(Acquire).then_some(&SLOT)
}
#[cfg(linux_sampler)]
pub(super) fn perf_poll(only_async: bool) {
    let running = || STATE.load(Acquire) == 2;
    let only_async = only_async || !CLOCK.load(Acquire);
    return_if!(!running() || (only_async && bpftime_async_ring().is_null()));
    let s = some_or_return!(sampler(true));
    s.poll_if(only_async, running);
    // Exit never waits for a poller. A busy poller completes teardown.
    if !running() {
        s.finish();
    }
}
fn resolve_probe<'a>(name: &'a CStr, out: &'a mut [Path; 2]) -> &'a CStr {
    let bytes = name.to_bytes();
    let link = maps::link(bytes);
    return_if!(link.is_none() && !bytes.starts_with(utils::PROC_FD), name);
    match bpftime_runtime::linux::readlink(name, &mut out[0][..4095]) as i64 {
        1.. if out[0][0] == b'/' => {}
        -1 | -13 if link.is_some_and(|l| rootless_map_files::resolve(l, out).is_some()) => {}
        _ => return name,
    }
    cstr(&out[0]).unwrap_or(name)
}
pub(super) fn open(call: Call) -> i32 {
    let forward = || call.forward(false) as i32;
    return_if!(!active(), forward());
    let (a, sz) = some_or_return!(call.perf_open(), forward());
    let (_, [_, pid, cpu, ..]) = call.parts();
    let (p32, c32, uprobe) = (pid as i32, cpu as i32, a.ty == utils::UPROBE.read());
    return_if!(uprobe && kernel(), forward());
    let name = (uprobe || a.ty == utils::KPROBE.read()).then(|| a.name());
    return_if!(name == Some(None), -EFAULT);
    if let Some(s) = name.flatten() {
        let cnt = (a.config >> 32) as usize;
        let bit = if uprobe { &utils::URET } else { &utils::KRET };
        let is_ret = a.config & 1u64.wrapping_shl(bit.read() as u32) != 0;
        if uprobe {
            let mut path = [[0; 4096]; 2];
            let p = resolve_probe(s, &mut path);
            return probe_event(-1, p32, p.to_bytes(), a.offset, 6 + i32::from(is_ret), cnt);
        }
        #[cfg(feature = "rocm")]
        if let Some(symbol) = s.to_bytes().strip_prefix(b"rocm__") {
            let prefix = if is_ret { "rocm:exit:" } else { "rocm:entry:" };
            let mut buf = [0; 2048];
            let l = join(&mut buf, &[prefix.as_bytes(), symbol]).and_then(|_| cstr(&buf));
            return l.map_or(-36, |l| custom_event(-1, 1018, l));
        }
        let kind = 8 + i32::from(is_ret);
        let create = |fd, text: &CStr| probe_event(fd, 0, text.to_bytes(), a.offset, kind, cnt);
        return_if!(!kernel(), create(-1, s));
        let sym = s.to_bytes_with_nul().strip_prefix(b"cuda_").and_then(cstr);
        let sym = some_or_return!(sym.filter(|_| sz <= size_of::<PerfAttr>()), forward());
        return fd::create(a.fwd_as(call, c"do_exit", 0), |fd| create(fd, sym));
    }
    if matches!(a.ty, 1008 | 1009) {
        let label = a.name().map_or(&[][..], CStr::to_bytes);
        return probe_event(-1, p32, label, a.offset, a.ty, 0);
    }
    let enabled = a.bits & 1 == 0;
    if a.ty == 2 && !kernel() {
        let id = utils::tracepoint_id(a.config as u32);
        let fd = probe_event(-1, p32, &[], id as i32 as u64, a.ty, 0);
        if fd >= 0 && id == utils::BPF_ENTRY && enabled {
            set_event_enabled(fd, true);
        }
        return fd;
    }
    return_if!(a.ty != 1 || !matches!(a.config, 0 | 1 | 9 | 10), forward());
    if a.config == 9 {
        let fd = call.forward(true) as i32;
        return_if!(kernel() || !matches!(fd, -1 | -13), fd);
    }
    let fd = fd::create(fd::bounded(io(Io::EventFd()) as i32, 3), |fd| {
        probe_event(fd, c32, &[], a.config, a.ty, a.sample as i32 as usize)
    });
    return_if!(fd < 0, fd);
    configure_perf(fd, a.rate, a.bits & (1 << 10) != 0, p32, enabled);
    #[cfg(linux_sampler)]
    if a.config <= 1 {
        CLOCK.store(true, Release);
    }
    fd
}
pub(super) fn control(call: Call) -> i32 {
    return_if!(!active(), call.forward(false) as i32);
    let (_, [fd, req, arg, ..]) = call.parts();
    let (fd, req, perf) = (fd as i32, req as usize, is_perf_event(fd as i32));
    let dummy = || handler_fields(fd, 4, |item| item.ty == 1 && item.value == 9) == Some(true);
    match req {
        PERF_EVENT_IOC_ENABLE | PERF_EVENT_IOC_DISABLE if !kernel() || perf => {
            let rc = set_event_enabled(fd, req == PERF_EVENT_IOC_ENABLE);
            return_if!(rc >= 0, rc);
        }
        PERF_EVENT_IOC_RESET | PERF_EVENT_IOC_PAUSE_OUTPUT if perf && dummy() => return 0,
        PERF_EVENT_IOC_SET_BPF if perf => {
            return bpf::attach(attach_link(-1, fd, arg as i32, None, getpid())).min(0);
        }
        PERF_EVENT_IOC_ID if perf_data(fd).is_some() => return call.write_perf_id(fd as u64),
        _ => {}
    }
    call.forward(false) as i32
}
