// SPDX-License-Identifier: MIT
use super::Callback;
use crate::*;
record!(StackBounds {
    lo: usize,
    hi: usize
});
#[cfg(target_os = "linux")]
pub(crate) mod procfs {
    use super::*;
    use helpers::identity;
    pub(super) fn proc_reader(path: &CStr) -> Option<impl FnMut(&mut [u8]) -> usize> {
        // Avoid libc cancellation points while holding an async slot.
        const X86: bool = cfg!(target_arch = "x86_64");
        let read = if X86 { 0 } else { 63 };
        struct File(isize);
        impl Drop for File {
            fn drop(&mut self) {
                sys::shm::close(self.0 as i32);
            }
        }
        let fd = sys::shm::open(path, 0o4000, 0); // O_NONBLOCK
        return_if!(fd < 0, None);
        let file = File(fd);
        Some(move |buf: &mut [u8]| loop {
            let File(fd) = &file; // Capture the owner, not just its descriptor.
            match unsafe {
                sys::raw(
                    read,
                    [*fd as usize, buf.as_mut_ptr() as usize, buf.len(), 0, 0, 0],
                )
            } {
                n if n > 0 => return n as usize,
                -4 => continue, // EINTR
                _ => return 0,
            }
        })
    }
    pub(crate) fn proc_bytes<const N: usize>(path: &CStr) -> Option<impl Iterator<Item = u8>> {
        let mut read = proc_reader(path)?;
        let mut buf = [0; N];
        let (mut pos, mut end) = (0, 0);
        Some(core::iter::from_fn(move || {
            if pos == end {
                end = read(&mut buf);
                return_if!(end == 0, None);
                pos = 0;
            }
            pos += 1;
            buf.get(pos - 1).copied()
        }))
    }
    #[test]
    fn failed_proc_open_preserves_errno() {
        let before = unsafe { *sys::errno() };
        let missing = proc_bytes::<16>(c"/proc/self/status/missing");
        let after = unsafe { *sys::errno() };
        assert!(missing.is_none());
        assert_eq!(before, after);
    }
    pub(super) fn host_identity(bytes: &[u8], id: u64) -> u64 {
        CStr::from_bytes_until_nul(bytes)
            .ok()
            .filter(|p| !p.is_empty())
            .map_or(id, |p| identity::translate(p.to_bytes(), id))
    }
    pub(crate) extern "C" fn cgroup_id(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        identity::cgroup(unsafe { FORK_STATUS } == 0)
    }
}
pub(crate) unsafe extern "C" fn bpftime_get_ns_current_pid_tgid(
    _dev: u64,
    _ino: u64,
    dst: u64,
    size: u64,
    _: u64,
) -> u64 {
    // The verifier supplies a writable output buffer. An invalid size or
    // namespace clears it, including on platforms without PID namespaces.
    return_if!(
        dst == 0 || size > isize::MAX as u64 || dst.checked_add(size).is_none(),
        (-sys::EINVAL) as u64
    );
    #[cfg(target_os = "linux")]
    if size == 8 && helpers::identity::own_namespace(_dev, _ino) {
        let id = local_identity();
        (dst as *mut [u32; 2]).write_unaligned([id as u32, (id >> 32) as u32]);
        return 0;
    }
    core::ptr::write_bytes(dst as *mut u8, 0, size as usize);
    let unsupported = cfg!(target_os = "macos") && size == 8; // Darwin EOPNOTSUPP
    -(if unsupported { 102 } else { sys::EINVAL }) as u64
}
extern "C" {
    fn getuid() -> u32;
    fn getgid() -> u32;
}
pub fn clock(id: i32) -> u64 {
    sys::helpers::clock(id).unwrap_or(0)
}
fn monotonic() -> u64 {
    prog::clock(algorithms::MONOTONIC)
}
extern "C" fn bpftime_ktime_get_boot_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    #[cfg(target_os = "linux")]
    return sys::helpers::clock(7).unwrap_or_else(monotonic);
    #[cfg(target_os = "macos")]
    monotonic()
}
extern "C" fn bpf_get_current_uid_gid(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { (u64::from(getgid()) << 32) | u64::from(getuid()) }
}
extern "C" fn bpftime_get_smp_processor_id() -> u64 {
    platform::my_sched_getcpu().max(0) as u64
}
#[cold]
unsafe fn prng_seed(state: *mut u64) -> u64 {
    // Mix clock, hardware counter, TLS and stack addresses.
    #[cfg(target_arch = "x86_64")]
    let hw = core::arch::x86_64::_rdtsc();
    #[cfg(target_arch = "aarch64")]
    let hw: u64;
    #[cfg(target_arch = "aarch64")]
    core::arch::asm!("mrs {}, cntvct_el0", out(reg) hw);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let hw = 0u64;
    algorithms::seed(hw ^ state as u64, &hw as *const _ as u64)
}

// BPF buffers may be shared or unaligned. Read words by value and strings
// lazily, since the first NUL can precede the end of the supplied bound.
pub(crate) unsafe extern "C" fn bpftime_csum_diff(
    from: *const u8,
    from_size: i32,
    to: *const u8,
    to_size: i32,
    seed: i32,
) -> i64 {
    return_if!((from_size | to_size) & 3 != 0, -sys::EINVAL);
    let words = |p: *const u8, size: i32| {
        let n = if p.is_null() { 0 } else { size.max(0) / 2 } as usize;
        (0..n).map(move |i| p.cast::<u16>().add(i).read_unaligned())
    };
    algorithms::checksum(
        seed,
        words(from, from_size).map(|v| !v).chain(words(to, to_size)),
    )
}
pub(crate) unsafe extern "C" fn bpftime_strncmp(a: *const u8, size: u64, b: *const u8) -> i64 {
    return_if!(a.is_null() || b.is_null(), -sys::EINVAL);
    algorithms::strncmp(size as usize, |i| (*a.add(i), *b.add(i)))
}
record!(ProbeWindow {
    base: usize,
    len: usize,
    generation: u64,
    prev: usize,
    storage: [u8; 512]
});
#[cfg(target_os = "linux")]
#[inline(never)]
unsafe fn probe_window(window: *mut ProbeWindow, dst: usize, src: usize, size: usize) -> i64 {
    let mut config = 0;
    let generation = event_generation(&mut config);
    let w = &mut *window;
    // The low bits encode window size plus one. Zero selects the defaults.
    return_if!(
        generation == 0 || config == 1,
        probe_copy(0, dst, src, size, false)
    );
    if let Some(bytes) = w.hit(generation, src, size) {
        // Hits target verifier-approved BPF stack/map buffers.
        let copy = |n| copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, n);
        match size {
            8 => copy(8),
            16 => copy(16),
            _ => copy(size),
        }
        return 0;
    }
    w.refill(generation, config, src, size, |buf, behind| {
        // Land the requested bytes through the kernel so a bad destination
        // fails the fill. Complete the snapshot only after that succeeded.
        let base = buf.as_mut_ptr() as usize;
        let end = behind + size;
        let local = [[base, behind], [dst, size], [base + end, buf.len() - end]];
        let remote = [src - behind, buf.len()];
        let got = transfer(local_pid(), &local, remote, false);
        if got >= end {
            copy_nonoverlapping(dst as *const u8, (base + behind) as *mut u8, size);
        }
        got
    })
    .unwrap_or_else(|| probe_copy(0, dst, src, size, false))
}

unsafe fn probe_string(dst: usize, size: usize, src: usize, exact: bool, checked: bool) -> i64 {
    if dst < 4096 || !valid_buffer(dst as u64, size as u64) || synthetic(dst) {
        return -EFAULT;
    }
    // Check for NUL before crossing even the shortest synthetic window.
    let page = if synthetic(src) {
        algorithms::STUB_SIZE
    } else {
        4096
    };
    algorithms::probe_string(
        size,
        src,
        page,
        |addr, buf| {
            let to = buf.as_mut_ptr() as usize;
            if synthetic(src) {
                synthetic_read(to, buf.len(), addr, false) == 0
            } else if exact {
                probe_copy(0, to, addr, buf.len(), false) == 0
            } else {
                probe(to, buf.len(), addr) == 0
            }
        },
        |i, buf| {
            return_if!(
                checked,
                probe_copy(0, dst + i, buf.as_ptr() as usize, buf.len(), true) == 0
            );
            // Unchecked builds still read remote samples through the kernel.
            copy_nonoverlapping(buf.as_ptr(), (dst + i) as *mut u8, buf.len());
            true
        },
    )
}
pub(crate) unsafe fn probe_read_str(dst: *mut u8, size: u64, src: *const u8) -> i64 {
    return_if!(dst.is_null() || src.is_null(), -sys::EINVAL);
    algorithms::read_str(size as usize, |i| *src.add(i), |i, b| dst.add(i).write(b))
}
// Only the caller initializing the BSS slot or a private buffer can write here.
#[cfg(target_os = "macos")]
unsafe fn read_comm(_: *mut c_char, _: usize) -> Name {
    extern "C" {
        fn getprogname() -> Name;
    }
    getprogname()
}
#[cfg(target_os = "linux")]
unsafe fn read_comm(path: *mut c_char, size: usize) -> Name {
    let nr = if cfg!(target_arch = "x86_64") {
        267
    } else {
        78
    }; // readlinkat
    let n = sys::helpers::at(nr, c"/proc/self/exe", path as usize, size - 1) as usize;
    if n < size - 1 {
        *path.add(n) = 0;
        return path.add(algorithms::basename((0..n).map(|i| *path.add(i) as u8)));
    }
    core::ptr::null()
}
// BPF supplies readable format/argument storage and a writable destination.
// Never borrow potentially shared, unaligned argument words as a Rust slice.
unsafe fn format_output(dst: u64, size: u64, fmt: u64, data: u64, len: u64, trace: bool) -> i64 {
    let mut buf = [0u8; 1024];
    let limit = if trace {
        size.min(buf.len() as u64)
    } else {
        isize::MAX as u64
    };
    return_if!(
        !valid_buffer(fmt, limit) || (!trace && !valid_buffer(dst, size)),
        -EINVAL
    );
    return_if!(
        len > 96 || !len.is_multiple_of(8) || !valid_buffer(data, len),
        -sys::EINVAL
    );
    // Finish reading all inputs before touching a possibly overlapping destination.
    // Only oversized, non-aliasing output needs a second pass.
    let cap = (size as usize).saturating_sub(1);
    let overlaps = |p: u64, n: u64| {
        n != 0 && size != 0 && p < dst.saturating_add(size) && dst < p.saturating_add(n)
    };
    let mut out = buf.as_mut_ptr();
    let mut available = buf.len();
    loop {
        let mut used = 0usize;
        let mut alias = overlaps(data, len);
        let mut end = 0;
        let bytes = (0..limit).map(|i| {
            end = i + 1;
            *((fmt + i) as *const u8)
        });
        let args = (0..len / 8).map(|i| (data as *const u64).add(i as usize).read_unaligned());
        let string = |arg: u64, buf: &mut [u8]| {
            let p = buf.as_mut_ptr() as usize;
            let n = if trace {
                probe_string(p, buf.len(), arg as usize, true, false)
            } else {
                bpf_probe_read_str(p, buf.len(), arg, 0, 0)
            };
            alias |= n > 0 && overlaps(arg, n as u64);
            (n - 1).max(0) as usize
        };
        if let Err(e) = helpers::render(bytes, args, trace, string, |b, n| {
            if used < available {
                out.add(used).write_bytes(b, n.min(available - used));
            }
            used = used.saturating_add(n);
        }) {
            return e;
        }
        if trace {
            return_if!(used > logger::MAX, -sys::ENOSPC);
            log_emit(-1, buf.get(..used).unwrap_or_default());
            return used as i64;
        }
        if size != 0 {
            let dst = dst as *mut u8;
            if out != dst {
                if used.min(cap) > available {
                    return_if!(alias || overlaps(fmt, end), -EINVAL);
                    out = dst;
                    available = cap;
                    continue;
                }
                copy_nonoverlapping(out, dst, used.min(cap));
            }
            dst.add(used.min(cap)).write(0);
        }
        return used as i64 + 1;
    }
}
#[export_name = "bpftime_trace_printk"]
pub unsafe extern "C" fn trace_printk(fmt: u64, size: u64, a: u64, b: u64, c: u64) -> u64 {
    format_output(0, size, fmt, [a, b, c].as_ptr() as u64, 24, true) as u64
}
pub(crate) unsafe extern "C" fn bpftime_trace_vprintk(
    fmt: u64,
    size: u64,
    data: u64,
    len: u64,
) -> u64 {
    format_output(0, size, fmt, data, len, true) as u64
}
pub(crate) unsafe extern "C" fn bpftime_snprintf(
    dst: u64,
    size: u64,
    fmt: u64,
    data: u64,
    len: u64,
) -> u64 {
    format_output(dst, size, fmt, data, len, false) as u64
}
pub(crate) use algorithms::EFAULT;
use helpers::valid_buffer;
use sys::helpers::probe_copy;
pub use sys::helpers::tls;
#[cfg(target_os = "linux")]
use sys::helpers::transfer;

record!(PerfSample {
    pid: i32, tid: i32, fsbase: u64, stack_rsp: usize, stack_data: *const u8, stack_len: usize, comm: Name, ktime_ns: u64,
    has_cookie: bool, attach_cookie: u64, func_ip: u64,
});
record!(HelperTls {
    sample: *const PerfSample, host: u64, local: u64, random: u64, depth: u32, pushing: bool, cache: *mut *const u8,
    window: ProbeWindow, stack: StackBounds, scratch: i32,
});
extern "C" {
    pub(crate) fn getpid() -> i32;
}
extern "C" fn bpftime_seq_write(_: u64, _: u64, _: u64) -> u64 {
    -sys::EOPNOTSUPP as u64
}
pub(crate) unsafe extern "C" fn bpftime_get_prandom_u32() -> u64 {
    let state = &raw mut (*tls()).random;
    let seed = if *state == 0 {
        prng_seed(state)
    } else {
        *state
    };
    let (next, value) = algorithms::prandom(seed);
    *state = next;
    value as u64
}
// Private VM adapters have five registers. Only the VM or a caller supplying
// verified register values may enter them, even when a pointer is encoded as u64.
macro_rules! vm_helper {
    ($vis:vis $name:ident($a:tt, $b:tt, $c:tt, $d:tt, $e:tt) => $body:expr) => {
        $vis unsafe extern "C" fn $name($a: u64, $b: u64, $c: u64, $d: u64, $e: u64) -> u64 {
            $body
        }
    };
}
vm_helper!(bpftime_ktime_get_ns(_, _, _, _, _) => sample_clock(monotonic));
// MONOTONIC_COARSE on Linux, MONOTONIC on Darwin.
vm_helper!(bpf_ktime_get_coarse_ns(_, _, _, _, _) => sample_clock(|| prog::clock(6)));
pub(crate) unsafe fn sample() -> Option<&'static PerfSample> {
    (*tls()).sample.as_ref()
}
unsafe fn sample_clock(clock: impl FnOnce() -> u64) -> u64 {
    sample()
        .map(|s| s.ktime_ns)
        .filter(|&ns| ns != 0)
        .unwrap_or_else(clock)
}
extern "C" fn bpftime_ktime_get_tai_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    prog::clock(if cfg!(target_os = "linux") { 11 } else { 0 })
}
pub(crate) fn local_pid() -> i32 {
    unsafe { (local_identity() >> 32) as i32 }
}
pub(crate) unsafe fn local_identity() -> u64 {
    let t = tls();
    if (*t).local == 0 {
        let id = ((getpid() as u64) << 32) | sys::helpers::tid() as u64;
        return_if!(FORK_STATUS != 0, id);
        (*t).local = id;
    }
    (*t).local
}
pub unsafe extern "C" fn bpftime_get_current_pid_tgid(
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
) -> u64 {
    identity()
}
#[inline(always)]
pub unsafe fn identity() -> u64 {
    let t = tls();
    if let Some(s) = (*t).sample.as_ref().filter(|s| s.pid > 0) {
        return ((s.pid as u64) << 32) | s.tid as u32 as u64;
    }
    return_if!((*t).host != 0, (*t).host);
    cold_identity(t)
}
#[cold]
#[inline(never)]
unsafe fn cold_identity(t: *mut HelperTls) -> u64 {
    let id = local_identity();
    #[cfg(target_os = "linux")]
    let id = {
        let root = &raw const (*agent_config()).host_procfs;
        procfs::host_identity(&*root.cast::<[u8; 1024]>(), id)
    };
    if FORK_STATUS == 0 {
        (*t).host = id;
    }
    id
}
pub use sys::task::{current as current_task, tp_offset};
pub unsafe extern "C" fn bpftime_get_current_task(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    sys::task::current()
}

// Publish a basename inside BSS once per image. The base itself means
// "initializing": concurrent callers use their own stack without waiting.
pub(crate) static COMM: AtomicPtr<c_char> = AtomicPtr::new(null_mut());
pub(crate) unsafe fn comm(dst: *mut c_char, size: usize) -> i64 {
    static mut PATH: [c_char; 4097] = [0; 4097];
    let path = (&raw mut PATH).cast();
    let mut name = sample().map_or(null_mut(), |s| s.comm.cast_mut());
    return_if!(
        dst.is_null() || !valid_buffer(dst as u64, size as u64),
        -EFAULT
    );
    return_if!(size == 0, -EINVAL);
    let mut fallback = [0u8; 32];
    if name.is_null() {
        name = COMM.load(Acquire);
    }
    if name.is_null() {
        name = match COMM.compare_exchange(null_mut(), path, Acquire, Acquire) {
            Ok(_) => {
                let p = read_comm(path, 4097).cast_mut();
                COMM.store(p, Release);
                p
            }
            Err(p) => p,
        };
    }
    if name == path {
        #[cfg(target_os = "linux")]
        {
            let n = procfs::proc_reader(c"/proc/self/comm")
                .map_or(0, |mut read| read(&mut fallback[..31]));
            name = if n == 0 {
                null_mut()
            } else {
                if let Some(b @ b'\n') = fallback.get_mut(n - 1) {
                    *b = 0
                }
                fallback.as_mut_ptr().cast()
            };
        }
        #[cfg(target_os = "macos")]
        {
            name = read_comm(fallback.as_mut_ptr().cast(), 32).cast_mut();
        }
    }
    if name.is_null() {
        dst.write_bytes(0, size);
        return -sys::ENOENT;
    }
    let n = (0..size - 1).take_while(|&i| *name.add(i) != 0).count();
    copy(name, dst, n);
    dst.add(n).write_bytes(0, size - n);
    0
}
pub unsafe extern "C" fn bpftime_get_current_comm(dst: u64, n: u64, _: u64, _: u64, _: u64) -> u64 {
    comm(dst as *mut c_char, n as usize) as u64
}

// Outside a program or event, checked probes still have to validate an
// arbitrary native destination. In a callback the destination is a BPF
// stack/map buffer, as on a regular event-window hit.
unsafe fn check_destination() -> bool {
    checked_read() && platform::tls().entry.get().0 == 0 && !sys::helpers::active()
}

fn synthetic(src: usize) -> bool {
    sys::task::SUPPORTED && src >= 0xffff_0000_0000_0000
}

#[inline(never)]
unsafe fn synthetic_read(dst: usize, n: usize, src: usize, checked: bool) -> i64 {
    let (offset, bytes) = some_or_return!(
        algorithms::tp_stub(src, sys::task::tp_offset() as u32),
        -EFAULT
    );
    return_if!(
        dst < 4096 || synthetic(dst) || n > algorithms::STUB_SIZE - offset,
        -EFAULT
    );
    let mut stub = [0u8; algorithms::STUB_SIZE];
    stub[..8].copy_from_slice(&bytes);
    let data = stub.as_ptr().add(offset);
    if checked {
        return probe_copy(0, dst, data as usize, n, false);
    }
    copy(data, dst as *mut u8, n);
    0
}

fn checked_read() -> bool {
    !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
}
pub unsafe fn probe(dst: usize, n: usize, src: usize) -> i64 {
    return_if!(n == 0, 0);
    return_if!(
        !valid_buffer(dst as u64, n as u64) || !valid_buffer(src as u64, n as u64),
        -EFAULT
    );
    if synthetic(src) {
        return synthetic_read(dst, n, src, check_destination());
    }
    // Mapped task and stack bytes stay local even during remote replay.
    #[cfg(target_os = "linux")]
    if sys::task::contains(src, n) {
        return_if!(check_destination(), probe_copy(0, dst, src, n, false));
        copy(src as *const u8, dst as *mut u8, n);
        return 0;
    }
    #[cfg(target_os = "linux")]
    let (pid, src) = {
        let t = tls();
        match sample() {
            Some(s) if s.pid > 0 => {
                if !s.stack_data.is_null() && helpers::contains(s.stack_rsp, s.stack_len, src, n) {
                    (0, s.stack_data as usize + (src - s.stack_rsp))
                } else {
                    (s.pid, src)
                }
            }
            _ if checked_read() && sys::helpers::active() => {
                return probe_window(&raw mut (*t).window, dst, src, n)
            }
            _ => (0, src),
        }
    };
    #[cfg(target_os = "macos")]
    let pid = 0;
    return_if!(
        checked_read() || pid != 0,
        probe_copy(pid, dst, src, n, false)
    );
    copy(src as *const u8, dst as *mut u8, n);
    0
}
pub unsafe extern "C" fn bpftime_probe_read(
    dst: usize,
    n: isize,
    src: usize,
    _: u64,
    _: u64,
) -> i64 {
    probe(dst, n as usize, src)
}
pub(crate) unsafe extern "C" fn bpftime_probe_write_user(
    dst: usize,
    src: usize,
    n: isize,
    _: u64,
    _: u64,
) -> i64 {
    let t = tls();
    return_if!(!(*t).sample.is_null(), -sys::EPERM);
    (*t).window.len = 0;
    (*t).window.generation = 0;
    return_if!(n == 0, 0);
    return_if!(
        n < 0 || dst == 0 || src == 0 || synthetic(dst) || synthetic(src),
        -EFAULT
    );
    if matches!(option_env!("BPFTIME_CHECK_WRITE"), Some("0")) {
        copy(src as *const u8, dst as *mut u8, n as usize);
        return 0;
    }
    probe_copy(0, dst, src, n as usize, true)
}
pub unsafe extern "C" fn bpf_probe_read_str(dst: usize, n: usize, src: u64, _: u64, _: u64) -> i64 {
    return_if!(n == 0, 0);
    if synthetic(src as usize) {
        return probe_string(dst, n, src as usize, false, check_destination());
    }
    let sample = sample();
    return_if!(
        !checked_read() && sample.is_none_or(|s| s.pid <= 0),
        probe_read_str(dst as *mut u8, n as u64, src as *const u8)
    );
    let exact = sample.is_none() && !sys::helpers::active();
    probe_string(dst, n, src as usize, exact, checked_read())
}
pub(crate) unsafe extern "C" fn bpftime_tail_call(ctx: u64, array: u64, index: u64) -> i64 {
    sys::tail::run(ctx, algorithms::map_fd(array), index as i32)
}
vm_helper!(bpftime_get_func_ip(_, _, _, _, _) => callback(true));
vm_helper!(bpftime_get_attach_cookie(_, _, _, _, _) => callback(false));
unsafe extern "C" fn set_retval(v: u64) -> u64 {
    override_value(0, v)
}
#[cfg_attr(native_tests, export_name = "bpftime_get_stackid")]
pub unsafe extern "C" fn get_stackid(_: u64, map: u64, flags: u64, _: u64, _: u64) -> i64 {
    return_if!(flags & 256 == 0, -sys::ENOTSUP);
    let mut frames = [0; 127];
    let n = walk_stack(&mut frames);
    return_if!(n < 0, n as i64);
    let h = some_or_return!(stack_map(algorithms::map_fd(map)), -EINVAL);
    let skip = (flags as usize & 255).min(n as usize);
    stack_trace::fill(
        &h,
        frames.as_ptr().add(skip),
        n as usize - skip,
        (((flags >> 10) & 1) as u8, ((flags >> 9) & 1) as u8),
    )
}
#[cfg_attr(native_tests, export_name = "bpftime_get_stack")]
pub unsafe extern "C" fn get_stack(_: u64, addr: u64, size: usize, flags: u64, _: u64) -> i64 {
    let dst = addr as *mut u8;
    return_if!(flags & (256 | 2048) != 256, -sys::ENOTSUP);
    return_if!(!valid_buffer(dst as u64, size as u64), -EFAULT);
    if !size.is_multiple_of(8) {
        dst.write_bytes(0, size);
        return -EINVAL;
    }
    let mut frames = [0; 127];
    let n = walk_stack(&mut frames);
    return_if!(n < 0, n as i64);
    let skip = flags as usize & 255;
    let len = size.min((n as usize).saturating_sub(skip) * 8);
    if len > 0 {
        copy_nonoverlapping(frames.as_ptr().add(skip).cast(), dst, len);
    }
    if len < size {
        dst.add(len).write_bytes(0, size - len);
    }
    return_if!(n > 0 && skip > n as usize, -EFAULT);
    len as i64
}

// Six words as in example/xdp-counter/userspace_xdp.h, including metadata.
pub(crate) unsafe extern "C" fn bpftime_xdp_adjust_head(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let start = some_or_return!(helpers::head(data, end, lo, hi, delta), -EINVAL);
    if start < lo {
        copy(data as *const u8, lo as *mut u8, (end - data) as usize);
    }
    p.cast::<u64>().write_unaligned(start.max(lo));
    0
}
pub(crate) unsafe extern "C" fn bpftime_xdp_adjust_tail(p: *mut [u64; 6], delta: i32) -> i64 {
    let [data, end, _, _, lo, hi] = p.read_unaligned();
    let next = some_or_return!(helpers::tail(data, end, lo, hi, delta), -EINVAL);
    if delta > 0 {
        core::ptr::write_bytes(end as *mut u8, 0, delta as usize);
    }
    p.cast::<u64>().add(1).write_unaligned(next);
    0
}

// Backends own 183/184/186. Shared IDs also require a matching address.
pub(crate) extern "C" fn signal_safe(id: u32, p: *const c_void) -> bool {
    match id {
        183 | 184 | 186 => true,
        173 => p == bpftime_get_func_ip as _,
        174 => p == bpftime_get_attach_cookie as _,
        58 => p == override_value as _,
        187 => p == set_retval as _,
        _ => false,
    }
}
type Address = unsafe extern "C" fn();
record!(HelperEntry {
    id: u32,
    name: Name,
    func: Address
});
pub fn helper_entries(group: u32) -> &'static [HelperEntry] {
    macro_rules! entry {
        ($id:ident, $f:path) => {entry!($id, $id, $f)};
        ($id:ident, $name:ident, $f:path) => {
            entry!(@emit helpers::$id, concat!("bpf_",stringify!($name)), $f)
        };
        ($id:literal, $f:ident) => {entry!(@emit $id, stringify!($f), $f)};
        (@emit $id:expr, $name:expr, $f:path) => {
            HelperEntry {
                id: $id as u32,
                name: concat!($name, "\0").as_ptr().cast(),
                // Erase the signature for registration only. The VM supplies the registers.
                func: unsafe {core::mem::transmute::<*const (), Address>($f as _)},
            }
        };
    }
    const KERNEL: &[HelperEntry] = &[
        entry!(probe_read, bpftime_probe_read),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        entry!(get_numa_node_id, sys::helpers::node),
        entry!(get_smp_processor_id, bpftime_get_smp_processor_id),
        entry!(csum_diff, bpftime_csum_diff),
        entry!(xdp_adjust_head, bpftime_xdp_adjust_head),
        entry!(xdp_adjust_tail, bpftime_xdp_adjust_tail),
        entry!(probe_read_kernel, bpftime_probe_read),
        entry!(probe_read_user, bpftime_probe_read),
        entry!(ktime_get_ns, bpftime_ktime_get_ns),
        entry!(ktime_get_boot_ns, bpftime_ktime_get_boot_ns),
        entry!(ktime_get_tai_ns, bpftime_ktime_get_tai_ns),
        entry!(seq_write, bpftime_seq_write),
        entry!(snprintf, bpftime_snprintf),
        entry!(trace_printk, prog::trace_printk),
        entry!(trace_vprintk, bpftime_trace_vprintk),
        entry!(get_prandom_u32, bpftime_get_prandom_u32),
        entry!(get_current_pid_tgid, bpftime_get_current_pid_tgid),
        #[cfg(target_os = "linux")]
        entry!(get_current_cgroup_id, procfs::cgroup_id),
        entry!(get_ns_current_pid_tgid, bpftime_get_ns_current_pid_tgid),
        entry!(get_current_uid_gid, bpf_get_current_uid_gid),
        entry!(get_current_task, bpftime_get_current_task),
        entry!(get_current_task_btf, bpftime_get_current_task),
        entry!(get_current_comm, bpftime_get_current_comm),
        entry!(override_return, override_value),
        entry!(strncmp, bpftime_strncmp),
        entry!(probe_write_user, bpftime_probe_write_user),
        entry!(set_retval, set_retval),
        entry!(probe_read_user_str, probe_read_str, bpf_probe_read_str),
        entry!(probe_read_kernel_str, bpf_probe_read_str),
        entry!(probe_read_str, probe_str, bpf_probe_read_str),
        entry!(get_stack, prog::get_stack),
        entry!(get_stackid, prog::get_stackid),
        entry!(ktime_get_coarse_ns, bpf_ktime_get_coarse_ns),
        entry!(ringbuf_reserve, bpf_ringbuf_reserve),
        entry!(ringbuf_submit, bpf_ringbuf_submit),
        entry!(ringbuf_discard, bpf_ringbuf_discard),
        entry!(perf_event_output, bpf_perf_event_output),
        entry!(ringbuf_output, bpf_ringbuf_output),
        entry!(ringbuf_query, bpf_ringbuf_query),
        entry!(tail_call, bpftime_tail_call),
        entry!(get_attach_cookie, bpftime_get_attach_cookie),
        entry!(get_func_ip, bpftime_get_func_ip),
    ];
    const MAPS: &[HelperEntry] = &[
        entry!(map_lookup_elem, map_lookup_elem),
        entry!(map_update_elem, map_update_elem),
        entry!(map_delete_elem, map_delete_elem),
        entry!(map_push_elem, map_push_elem),
        entry!(map_pop_elem, map_pop_elem),
        entry!(map_peek_elem, map_peek_elem),
        entry!(map_lookup_percpu_elem, map_lookup_percpu_elem),
    ];
    const UFUNC: &[HelperEntry] = &[
        entry!(1001, __ebpf_call_find_ufunc_id),
        entry!(1000, __ebpf_call_ufunc_dispatcher),
    ];
    match group {
        1 => KERNEL,
        2 => MAPS,
        3 => UFUNC,
        _ => &[],
    }
}

#[cold]
pub(crate) fn host_errno() -> i32 {
    unsafe { *sys::errno() }
}
#[inline]
unsafe fn map_op(op: u32, map: u64, k: u64, v: u64, flags: u64) -> u64 {
    let rc = map::apply(algorithms::map_fd(map), op, k as _, v as _, flags, false);
    algorithms::map_result(rc, host_errno)
}
vm_helper!(pub(crate) map_lookup_elem(m, k, _, _, _) =>
    map::lookup(algorithms::map_fd(m), k as *const u8, false) as u64);
vm_helper!(pub(crate) map_lookup_percpu_elem(m, k, c, _, _) =>
    map_lookup_percpu(algorithms::map_fd(m), k as *const u8, u32::try_from(c).unwrap_or(u32::MAX)) as u64);
vm_helper!(pub(crate) map_update_elem(m, k, v, f, _) => map_op(1, m, k, v, f));
vm_helper!(pub(crate) map_delete_elem(m, k, _, _, _) => map_op(2, m, k, 0, 0));
vm_helper!(map_push_elem(m, v, f, _, _) => map_op(5, m, v, v, f));
vm_helper!(map_pop_elem(m, v, _, _, _) => map_op(7, m, v, v, 0));
vm_helper!(map_peek_elem(m, v, _, _, _) => map_op(6, m, v, v, 0));

// The BPF helper exposes only success or -1, even for detailed runtime errors.
fn perf_output_result(rc: i32) -> u64 {
    u64::from(rc < 0).wrapping_neg()
}

// Consumers poll every slot, so migration after the CPU lookup is harmless.
// Never pin the caller or change its affinity to emulate per-CPU delivery.
pub unsafe extern "C" fn bpf_perf_event_output(_: u64, m: u64, _: u64, d: u64, sz: u64) -> u64 {
    let fd = algorithms::map_fd(m);
    return_if!(!valid_buffer(d, sz), u64::MAX);
    let ty = map::kind(fd);
    let (data, size) = (d as *const u8, sz as usize);
    #[cfg(target_os = "linux")]
    return_if!(
        ty == 1004,
        perf_output_result(map::shared_perf_event_output(fd, data, size))
    );
    return_if!(ty != 4, u64::MAX);
    let cpu = prog::get_perf_output_cpu();
    let slot =
        map::lookup(fd, (&cpu as *const i32).cast(), false).cast::<core::sync::atomic::AtomicI32>();
    return_if!(slot.is_null() || !slot.is_aligned(), u64::MAX);
    let event = (*slot).load(core::sync::atomic::Ordering::Acquire);
    perf_output_result(handler::perf_event_output(event, data, size))
}
pub(crate) unsafe extern "C" fn bpf_ringbuf_output(
    rb: u64,
    data: u64,
    size: u64,
    flags: u64,
    _: u64,
) -> u64 {
    return_if!(
        flags & !3 != 0 || !valid_buffer(data, size),
        -sys::EINVAL as u64
    );
    let Ok(buf) = map::ringbuf_reserve(algorithms::map_fd(rb), size) else {
        return u64::MAX;
    };
    if size != 0 {
        core::ptr::copy(data as *const u8, buf, size as usize);
    }
    publish_record(buf.sub(HEADER).cast(), 0);
    0
}
vm_helper!(pub(crate) bpf_ringbuf_reserve(rb, size, _, _, _) =>
    map::ringbuf_reserve(algorithms::map_fd(rb), size).map_or(0, |p| p as u64));
// The verifier supplies a live reservation. Its last header word is the fd.
// Wakeup flags are advisory since the consumer polls both kinds of record.
unsafe fn commit(data: u64, discard: i32) -> u64 {
    return_if!(
        data < 8 || !data.is_multiple_of(8) || !in_segment(null_mut(), data - 8, 8),
        -sys::EINVAL as u64
    );
    map::ringbuf_submit(*((data - 4) as *const i32), data as *mut u8, discard);
    0
}
vm_helper!(pub(crate) bpf_ringbuf_submit(data, _, _, _, _) => commit(data, 0));
vm_helper!(pub(crate) bpf_ringbuf_discard(data, _, _, _, _) => commit(data, 1));
pub(crate) unsafe extern "C" fn bpf_ringbuf_query(
    rb: u64,
    flags: u64,
    _: u64,
    _: u64,
    _: u64,
) -> u64 {
    let r = ring_view(algorithms::map_fd(rb));
    return_if!(r.data.is_null(), 0);
    shm::ring::query(sys::atom64(r.tail), sys::atom64(r.head), r.cap, flags)
}

#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod synthetic_tests {
    use super::*;
    use algorithms::{FSBASE, TLS_SET};

    #[test]
    fn stub_reads_are_bounded_and_leave_errno_unchanged() {
        unsafe {
            let off = sys::task::tp_offset() as u32;
            let err = sys::errno();
            let before = err.read();
            let mut buf = [0xab_u8; 129];
            let dst = buf.as_mut_ptr() as usize;
            let read = |n, addr| bpftime_probe_read(dst, n, addr, 0, 0);
            assert_eq!(read(0, FSBASE), 0);
            assert_eq!(read(1, FSBASE), 0);
            assert_eq!(&buf[..2], &[0x48, 0xab]);
            assert_eq!(read(128, FSBASE), 0);
            assert_eq!(&buf[..3], &[0x48, 0x89, 0xb7]);
            assert_eq!(&buf[3..7], &off.to_le_bytes());
            assert_eq!(&buf[7..128], &[0; 121]);
            assert_eq!(buf[128], 0xab);
            assert_eq!(read(4, FSBASE + 3), 0);
            assert_eq!(&buf[..4], &off.to_le_bytes());
            assert_eq!(read(4, TLS_SET), 0);
            assert_eq!(
                &buf[..4],
                &(0xf9400000u32 | ((off / 8) << 10)).to_le_bytes()
            );
            for addr in [FSBASE, TLS_SET] {
                assert_eq!(read(1, addr + 127), 0);
                assert_eq!(buf[0], 0);
                assert_eq!(read(2, addr + 127), -EFAULT);
                assert_eq!(read(129, addr), -EFAULT);
                assert_eq!(read(1, addr + 128), -EFAULT);
            }
            assert_eq!(bpf_probe_read_str(dst, 128, (FSBASE + 127) as u64, 0, 0), 1);
            assert_eq!(bpftime_probe_write_user(FSBASE, dst, 1, 0, 0), -EFAULT);
            assert_eq!(read(-1, FSBASE), -EFAULT);
            assert_eq!(read(8, usize::MAX - 2), -EFAULT);
            assert_eq!(bpftime_probe_read(0, 1, FSBASE, 0, 0), -EFAULT);
            if checked_read() {
                assert_eq!(bpftime_probe_read(0x10000, 1, FSBASE, 0, 0), -EFAULT);
                assert_eq!(
                    bpf_probe_read_str(0x10000, 1, TLS_SET as u64, 0, 0),
                    -EFAULT
                );
                assert_eq!(read(1, 1), -EFAULT);
            }
            assert_eq!(err.read(), before);
        }
    }
}

unsafe extern "C" fn __ebpf_call_find_ufunc_id(name: Name) -> i64 {
    return_if!(name.is_null(), -1);
    ufunc::find(|i| *name.add(i) as u8)
}
unsafe extern "C" fn __ebpf_call_ufunc_dispatcher(id: u64, args: u64) -> u64 {
    // Trusted BPF argument words and the registered five-register C ABI.
    ufunc::dispatch(
        id,
        args != 0,
        |i| (args as *const u64).add(i).read_unaligned(),
        |p, [a, b, c, d, e]| core::mem::transmute::<Ptr, Callback>(p)(a, b, c, d, e) as u64,
    )
}
