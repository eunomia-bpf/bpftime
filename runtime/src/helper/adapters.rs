// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! VM register adapters. Pointers encoded in registers require verified spans.
use super::probe::copy_padded;
pub use super::probe::*;
use super::{algorithms::map_fd, pair, valid_buffer};
use crate::*;
use core::sync::atomic::{AtomicI32, Ordering::*};
use map::{ringbuf::HEADER, Data, Key};
use sys::{abi::*, platform, EFAULT, EINVAL};

// Helpers that ignore all five registers need no verified inputs.
macro_rules! vm_helper {
    ($name:ident => $body:expr) => {
        pub(crate) extern "C" fn $name(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 { $body }
    };
    ($vis:vis $name:ident($a:tt, $b:tt, $c:tt, $d:tt, $e:tt) => $body:expr) => {
        vm_helper!($vis $name($a: u64, $b: u64, $c: u64, $d: u64, $e: u64) -> u64 => $body);
    };
    // Typed helpers keep their C arity, widths and signedness.
    ($vis:vis $name:ident($($arg:tt: $ty:ty),+) -> $ret:ty => $body:expr) => {
        $vis unsafe extern "C" fn $name($($arg: $ty),+) -> $ret { $body }
    };
}
pub(crate) use vm_helper;

vm_helper!(pub(crate) get_ns_current_pid_tgid(_dev, _ino, dst, size, _) => {
    // Clear the verified output on invalid size or namespace.
    return_if!(dst == 0 || !valid_buffer(dst, size), -EINVAL as u64);
    #[cfg(target_os = "linux")]
    let ok = size == 8 && _ino == sys::os::procfs::pid_namespace() && _ino != u64::MAX
        && _dev == PROCESS.dev.load(Relaxed);
    #[cfg(not(target_os = "linux"))]
    let ok = false;
    let out = if ok { let id = local_identity(); [id as u32, (id >> 32) as u32] } else { [0; 2] };
    unsafe { copy_padded(dst as Data, size as usize, out.as_ptr().cast(), usize::from(ok) * 8) };
    return_if!(ok, 0);
    (if cfg!(target_os = "macos") && size == 8 { -sys::EOPNOTSUPP } else { -EINVAL }) as u64
});

pub fn clock(id: i32) -> u64 {
    sys::os::clock(id).unwrap_or(0)
}

fn sample<R>(read: impl FnOnce(&PerfSample) -> R) -> Option<R> {
    sys::task::thread_state()?.with_sample(read)
}

fn sample_clock(id: i32) -> u64 {
    let ns = sample(|ev| ev.ktime_ns).unwrap_or(0);
    return_if!(ns != 0, ns);
    clock(id)
}

vm_helper!(ktime_get_ns => sample_clock(CLOCK_MONOTONIC));
// MONOTONIC_COARSE on Linux, MONOTONIC on Darwin.
vm_helper!(ktime_get_coarse_ns => sample_clock(CLOCK_MONOTONIC_COARSE));
vm_helper!(ktime_get_boot_ns => sys::os::clock(CLOCK_BOOTTIME).unwrap_or_else(|| clock(CLOCK_MONOTONIC)));
vm_helper!(ktime_get_tai_ns => clock(CLOCK_TAI));
// Credentials may change even between events on the same thread.
vm_helper!(get_current_uid_gid => pair(sys::os::getgid(), sys::os::getuid()));
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
vm_helper!(get_numa_node_id => sys::os::cpu().1.into());
vm_helper!(get_smp_processor_id => my_sched_getcpu().max(0) as u64);

#[cold]
fn prng_seed(state: &core::cell::Cell<u64>) -> u64 {
    // Mix clock, hardware counter, TLS and stack addresses.
    #[cfg(target_arch = "x86_64")]
    let hw = unsafe { core::arch::x86_64::_rdtsc() };
    #[cfg(target_arch = "aarch64")]
    let hw = {
        let val: u64;
        unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) val) };
        val
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let hw = 0u64;
    sys::os::seed(hw ^ core::ptr::from_ref(state) as u64, &raw const hw as u64)
}

vm_helper!(get_prandom_u32 => {
    let st = some_or_return!(sys::task::thread_state(), 0);
    let cur = st.random.get();
    let mut word = if cur == 0 { prng_seed(&st.random) } else { cur };
    word ^= word >> 12;
    word ^= word << 25;
    word ^= word >> 27;
    st.random.set(word);
    word.wrapping_mul(0x2545F4914F6CDD1D) as u32 as u64
});

// BPF buffers may be shared or unaligned. Read words by value and strings
// lazily, since the first NUL can precede the end of the supplied bound.
// Each consumed word must be readable and valid as T. No slice borrows the source.
pub(crate) unsafe fn words<T: Copy>(p: Key, n: usize) -> impl ExactSizeIterator<Item = T> + Clone {
    (0..n).map(move |i| unsafe { p.cast::<T>().add(i).read_unaligned() })
}

vm_helper!(pub(crate) csum_diff(from: Key, from_size: i32, to: Key, to_size: i32, seed: i32) -> i64 => {
    return_if!((from_size | to_size) & 3 != 0, -EINVAL);
    let halves = |p: Key, n: i32| unsafe { words::<u16>(p, if p.is_null() { 0 } else { n.max(0) as usize / 2 }) };
    let sum = halves(from, from_size).map(|v| !v).chain(halves(to, to_size));
    let r = sum.fold(seed, |s, w| s.wrapping_add(w as i32));
    if r < 0 { -EINVAL } else { r as i64 }
});

vm_helper!(pub(crate) strncmp(a: Key, size: u64, b: Key) -> i64 => {
    return_if!(a.is_null() || b.is_null(), -EINVAL);
    // A byte past the first NUL can belong to an unmapped page.
    for (x, y) in unsafe { words::<u8>(a, size as usize).zip(words::<u8>(b, size as usize)) } {
        return_if!(x == 0 || x != y, x as i64 - y as i64);
    }
    0
});

pub(crate) fn local_identity() -> u64 {
    pid_tgid(false)
}
vm_helper!(get_current_pid_tgid => identity());
pub fn identity() -> u64 {
    pid_tgid(true)
}

fn pid_tgid(translate: bool) -> u64 {
    use sys::os::{cached_id, tid};
    let (local, _owner) = some_or_return!(sys::task::slot(), pair(local_pid() as u32, tid()));
    let state = &local.helpers;
    if let Some((pid, tid_val)) = state.with_sample(|ev| (ev.pid, ev.tid)) {
        return_if!(translate && pid > 0, pair(pid as u32, tid_val as u32));
    }
    let (pid, caller, host) = (local_pid() as u32, state.caller.get(), &state.host_tid);
    return_if!(caller != 0, pair(pid, caller));
    #[cfg(target_os = "macos")]
    return pair(pid, cached_id(host, tid));
    #[cfg(target_os = "linux")]
    {
        // The slot owner already carries the local TID, including after fork.
        let native = || {
            return_if!(!PROCESS.fork_ready.load(Relaxed), tid());
            _owner.load(Relaxed) as u32
        };
        return_if!(!translate, pair(pid, native()));
        let root = unsafe { &*(&raw const (*agent_config()).host_procfs).cast::<[u8; 1024]>() };
        let read = |suffix| helper::identity::nspid(root, suffix);
        let pid = cached_id(&PROCESS.host_pid, || read(b"/self/status").unwrap_or(pid));
        let tid = cached_id(host, || read(b"/thread-self/status").unwrap_or_else(native));
        pair(pid, tid)
    }
}

pub use sys::task::current as current_task;
vm_helper!(get_current_task => current_task());

// Publish a basename inside BSS once per image. The base itself means
// "initializing": concurrent callers use their own stack without waiting.
fn read_comm(buf: Option<(u64, usize)>, write: impl FnOnce(&[u8])) -> i64 {
    if let Some((dst, len)) = buf {
        return_if!(dst == 0 || !valid_buffer(dst, len as u64), -EFAULT);
        return_if!(len == 0, -EINVAL);
    }
    let cache = &PROCESS.comm;
    let replay = sample(|ev| ev.comm).filter(|ptr| !ptr.is_null());
    let mut name = replay.map_or_else(|| cache.load(Acquire), |ptr| ptr.cast_mut());
    #[cfg(target_os = "macos")]
    if name.is_null() {
        name = sys::os::getprogname().cast_mut();
        cache.store(name, Release);
    }
    #[cfg(target_os = "linux")]
    {
        let path = PROCESS.path.get().cast::<c_char>();
        if name.is_null() {
            if let Err(cur) = cache.compare_exchange(null_mut(), path, Acquire, Acquire) {
                name = cur;
            } else {
                // Only the winner owns the path buffer until publication.
                let off = unsafe { sys::os::procfs::basename(&mut *PROCESS.path.get()) };
                name = off.map_or(null_mut(), |idx| path.wrapping_add(idx));
                cache.store(name, Release);
            }
        }
        if name == path {
            let mut buf = [0u8; 31];
            let open = sys::os::procfs::proc_reader(c"/proc/self/comm");
            let got = open.map_or(0, |mut read| read(&mut buf));
            let text = buf.get(..got).unwrap_or(&[]);
            write(text.strip_suffix(b"\n").unwrap_or(text));
            return if got == 0 { -sys::ENOENT } else { 0 };
        }
    }
    let bytes = (!name.is_null()).then(|| unsafe { CStr::from_ptr(name) }.to_bytes());
    write(bytes.unwrap_or(&[]));
    return_if!(bytes.is_some(), 0);
    -sys::ENOENT
}

// Copy the current task or replay sample comm into a validated raw output buffer.
pub(crate) unsafe fn comm(dst: *mut c_char, len: usize) -> i64 {
    read_comm(Some((dst as u64, len)), |src| unsafe {
        copy_padded(dst.cast(), len, src.as_ptr(), src.len().min(len - 1));
    })
}
// Safe slice variant used by async tail-call frame construction without raw pointers.
pub(crate) fn comm_slice(out: &mut [c_char]) {
    let _ = read_comm(None, |bytes| {
        let take = bytes.len().min(out.len().saturating_sub(1));
        for (dst, &src) in out[..take].iter_mut().zip(bytes) {
            *dst = src as c_char;
        }
        out[take..].fill(0);
    });
}

vm_helper!(pub(crate) get_current_comm(d, n, _, _, _) => unsafe { comm(d as _, n as _) } as u64);

vm_helper!(get_func_ip => callback(true).unwrap_or(0));
vm_helper!(get_attach_cookie => callback(false).unwrap_or(0));
vm_helper!(pub(crate) set_retval(v, _, _, _, _) => set_override(v) as i64 as u64);

// Six words as in example/xdp-counter/userspace_xdp.h, including metadata.
type Packet = *mut [u64; 6];

vm_helper!(pub(crate) xdp_adjust_head(p: Packet, d: i32) -> i64 => unsafe { adjust(p, d, false) });
vm_helper!(pub(crate) xdp_adjust_tail(p: Packet, d: i32) -> i64 => unsafe { adjust(p, d, true) });

fn xdp_plan(w: [u64; 6], delta: i32, tail: bool) -> Option<(u64, [usize; 4])> {
    let [data, end, _, _, lo, hi] = w;
    let next = if tail { end } else { data }.checked_add_signed(delta.into())?;
    let op = if tail {
        let bad = !(data.max(lo)..=hi).contains(&next) || (delta > 0 && end == 0);
        return_if!(bad, None);
        [end as usize, delta.max(0) as usize, 0, 0]
    } else {
        // A head before buffer_start relocates the whole packet there. Keep the
        // Ethernet header and the entire source and destination inside the buffer.
        let bad = !(lo..=end).contains(&data) || end > hi || end.saturating_sub(next) < 14;
        return_if!(bad, None);
        let n = if next < lo { (end - data) as usize } else { 0 };
        [lo as usize, n, data as usize, n]
    };
    Some((next.max(lo), op))
}

unsafe fn adjust(p: Packet, d: i32, tail: bool) -> i64 {
    return_if!(p.is_null(), -EINVAL);
    let (v, a) = some_or_return!(xdp_plan(unsafe { p.read_unaligned() }, d, tail), -EINVAL);
    unsafe { copy_padded(a[0] as Data, a[1], a[2] as Key, a[3]) };
    unsafe { p.cast::<u64>().add(tail as usize).write_unaligned(v) };
    0
}

record! { HelperEntry { id: u32, name: Name, func: *const () } }

fn map_status(rc: i64) -> u64 {
    // Only legacy backends signal an error via -1 and host errno.
    return_if!(rc != -1, rc.min(0) as u64);
    let err = crate::host_errno() as i64;
    (if err == 0 { -EINVAL } else { -err }) as u64
}

vm_helper!(pub(crate) map_lookup_elem(map, key, _, _, _) => {
    unsafe { lookup(map_fd(map), key as Key, i32::MIN, &mut 0) as u64 }
});
vm_helper!(pub(crate) map_lookup_percpu_elem(map, key, cpu, _, _) => {
    let fd = map_fd(map);
    let ok = map::with_slab(fd, |slab| cpu < u64::from(slab.plan.ncpu)).unwrap_or(false);
    return_if!(!ok, 0);
    unsafe { lookup(fd, key as Key, cpu as i32, &mut 0) as u64 }
});
vm_helper!(pub(crate) map_update_elem(m, k, v, f, _) => map_status(unsafe { apply(map_fd(m), 1, k as _, v as _, f, false) }));
vm_helper!(pub(crate) map_delete_elem(m, k, _, _, _) => map_status(unsafe { apply(map_fd(m), 2, k as _, null_mut(), 0, false) }));
vm_helper!(pub(crate) map_push_elem(m, v, f, _, _) => map_status(unsafe { apply(map_fd(m), 5, v as _, v as _, f, false) }));
vm_helper!(pub(crate) map_pop_elem(m, v, _, _, _) => map_status(unsafe { apply(map_fd(m), 7, v as _, v as _, 0, false) }));
vm_helper!(pub(crate) map_peek_elem(m, v, _, _, _) => map_status(unsafe { apply(map_fd(m), 6, v as _, v as _, 0, false) }));

// Consumers poll every slot, so migration after the CPU lookup is harmless.
// Never pin the caller or change its affinity to emulate per-CPU delivery.
vm_helper!(pub bpf_perf_event_output(_, m, _, d, sz) => {
    return_if!(!valid_buffer(d, sz), u64::MAX);
    let (fd, data, size) = (map_fd(m), d as Key, sz as usize);
    // The BPF helper exposes only success or -1, even for detailed runtime errors.
    let result = |rc: i32| u64::from(rc < 0).wrapping_neg();
    map::with_slab(fd, |slab| {
        #[cfg(target_os = "linux")]
        if slab.plan.ty == 1004 {
            let buf = (size != 0).then(|| unsafe { core::slice::from_raw_parts(data, size) });
            let out = |imp: &dyn MapBackend| imp.output(slab.bytes().0, buf.unwrap_or(&[]));
            return result(map::backend(false).map_or(-sys::ENOTSUP as i32, out));
        }
        let slots = some_or_return!(slab.descriptors(map::dispatch::PERF_EVENT_ARRAY), u64::MAX);
        let cpu = bpftime_get_perf_output_cpu() as usize;
        let event = some_or_return!(slots.get(cpu), u64::MAX).load(Acquire);
        result(unsafe { bpftime_perf_event_output(event, data, size) })
    })
    .unwrap_or(u64::MAX)
});

fn reserve(rb: u64, sz: u64) -> Result<Data, i64> {
    let fd = map_fd(rb);
    ring_view(fd).reserve(fd, sz as usize)
}

vm_helper!(pub(crate) ringbuf_output(rb, data, size, flags, _) => {
    return_if!(flags & !3 != 0 || !valid_buffer(data, size), INVALID as u64);
    let Ok(buf) = reserve(rb, size) else { return u64::MAX };
    unsafe { copy_padded(buf, size as usize, data as Key, size as usize); publish_record(buf.sub(HEADER).cast(), 0); }
    0
});
vm_helper!(pub(crate) ringbuf_reserve(rb, sz, _, _, _) => reserve(rb, sz).unwrap_or(null_mut()) as u64);

// The verifier supplies a live reservation. Its last header word is the fd.
// Wakeup flags are advisory since the consumer polls both kinds of record.
fn commit(data: u64, discard: i32) -> u64 {
    let hdr = data.wrapping_sub(HEADER as u64);
    let ok = hdr.is_multiple_of(8) && shm::segment::bounds(hdr, HEADER as u64);
    return_if!(!ok, INVALID as u64);
    let (ptr, raw) = ((hdr as *mut i32).wrapping_add(1), data as Data);
    unsafe { bpftime_ringbuf_submit(AtomicI32::from_ptr(ptr).load(Relaxed), raw, discard) };
    0
}

vm_helper!(pub(crate) ringbuf_submit(data, _, _, _, _) => commit(data, 0));
vm_helper!(pub(crate) ringbuf_discard(data, _, _, _, _) => commit(data, 1));
vm_helper!(pub(crate) ringbuf_query(rb, flags, _, _, _) => {
    let view = ring_view(map_fd(rb));
    return_if!(view.data.is_null(), 0);
    unsafe { shm::ring::query(sys::atom64(view.tail), sys::atom64(view.head), view.cap, flags) }
});

pub fn bpftime_get_perf_output_cpu() -> i32 {
    let (n, t) = (bpftime_possible_cpus(), some_or_return!(platform::tls(), 0));
    let b = t.cpu.get();
    return_if!((0..n).contains(&b), b);
    let cpu = platform::current_cpu(t);
    return_if!((0..n).contains(&cpu), cpu);
    b.max(0) % n
}

pub fn override_vcpu(vcpu: i32) -> (i32, bool) {
    let t = some_or_return!(platform::tls(), (-1, false));
    return_if!(vcpu < 0, (t.cpu.get(), t.leased.get()));
    (t.cpu.replace(vcpu), t.leased.replace(false))
}

pub fn restore_vcpu((cpu, leased): (i32, bool)) {
    let Some(t) = platform::tls() else { return };
    t.cpu.set(cpu);
    t.leased.set(leased);
}

// Keep both private helper IDs and the empty-registry results. Name lookup
// always misses. Dispatch distinguishes an empty slot from an invalid ID.
vm_helper!(pub(crate) __ebpf_call_find_ufunc_id(_, _, _, _, _) => u64::MAX);
vm_helper!(pub(crate) __ebpf_call_ufunc_dispatcher(id, _, _, _, _) => if id >= 32768 { u64::MAX } else { 0 });
