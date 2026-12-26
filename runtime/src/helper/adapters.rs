// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! VM register adapters. Pointers encoded in registers require verified spans.
#[cfg(target_os = "linux")]
pub(crate) use super::iter::{copy_from_user_task, seq_printf, seq_write};
#[cfg(test)]
pub(crate) use super::probe::overlaps;
pub use super::probe::{bpf_probe_read_str, bpftime_get_stack, get_stackid, probe, trace_printk};
#[cfg(target_os = "linux")]
pub(super) use super::probe::{clear_fault, valid_args};
use super::probe::{copy_padded, copy_string};
pub(crate) use super::probe::{probe_read, probe_write_user, snprintf, trace_vprintk, with_window};
use super::{algorithms::map_fd, pair, valid_buffer};
use crate::*;
use core::{ptr::copy, sync::atomic::Ordering::*};
use map::{ringbuf::HEADER, Data, Key};
use sys::{platform, EFAULT, EINVAL};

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

#[cfg(not(target_os = "linux"))]
vm_helper!(seq_write => -sys::EOPNOTSUPP as u64);

vm_helper!(pub(crate) get_ns_current_pid_tgid(_dev, _ino, dst, size, _) => {
    // Clear the verified output on invalid size or namespace.
    return_if!(dst == 0 || !valid_buffer(dst, size), -EINVAL as u64);
    #[cfg(target_os = "linux")]
    let ok = size == 8 && _ino == sys::os::procfs::pid_namespace() && _ino != u64::MAX
        && _dev == PROCESS.dev.load(Relaxed);
    #[cfg(not(target_os = "linux"))]
    let ok = false;
    let id = if ok { local_identity() } else { 0 };
    let out = [id as u32, (id >> 32) as u32];
    unsafe { copy_padded(dst as Data, size as usize, out.as_ptr().cast(), usize::from(ok) * 8) };
    return_if!(ok, 0);
    return_if!(cfg!(target_os = "macos") && size == 8, -sys::EOPNOTSUPP as u64);
    INVALID as u64
});

pub fn clock(id: i32) -> u64 {
    sys::os::clock(id).unwrap_or(0)
}

pub(crate) unsafe fn sample() -> Option<&'static PerfSample> {
    unsafe { tls().as_ref()?.sample.as_ref() }
}

fn sample_clock(id: i32) -> u64 {
    let ns = unsafe { sample() }.map_or(0, |s| s.ktime_ns);
    return_if!(ns != 0, ns);
    clock(id)
}

vm_helper!(ktime_get_ns => sample_clock(sys::os::MONOTONIC));
// MONOTONIC_COARSE on Linux, MONOTONIC on Darwin.
vm_helper!(ktime_get_coarse_ns => sample_clock(6));
vm_helper!(ktime_get_boot_ns =>
    cfg!(target_os = "linux").then(|| sys::os::clock(7)).flatten()
        .unwrap_or_else(|| clock(sys::os::MONOTONIC)));
vm_helper!(ktime_get_tai_ns => clock(if cfg!(target_os = "linux") { 11 } else { 0 }));
// Credentials may change even between events on the same thread.
vm_helper!(get_current_uid_gid => pair(sys::os::getgid(), sys::os::getuid()));
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
vm_helper!(get_numa_node_id => sys::os::cpu().1.into());
vm_helper!(get_smp_processor_id => my_sched_getcpu().max(0) as u64);

#[cold]
fn prng_seed(state: &u64) -> u64 {
    // Mix clock, hardware counter, TLS and stack addresses.
    #[cfg(target_arch = "x86_64")]
    let hw = unsafe { core::arch::x86_64::_rdtsc() };
    #[cfg(target_arch = "aarch64")]
    let hw = {
        let v: u64;
        unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) v) };
        v
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let hw = 0u64;
    sys::os::seed(hw ^ core::ptr::from_ref(state) as u64, &raw const hw as u64)
}

vm_helper!(get_prandom_u32 => {
    let s = some_or_return!(unsafe { tls().as_mut() }, 0);
    let mut x = if s.random == 0 { prng_seed(&s.random) } else { s.random };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s.random = x;
    x.wrapping_mul(0x2545F4914F6CDD1D) as u32 as u64
});

// BPF buffers may be shared or unaligned. Read words by value and strings
// lazily, since the first NUL can precede the end of the supplied bound.
// Each consumed word must be readable and valid as T. No slice borrows the source.
pub(crate) unsafe fn words<T: Copy>(p: Key, n: usize) -> impl ExactSizeIterator<Item = T> + Clone {
    (0..n).map(move |i| unsafe { p.cast::<T>().add(i).read_unaligned() })
}

vm_helper!(pub(crate) csum_diff(
    from: Key, from_size: i32, to: Key, to_size: i32, seed: i32
) -> i64 => {
    return_if!((from_size | to_size) & 3 != 0, -EINVAL);
    let halves = |p: Key, n: i32| unsafe {
        words::<u16>(p, if p.is_null() { 0 } else { n.max(0) as usize / 2 })
    };
    let sum = halves(from, from_size).map(|v| !v).chain(halves(to, to_size));
    let r = sum.fold(seed, |s, w| s.wrapping_add(w as i32));
    return_if!(r < 0, -EINVAL);
    r as i64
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
    let t = local.helpers.get();
    // The calling thread owns these fields. Keep no borrow across a TID lookup.
    let (sample, caller, host) = unsafe { ((*t).sample.as_ref(), (*t).caller, &(*t).host_tid) };
    if let Some(s) = sample.filter(|s| translate && s.pid > 0) {
        return pair(s.pid as u32, s.tid as u32);
    }
    let pid = local_pid() as u32;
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
fn resolve_comm(buf: &mut [u8; 31]) -> Option<(Key, Option<usize>)> {
    let cache = &PROCESS.comm;
    let replay = unsafe { sample() }.filter(|s| !s.comm.is_null());
    let mut name = replay.map_or_else(|| cache.load(Acquire), |s| s.comm.cast_mut());
    #[cfg(target_os = "macos")]
    if name.is_null() {
        name = sys::os::getprogname().cast_mut();
        cache.store(name, Release);
    }
    #[cfg(target_os = "linux")]
    {
        let path = PROCESS.path.get().cast::<c_char>();
        if name.is_null() {
            if let Err(p) = cache.compare_exchange(null_mut(), path, Acquire, Acquire) {
                name = p;
            } else {
                // Only the winner owns the path buffer until publication.
                let off = unsafe { sys::os::procfs::basename(&mut *PROCESS.path.get()) };
                name = off.map_or(null_mut(), |o| path.wrapping_add(o));
                cache.store(name, Release);
            }
        }
        if name == path {
            let r = sys::os::procfs::proc_reader(c"/proc/self/comm").map_or(0, |mut f| f(buf));
            return_if!(r == 0, None);
            let n = r - usize::from(buf.get(r.wrapping_sub(1)) == Some(&b'\n'));
            return Some((buf.as_ptr(), Some(n)));
        }
    }
    return_if!(name.is_null(), None);
    Some((name.cast(), None))
}

pub(crate) unsafe fn comm(dst: *mut c_char, size: usize) -> i64 {
    let d = dst as Data;
    return_if!(d.is_null() || !valid_buffer(d as u64, size as u64), -EFAULT);
    return_if!(size == 0, -EINVAL);
    let mut buf = [0u8; 31];
    let Some((src, len)) = resolve_comm(&mut buf) else {
        unsafe { copy_padded(d, size, core::ptr::null(), 0) };
        return -sys::ENOENT;
    };
    match len {
        Some(n) => unsafe { copy_padded(d, size, src, n.min(size - 1)) },
        None => _ = unsafe { copy_string(d, src, size, true) },
    }
    0
}

vm_helper!(pub(crate) get_current_comm(d, n, _, _, _) => unsafe { comm(d as _, n as _) } as u64);

vm_helper!(get_func_ip => callback(true).unwrap_or(0));
vm_helper!(get_attach_cookie => callback(false).unwrap_or(0));
vm_helper!(pub(crate) set_retval(v, _, _, _, _) => unsafe { override_value(0, v) });

// Six words as in example/xdp-counter/userspace_xdp.h, including metadata.
type Packet = *mut [u64; 6];

vm_helper!(pub(crate) xdp_adjust_head(p: Packet, d: i32) -> i64 => unsafe { adjust(p, d, false) });
vm_helper!(pub(crate) xdp_adjust_tail(p: Packet, d: i32) -> i64 => unsafe { adjust(p, d, true) });

unsafe fn adjust(p: Packet, delta: i32, tail: bool) -> i64 {
    return_if!(p.is_null(), -EINVAL);
    let [data, end, _, _, lo, hi] = unsafe { p.read_unaligned() };
    let old = if tail { end } else { data };
    let next = some_or_return!(old.checked_add_signed(delta.into()), -EINVAL);
    if tail {
        return_if!(!(data.max(lo)..=hi).contains(&next), -EINVAL);
        if delta > 0 {
            return_if!(end == 0, -EINVAL);
            unsafe { (end as Data).write_bytes(0, delta as usize) };
        }
    } else {
        // A head before buffer_start relocates the whole packet there. Keep the
        // Ethernet header and the entire source and destination inside the buffer.
        return_if!(!(lo..=end).contains(&data) || end > hi, -EINVAL);
        return_if!(end.saturating_sub(next) < 14, -EINVAL);
        if next < lo {
            unsafe { copy(data as Key, lo as Data, (end - data) as usize) };
        }
    }
    let field = p.cast::<u64>().wrapping_add(tail as usize);
    unsafe { field.write_unaligned(next.max(lo)) };
    0
}

// Backends own 183/184/186. Shared IDs also require a matching address.
pub(crate) extern "C" fn signal_safe(id: u32, p: *const c_void) -> bool {
    match id {
        183 | 184 | 186 => true,
        173 => p == get_func_ip as _,
        174 => p == get_attach_cookie as _,
        58 => p == override_value as _,
        187 => p == set_retval as _,
        _ => false,
    }
}
record! { HelperEntry { id: u32, name: Name, func: *const () } }

#[cold]
pub fn host_errno() -> i32 {
    unsafe { *sys::errno() }
}

#[inline]
unsafe fn map_op(op: u32, map: u64, k: u64, v: u64, flags: u64) -> u64 {
    // Only legacy backends signal an error via -1 and host errno.
    let rc = unsafe { apply(map_fd(map), op, k as _, v as _, flags, false) };
    return_if!(rc != -1, rc.min(0) as u64);
    let error = host_errno() as i64;
    return_if!(error == 0, -EINVAL as u64);
    -error as u64
}

vm_helper!(pub(crate) map_lookup_elem(m, k, _, _, _) => unsafe { lookup(map_fd(m), k as Key, false) } as u64);
vm_helper!(pub(crate) map_lookup_percpu_elem(m, k, c, _, _) => {
    let fd = map_fd(m);
    let slab = some_or_return!(unsafe { map_slab(fd) }, 0);
    return_if!(c >= u64::from(slab.plan.ncpu), 0);
    unsafe { slab.lookup(fd, k as Key, c as i32, &mut 0) as u64 }
});
vm_helper!(pub(crate) map_update_elem(m, k, v, f, _) => unsafe { map_op(1, m, k, v, f) });
vm_helper!(pub(crate) map_delete_elem(m, k, _, _, _) => unsafe { map_op(2, m, k, 0, 0) });
vm_helper!(pub(crate) map_push_elem(m, v, f, _, _) => unsafe { map_op(5, m, v, v, f) });
vm_helper!(pub(crate) map_pop_elem(m, v, _, _, _) => unsafe { map_op(7, m, v, v, 0) });
vm_helper!(pub(crate) map_peek_elem(m, v, _, _, _) => unsafe { map_op(6, m, v, v, 0) });

// Consumers poll every slot, so migration after the CPU lookup is harmless.
// Never pin the caller or change its affinity to emulate per-CPU delivery.
vm_helper!(pub bpf_perf_event_output(_, m, _, d, sz) => {
    return_if!(!valid_buffer(d, sz), u64::MAX);
    let (fd, data, size) = (map_fd(m), d as Key, sz as usize);
    // The BPF helper exposes only success or -1, even for detailed runtime errors.
    let result = |rc: i32| u64::from(rc < 0).wrapping_neg();
    let slab = some_or_return!(unsafe { map_slab(fd) }, u64::MAX);
    #[cfg(target_os = "linux")]
    if slab.plan.ty == 1004 {
        let hooks = some_or_return!(kernel(), u64::MAX);
        return result(unsafe { (hooks.output)(slab.data().cast(), data, size) } as i32);
    }
    let slots = some_or_return!(slab.descriptors(map::dispatch::PERF_EVENT_ARRAY), u64::MAX);
    let event = some_or_return!(slots.get(bpftime_get_perf_output_cpu() as usize), u64::MAX).load(Acquire);
    result(unsafe { bpftime_perf_event_output(event, data, size) })
});

vm_helper!(pub(crate) ringbuf_output(rb, data, size, flags, _) => {
    return_if!(flags & !3 != 0 || !valid_buffer(data, size), INVALID as u64);
    let Ok(buf) = (unsafe { ring_reserve(map_fd(rb), size) }) else { return u64::MAX };
    unsafe { copy_padded(buf, size as usize, data as Key, size as usize); publish_record(buf.sub(HEADER).cast(), 0); }
    0
});
vm_helper!(pub(crate) ringbuf_reserve(rb, sz, _, _, _) => unsafe { ring_reserve(map_fd(rb), sz) }.unwrap_or(null_mut()) as u64);

// The verifier supplies a live reservation. Its last header word is the fd.
// Wakeup flags are advisory since the consumer polls both kinds of record.
unsafe fn commit(data: u64, discard: i32) -> u64 {
    let hdr = data.wrapping_sub(HEADER as u64);
    return_if!(!hdr.is_multiple_of(8), INVALID as u64);
    return_if!(!shm::segment::bounds(hdr, HEADER as u64), INVALID as u64);
    let p = (hdr as Key).cast::<i32>();
    unsafe { bpftime_ringbuf_submit(p.add(1).read_unaligned(), data as Data, discard) };
    0
}

vm_helper!(pub(crate) ringbuf_submit(data, _, _, _, _) => unsafe { commit(data, 0) });
vm_helper!(pub(crate) ringbuf_discard(data, _, _, _, _) => unsafe { commit(data, 1) });
vm_helper!(pub(crate) ringbuf_query(rb, flags, _, _, _) => {
    let r = ring_view(map_fd(rb));
    return_if!(r.data.is_null(), 0);
    unsafe { shm::ring::query(sys::atom64(r.tail), sys::atom64(r.head), r.cap, flags) }
});

pub fn bpftime_get_perf_output_cpu() -> i32 {
    let n = bpftime_possible_cpus();
    let t = some_or_return!(platform::tls(), 0);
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
