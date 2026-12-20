// SPDX-License-Identifier: MIT
// Foreign buffers must be valid for their supplied lengths. All arithmetic
// and indexing below is bounded; OS access and PRNG seeding stay in C++.
use core::ffi::{c_char, c_int};
extern "C" {
    fn snprintf(dst: *mut c_char, size: usize, fmt: *const c_char, ...) -> c_int;
}
pub(crate) fn bpftime_rs_splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
pub(crate) unsafe fn bpftime_rs_prandom_u32(state: *mut u64) -> u32 {
    let mut s = state.read();
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    state.write(s);
    s.wrapping_mul(0x2545F4914F6CDD1D) as u32
}
pub(crate) unsafe fn bpftime_csum_diff(from: *const u8, from_size: i32, to: *const u8, to_size: i32, seed: i32) -> i64 {
    if from_size % 4 != 0 || to_size % 4 != 0 { return -22; }
    let mut sum = seed;
    for (ptr, size, invert) in [(from, from_size, true), (to, to_size, false)] {
        if ptr.is_null() { continue; }
        for i in 0..(size.max(0) as usize / 2) {
            let v = (ptr as *const u16).add(i).read_unaligned();
            sum = sum.wrapping_add(if invert { !v } else { v } as i32);
        }
    }
    if sum < 0 { -22 } else { sum as i64 }
}
pub(crate) unsafe fn bpftime_strncmp(a: *const u8, size: u64, b: *const u8) -> i64 {
    for i in 0..size as usize {
        let (x, y) = (a.add(i).read(), b.add(i).read());
        if x != y || x == 0 { return x as i64 - y as i64; }
    }
    0
}
pub(crate) unsafe fn bpftime_rs_probe_read_str(dst: *mut u8, size: u64, src: *const u8) -> i64 {
    for i in 0..size as usize {
        let c = src.add(i).read();
        dst.add(i).write(if i == size as usize - 1 { 0 } else { c });
        if c == 0 { return i as i64 + 1; }
    }
    size as i64
}
// Copy possibly unaligned arguments into local storage, validate the kernel
// bprintf grammar and fetch snprintf strings through the fault-safe backend.
// libc retains exact width, pointer and truncation behavior without a second
// hand-written renderer. No conversion can consume more than the 12 values.
unsafe fn prepare(fmt: *const u8, limit: usize, data: u64, len: u64, args: *mut u64, scratch: *mut u8, read: Option<ProbeRead>) -> i64 {
    if fmt.is_null() || len % 8 != 0 || len > 96 || (len != 0 && data == 0) { return -22; }
    let mut end = 0;
    while end < limit && fmt.add(end).read() != 0 { end += 1; }
    if end == limit { return -22; }
    if len != 0 { core::ptr::copy_nonoverlapping(data as *const u8, args as *mut u8, len as usize); }
    let (mut i, mut n, mut used) = (0usize, 0usize, 0usize);
    while i < end {
        let c = fmt.add(i).read(); i += 1;
        if (c < 0x20 && !(9..=13).contains(&c)) || c == 0x7f { return -22; }
        if c != b'%' { continue; }
        if i < end && fmt.add(i).read() == b'%' { i += 1; continue; }
        if n >= len as usize / 8 { return -22; }
        while i < end && matches!(fmt.add(i).read(), b'0' | b'+' | b'-' | b' ') { i += 1; }
        while i < end && fmt.add(i).read().is_ascii_digit() { i += 1; }
        let precision = i < end && fmt.add(i).read() == b'.';
        if precision {
            i += 1;
            while i < end && fmt.add(i).read().is_ascii_digit() { i += 1; }
        }
        if i == end { return -22; }
        let c = fmt.add(i).read();
        if precision && c != b's' { return -22; }
        if c == b's' && !scratch.is_null() {
            if used == 512 { return -28; }
            let Some(read) = read else { return -22; };
            let got = read(scratch.add(used) as u64, (512 - used) as u64, args.add(n).read(), 0, 0);
            args.add(n).write(scratch.add(used) as u64);
            if got <= 0 { scratch.add(used).write(0); used += 1; }
            else { used += got as usize; }
        } else if c != b's' && c != b'c' && !(c == b'p' && (scratch.is_null() || !fmt.add(i + 1).read().is_ascii_alphanumeric())) {
            if c == b'l' {
                i += 1;
                if i < end && fmt.add(i).read() == b'l' { i += 1; }
            }
            if i == end || !matches!(fmt.add(i).read(), b'd' | b'i' | b'u' | b'x' | b'X') { return -22; }
        }
        n += 1; i += 1;
    }
    0
}
// Fixed local argument array; macro expansion avoids any panicking indexing.
macro_rules! render {
    ($f:ident, $a:expr, $($prefix:expr),+) => {{
        let p = $a.as_ptr();
        $f($($prefix),+, p.read(), p.add(1).read(), p.add(2).read(), p.add(3).read(),
           p.add(4).read(), p.add(5).read(), p.add(6).read(), p.add(7).read(),
           p.add(8).read(), p.add(9).read(), p.add(10).read(), p.add(11).read())
    }};
}
pub(crate) unsafe fn bpftime_trace_printk(fmt: u64, size: u64, a: u64, b: u64, c: u64) -> u64 {
    let args = [a, b, c];
    let rc = bpftime_trace_vprintk(fmt, size, args.as_ptr() as u64, 24);
    if (rc as i64) < 0 { rc } else { 0 }
}
pub(crate) unsafe fn bpftime_trace_vprintk(fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    if fmt == 0 || size == 0 || size > 512 { return (-22i64) as u64; }
    let mut args = [0u64; 12];
    let rc = prepare(fmt as *const u8, size as usize, data, len,
                     args.as_mut_ptr(), core::ptr::null_mut(), None);
    if rc < 0 { return rc as u64; }
    let mut bytes = [0u8; super::trace::RECORD_SIZE];
    let ret = render!(snprintf, args, bytes.as_mut_ptr() as *mut c_char,
                      bytes.len(), fmt as *const c_char);
    if ret < 0 { return (-22i64) as u64; }
    let len = (ret as usize).min(super::trace::RECORD_SIZE - 1);
    super::trace::store(bytes.get(..len).unwrap_or(&[]));
    ret as u64
}
pub(crate) unsafe fn bpftime_rs_snprintf(dst: u64, size: u64, fmt: u64, data: u64, len: u64, read: ProbeRead) -> u64 {
    if size != 0 && dst == 0 { return (-22i64) as u64; }
    let mut a = [0u64; 12]; let mut scratch = [0u8; 512];
    let rc = prepare(fmt as *const u8, isize::MAX as usize, data, len, a.as_mut_ptr(), scratch.as_mut_ptr(), Some(read));
    if rc < 0 { return rc as u64; }
    let ret = render!(snprintf, a, dst as *mut c_char, size as usize, fmt as *const c_char);
    if ret < 0 { (-22i64) as u64 } else { ret as u64 + 1 }
}
pub(crate) unsafe fn bpftime_rs_neutralize_core_poison(insns: *mut u8, count: usize, context: *const u8, notify: PoisonNotify) {
    let mut i = 0;
    while i < count {
        let p = insns.add(i * 8);
        if p.read() == 0x18 { i += 1; }
        else if p.read() == 0x85 && p.add(1).read() >> 4 == 0 && (p.add(4) as *const i32).read_unaligned() == 0xbad2310 {
            core::ptr::write_bytes(p, 0, 8); p.write(0x95); notify(i, context);
        }
        i += 1;
    }
}
pub(crate) type PoisonNotify = extern "C" fn(usize, *const u8);
pub(crate) type ProbeRead = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> i64;

use core::sync::atomic::{AtomicU32, Ordering};
// Process-wide executable-basename cache. BSS and atomic publication avoid
// heap allocation and allocator-lock reentry from malloc/mmap/brk probes.
// The first call stays allocation-free; acquire/release publication prevents
// readers from seeing a partial name. execve rebuilds the address space, and
// the existing atfork child handler resets inherited publication state.
// Resolution uses readlink and scans only the fixed stack/BSS buffer.
// Trap-backend SIGTRAP context needs a separate async-signal-safety audit
// before this helper is admitted there.
static COMM_STATE: AtomicU32 = AtomicU32::new(0);
static mut COMM_BASENAME: [u8; 4096] = [0; 4096];
extern "C" {
    fn readlink(path: *const c_char, buf: *mut c_char, size: usize) -> isize;
    fn getuid() -> u32;
    fn getgid() -> u32;
}

pub(crate) unsafe fn bpf_get_current_uid_gid(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    ((getgid() as u64) << 32) | getuid() as u64
}
// Match strncpy plus forced NUL termination; a zero-sized buffer is untouched.

pub(crate) unsafe fn bpftime_copy_comm(buf: *mut c_char, size: usize, comm: *const c_char) {
    if size == 0 { return; }
    let mut i = 0;
    while i + 1 < size && comm.add(i).read() != 0 {
        buf.add(i).write(comm.add(i).read());
        i += 1;
    }
    while i < size {
        buf.add(i).write(0);
        i += 1;
    }
}

pub(crate) fn bpftime_rs_reset_current_comm() {
    COMM_STATE.store(0, Ordering::Relaxed);
    super::trace::reset_in_child();
}

unsafe fn resolve_current_comm(path: *mut u8) -> isize {
    // Resolve during an allocation-callback uprobe without touching the heap.
    let len = readlink(b"/proc/self/exe\0".as_ptr() as *const c_char, path as *mut c_char, 4095);
    if len < 0 { return len; }
    path.add(len as usize).write(0);
    let mut filename = path;
    let mut i = 0;
    while i < len as usize {
        if path.add(i).read() == b'/' { filename = path.add(i + 1); }
        i += 1;
    }
    let name_len = len as usize + 1 - filename.offset_from(path) as usize;
    core::ptr::copy(filename, path, name_len);
    name_len as isize - 1
}

// Keep the PATH_MAX stack buffer out of both the cold cache owner and hits.
#[inline(never)]
unsafe fn current_comm_fallback(destination: *mut c_char, size: usize) -> u64 {
    let mut local = [0u8; 4096];
    if resolve_current_comm(local.as_mut_ptr()) < 0 { return 1; }
    bpftime_copy_comm(destination, size, local.as_ptr() as *const c_char);
    0
}

pub(crate) unsafe fn bpftime_rs_get_current_comm(buf: u64, size: u64, use_cache: u8) -> u64 {
    let destination = buf as *mut c_char;
    if use_cache != 0 {
        let name = core::ptr::addr_of_mut!(COMM_BASENAME) as *mut u8;
        if COMM_STATE.load(Ordering::Acquire) != 2
            && COMM_STATE.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            // Preserve the former same-call fallback after a transient error,
            // keeping ownership until either attempt publishes a complete name.
            if resolve_current_comm(name) < 0 && resolve_current_comm(name) < 0 {
                COMM_STATE.store(0, Ordering::Release);
                return 1;
            }
            COMM_STATE.store(2, Ordering::Release);
        }
        if COMM_STATE.load(Ordering::Acquire) == 2 {
            bpftime_copy_comm(destination, size as usize, name as *const c_char);
            return 0;
        }
        // Initialization may be reentered by a probe or inherited across fork.
        // Skip this sample; never wait or issue another process lookup.
        return 1;
    }
    current_comm_fallback(destination, size as usize)
}

#[repr(C)]
struct TimeSpec { sec: i64, nsec: i64 }
extern "C" { fn clock_gettime(clock: c_int, ts: *mut TimeSpec) -> c_int; }
unsafe fn ktime(clock: c_int) -> u64 {
    let mut ts = TimeSpec { sec: 0, nsec: 0 };
    clock_gettime(clock, &mut ts);
    (ts.sec as u64).wrapping_mul(1_000_000_000).wrapping_add(ts.nsec as u64)
}
#[cfg(target_os = "linux")]
pub(crate) unsafe fn bpftime_ktime_get_boot_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    let mut ts = TimeSpec { sec: 0, nsec: 0 };
    if clock_gettime(7, &mut ts) == 0 { return (ts.sec as u64).wrapping_mul(1_000_000_000).wrapping_add(ts.nsec as u64); }
    ktime(1)
}
#[cfg(not(target_os = "linux"))]
pub(crate) unsafe fn bpftime_ktime_get_boot_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 { ktime(6) }
// CLOCK_TAI is served by Linux's vDSO; CLOCK_REALTIME is the portable fallback.
#[cfg(target_os = "linux")]
pub(crate) unsafe fn bpftime_ktime_get_tai_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 { ktime(11) }
#[cfg(not(target_os = "linux"))]
pub(crate) unsafe fn bpftime_ktime_get_tai_ns(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 { ktime(0) }

use crate::ffi::xdp_md_userspace;
extern "C" {
    fn memmove(dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, len: usize) -> *mut core::ffi::c_void;
    fn memset(dst: *mut core::ffi::c_void, value: c_int, len: usize) -> *mut core::ffi::c_void;
}
pub(crate) unsafe fn bpftime_xdp_adjust_head(xdp: *mut xdp_md_userspace, offset: c_int) -> i64 {
    let x = &mut *xdp;
    let data = x.data.wrapping_add(offset as i64 as u64);
    if data > x.data_end.wrapping_sub(14) || data > x.buffer_end { return -22; }
    if data < x.buffer_start {
        // Move the packet to buffer_start so the adjusted head and all copied
        // bytes stay inside [buffer_start, buffer_end). A mirrored destination
        // computed from buffer_start can pass the requested head and exceed
        // buffer_end.
        let len = x.data_end.wrapping_sub(x.data);
        if len > x.buffer_end.wrapping_sub(x.buffer_start) { return -22; }
        memmove(x.buffer_start as *mut core::ffi::c_void, x.data as *const core::ffi::c_void, len as usize);
        x.data = x.buffer_start;
    } else { x.data = data; }
    0
}
pub(crate) unsafe fn bpftime_xdp_adjust_tail(xdp: *mut xdp_md_userspace, delta: c_int) -> i64 {
    let x = &mut *xdp;
    let data = x.data_end.wrapping_add(delta as i64 as u64);
    if data < x.data || data < x.buffer_start || data > x.buffer_end { return -22; }
    if delta > 0 { memset(x.data_end as *mut core::ffi::c_void, 0, delta as usize); }
    x.data_end = data;
    0
}
