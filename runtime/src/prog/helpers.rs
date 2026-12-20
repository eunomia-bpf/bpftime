// SPDX-License-Identifier: MIT
// Foreign buffers must be valid for their supplied lengths. All arithmetic
// and indexing below is bounded; OS access and PRNG seeding stay in C++.
use core::ffi::{c_char, c_int};
extern "C" {
    fn printf(fmt: *const c_char, ...) -> c_int;
    fn snprintf(dst: *mut c_char, size: usize, fmt: *const c_char, ...) -> c_int;
}

#[forbid(unsafe_code)]
impl crate::ffi::XdpMd {
    pub(crate) fn head(&self, delta: i32) -> Option<(u64, usize)> {
        const ETH_HLEN: u64 = 14;
        let head = self.data.checked_add_signed(delta.into())?;
        if head > self.data_end.checked_sub(ETH_HLEN)? || self.data_end > self.buffer_end {
            return None;
        }
        // Out of headroom: relocate the packet exactly to buffer_start.
        // The source must fit too, and the two ranges may overlap.
        if head < self.buffer_start {
            let len = usize::try_from(self.data_end.checked_sub(self.data)?).ok()?;
            return (self.data >= self.buffer_start).then_some((self.buffer_start, len));
        }
        Some((head, 0))
    }

    pub(crate) fn tail(&self, delta: i32) -> Option<u64> {
        let end = self.data_end.checked_add_signed(delta.into())?;
        let start = self.data.max(self.buffer_start);
        (self.data_end >= start && (start..=self.buffer_end).contains(&end)).then_some(end)
    }
}

pub(crate) fn bpftime_rs_splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
pub(crate) unsafe fn bpftime_rs_prandom_u32(state: *mut u64) -> u32 {
    let mut s = state.read();
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    state.write(s);
    s.wrapping_mul(0x2545F4914F6CDD1D) as u32
}
pub(crate) unsafe fn bpftime_csum_diff(
    from: *const u8,
    from_size: i32,
    to: *const u8,
    to_size: i32,
    seed: i32,
) -> i64 {
    if from_size % 4 != 0 || to_size % 4 != 0 {
        return -22;
    }
    let mut sum = seed;
    for (ptr, size, invert) in [(from, from_size, true), (to, to_size, false)] {
        if ptr.is_null() {
            continue;
        }
        for i in 0..(size.max(0) as usize / 2) {
            let v = (ptr as *const u16).add(i).read_unaligned();
            sum = sum.wrapping_add(if invert { !v } else { v } as i32);
        }
    }
    if sum < 0 {
        -22
    } else {
        sum as i64
    }
}
pub(crate) unsafe fn bpftime_strncmp(a: *const u8, size: u64, b: *const u8) -> i64 {
    for i in 0..size as usize {
        let (x, y) = (a.add(i).read(), b.add(i).read());
        if x != y || x == 0 {
            return x as i64 - y as i64;
        }
    }
    0
}
pub(crate) unsafe fn bpftime_rs_probe_read_str(dst: *mut u8, size: u64, src: *const u8) -> i64 {
    for i in 0..size as usize {
        let c = src.add(i).read();
        dst.add(i).write(if i == size as usize - 1 { 0 } else { c });
        if c == 0 {
            return i as i64 + 1;
        }
    }
    size as i64
}
// Copy possibly unaligned arguments into local storage, validate the kernel
// bprintf grammar and fetch snprintf strings through the fault-safe backend.
// libc retains exact width, pointer and truncation behavior without a second
// hand-written renderer. No conversion can consume more than the 12 values.
unsafe fn prepare(
    fmt: *const u8,
    limit: usize,
    data: u64,
    len: u64,
    args: *mut u64,
    scratch: *mut u8,
    read: Option<ProbeRead>,
) -> i64 {
    if fmt.is_null() || len % 8 != 0 || len > 96 || (len != 0 && data == 0) {
        return -22;
    }
    let mut end = 0;
    while end < limit && fmt.add(end).read() != 0 {
        end += 1;
    }
    if end == limit {
        return -22;
    }
    if len != 0 {
        core::ptr::copy_nonoverlapping(data as *const u8, args as *mut u8, len as usize);
    }
    let (mut i, mut n, mut used) = (0usize, 0usize, 0usize);
    while i < end {
        let c = fmt.add(i).read();
        i += 1;
        if (c < 0x20 && !(9..=13).contains(&c)) || c == 0x7f {
            return -22;
        }
        if c != b'%' {
            continue;
        }
        if i < end && fmt.add(i).read() == b'%' {
            i += 1;
            continue;
        }
        if n >= len as usize / 8 {
            return -22;
        }
        while i < end && matches!(fmt.add(i).read(), b'0' | b'+' | b'-' | b' ') {
            i += 1;
        }
        while i < end && fmt.add(i).read().is_ascii_digit() {
            i += 1;
        }
        if i == end {
            return -22;
        }
        let c = fmt.add(i).read();
        if c == b's' && !scratch.is_null() {
            if used == 512 {
                return -28;
            }
            let Some(read) = read else {
                return -22;
            };
            let got = read(
                scratch.add(used) as u64,
                (512 - used) as u64,
                args.add(n).read(),
                0,
                0,
            );
            args.add(n).write(scratch.add(used) as u64);
            if got <= 0 {
                scratch.add(used).write(0);
                used += 1;
            } else {
                used += got as usize;
            }
        } else if c != b's'
            && c != b'c'
            && !(c == b'p' && (scratch.is_null() || !fmt.add(i + 1).read().is_ascii_alphanumeric()))
        {
            if c == b'l' {
                i += 1;
                if i < end && fmt.add(i).read() == b'l' {
                    i += 1;
                }
            }
            if i == end || !matches!(fmt.add(i).read(), b'd' | b'i' | b'u' | b'x' | b'X') {
                return -22;
            }
        }
        n += 1;
        i += 1;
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
pub(crate) unsafe fn bpftime_trace_printk(fmt: u64, _size: u64, a: u64, b: u64, c: u64) -> u64 {
    printf(fmt as *const c_char, a, b, c);
    0
}
pub(crate) unsafe fn bpftime_trace_vprintk(fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    let mut a = [0u64; 12];
    let rc = prepare(
        fmt as *const u8,
        size as usize,
        data,
        len,
        a.as_mut_ptr(),
        core::ptr::null_mut(),
        None,
    );
    if rc < 0 {
        return rc as u64;
    }
    let ret = render!(printf, a, fmt as *const c_char);
    if ret < 0 {
        (-5i64) as u64
    } else {
        ret as u64
    }
}
pub(crate) unsafe fn bpftime_rs_snprintf(
    dst: u64,
    size: u64,
    fmt: u64,
    data: u64,
    len: u64,
    read: ProbeRead,
) -> u64 {
    if size != 0 && dst == 0 {
        return (-22i64) as u64;
    }
    let mut a = [0u64; 12];
    let mut scratch = [0u8; 512];
    let rc = prepare(
        fmt as *const u8,
        isize::MAX as usize,
        data,
        len,
        a.as_mut_ptr(),
        scratch.as_mut_ptr(),
        Some(read),
    );
    if rc < 0 {
        return rc as u64;
    }
    let ret = render!(
        snprintf,
        a,
        dst as *mut c_char,
        size as usize,
        fmt as *const c_char
    );
    if ret < 0 {
        (-22i64) as u64
    } else {
        ret as u64 + 1
    }
}
pub(crate) unsafe fn bpftime_rs_neutralize_core_poison(
    insns: *mut u8,
    count: usize,
    context: *const u8,
    notify: PoisonNotify,
) {
    let mut i = 0;
    while i < count {
        let p = insns.add(i * 8);
        if p.read() == 0x18 {
            i += 1;
        } else if p.read() == 0x85
            && p.add(1).read() >> 4 == 0
            && (p.add(4) as *const i32).read_unaligned() == 0xbad2310
        {
            core::ptr::write_bytes(p, 0, 8);
            p.write(0x95);
            notify(i, context);
        }
        i += 1;
    }
}
pub(crate) type PoisonNotify = extern "C" fn(usize, *const u8);
pub(crate) type ProbeRead = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> i64;
