// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use crate::sys::{EINVAL, ENOSPC};

pub(crate) mod algorithms {
    use crate::ffi::bpftime_rs_clock as clock;
    use core::sync::atomic::{AtomicU64, Ordering};

    pub const MONOTONIC: i32 = if cfg!(target_os = "linux") { 1 } else { 6 };

    pub fn nanos([sec, ns]: [u64; 2]) -> u64 {
        sec.wrapping_mul(1_000_000_000).wrapping_add(ns)
    }

    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub fn seed(counter: u64, stack: u64) -> u64 {
        let ns = clock(MONOTONIC);
        static SEQ: AtomicU64 = AtomicU64::new(1);
        const STEP: u64 = 0x9E3779B97F4A7C15;
        match mix(ns ^ mix(counter) ^ mix(stack ^ SEQ.fetch_add(STEP, Ordering::Relaxed))) {
            0 => STEP,
            s => s,
        }
    }

    pub fn prandom(mut s: u64) -> (u64, u32) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        (s, s.wrapping_mul(0x2545F4914F6CDD1D) as u32)
    }

    pub fn checksum(seed: i32, words: impl Iterator<Item = u16>) -> i64 {
        match words.fold(seed, |sum, w| sum.wrapping_add(w as i32)) {
            n @ 0.. => n as i64,
            _ => -crate::sys::EINVAL,
        }
    }

    pub fn strncmp(size: usize, read: impl Fn(usize) -> (u8, u8)) -> i64 {
        // Amortize the length check without loading past a NUL at a page boundary.
        let compare = |i| {
            let (x, y) = read(i);
            (x == 0 || x != y).then_some(x as i64 - y as i64)
        };
        let end = size & !3;
        (0..end)
            .step_by(4)
            .find_map(|i| (i..i + 4).find_map(compare))
            .or_else(|| (end..size).find_map(compare))
            .unwrap_or(0)
    }

    // A userspace target shares large register contexts (including writes).
    // Kernel targets and short aliases use a zero-padded 64-byte copy. Outside
    // the entry region, the verifier must ensure a replacement BPF stack
    // context has 64 readable bytes: r1 carries no size (#699).
    pub fn tail_context(ctx: u64, base: u64, len: usize, user: bool) -> usize {
        match (ctx, len.saturating_sub(ctx.wrapping_sub(base) as usize)) {
            (0, _) => 0,
            (_, 0) => 64,
            (_, n) if user => n,
            (_, n) => n.min(64),
        }
    }

    pub const EFAULT: i64 = 14;

    // The rootless symbol table reserves 128 bytes at each function.
    pub const FSBASE: usize = 0xffff_ffff_8120_0700;
    pub const TLS_SET: usize = 0xffff_ffff_8120_0800;
    pub const STUB_SIZE: usize = 128;

    pub fn tp_stub(addr: usize, offset: u32) -> Option<(usize, [u8; 8])> {
        if addr.wrapping_sub(FSBASE) < STUB_SIZE {
            // mov %rsi, disp32(%rdi)
            let [a, b, c, d] = offset.to_le_bytes();
            Some((addr - FSBASE, [0x48, 0x89, 0xb7, a, b, c, d, 0]))
        } else if addr.wrapping_sub(TLS_SET) < STUB_SIZE && offset & !0x7ff8 == 0 {
            // ldr x0, [x0, #imm12 * 8]
            let insn = 0xf940_0000_u64 | ((offset as u64 / 8) << 10);
            Some((addr - TLS_SET, insn.to_le_bytes()))
        } else {
            None
        }
    }

    // Stack walks repeatedly read adjacent words. Only the current outer
    // callback (including nested tail calls) may reuse this snapshot. Stores
    // outside probe_write_user need not be visible until the next event.
    #[cfg(target_os = "linux")]
    impl crate::ffi::ProbeWindow {
        pub fn hit(&mut self, generation: u64, src: usize, size: usize) -> Option<&[u8]> {
            let offset = src.checked_sub(self.base)?;
            if self.generation != generation || size > self.len.checked_sub(offset)? {
                return None;
            }
            self.prev = src;
            self.storage.get(offset..offset + size)
        }

        // Keep the syscall and its iovecs off the stack on hits.
        #[inline(never)]
        pub fn refill(
            &mut self,
            generation: u64,
            config: u32,
            src: usize,
            size: usize,
            fill: impl FnOnce(&mut [u8], usize) -> usize,
        ) -> Option<i64> {
            let backward = generation == self.generation && src < self.prev;
            self.prev = src;
            self.generation = generation;
            const DEFAULT: u32 = (512 + 1) | (64 << 13);
            let config = if config == 0 { DEFAULT } else { config };
            let bytes = (config as usize & 8191).saturating_sub(1);
            let pre = (config >> 13) as usize;
            self.len = 0;
            // Widen only within this 4 KiB page. Oversized and straddling
            // reads fall back to a single exact transfer.
            let page = src & 4095;
            let bytes = bytes.min(self.storage.len());
            let reverse = bytes.saturating_sub(pre);
            let bias = if backward && pre != 0 { reverse } else { pre };
            let behind = bias.min(page).min(bytes.checked_sub(size)?);
            let fetch = bytes.min(4096 - page + behind);
            if behind + size > fetch {
                return None;
            }
            let n = fill(self.storage.get_mut(..fetch)?, behind);
            if n < behind + size || n > fetch {
                return Some(-EFAULT);
            }
            self.base = src - behind;
            self.len = n;
            Some(0)
        }
    }

    pub fn probe_string(
        size: usize,
        src: usize,
        page: usize,
        read: impl Fn(usize, &mut [u8]) -> bool,
        write: impl Fn(usize, &[u8]) -> bool,
    ) -> i64 {
        let mut scratch = [0; 256];
        let mut copied = 0;
        while copied < size {
            // Never touch the next page before checking this one for NUL.
            let addr = src.wrapping_add(copied);
            let n = (size - copied)
                .min(page - (addr & (page - 1)))
                .min(scratch.len());
            let Some(chunk) = scratch.get_mut(..n) else {
                return -EFAULT;
            };
            if addr < src || !read(addr, chunk) {
                static ZEROS: [u8; 256] = [0; 256];
                for i in (0..size).step_by(ZEROS.len()) {
                    if !write(i, ZEROS.get(..size - i).unwrap_or(&ZEROS)) {
                        break;
                    }
                }
                return -EFAULT;
            }
            if let Some(last) = chunk.last_mut().filter(|_| copied + n == size) {
                *last = 0;
            }
            let nul = core::ffi::CStr::from_bytes_until_nul(chunk);
            let out = nul.map_or(&*chunk, |s| s.to_bytes_with_nul());
            if !write(copied, out) {
                return -EFAULT;
            }
            copied += out.len();
            if nul.is_ok() {
                break;
            }
        }
        copied as i64
    }

    pub fn read_str(size: usize, read: impl Fn(usize) -> u8, write: impl Fn(usize, u8)) -> i64 {
        for i in 0..size {
            let byte = if i + 1 == size { 0 } else { read(i) };
            write(i, byte);
            if byte == 0 {
                return i as i64 + 1;
            }
        }
        0
    }

    #[cfg(target_os = "linux")]
    pub fn basename(mut path: impl DoubleEndedIterator<Item = u8> + ExactSizeIterator) -> usize {
        path.rposition(|b| b == b'/').map_or(0, |i| i + 1)
    }

    // Clamp out-of-range scalars to -1 so truncation cannot alias a live map fd.
    pub fn map_fd(raw: u64) -> i32 {
        i32::try_from(raw).unwrap_or(-1)
    }

    // Converted backends return negative kernel errnos directly; legacy backends
    // still return -1 with host errno set.
    pub fn map_result(result: i64, last_errno: impl FnOnce() -> i32) -> u64 {
        match result {
            0.. => 0,
            -1 => match last_errno() {
                0 => -super::EINVAL as u64,
                e => -(e as i64) as u64,
            },
            r => r as u64,
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) mod identity {
    use crate::{ffi::procfs::proc_bytes, sys::helpers::inode};
    use core::ffi::CStr;
    use core::sync::atomic::{AtomicU64, AtomicU8, Ordering::*};

    // A worker stack ends at its thread pointer. Only the main stack
    // may extend to the end of the readable mapping without a nearby TP.
    #[cold]
    #[inline(never)]
    pub fn stack_range(sp: usize, tp: usize) -> Option<(usize, usize)> {
        let mut buf = [0; 159];
        let mut n = 0;
        for b in proc_bytes::<4096>(c"/proc/self/maps")? {
            if b != b'\n' {
                if let Some(dst) = buf.get_mut(n) {
                    *dst = b;
                    n += 1;
                }
                continue;
            }
            let line = buf.get(..n)?;
            n = 0;
            let mut fields = line.split(|&b| b == b'-' || b == b' ');
            let hex = |s| usize::from_str_radix(core::str::from_utf8(s).ok()?, 16).ok();
            let lo = hex(fields.next()?)?;
            let hi = hex(fields.next()?)?;
            if (lo..hi).contains(&sp) && fields.next()?.starts_with(b"r") {
                if tp > sp && tp <= hi && tp - sp <= 64 << 20 {
                    return Some((lo, tp));
                }
                return line.ends_with(b"[stack]").then_some((lo, hi));
            }
        }
        None
    }

    static DEV: AtomicU64 = AtomicU64::new(0);
    static INO: AtomicU64 = AtomicU64::new(0);
    static CGROUP: AtomicU64 = AtomicU64::new(0);
    static STATE: AtomicU8 = AtomicU8::new(0);

    pub fn reset() {
        // A child may change PID namespace or cgroup at fork.
        INO.store(0, Relaxed);
        STATE.store(0, Relaxed);
    }

    pub fn own_namespace(dev: u64, ino: u64) -> bool {
        let mut cached = INO.load(Acquire);
        if cached == 0 {
            let mut device = 0;
            cached = inode(c"/proc/self/ns/pid", Some(&mut device));
            if cached == 0 || cached == u64::MAX {
                cached = u64::MAX; // A failed lookup must not overwrite a concurrent success's device.
            } else {
                DEV.store(device, Relaxed);
            }
            INO.store(cached, Release);
        }
        cached != u64::MAX && ino == cached && dev == DEV.load(Relaxed)
    }

    pub fn cgroup(cache: bool) -> u64 {
        if !cache {
            return 0;
        }
        if STATE.load(Acquire) != 2 {
            let id = read_cgroup().unwrap_or(0);
            match STATE.compare_exchange(0, 1, AcqRel, Acquire) {
                Ok(_) => {
                    CGROUP.store(id, Relaxed);
                    STATE.store(2, Release);
                }
                Err(1) => return id, // Never wait on a publisher.
                _ => {}
            }
        }
        CGROUP.load(Relaxed)
    }

    // Groups may be arbitrarily long. Match only line starts and stream
    // past other fields without allocating or truncating at read boundaries.
    fn field(bytes: &mut impl Iterator<Item = u8>, prefix: &[u8]) -> Option<()> {
        let mut input = bytes.peekable();
        while input.peek().is_some() {
            let mut line = input.by_ref().take_while(|&b| b != b'\n');
            if prefix.iter().all(|&b| line.next() == Some(b)) {
                return Some(());
            }
            line.for_each(drop);
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn read_cgroup() -> Option<u64> {
        // Only the unified hierarchy has a v2 ID. Reject truncated files.
        let mut path = [0; 4100];
        let mut left = path.len() - 1;
        let file = proc_bytes::<512>(c"/proc/self/cgroup")?;
        let mut bytes = file.take(left).inspect(|_| left -= 1);
        field(&mut bytes, b"0::/")?;
        let suffix = bytes.by_ref().take_while(|&b| b != b'\n');
        let mut dest = path.iter_mut();
        for b in b"/sys/fs/cgroup/".iter().copied().chain(suffix) {
            *dest.next()? = b;
        }
        bytes.for_each(drop);
        let name = CStr::from_bytes_until_nul(&path).ok()?;
        (left > 0).then(|| inode(name, None))
    }

    fn nspid(root: &[u8], suffix: &[u8]) -> Option<u32> {
        let mut path = [0; 1024 + b"/thread-self/status".len()];
        for (dst, &b) in path.iter_mut().zip(root.iter().chain(suffix)) {
            *dst = b;
        }
        let mut bytes = proc_bytes::<512>(CStr::from_bytes_until_nul(&path).ok()?)?;
        field(&mut bytes, b"NSpid:")?;
        let mut pid = 0i32;
        let mut start = true;
        let line = bytes.take_while(|&b| b != b'\n');
        for b in line.skip_while(u8::is_ascii_whitespace) {
            match b {
                b'+' if start => (),
                b'0'..=b'9' => pid = pid.checked_mul(10)?.checked_add((b - b'0') as i32)?,
                0 | b' ' | b'\t' => break,
                _ => return None,
            }
            start = false;
        }
        (pid > 0).then_some(pid as u32)
    }

    pub fn translate(root: &[u8], local: u64) -> u64 {
        let pid = nspid(root, b"/self/status").unwrap_or((local >> 32) as u32);
        let tid = nspid(root, b"/thread-self/status").unwrap_or(local as u32);
        (u64::from(pid) << 32) | u64::from(tid)
    }
}

// Parse only kernel bprintf conversions. Consume bytes lazily through the
// first NUL, including when the bound extends past the readable mapping.
pub fn render(
    bytes: impl Iterator<Item = u8>,
    mut args: impl Iterator<Item = u64>,
    trace: bool,
    mut string: impl FnMut(u64, &mut [u8]) -> usize,
    mut emit: impl FnMut(u8, usize),
) -> Result<(), i64> {
    let mut fmt = bytes.peekable();
    let mut free = 512;
    let mut scratch = [0; 512];
    while let Some(c) = fmt.next() {
        match c {
            0 => return Ok(()),
            1..=8 | 14..=31 | 127 => return Err(-EINVAL),
            b'%' if fmt.next_if_eq(&b'%').is_none() => (),
            _ => {
                emit(c, 1);
                continue;
            }
        }
        let arg = args.next().ok_or(-EINVAL)?;
        let mut alternate = false;
        let (mut zero, mut left, mut sign) = (false, false, b"".as_slice());
        while let Some(f) = fmt.next_if(|b| matches!(b, b'0' | b'+' | b'-' | b' ' | b'#')) {
            match f {
                b'#' => alternate = true,
                b'0' => zero = true,
                b'-' => left = true,
                b'+' => sign = b"+",
                _ if sign.is_empty() => sign = b" ",
                _ => (),
            }
        }
        let mut number = |precision: bool| -> Result<Option<usize>, i64> {
            if precision && !(trace && fmt.next_if_eq(&b'.').is_some()) {
                return Ok(None);
            }
            let mut n = 0i32;
            while let Some(d) = fmt.next_if(u8::is_ascii_digit) {
                n = n
                    .checked_mul(10)
                    .and_then(|v| v.checked_add((d - b'0') as i32))
                    .ok_or(-EINVAL)?;
            }
            if trace && n > 256 {
                return Err(-EINVAL);
            }
            Ok(Some(n as usize))
        };
        let width = number(false)?.unwrap_or(0);
        let precision = number(true)?;
        let long = if fmt.next_if_eq(&b'l').is_some() {
            fmt.next_if_eq(&b'l');
            true
        } else {
            fmt.next_if_eq(&b'z').is_some()
        };
        let spec = fmt.next().ok_or(-EINVAL)?;
        if alternate && !matches!(spec, b'x' | b'X' | b'o') {
            return Err(-EINVAL);
        }
        let mut prefix: &[u8] = b"";
        let mut zeros = 0;
        let value: &[u8] = match spec {
            b's' if !long => {
                if free == 0 {
                    return Err(-ENOSPC);
                }
                let n = string(arg, scratch.get_mut(..free).ok_or(-EINVAL)?);
                free = free.saturating_sub(n + 1);
                zero = false;
                scratch
                    .get(..n.min(precision.unwrap_or(n)))
                    .ok_or(-EINVAL)?
            }
            b'c' if !long => {
                zero = false;
                scratch[0] = arg as u8;
                &scratch[..1]
            }
            b'p' if long || (!trace && fmt.peek().is_some_and(u8::is_ascii_alphanumeric)) => {
                return Err(-EINVAL)
            }
            b'p' if arg == 0 => b"(nil)",
            b'i' | b'd' | b'u' | b'x' | b'X' | b'o' | b'p' => {
                let mut v = if long || spec == b'p' {
                    arg
                } else {
                    arg as u32 as u64
                };
                if matches!(spec, b'i' | b'd') {
                    let signed = if long { v as i64 } else { v as i32 as i64 };
                    prefix = if signed < 0 { b"-" } else { sign };
                    v = signed.unsigned_abs();
                } else if spec == b'p' {
                    prefix = b"0x";
                }
                let alphabet = if spec == b'X' {
                    b"0123456789ABCDEF"
                } else {
                    b"0123456789abcdef"
                };
                let hex = matches!(spec, b'x' | b'X' | b'p');
                let radix = if hex {
                    16
                } else if spec == b'o' {
                    8
                } else {
                    10
                };
                if alternate && v != 0 && hex {
                    prefix = if spec == b'X' { b"0X" } else { b"0x" }
                }
                let mut n = 0;
                while v != 0 || (n == 0 && precision != Some(0)) {
                    let d = (v % radix) as usize;
                    *scratch.get_mut(n).ok_or(-EINVAL)? = *alphabet.get(d).ok_or(-EINVAL)?;
                    n += 1;
                    v /= radix;
                }
                let digits = scratch.get_mut(..n).ok_or(-EINVAL)?;
                digits.reverse();
                zeros = precision.unwrap_or(0).saturating_sub(n);
                if alternate && spec == b'o' && zeros == 0 && digits.first() != Some(&b'0') {
                    zeros = 1
                }
                zero &= precision.is_none();
                digits
            }
            _ => return Err(-EINVAL),
        };
        let pad = width.saturating_sub(prefix.len() + zeros + value.len());
        if !left && !zero {
            emit(b' ', pad);
        }
        for &b in prefix {
            emit(b, 1);
        }
        emit(b'0', zeros + if zero && !left { pad } else { 0 });
        for &b in value {
            emit(b, 1);
        }
        if left {
            emit(b' ', pad);
        }
    }
    Err(-EINVAL)
}

// copied from kernel/include/uapi/linux/bpf.h
// Maintainer decision (see DECISIONS.md, #1238 / #1244 / #1404): DO NOT delete or trim entries
// from this table; keep the complete Linux UAPI bpf_func_id enum intact.
// Rationale: helper IDs stay aligned with upstream UAPI across Linux and Darwin builds.
include!(concat!(env!("OUT_DIR"), "/bpf_func_id.rs"));

// A head before buffer_start relocates the whole packet there. Keep the
// Ethernet header and the entire source and destination inside the buffer.
pub fn head(data: u64, end: u64, lo: u64, hi: u64, delta: i32) -> Option<u64> {
    let start = data.checked_add_signed(delta.into())?;
    (lo <= data && data <= end && end <= hi && start <= end.checked_sub(14)?).then_some(start)
}

pub fn tail(data: u64, end: u64, lo: u64, hi: u64, delta: i32) -> Option<u64> {
    end.checked_add_signed(delta.into())
        .filter(|v| (data.max(lo)..=hi).contains(v))
}

pub fn valid_buffer(addr: u64, len: u64) -> bool {
    len == 0 || (addr != 0 && len <= isize::MAX as u64 && addr.checked_add(len).is_some())
}

#[cfg(target_os = "linux")]
impl crate::ffi::StackBounds {
    pub fn bytes(&mut self, sp: usize, tp: usize, max: usize, cache: bool) -> usize {
        if sp == 0 {
            return 0;
        }
        if !cache || !(self.lo..self.hi).contains(&sp) {
            if cache && self.lo == usize::MAX {
                return 0;
            }
            (self.lo, self.hi) = identity::stack_range(sp, tp).unwrap_or((usize::MAX, 0));
        }
        self.hi.saturating_sub(sp).min(max)
    }
}

pub fn contains(base: usize, len: usize, addr: usize, size: usize) -> bool {
    addr >= base && size <= len && addr - base <= len - size
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(fmt: &[u8], args: &[u64], trace: bool, expected: &[u8]) {
        let mut rest = expected;
        let result = render(
            fmt.iter().copied(),
            args.iter().copied(),
            trace,
            |addr, buf| {
                assert_eq!(addr, 7);
                buf[..5].copy_from_slice(b"hello");
                5
            },
            |byte, count| {
                let (part, tail) = rest.split_at(count);
                assert!(part.iter().all(|&b| b == byte));
                rest = tail;
            },
        );
        assert_eq!(result, Ok(()));
        assert!(rest.is_empty());
    }

    #[test]
    fn snprintf_integer_width_and_signedness() {
        check(
            b"%+05d %u %04X %lld %%\0ignored",
            &[u64::MAX, u64::MAX, 0xab, i64::MIN as u64],
            false,
            b"-0001 4294967295 00AB -9223372036854775808 %",
        );
    }

    #[test]
    fn trace_precision_padding_and_pointers() {
        check(
            b"%-5.3s|%06.3d|%p|%p\0",
            &[7, 12, 0, 0xabc],
            true,
            b"hel  |   012|(nil)|0xabc",
        );
    }

    #[test]
    fn rejects_invalid_formats_and_missing_arguments() {
        for fmt in [
            b"%d %u\0".as_slice(),
            b"%n\0",
            b"%.2d\0",
            b"%2147483648d\0",
            b"no nul",
        ] {
            assert_eq!(
                render(
                    fmt.iter().copied(),
                    [1].into_iter(),
                    false,
                    |_, _| 0,
                    |_, _| {}
                ),
                Err(-EINVAL)
            );
        }
    }
}
