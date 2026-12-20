// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use crate::sys::EINVAL;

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
    use crate::ffi::procfs::{inode, proc_bytes};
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

fn field(fmt: &mut core::iter::Peekable<impl Iterator<Item = u8>>) -> Result<usize, i64> {
    let mut n = 0;
    while let Some(d) = fmt.next_if(u8::is_ascii_digit) {
        n = n * 10 + usize::from(d - b'0');
        if n > 256 {
            return Err(-EINVAL);
        }
    }
    Ok(n)
}

// Read the format once. BPF passes registers, not C variadic arguments.
// The caller limits the destination while counting the untruncated length.
pub fn format_output(
    bytes: impl Iterator<Item = u8>,
    args: &[u64],
    trace: bool,
    mut string: impl FnMut(u64, &mut [u8]) -> usize,
    mut put: impl FnMut(u8),
) -> Result<(), i64> {
    let mut fmt = bytes.peekable();
    let mut values = args.iter();
    while let Some(c) = fmt.next() {
        match c {
            0 => return Ok(()),
            1..=8 | 14..=31 | 127 => return Err(-EINVAL),
            b'%' if fmt.next_if_eq(&b'%').is_none() => (),
            _ => {
                put(c);
                continue;
            }
        }
        let &arg = values.next().ok_or(-EINVAL)?;
        let (mut left, mut zero, mut alt) = (false, false, false);
        let mut sign = b"".as_slice();
        loop {
            match fmt.peek() {
                Some(b'-') => left = true,
                Some(b'0') => zero = true,
                Some(b'+') => sign = b"+",
                Some(b' ') => {
                    if sign.is_empty() {
                        sign = b" ";
                    }
                }
                Some(b'#') => alt = true,
                _ => break,
            }
            fmt.next();
        }
        let width = field(&mut fmt)?;
        let precision = if trace && fmt.next_if_eq(&b'.').is_some() {
            Some(field(&mut fmt)?)
        } else {
            None
        };
        let wide = if fmt.next_if_eq(&b'l').is_some() {
            fmt.next_if_eq(&b'l');
            true
        } else {
            fmt.next_if_eq(&b'z').is_some()
        };
        let kind = fmt.next().ok_or(-EINVAL)?;
        if alt && !matches!(kind, b'x' | b'X' | b'o') {
            return Err(-EINVAL);
        }
        let mut buf = [0; 512];
        let mut prefix = b"".as_slice();
        let mut zeros = 0;
        let ch = arg as u8;
        let body: &[u8] = match kind {
            b's' if !wide => {
                let limit = precision.map_or(buf.len(), |p| p + 1);
                let n = string(arg, buf.get_mut(..limit).ok_or(-EINVAL)?);
                buf.get(..n).ok_or(-EINVAL)?
            }
            b'c' if !wide => core::slice::from_ref(&ch),
            b'p' if wide || (!trace && fmt.peek().is_some_and(u8::is_ascii_alphanumeric)) => {
                return Err(-EINVAL)
            }
            b'p' if arg == 0 => b"(nil)",
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'p' => {
                let mut v = if wide || kind == b'p' {
                    arg
                } else {
                    arg as u32 as u64
                };
                if matches!(kind, b'd' | b'i') {
                    let signed = if wide { arg as i64 } else { arg as i32 as i64 };
                    prefix = if signed < 0 { b"-" } else { sign };
                    v = signed.unsigned_abs();
                } else if kind == b'p' || (alt && v != 0 && kind != b'o') {
                    prefix = if kind == b'X' { b"0X" } else { b"0x" };
                }
                let radix = match kind {
                    b'o' => 8,
                    b'x' | b'X' | b'p' => 16,
                    _ => 10,
                };
                let octal_prefix = alt && kind == b'o' && (v != 0 || precision == Some(0));
                let mut digits = 0;
                if v != 0 || precision != Some(0) {
                    for slot in buf.iter_mut().rev() {
                        let d = (v % radix) as u8;
                        *slot = match d {
                            0..=9 => b'0' + d,
                            _ if kind == b'X' => b'A' + d - 10,
                            _ => b'a' + d - 10,
                        };
                        digits += 1;
                        v /= radix;
                        if v == 0 {
                            break;
                        }
                    }
                }
                zeros = precision.unwrap_or(0).saturating_sub(digits);
                if octal_prefix {
                    zeros = zeros.max(1);
                }
                if zero && !left && precision.is_none() {
                    zeros = zeros.max(width.saturating_sub(prefix.len() + digits));
                }
                buf.get(buf.len() - digits..).ok_or(-EINVAL)?
            }
            _ => return Err(-EINVAL),
        };
        let pad = width.saturating_sub(prefix.len() + zeros + body.len());
        if !left {
            for _ in 0..pad {
                put(b' ');
            }
        }
        prefix.iter().copied().for_each(&mut put);
        for _ in 0..zeros {
            put(b'0');
        }
        body.iter().copied().for_each(&mut put);
        if left {
            for _ in 0..pad {
                put(b' ');
            }
        }
    }
    Err(-EINVAL)
}
