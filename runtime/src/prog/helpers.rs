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

// Keep the unread format at the right of a single buffer. Each conversion
// releases its input bytes before writing on the left, so neither a second
// format read nor a second record-sized allocation is needed.
pub const FORMAT_LIMIT: usize = 1024;

fn number(input: &mut &[u8]) -> Result<usize, i64> {
    let mut n = 0;
    while let [d @ b'0'..=b'9', rest @ ..] = *input {
        n = n * 10 + usize::from(d - b'0');
        if n > FORMAT_LIMIT {
            return Err(-EINVAL);
        }
        *input = rest;
    }
    Ok(n)
}

#[derive(Default)]
struct Field {
    left: bool,
    zero: bool,
    alt: bool,
    sign: Option<u8>,
    width: usize,
    precision: Option<usize>,
    wide: bool,
}

impl Field {
    fn parse(input: &mut &[u8], trace: bool) -> Result<(Self, u8), i64> {
        let mut f = Self::default();
        while let Some((&c, rest)) = input.split_first() {
            match c {
                b'-' => f.left = true,
                b'0' => f.zero = true,
                b'+' => f.sign = Some(b'+'),
                b' ' => {
                    f.sign.get_or_insert(b' ');
                }
                b'#' if trace => f.alt = true,
                _ => break,
            }
            *input = rest;
        }
        f.width = number(input)?;
        if let Some(rest) = input.strip_prefix(b".").filter(|_| trace) {
            *input = rest;
            f.precision = Some(number(input)?);
        }
        if let Some(rest) = input.strip_prefix(b"l") {
            f.wide = true;
            *input = rest.strip_prefix(b"l").unwrap_or(rest);
        } else if let Some(rest) = input.strip_prefix(b"z").filter(|_| trace) {
            f.wide = true;
            *input = rest;
        }
        let (&kind, rest) = input.split_first().ok_or(-EINVAL)?;
        *input = rest;
        match kind {
            b'x' | b'X' => (),
            b'o' if trace => (),
            _ if f.alt => return Err(-EINVAL),
            b'i' | b'd' | b'u' => (),
            _ if f.wide => return Err(-EINVAL),
            b'c' | b's' => (),
            b'p' if trace || !rest.first().is_some_and(u8::is_ascii_alphanumeric) => (),
            _ => return Err(-EINVAL),
        }
        Ok((f, kind))
    }

    fn integer(&self, out: &mut [u8], kind: u8, arg: u64) -> Result<usize, i64> {
        let mut prefix: &[u8] = b"";
        let mut value = if self.wide || kind == b'p' {
            arg
        } else {
            arg as u32 as u64
        };
        if matches!(kind, b'i' | b'd') {
            let signed = if self.wide {
                value as i64
            } else {
                value as i32 as i64
            };
            value = signed.unsigned_abs();
            if signed < 0 {
                prefix = b"-";
            } else if let Some(sign) = &self.sign {
                prefix = core::slice::from_ref(sign);
            }
        } else if kind == b'p' || (self.alt && value != 0 && kind != b'o') {
            prefix = if kind == b'X' { b"0X" } else { b"0x" };
        }
        let nonzero = value != 0;
        let radix = match kind {
            b'o' => 8,
            b'x' | b'X' | b'p' => 16,
            _ => 10,
        };
        // Write least significant digits first, then reverse with zero padding.
        let mut digits = 0;
        if value != 0 || self.precision != Some(0) || kind == b'p' {
            loop {
                let d = (value % radix) as u8;
                *out.get_mut(digits).ok_or(-ENOSPC)? = match d {
                    0..=9 => b'0' + d,
                    _ if kind == b'X' => b'A' + (d - 10),
                    _ => b'a' + (d - 10),
                };
                digits += 1;
                value /= radix;
                if value == 0 {
                    break;
                }
            }
        }
        let mut padded = self.precision.unwrap_or(0).max(digits);
        if self.alt && kind == b'o' {
            padded = padded.max(if nonzero { digits + 1 } else { 1 });
        }
        if self.zero && !self.left && self.precision.is_none() {
            padded = padded.max(self.width.saturating_sub(prefix.len()));
        }
        let n = prefix.len() + padded;
        let field = out.get_mut(..n).ok_or(-ENOSPC)?;
        field.get_mut(digits..).ok_or(-ENOSPC)?.fill(b'0');
        field.reverse();
        field
            .get_mut(..prefix.len())
            .ok_or(-ENOSPC)?
            .copy_from_slice(prefix);
        Ok(n)
    }
}

pub fn format(
    buf: &mut [u8; FORMAT_LIMIT],
    fmt_len: usize,
    mut args: impl Iterator<Item = u64>,
    trace: bool,
    mut string: impl FnMut(u64, &mut [u8]) -> usize,
) -> Result<usize, i64> {
    let mut pos = buf.len().checked_sub(fmt_len).ok_or(-EINVAL)?;
    buf.copy_within(..fmt_len, pos);
    let mut used = 0;
    while let Some(&byte) = buf.get(pos) {
        pos += 1;
        if matches!(byte, 1..=8 | 14..=31 | 127) {
            return Err(-EINVAL);
        }
        if byte != b'%' || buf.get(pos) == Some(&b'%') {
            pos += usize::from(byte == b'%');
            *buf.get_mut(used).ok_or(-ENOSPC)? = byte;
            used += 1;
            continue;
        }
        let mut input = buf.get(pos..).ok_or(-EINVAL)?;
        let (field, kind) = Field::parse(&mut input, trace)?;
        pos = buf.len() - input.len();
        let arg = args.next().ok_or(-EINVAL)?;
        let out = buf.get_mut(used..pos).ok_or(-ENOSPC)?;
        let n = match kind {
            b'c' => {
                *out.first_mut().ok_or(-ENOSPC)? = arg as u8;
                1
            }
            b's' => {
                let limit = field.precision.unwrap_or(FORMAT_LIMIT).min(out.len());
                string(arg, out.get_mut(..limit).ok_or(-ENOSPC)?)
            }
            _ => field.integer(out, kind, arg)?,
        };
        let width = n.max(field.width);
        let written = out.get_mut(..width).ok_or(-ENOSPC)?;
        if field.left {
            written.get_mut(n..).ok_or(-ENOSPC)?.fill(b' ');
        } else if width > n {
            let pad = width - n;
            written.copy_within(..n, pad);
            written.get_mut(..pad).ok_or(-ENOSPC)?.fill(b' ');
        }
        used += width;
    }
    Ok(used)
}

#[test]
fn printk_integer_formats() {
    for (fmt, args, expected) in [
        ("%#x %#X %o", [42, 42, 9], "0x2a 0X2A 11"),
        ("%zu %zd %zx", [1 << 32, u64::MAX, 255], "4294967296 -1 ff"),
        ("%#08zx%#o", [42, 8, 0], "0x00002a010"),
        (
            "%d %u %lld",
            [u32::MAX as u64, 1 << 32, 1 << 63],
            "-1 0 -9223372036854775808",
        ),
        ("%+.3d:%-4c:%%", [7, 65, 0], "+007:A   :%"),
        ("%#.0o %.0u %#.4o", [0, 0, 8], "0  0010"),
    ] {
        let mut buf = [0; FORMAT_LIMIT];
        buf[..fmt.len()].copy_from_slice(fmt.as_bytes());
        let n = format(&mut buf, fmt.len(), args.into_iter(), true, |_, _| 0);
        assert_eq!(n, Ok(expected.len()));
        assert_eq!(&buf[..expected.len()], expected.as_bytes());
    }
}

#[test]
fn printk_rejects_unsafe_conversions() {
    for fmt in [
        "%n", "%#zn", "%lln", "%*d", "%.*s", "%1$x", "%2$s", "%zs", "%", "%#s", "%#c", "%#p",
        "%#d", "%#i", "%#u", "%1025u", "%.1025s",
    ] {
        let mut buf = [0; FORMAT_LIMIT];
        buf[..fmt.len()].copy_from_slice(fmt.as_bytes());
        assert_eq!(
            format(&mut buf, fmt.len(), [0; 3].into_iter(), true, |_, _| 0),
            Err(-EINVAL)
        );
    }
}
