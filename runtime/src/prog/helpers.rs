// SPDX-License-Identifier: MIT
// Foreign buffers must be valid for their supplied lengths.
use crate::sys::{EINVAL, ENOSPC};
use core::ffi::{c_char, c_int};
extern "C" {
    fn printf(fmt: *const c_char, ...) -> c_int;
    fn snprintf(dst: *mut c_char, size: usize, fmt: *const c_char, ...) -> c_int;
}

// Keep the pure helper algorithms separate from the legacy formatting ABI.
#[forbid(unsafe_code)]
pub(crate) mod algorithms {
    use core::sync::atomic::{AtomicU64, Ordering};

    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub fn seed(ns: u64, counter: u64, stack: u64) -> u64 {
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
}

#[cfg(target_os = "linux")]
#[forbid(unsafe_code)]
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
    read: ProbeRead,
) -> i64 {
    if fmt.is_null() || len % 8 != 0 || len > 96 || (len != 0 && data == 0) {
        return -EINVAL;
    }
    let mut end = 0;
    while end < limit && fmt.add(end).read() != 0 {
        end += 1;
    }
    if end == limit {
        return -EINVAL;
    }
    if len != 0 {
        core::ptr::copy_nonoverlapping(data as *const u8, args as *mut u8, len as usize);
    }
    let (mut i, mut n, mut used) = (0usize, 0usize, 0usize);
    while i < end {
        let c = fmt.add(i).read();
        i += 1;
        if (c < 0x20 && !(9..=13).contains(&c)) || c == 0x7f {
            return -EINVAL;
        }
        if c != b'%' {
            continue;
        }
        if i < end && fmt.add(i).read() == b'%' {
            i += 1;
            continue;
        }
        if n >= len as usize / 8 {
            return -EINVAL;
        }
        while i < end && matches!(fmt.add(i).read(), b'0' | b'+' | b'-' | b' ') {
            i += 1;
        }
        while i < end && fmt.add(i).read().is_ascii_digit() {
            i += 1;
        }
        if i == end {
            return -EINVAL;
        }
        let c = fmt.add(i).read();
        if c == b's' && !scratch.is_null() {
            if used == 512 {
                return -ENOSPC;
            }
            let Some(read) = read else {
                return -EINVAL;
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
                return -EINVAL;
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
    if fmt == 0 {
        return -EINVAL as u64;
    }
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
        return (-EINVAL) as u64;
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
        read,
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
        (-EINVAL) as u64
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
    let Some(notify) = notify else {
        return;
    };
    if insns.is_null() {
        return;
    }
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
pub(crate) type PoisonNotify = Option<extern "C" fn(usize, *const u8)>;
pub(crate) type ProbeRead = Option<unsafe extern "C" fn(u64, u64, u64, u64, u64) -> i64>;
