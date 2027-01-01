// SPDX-License-Identifier: MIT
pub(crate) mod adapters;
pub(crate) mod probe;

use crate::sys::{EINVAL, ENOSPC};
use core::iter::Peekable;

pub(crate) mod algorithms {
    // The rootless symbol table reserves 128 bytes at each function.
    pub const FSBASE: usize = 0xffff_ffff_8120_0700;
    pub(crate) const TLS_SET: usize = 0xffff_ffff_8120_0800;
    pub(crate) const STUB_SIZE: usize = 128;

    // Clamp out-of-range scalars to -1 so truncation cannot alias a live map fd.
    pub(crate) fn map_fd(raw: u64) -> i32 {
        i32::try_from(raw).unwrap_or(-1)
    }
}

#[cfg(target_os = "linux")]
pub(crate) mod identity {
    use crate::sys::{abi::*, linux, os::procfs};
    use crate::PROCESS;
    use core::{ffi::CStr, sync::atomic::Ordering::*};

    // A worker stack ends at its thread pointer. Only the main stack
    // may extend to the end of the readable mapping without a nearby TP.
    #[cold]
    #[inline(never)]
    pub(crate) fn stack_range(sp: usize, tp: usize) -> Option<(usize, usize)> {
        let file = linux::OwnedFd::open(c"/proc/self/maps", O_NONBLOCK)?;
        let (mut range, read) = (None, |buf: &mut [u8]| file.read(buf));
        crate::maps::headers::<4096>(read, |lo, hi, perms, line| {
            let (lo, hi) = (lo as usize, hi as usize);
            return_if!(!(lo..hi).contains(&sp) || perms[0] != b'r', false);
            let worker = tp > sp && tp <= hi && tp - sp <= 64 << 20;
            let end = if worker { tp } else { hi };
            range = (worker || line.ends_with(b"[stack]\n")).then_some((lo, end));
            true
        });
        range
    }

    super::adapters::vm_helper!(cgroup_id => {
        return_if!(!PROCESS.fork_ready.load(Relaxed), 0);
        let id = procfs::cached(&PROCESS.cgroup, read_cgroup);
        if id == u64::MAX { 0 } else { id }
    });

    // Groups may be arbitrarily long. Match only line starts and stream
    // past other fields without allocating or truncating at read boundaries.
    fn field(bytes: &mut impl Iterator<Item = u8>, prefix: &[u8]) -> Option<()> {
        let mut input = bytes.peekable();
        while input.peek().is_some() {
            let mut line = input.by_ref().take_while(|&b| b != b'\n');
            return_if!(prefix.iter().all(|&b| line.next() == Some(b)), Some(()));
            line.for_each(drop);
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn read_cgroup() -> Option<u64> {
        // Only the unified hierarchy has a v2 ID. Reject truncated files.
        let (mut path, mut left) = ([0; 4100], 4099);
        let file = procfs::proc_bytes::<512>(c"/proc/self/cgroup")?;
        let mut bytes = file.take(left).inspect(|_| left -= 1);
        field(&mut bytes, b"0::/")?;
        let suffix = bytes.by_ref().take_while(|&b| b != b'\n');
        let mut dest = path.iter_mut();
        for b in b"/sys/fs/cgroup/".iter().copied().chain(suffix) {
            *dest.next()? = b;
        }
        bytes.for_each(drop);
        return_if!(left == 0, None);
        let [_, ino, _, mode, ..] =
            linux::stat(AT_FDCWD as i32, CStr::from_bytes_until_nul(&path).ok()?)?;
        (mode & S_IFMT == S_IFDIR).then_some(ino)
    }

    pub(crate) fn nspid(root: &[core::ffi::c_char], suffix: &[u8]) -> Option<u32> {
        let len = root.iter().position(|&c| c == 0)?;
        let prefix = root.get(..len)?;
        let mut path = [0; 1024 + b"/thread-self/status".len()];
        for (dst, &src) in path.iter_mut().zip(prefix) {
            *dst = src as u8;
        }
        let rest = path.get_mut(len..)?;
        crate::maps::join(rest, &[suffix])?;
        let mut bytes = procfs::proc_bytes::<512>(CStr::from_bytes_until_nul(&path).ok()?)?;
        field(&mut bytes, b"NSpid:")?;
        let line = bytes.take_while(|&b| b != b'\n');
        let mut line = line.skip_while(u8::is_ascii_whitespace).peekable();
        if line.peek() == Some(&b'+') {
            line.next();
        }
        let pid = super::decimal(&mut line, i32::MAX as usize).ok()?;
        return_if!(!matches!(line.next(), None | Some(0 | b' ' | b'\t')), None);
        (pid > 0).then_some(pid as u32)
    }
}

fn pair(pid: u32, tid: u32) -> u64 {
    (u64::from(pid) << 32) | u64::from(tid)
}

fn decimal(input: &mut Peekable<impl Iterator<Item = u8>>, max: usize) -> Result<usize, i64> {
    let mut n = 0usize;
    while matches!(input.peek(), Some(b) if b.is_ascii_digit()) {
        let Some(b) = input.next() else {
            break;
        };
        n = n.saturating_mul(10).saturating_add(usize::from(b - b'0'));
        return_if!(n > max, Err(-EINVAL));
    }
    Ok(n)
}

// Parse only kernel bprintf conversions. Consume bytes lazily through the
// first NUL, including when the bound extends past the readable mapping.
pub(crate) fn render(
    bytes: impl Iterator<Item = u8>,
    mut args: impl Iterator<Item = u64>,
    trace: bool,
    mut string: impl FnMut(u64, &mut [u8]) -> usize,
    mut emit: impl FnMut(u8, usize),
) -> Result<(), i64> {
    let (mut fmt, mut scratch) = (bytes.peekable(), [0; 512]);
    let mut free = scratch.len();
    while let Some(c) = fmt.next() {
        return_if!(c == 0, Ok(()));
        return_if!(matches!(c, 1..=8 | 14..=31 | 127), Err(-EINVAL));
        if c != b'%' || fmt.next_if_eq(&b'%').is_some() {
            emit(c, 1);
            continue;
        }

        let arg = args.next().ok_or(-EINVAL)?;
        let (mut alt, mut zero, mut left, mut sign) = (false, false, false, b"".as_slice());
        while let Some(f) = fmt.next_if(|b| matches!(b, b'0' | b'+' | b'-' | b' ' | b'#')) {
            match f {
                b'#' => alt = true,
                b'0' => zero = true,
                b'-' => left = true,
                b'+' => sign = b"+",
                _ if sign.is_empty() => sign = b" ",
                _ => (),
            }
        }

        let width = decimal(&mut fmt, if trace { 256 } else { i32::MAX as usize })?;
        let prec = (trace && fmt.next_if_eq(&b'.').is_some()).then(|| decimal(&mut fmt, 256));
        let prec = prec.transpose()?;
        let length = fmt.next_if(|b| matches!(b, b'l' | b'z'));
        if length == Some(b'l') {
            let _ = fmt.next_if_eq(&b'l');
        }
        let spec = fmt.next().ok_or(-EINVAL)?;
        let (long, octal, hex) = (length.is_some(), spec == b'o', matches!(spec, b'x' | b'X'));
        return_if!(alt && !hex && !octal, Err(-EINVAL));

        let (mut prefix, mut zeros) = (b"".as_slice(), 0);
        let value: &[u8] = match spec {
            b's' if !long => {
                return_if!(free == 0, Err(-ENOSPC));
                let n = string(arg, scratch.get_mut(..free).ok_or(-EINVAL)?);
                free = free.saturating_sub(n + 1);
                scratch.get(..n.min(prec.unwrap_or(n))).ok_or(-EINVAL)?
            }
            b'c' if !long => &[arg as u8],
            b'p' if long || (!trace && fmt.peek().is_some_and(u8::is_ascii_alphanumeric)) => {
                return Err(-EINVAL)
            }
            b'p' if arg == 0 => b"(nil)",
            b'i' | b'd' | b'u' | b'x' | b'X' | b'o' | b'p' => {
                let wide = long || spec == b'p';
                let mut v = if wide { arg } else { arg as u32 as u64 };
                let base = 10 - 2 * u64::from(octal);
                let radix = if hex || spec == b'p' { 16 } else { base };
                if matches!(spec, b'i' | b'd') {
                    let s = if long { v as i64 } else { v as i32 as i64 };
                    (prefix, v) = (if s < 0 { b"-" } else { sign }, s.unsigned_abs());
                } else if spec == b'p' || (alt && hex && v != 0) {
                    prefix = if spec == b'X' { b"0X" } else { b"0x" };
                }
                let lo = if spec == b'X' { b'A' - 10 } else { b'a' - 10 };
                let mut start = scratch.len();
                while v != 0 || (start == scratch.len() && prec != Some(0)) {
                    start -= 1;
                    let d = (v % radix) as u8;
                    *scratch.get_mut(start).ok_or(-EINVAL)? = d + if d < 10 { b'0' } else { lo };
                    v /= radix;
                }
                let digits = scratch.get(start..).ok_or(-EINVAL)?;
                zeros = prec.unwrap_or(0).saturating_sub(digits.len());
                zeros |= usize::from(alt && octal && zeros == 0 && digits.first() != Some(&b'0'));
                zero &= prec.is_none();
                digits
            }
            _ => return Err(-EINVAL),
        };

        zero &= !matches!(spec, b's' | b'c');
        let pad = width.saturating_sub(prefix.len() + zeros + value.len());
        emit(b' ', if left || zero { 0 } else { pad });
        prefix.iter().for_each(|&b| emit(b, 1));
        emit(b'0', zeros + if zero && !left { pad } else { 0 });
        value.iter().for_each(|&b| emit(b, 1));
        emit(b' ', if left { pad } else { 0 });
    }
    Err(-EINVAL)
}

// copied from kernel/include/uapi/linux/bpf.h
// Maintainer decision (see DECISIONS.md, #1238 / #1244 / #1404): DO NOT delete or trim entries
// from this table; keep the complete Linux UAPI bpf_func_id enum intact.
// Rationale: helper IDs stay aligned with upstream UAPI across Linux and Darwin builds.
include!(concat!(env!("OUT_DIR"), "/bpf_func_id.rs"));

pub fn valid_buffer(addr: u64, len: u64) -> bool {
    len == 0 || (addr != 0 && len <= isize::MAX as u64 && addr.checked_add(len).is_some())
}

#[cfg(target_os = "linux")]
impl crate::sys::task::StackBounds {
    pub(crate) fn bytes(&mut self, sp: usize, tp: usize, max: usize, cache: bool) -> usize {
        return_if!(sp == 0, 0);
        if !cache || !(self.lo..self.hi).contains(&sp) {
            return_if!(cache && self.lo == usize::MAX, 0);
            (self.lo, self.hi) = identity::stack_range(sp, tp).unwrap_or((usize::MAX, 0));
        }
        self.hi.saturating_sub(sp).min(max)
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn contains(base: usize, len: usize, addr: usize, size: usize) -> bool {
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
