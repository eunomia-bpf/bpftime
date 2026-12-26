// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Minimal Linux OS primitives for sealed memfds, anonymous buffers, entropy, and pidfd probes.

use crate::linux;
use crate::raw::{stat, MappedRegion, OwnedFd};
use core::sync::atomic::{AtomicU64, Ordering::*};
use core::{ffi::CStr, slice};

// Sealed header: [0..8] nonce, [8..12] tag, [12..52] NUL-terminated name, [52..56] align pad.
const HDR: usize = 56;
// F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE.
const ALL_SEALS: isize = 0x0F;
static NONCE: AtomicU64 = AtomicU64::new(0);

pub fn getrandom(buf: &mut [u8], flags: usize) -> isize {
    unsafe { linux!(318, 278, buf.as_mut_ptr(), buf.len(), flags, 0, 0, 0) }
}

fn nonce() -> u64 {
    let v = NONCE.load(Acquire);
    return_if!(v != 0, v);
    let mut b = [0u8; 8];
    let _ = getrandom(&mut b, 0);
    let r = u64::from_ne_bytes(b) | 1;
    NONCE
        .compare_exchange(0, r, AcqRel, Acquire)
        .err()
        .unwrap_or(r)
}

fn fcntl(fd: i32, cmd: usize, arg: isize) -> isize {
    unsafe { linux!(72, 25, fd, cmd, arg, 0, 0, 0) }
}

fn new_fd(src: Result<&CStr, i32>) -> Result<OwnedFd, i32> {
    let d = match src {
        Ok(name) => unsafe { linux!(319, 279, name.as_ptr(), 1, 0, 0, 0, 0) },
        Err(fd) => fcntl(fd, 1030, 0), // F_DUPFD_CLOEXEC
    } as i32;
    // SAFETY: `memfd_create` and `F_DUPFD_CLOEXEC` return a fresh owned fd or negative errno.
    unsafe { OwnedFd::from_raw(d) }.ok_or(d)
}

/// Allocate a private zero-filled anonymous page-aligned buffer for the scope of `f`.
pub fn with_anon<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> Result<R, i32> {
    let mem = MappedRegion::writable(len)?;
    // SAFETY: anonymous RW mapping is page-aligned, zero-filled, and exclusively owned here.
    Ok(f(unsafe { slice::from_raw_parts_mut(mem.as_ptr(), len) }))
}

fn pwrite_all(fd: i32, chunks: &[&[u8]]) -> Result<(), i32> {
    let mut off = 0;
    for &(mut data) in chunks {
        while !data.is_empty() {
            let n = unsafe { linux!(18, 68, fd, data.as_ptr(), data.len(), off, 0, 0) };
            match n {
                -4 => {}
                1.. => (data, off) = (&data[n as usize..], off + n as usize),
                _ => return Err(if n == 0 { -5 } else { n as i32 }),
            }
        }
    }
    Ok(())
}

/// Create an anonymous `MFD_CLOEXEC` memfd containing `data` with file offset left at zero.
pub fn memfd_with_bytes(name: &CStr, data: &[u8]) -> Result<i32, i32> {
    let file = new_fd(Ok(name))?;
    pwrite_all(file.as_raw(), &[data])?;
    Ok(file.into_raw())
}

/// Write a process-nonce-stamped header and payload into `fd`, then apply full memfd seals.
pub fn seal_blob(fd: i32, tag: i32, name: &[u8], payload: &[u8]) -> Result<(), i32> {
    let (mut hdr, n) = ([0u8; HDR], name.len().min(39));
    hdr[..8].copy_from_slice(&nonce().to_ne_bytes());
    hdr[8..12].copy_from_slice(&tag.to_ne_bytes());
    hdr[12..12 + n].copy_from_slice(&name[..n]);
    pwrite_all(fd, &[&hdr, payload])?;
    let rc = fcntl(fd, 1033, ALL_SEALS); // F_ADD_SEALS
    (rc >= 0).then_some(()).ok_or(rc as i32)
}

/// Pin `fd` via `F_DUPFD_CLOEXEC`, verify full seals and process nonce, and map read-only.
pub fn with_sealed_blob<T>(
    fd: i32,
    max_payload: usize,
    f: impl FnOnce(i32, &CStr, &[u8]) -> Result<T, i32>,
) -> Result<T, i32> {
    return_if!(fd < 0, Err(-38));
    let pin = new_fd(Err(fd)).map_err(|_| -38)?;
    // Verify shrink/grow/write seals before `stat` so read-only `mmap` cannot SIGBUS or alias.
    let s = fcntl(pin.as_raw(), 1034, 0); // F_GET_SEALS
    return_if!(s < 0 || (s & ALL_SEALS) != ALL_SEALS, Err(-38));
    let max = HDR.saturating_add(max_payload) as u64;
    let raw = stat(pin.as_raw(), c"").ok_or(-38)?[6];
    return_if!(raw <= HDR as u64 || raw > max, Err(-38));
    let len = raw as usize;
    // SAFETY: `pin` is immutable and sealed against size/write changes; `mem` outlives `blob`.
    let mem = unsafe { MappedRegion::map(0, len, 1, 2, pin.as_raw()) }.ok_or(-12)?;
    let blob = unsafe { slice::from_raw_parts(mem.as_ptr(), len) };
    let ok = blob[..8] == nonce().to_ne_bytes() && blob[51] == 0;
    return_if!(!ok, Err(-38));
    let tag = i32::from_ne_bytes([blob[8], blob[9], blob[10], blob[11]]);
    let name = CStr::from_bytes_until_nul(&blob[12..52]).map_err(|_| -38)?;
    f(tag, name, &blob[HDR..])
}

/// Verify a pidfd refers to a live (non-zombie) task; maps `ENOSYS` to `EOPNOTSUPP`.
pub fn pidfd_alive(fd: i32) -> Result<(), i32> {
    let probe = |f: fn(i32) -> isize| {
        let r = f(fd);
        let r = if r == -4 { f(fd) } else { r };
        return_if!(r == -38, -95);
        r as i32
    };
    let r = probe(|f| unsafe { linux!(424, 424, f, 0, 0, 0, 0, 0) });
    return_if!(!matches!(r, 0 | -1), Err(r));
    let r = probe(|f| {
        let mut p = [f, 1]; // struct pollfd { fd, events: POLLIN, revents: 0 }
        unsafe { linux!(271, 73, &raw mut p, 1, [0i64; 2].as_ptr(), 0, 0, 0) }
    });
    return_if!(r != 0, Err(if r < 0 { r } else { -3 }));
    Ok(())
}
