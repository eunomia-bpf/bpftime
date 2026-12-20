/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, eunomia-bpf org
 */
//! NCCL-style flat POSIX shared-memory regions over direct libc FFI.
//!
//! One named, exact-size segment per object: `shm_open` + `ftruncate` +
//! `mmap`, no allocator, no offset pointer, no `std`, no `alloc`. The host
//! `errno` variable is read through `__errno_location()` for explicit
//! negative error codes but is never assigned by this module.

//! # Universal unsafe contract
//!
//! Every `unsafe extern "C"` entry point requires its pointer arguments to be valid and
//! mapped for the documented number of bytes; `*mut` targets must also be writable, ranges
//! must not overlap, and callers must guarantee no other alias violates the documented
//! access. Per-function notes state only the extra preconditions beyond this contract.

use core::ffi::c_void;
use core::ptr;

// open(2) flags used by shm_open(3). The numeric O_CREAT/O_EXCL (and Linux's
// atomic O_CLOEXEC) differ between glibc and Darwin, so every value is
// selected per target_os. Darwin's shm_open rejects O_CLOEXEC with EINVAL:
// there the close-on-exec bit is applied to the returned fd via fcntl (see
// apply_cloexec). Both paths guarantee the shm fd never survives exec.
const O_RDONLY: i32 = 0;
const O_RDWR: i32 = 2;
#[cfg(target_os = "linux")]
const O_CREAT: i32 = 0o100;
#[cfg(target_os = "linux")]
const O_EXCL: i32 = 0o200;
#[cfg(target_os = "linux")]
const O_CLOEXEC: i32 = 0o2000000;
#[cfg(target_os = "macos")]
const O_CREAT: i32 = 0o1000;
#[cfg(target_os = "macos")]
const O_EXCL: i32 = 0o4000;
#[cfg(target_os = "linux")]
const CREATE_OFLAG: i32 = O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC;
#[cfg(target_os = "macos")]
const CREATE_OFLAG: i32 = O_RDWR | O_CREAT | O_EXCL;
#[cfg(target_os = "linux")]
const MAP_RW_OFLAG: i32 = O_RDWR | O_CLOEXEC;
#[cfg(target_os = "linux")]
const MAP_RO_OFLAG: i32 = O_RDONLY | O_CLOEXEC;
#[cfg(target_os = "macos")]
const MAP_RW_OFLAG: i32 = O_RDWR;
#[cfg(target_os = "macos")]
const MAP_RO_OFLAG: i32 = O_RDONLY;

#[cfg(target_os = "macos")]
const F_SETFD: i32 = 2;
#[cfg(target_os = "macos")]
const FD_CLOEXEC: i32 = 1;

#[cfg(target_os = "linux")]
#[inline]
fn apply_cloexec(_fd: i32) {
	// O_CLOEXEC was already set atomically in the shm_open oflag.
}

#[cfg(target_os = "macos")]
#[inline]
fn apply_cloexec(fd: i32) {
	// Darwin's shm_open has no O_CLOEXEC; set close-on-exec on the fd instead.
	let _ = unsafe { fcntl(fd, F_SETFD, FD_CLOEXEC) };
}

/// Read-only accessor for the host errno, used by callers that need to
/// distinguish `EPERM` (process exists) from `ESRCH` (process gone). The value is only ever read, never assigned.
pub(crate) fn host_errno_read() -> i32 { host_errno() }

// mmap(2) protection and flag constants (identical on Linux and Darwin).
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;

// Segment access mode: owner only, matching the requirement 0600.
const SHM_MODE: u32 = 0o600;

// Longest shm object name including the leading '/' and NUL.
pub const SHM_NAME_CAP: usize = 96;

// Fixed per-process pre-map table size. Handler slots are direct indexes, so
// the hot path is one indexed load: no syscall, no hash, no allocation.
pub const REGION_TABLE_SLOTS: usize = 6144;

// The C ABI hard-codes the same 24-byte slot / direct-index table layout;
// fail the build rather than silently diverge.
const _: () = assert!(
    core::mem::size_of::<RegionSlot>() == 24
        && core::mem::size_of::<RegionTable>() == REGION_TABLE_SLOTS * 24
);

extern "C" {
    #[cfg(target_os = "linux")]
    fn shm_open(name: *const u8, oflag: i32, mode: u32) -> i32;
    #[cfg(target_os = "macos")]
    fn shm_open(name: *const u8, oflag: i32, ...) -> i32;
    fn shm_unlink(name: *const u8) -> i32;
    fn ftruncate(fd: i32, length: isize) -> i32;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn close(fd: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

// The thread-local errno accessor is libc-specific: glibc exposes
// `__errno_location`, while Darwin names the same slot `__error`. It is only
// ever read, never assigned.
#[cfg(target_os = "linux")]
extern "C" {
    fn __errno_location() -> *mut i32;
}
#[cfg(target_os = "macos")]
extern "C" {
    fn __error() -> *mut i32;
}

/// Read the host errno without ever writing it.
#[inline]
fn host_errno() -> i32 {
    // SAFETY: libc always provides a valid thread-local errno slot.
    unsafe {
        #[cfg(target_os = "linux")]
        {
            ptr::read(__errno_location())
        }
        #[cfg(target_os = "macos")]
        {
            ptr::read(__error())
        }
    }
}

#[inline]
fn mmap_failed(p: *mut c_void) -> bool { p as isize == -1 }

/// One pre-mapped per-object region. `gen == 0` means the slot is empty. A
/// stale entry (generation recycled by another session) is detected by the
/// caller against the monotonic region generation in the state segment.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RegionSlot { pub gen: u64, pub ptr: *mut u8, pub len: usize, }

impl RegionSlot {
    const EMPTY: RegionSlot = RegionSlot { gen: 0, ptr: ptr::null_mut(), len: 0, };
}

/// Process-local, zero-heap, trivially-destructible table of pre-mapped object regions, direct-indexed by handler slot.
#[repr(C)]
pub struct RegionTable {
    slots: [RegionSlot; REGION_TABLE_SLOTS],
}

impl RegionTable {
    /// Zero the table. `MaybeUninit`-free: every slot gets a fixed value.
    pub fn reset(&mut self) {
        for slot in self.slots.iter_mut() {
            *slot = RegionSlot::EMPTY;
        }
    }

    /// Record a mapping at direct index `idx`. Returns `-ENOSPC` when the
    /// index is outside the fixed table.
    pub fn insert(&mut self, idx: usize, gen: u64, map_ptr: *mut u8, len: usize) -> i32 {
        let Some(slot) = self.slots.get_mut(idx) else {
            return -28; // ENOSPC
        };
        *slot = RegionSlot { gen, ptr: map_ptr, len, };
        0
    }

    /// Fetch the pre-mapped pointer for `idx` when its generation matches.
    /// Returns null for empty, out-of-range or stale slots.
    pub fn get(&self, idx: usize, gen: u64) -> *mut u8 {
        match self.slots.get(idx) {
            Some(slot) if slot.gen == gen && !slot.ptr.is_null() => slot.ptr,
            _ => ptr::null_mut(),
        }
    }

    /// Drop one entry. The caller is responsible for the matching `munmap`.
    pub fn erase(&mut self, idx: usize) -> RegionSlot {
        match self.slots.get_mut(idx) {
            Some(slot) => {
                let old = *slot;
                *slot = RegionSlot::EMPTY;
                old
            }
            None => RegionSlot::EMPTY,
        }
    }
}

// FNV-1a 64-bit: deterministic, dependency-free hash used only to compress a
// long logical shm name into a fixed-size token on Darwin.
#[cfg(target_os = "macos")]
fn fnv1a_64(bytes: &[u8]) -> u64 {
	let mut h: u64 = 0xcbf29ce484222325;
	for &b in bytes {
		h ^= b as u64;
		h = h.wrapping_mul(0x100000001b3);
	}
	h
}

// Darwin limits a POSIX shm name component to PSHMNMLEN (31) bytes, far shorter
// than bpftime's session names. On macOS replace the readable component with a
// fixed 16-hex-char FNV token of the logical component: every cooperating
// process hashes the same input to the same shm object, and 16 < 31. Linux
// keeps the human-readable name. `component` is the bytes following the
// leading '/' already written into `out`; its length is `component_len`.
#[cfg(target_os = "macos")]
fn darwin_short_name(out: &mut [u8; SHM_NAME_CAP], component_len: usize) -> i32 {
	let mut h = fnv1a_64(unsafe {
		core::slice::from_raw_parts(out.as_ptr().add(1), component_len)
	});
	unsafe {
		out[0] = b'/';
		for i in (0..16).rev() {
			let nib = (h & 0xf) as u8;
			out[1 + i] = if nib < 10 {
				b'0' + nib
			} else {
				b'a' + nib - 10
			};
			h >>= 4;
		}
		out[17] = 0;
	}
	17 // '/' + 16 hex chars, excluding the NUL
}

// Keep the readable name on every non-Darwin target.
#[inline]
fn finalize_name(out: &mut [u8; SHM_NAME_CAP], component_len: usize) -> i32 {
	#[cfg(target_os = "macos")]
	{
		darwin_short_name(out, component_len)
	}
	#[cfg(not(target_os = "macos"))]
	{
		let _ = out;
		(component_len + 1) as i32
	}
}

/// Write a NUL-terminated shm name built from `prefix` and `suffix` into the
/// fixed `out` buffer. `prefix` must not contain a leading '/'. Returns the
/// byte count excluding NUL, or `-ENAMETOOLONG` when the buffer is too small.
pub fn build_segment_name(out: &mut [u8; SHM_NAME_CAP], prefix: &[u8], suffix: &[u8]) -> i32 {
    let total = 1usize + prefix.len() + suffix.len() + 1;
    if total > out.len() {
        return -36; // ENAMETOOLONG
    }
    let base = out.as_mut_ptr();
    let cur;
    unsafe {
        base.write(b'/');
        let mut pos = 1usize;
        ptr::copy_nonoverlapping(prefix.as_ptr(), base.add(pos), prefix.len());
        pos += prefix.len();
        ptr::copy_nonoverlapping(suffix.as_ptr(), base.add(pos), suffix.len());
        pos += suffix.len();
        base.add(pos).write(0);
        cur = pos;
    }
    finalize_name(out, cur - 1)
}

/// Build the per-object name `/<prefix>_m_<gen>` into `out` using fixed-size
/// integer formatting (no heap). Returns the same codes as [`build_segment_name`].
pub fn build_object_name(out: &mut [u8; SHM_NAME_CAP], prefix: &[u8], gen: u64) -> i32 {
    let mut digits = [0u8; 20]; // u64::MAX is 20 digits
    let mut n = 0usize;
    let mut value = gen;
    if value == 0 {
        unsafe { digits.as_mut_ptr().write(b'0') };
        n = 1;
    } else {
        while value != 0 {
            // A u64 has at most 20 decimal digits; `digits` is 20 bytes.
            unsafe {
                digits.as_mut_ptr().add(n).write(b'0' + (value % 10) as u8)
            };
            value /= 10;
            n += 1;
        }
    }
    let total = 1usize + prefix.len() + 3 + n + 1; // "/" prefix "_m_" digits NUL
    if total > out.len() { return -36; }
    let base = out.as_mut_ptr();
    let cur;
    unsafe {
        base.write(b'/');
        let mut pos = 1usize;
        ptr::copy_nonoverlapping(prefix.as_ptr(), base.add(pos), prefix.len());
        pos += prefix.len();
        base.add(pos).write(b'_');
        base.add(pos + 1).write(b'm');
        base.add(pos + 2).write(b'_');
        pos += 3;
        for i in 0..n {
            base.add(pos)
                .write(ptr::read(digits.as_ptr().add(n - 1 - i)));
            pos += 1;
        }
        base.add(pos).write(0);
        cur = pos;
    }
    finalize_name(out, cur - 1)
}

/// Create a zero-filled, exact-size segment, or recreate it when a crashed
/// holder left a stale object of the same name. The returned mapping is
/// read-write; the fd is closed before return, so no fd is leaked.
///
pub unsafe fn create_region(name: *const u8, size: usize) -> Result<*mut u8, i32> {
    let mut fd = shm_open(name, CREATE_OFLAG, SHM_MODE);
    if fd < 0 && host_errno() == 17 {
        // EEXIST: a previous holder was killed before unlink. Reclaim it.
        let _ = shm_unlink(name);
        fd = shm_open(name, CREATE_OFLAG, SHM_MODE);
    }
    if fd < 0 { return Err(-host_errno()); }
    apply_cloexec(fd);
    if ftruncate(fd, size as isize) != 0 {
        let rc = -host_errno();
        let _ = close(fd);
        let _ = shm_unlink(name);
        return Err(rc);
    }
    let mapped = mmap(
        ptr::null_mut(),
        size,
        PROT_READ | PROT_WRITE,
        MAP_SHARED,
        fd,
        0,
    );
    let _ = close(fd);
    if mmap_failed(mapped) {
        let rc = -host_errno();
        let _ = shm_unlink(name);
        return Err(rc);
    }
    Ok(mapped as *mut u8)
}

/// Map an existing segment. `writable` selects `PROT_READ|PROT_WRITE` vs the
/// agent-side `PROT_READ`-only mapping that makes corruption faults local.
///
pub unsafe fn map_region(name: *const u8, size: usize, writable: bool) -> Result<*mut u8, i32> {
    let flags = if writable { MAP_RW_OFLAG } else { MAP_RO_OFLAG };
    let fd = shm_open(name, flags, 0);
    if fd < 0 { return Err(-host_errno()); }
    apply_cloexec(fd);
    let prot = if writable {
        PROT_READ | PROT_WRITE
    } else {
        PROT_READ
    };
    let mapped = mmap(
        ptr::null_mut(),
        size,
        prot,
        MAP_SHARED,
        fd,
        0,
    );
    let _ = close(fd);
    if mmap_failed(mapped) { return Err(-host_errno()); }
    Ok(mapped as *mut u8)
}

/// Unmap a region. Returns the negative host error on failure.
///
pub unsafe fn unmap_region(map_ptr: *mut u8, len: usize) -> i32 {
    if munmap(map_ptr as *mut c_void, len) != 0 { return -host_errno(); }
    0
}

/// Remove a segment name from the filesystem. `ENOENT` is treated as success.
///
pub unsafe fn unlink_region(name: *const u8) -> i32 {
    if shm_unlink(name) != 0 {
        let rc = host_errno();
        if rc == 2 {
            // ENOENT: nothing to remove, which is the desired end state.
            return 0;
        }
        return -rc;
    }
    0
}
