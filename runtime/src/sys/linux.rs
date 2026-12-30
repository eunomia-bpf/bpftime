// SPDX-License-Identifier: MIT
//! Layer-0 Linux raw syscall and OS primitives (zero upward runtime imports).
use super::abi::*;
use crate::{Addr, Path};
use core::ffi::CStr;

pub type Id = [u64; 3];
type Res<T> = Result<T, i32>;
pub const EXE: &CStr = c"/proc/self/exe";
pub use super::abi::{EIO, ENOSYS, O_CLOEXEC};
macro_rules! e32 { ($($n:ident),*) => { $(pub const $n: i32 = super::abi::$n as i32;)* }; }
e32!(ENOENT, ENOMEM, EBUSY, EEXIST, EINVAL, ENOSPC, EOPNOTSUPP);

pub use super::os::{getenv, getpagesize, getpid, sysconf};
pub use super::task::tp;
pub use super::{errno_slot, host_errno as errno};

/// Return kernel errors without touching the host thread's errno.
/// # Safety
/// Arguments and pointed-to storage must satisfy the selected syscall's ABI.
#[inline(always)]
pub unsafe fn raw(nr: usize, [arg0, arg1, arg2, arg3, arg4, arg5]: [usize; 6]) -> isize {
    let rc: isize;
    unsafe {
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("syscall", inlateout("rax") nr => rc, in("rdi") arg0,
            in("rsi") arg1, in("rdx") arg2, in("r10") arg3, in("r8") arg4, in("r9") arg5,
            lateout("rcx") _, lateout("r11") _);
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("svc #0", in("x8") nr, inlateout("x0") arg0 => rc,
            in("x1") arg1, in("x2") arg2, in("x3") arg3, in("x4") arg4, in("x5") arg5);
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("ecall", in("a7") nr, inlateout("a0") arg0 => rc,
            in("a1") arg1, in("a2") arg2, in("a3") arg3, in("a4") arg4, in("a5") arg5);
    }
    rc
}

macro_rules! raw_fn {
    () => {};
    ($(#[$m:meta])* pub fn $n:ident($($a:ident: $t:ty),*) -> $r:ty
        => $s:ident($($e:expr),*); $($x:tt)*) => {
        $(#[$m])* pub fn $n($($a: $t),*) -> $r { unsafe { crate::sys!($s $(,$e)*) as $r } }
        raw_fn!($($x)*);
    };
    ($(#[$m:meta])* pub unsafe fn $n:ident($($a:ident: $t:ty),*) -> $r:ty
        => $s:ident($($e:expr),*); $($x:tt)*) => {
        $(#[$m])* pub unsafe fn $n($($a: $t),*) -> $r { unsafe { crate::sys!($s $(,$e)*) as $r } }
        raw_fn!($($x)*);
    };
}
raw_fn! {
    pub fn pid() -> i32 => SYS_GETPID();
    pub fn euid() -> u32 => SYS_GETEUID();
    pub fn tid() -> i32 => SYS_GETTID();
    pub fn close(fd: i32) -> i32 => SYS_CLOSE(fd);
    pub fn unlink(path: &CStr) -> i32 => SYS_UNLINKAT(AT_FDCWD, path.as_ptr(), 0);
    pub fn kill(pid: i32, sig: i32) -> isize => SYS_KILL(pid, sig);
    pub fn ftruncate(fd: i32, len: usize) -> isize => SYS_FTRUNCATE(fd, len);
    /// # Safety
    /// `[ptr, ptr + len)` must be a live mapping owned by the caller.
    pub unsafe fn munmap(ptr: *mut u8, len: usize) -> i32 => SYS_MUNMAP(ptr, len);
    /// Change protections without writing the host thread's errno.
    /// # Safety
    /// Caller owns the page-aligned range and must restore permissions before release.
    pub unsafe fn mprotect(addr: Addr, len: usize, prot: i32) -> i32 => SYS_MPROTECT(addr, len, prot);
    /// # Safety
    /// `arg` must satisfy the kernel ABI for `req`.
    pub unsafe fn ioctl_arg(fd: i32, req: usize, arg: usize) -> i32 => SYS_IOCTL(fd, req, arg);
    pub fn getrandom(buf: &mut [u8]) -> isize => SYS_GETRANDOM(buf.as_mut_ptr(), buf.len());
    pub fn pwrite(fd: i32, data: &[u8], off: usize) -> isize => SYS_PWRITE64(fd, data.as_ptr(), data.len(), off);
    pub fn pidfd_send_signal(fd: i32, sig: i32) -> isize => SYS_PIDFD_SEND_SIGNAL(fd, sig);
    pub fn raise(sig: i32) -> i32 => SYS_TGKILL(pid(), tid(), sig);
    pub fn readlink(path: &CStr, buf: &mut [u8]) -> isize => SYS_READLINKAT(AT_FDCWD, path.as_ptr(), buf.as_mut_ptr(), buf.len());
}
unsafe extern "C" {
    safe fn bpftime_syscall_entry(
        idx: usize,
        len: &mut usize,
        nr: &mut i32,
    ) -> Option<core::ptr::NonNull<u8>>;
}
pub fn syscalls() -> impl Iterator<Item = (&'static str, i32)> {
    (0..).map_while(|idx| {
        let (mut len, mut nr) = (0, 0);
        let ptr = bpftime_syscall_entry(idx, &mut len, &mut nr)?;
        // SAFETY: build.rs generates static ASCII/UTF-8 names and exact
        // lengths in libbpftime_sym.a.
        let bytes = unsafe { core::slice::from_raw_parts(ptr.as_ptr(), len) };
        Some((core::str::from_utf8(bytes).ok()?, nr))
    })
}

pub fn nofile_limit() -> Option<usize> {
    let mut lim = [0usize; 2];
    let rc = unsafe { crate::sys!(SYS_PRLIMIT64, 0, RLIMIT_NOFILE, 0, lim.as_mut_ptr()) };
    (rc == 0).then_some(lim[0])
}
/// Raw `process_vm_readv`/`writev` keeps faults out of host errno.
/// # Safety
/// Local iovecs must be valid for the direction of transfer.
pub(crate) unsafe fn vm_io(pid: i32, loc: &[[usize; 2]], rem: [usize; 2], wr: bool) -> usize {
    let nr = if wr {
        SYS_PROCESS_VM_WRITEV
    } else {
        SYS_PROCESS_VM_READV
    };
    let (lp, rp) = (loc.as_ptr() as usize, rem.as_ptr() as usize);
    unsafe { raw(nr as usize, [pid as usize, lp, loc.len(), rp, 1, 0]) }.max(0) as usize
}
pub fn vm_read(pid: i32, addr: u64, buf: &mut [u8]) -> bool {
    let (p, n) = (buf.as_mut_ptr() as usize, buf.len());
    unsafe { vm_io(pid, &[[p, n]], [addr as usize, n], false) == n }
}
pub fn fcntl(fd: i32, cmd: usize, arg: isize) -> isize {
    // Restrict to scalar commands so callers cannot pass pointer-taking fcntl ops safely.
    let ok = [F_DUPFD, F_GETFD, F_DUPFD_CLOEXEC, F_ADD_SEALS, F_GET_SEALS].map(|c| c as usize);
    return_if!(!ok.contains(&cmd), -EINVAL as isize);
    unsafe { crate::sys!(SYS_FCNTL, fd, cmd, arg) }
}
pub fn ppoll(fd: i32, events: i16) -> isize {
    let mut pollfd = [fd, i32::from(events)]; // struct pollfd { fd, events, revents: 0 }
    unsafe { crate::sys!(SYS_PPOLL, pollfd.as_mut_ptr(), 1, [0i64; 2].as_ptr()) }
}
pub fn memfd_create(name: &CStr, flags: usize) -> Result<OwnedFd, i32> {
    let fd = unsafe { crate::sys!(SYS_MEMFD_CREATE, name.as_ptr(), flags) } as i32;
    (fd >= 0).then_some(OwnedFd(fd)).ok_or(fd)
}

#[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
extern "C" {
    #[cfg(target_arch = "aarch64")]
    fn __clear_cache(begin: usize, end: usize);
    #[cfg(target_arch = "riscv64")]
    fn __riscv_flush_icache(start: usize, end: usize, flags: usize) -> i32;
}

/// RISC-V needs the Linux all-hart flush; generic `__clear_cache` can be a no-op.
/// # Safety
/// `[addr, addr + len)` must be a valid, mapped instruction range.
pub unsafe fn flush_icache(addr: usize, len: usize) {
    let _end = some_or_return!(addr.checked_add(len));
    #[cfg(target_arch = "aarch64")]
    let () = unsafe { __clear_cache(addr, _end) };
    #[cfg(target_arch = "riscv64")]
    let _ = unsafe { __riscv_flush_icache(addr, _end, 0) };
}

#[repr(transparent)]
pub struct OwnedFd(i32);
impl OwnedFd {
    /// # Safety
    /// A nonnegative result must transfer sole ownership of an open descriptor.
    pub unsafe fn from_raw(fd: i32) -> Option<Self> {
        (fd >= 0).then(|| Self(fd))
    }
    pub fn as_raw(&self) -> i32 {
        self.0
    }
    pub fn into_raw(self) -> i32 {
        core::mem::ManuallyDrop::new(self).0
    }
    pub fn open(path: &CStr, flags: i32) -> Option<Self> {
        let fd = unsafe { crate::sys!(SYS_OPENAT, AT_FDCWD, path.as_ptr(), flags | O_CLOEXEC) };
        (fd >= 0).then_some(Self(fd as i32))
    }
    pub fn entries(&self, mut visit: impl FnMut(&CStr)) {
        let (mut buf, ro, no) = ([0u8; 4096], DIRENT64_RECLEN_OFF, DIRENT64_NAME_OFF);
        let p = buf.as_mut_ptr();
        loop {
            let n = unsafe { crate::sys!(SYS_GETDENTS64, self.0, p, 4096) };
            return_if!(n <= 0);
            let mut data = buf.get(..n as usize).unwrap_or_default();
            let mut next = || {
                let len = u16::from_ne_bytes(data.get(ro..ro + 2)?.try_into().ok()?);
                CStr::from_bytes_until_nul(data.split_off(..usize::from(len))?.get(no..)?).ok()
            };
            while let Some(name) = next() {
                visit(name);
            }
        }
    }
    pub fn read(&self, buf: &mut [u8]) -> usize {
        read(self.0, buf)
    }
}
impl Drop for OwnedFd {
    fn drop(&mut self) {
        close(self.0);
    }
}

pub struct MappedRegion(usize, usize);
impl MappedRegion {
    fn map_fresh(len: usize, prot: i32, flags: i32, fd: Option<&OwnedFd>, off: usize) -> Res<Self> {
        let raw_fd = fd.map_or(-1, OwnedFd::as_raw);
        // SAFETY: addr is 0 without MAP_FIXED, so kernel chooses a fresh non-overlapping range.
        let res = unsafe { crate::sys!(SYS_MMAP, 0, len, prot, flags, raw_fd, off) };
        (res >= 0)
            .then_some(Self(res as usize, len))
            .ok_or(res as i32)
    }
    /// # Safety
    /// Fixed mappings must not replace live storage. Page zero is a valid trampoline.
    pub unsafe fn map(addr: usize, len: usize, prot: i32, flags: i32, fd: i32) -> Option<Self> {
        let res = unsafe { crate::sys!(SYS_MMAP, addr, len, prot, flags, fd, 0) };
        (res >= 0).then_some(Self(res as usize, len))
    }
    /// Create a kernel-placed `MAP_SHARED` mapping backed by `fd` at byte offset `off`.
    pub fn shared(fd: &OwnedFd, len: usize, prot: i32, off: usize) -> Res<Self> {
        Self::map_fresh(len, prot, MAP_SHARED, Some(fd), off)
    }
    pub fn writable(len: usize) -> Result<Self, i32> {
        let (prot, flags) = (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS);
        let reg = Self::map_fresh(len, prot, flags, None, 0);
        reg.ok().filter(|region| region.0 != 0).ok_or(-ENOMEM)
    }
    /// Allocate a private zero-filled anonymous region and populate it via a safe mutable slice.
    pub fn init_anon<R>(len: usize, fill: impl FnOnce(&mut [u8]) -> R) -> Res<(Self, R)> {
        let mem = Self::writable(len)?;
        // SAFETY: anonymous mmap is page-aligned, zero-filled, and exclusively owned here.
        let res = fill(unsafe { core::slice::from_raw_parts_mut(mem.as_ptr(), len) });
        Ok((mem, res))
    }
    /// Build a private RX executable mapping once from temporary RW storage.
    pub fn build_exec(
        size: usize,
        f: impl FnOnce(&mut [u8]) -> Option<usize>,
    ) -> Option<(Self, usize)> {
        return_if!(size == 0 || size > isize::MAX as usize, None);
        let (region, offset) = Self::init_anon(size, f).ok()?;
        let (base, offset) = (region.as_ptr(), offset?);
        return_if!(offset >= size, None);
        unsafe { flush_icache(base as usize, size) };
        let ok = unsafe { mprotect(base.cast(), size, PROT_READ | PROT_EXEC) } == 0;
        ok.then_some((region, base.wrapping_add(offset) as usize))
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.0 as *mut u8
    }
    pub fn leak(self) -> usize {
        core::mem::ManuallyDrop::new(self).0
    }
}
impl Drop for MappedRegion {
    fn drop(&mut self) {
        unsafe { crate::sys!(SYS_MUNMAP, self.0, self.1) };
    }
}

pub fn read(fd: i32, buf: &mut [u8]) -> usize {
    let (p, n) = (buf.as_mut_ptr(), buf.len());
    loop {
        let k = unsafe { crate::sys!(SYS_READ, fd, p, n) };
        match k {
            k if k > 0 => return k as usize,
            k if k == -EINTR => continue,
            _ => return 0,
        }
    }
}

// Most maps records fit in the stack window; long paths and map_files spill here.
#[derive(Default)]
pub struct LongPath(Option<MappedRegion>);
impl LongPath {
    pub fn get(&mut self) -> Option<&mut Path> {
        if self.0.is_none() {
            self.0 = Some(MappedRegion::writable(size_of::<Path>()).ok()?);
        }
        // Private anonymous storage, borrowed only until the next mutable access.
        unsafe { self.0.as_ref()?.as_ptr().cast::<Path>().as_mut() }
    }
}

/// Decoded `[dev, ino, nlink, mode, uid, size]` from target `struct stat`.
pub fn stat_at(fd: i32, path: &CStr, flags: i32) -> Result<[u64; 6], i32> {
    let fl = if fd >= 0 && path.is_empty() {
        flags | AT_EMPTY_PATH
    } else {
        flags
    };
    let mut st = [0; STAT_WORDS];
    let rc = unsafe { crate::sys!(SYS_NEWFSTATAT, fd, path.as_ptr(), st.as_mut_ptr(), fl) };
    (rc == 0)
        .then(|| super::os::decode_stat(&st))
        .ok_or(rc as i32)
}
pub fn stat(fd: i32, path: &CStr) -> Option<[u64; 6]> {
    stat_at(fd, path, 0).ok()
}
pub fn id(path: &CStr) -> Option<Id> {
    // QEMU user mode redirects open of /proc/self/exe to the guest; O_PATH needs no read access.
    let st = if path == EXE {
        stat(OwnedFd::open(path, O_PATH)?.as_raw(), c"")?
    } else {
        stat(AT_FDCWD as i32, path)?
    };
    Some(stat_id(&st))
}
pub fn stat_id(&[d, ino, ..]: &[u64; 6]) -> Id {
    let maj = (d >> 8 & 0xfff) | (d >> 32 & 0xfffff000);
    [ino, maj, (d & 0xff) | (d >> 12 & 0xffffff00)]
}
fn map_ro(fd: &OwnedFd, min: usize, max: usize, err: i32) -> Result<MappedRegion, i32> {
    let len = stat(fd.as_raw(), c"").ok_or(err)?[5] as usize;
    return_if!(!(min..=max).contains(&len), Err(err));
    MappedRegion::map_fresh(len, PROT_READ, MAP_PRIVATE, Some(fd), 0).map_err(|_| -ENOMEM)
}
pub(crate) fn with_ro_file<R>(path: &CStr, min: usize, run: impl FnOnce(&[u8]) -> R) -> Option<R> {
    // The private view outlives the file but not its mapping.
    let map = map_ro(&OwnedFd::open(path, 0)?, min, isize::MAX as usize, -EINVAL).ok()?;
    return_if!(map.0 == 0, None);
    let bytes = unsafe { core::slice::from_raw_parts(map.as_ptr(), map.1) };
    Some(run(bytes))
}
/// Allocate a private zero-filled anonymous page-aligned buffer for the scope of `visit`.
pub fn with_anon<R>(len: usize, visit: impl FnOnce(&mut [u8]) -> R) -> Res<R> {
    MappedRegion::init_anon(len, visit).map(|(_, res)| res)
}
/// Pin fd, check shrink/grow/write seals before stat, and map a sealed memfd read-only for `visit`.
pub fn with_sealed_map<R>(fd: i32, max: usize, visit: impl FnOnce(&[u8]) -> R) -> Res<R> {
    let err = -ENOSYS as i32;
    let dup = fcntl(fd, F_DUPFD_CLOEXEC as usize, 0) as i32;
    let pin = (dup >= 0).then_some(OwnedFd(dup)).ok_or(err)?;
    let sealed = fcntl(pin.as_raw(), F_GET_SEALS as usize, 0) & 15 == 15;
    return_if!(!sealed, Err(err));
    let mem = map_ro(&pin, 1, max, err)?;
    // SAFETY: `pin` is sealed against shrink/grow/write before stat, so [0..len) is immutable.
    let bytes = unsafe { core::slice::from_raw_parts(mem.as_ptr(), mem.1) };
    Ok(visit(bytes))
}

/// Return `(base, bytes)` for the immutable kernel-mapped vDSO ELF64 image.
pub(crate) fn vdso_image() -> Option<(usize, &'static [u8])> {
    let base = crate::sys::os::getauxval(AT_SYSINFO_EHDR);
    return_if!(base == 0, None);
    let at64 = |buf: &[u8], off| Some(usize::from_le_bytes(*buf.get(off..)?.first_chunk()?));
    // SAFETY: `base` comes solely from kernel `getauxval(AT_SYSINFO_EHDR)`, pointing to the
    // immutable kernel-mapped vDSO ELF64 header, program table, and initial PT_LOAD segment.
    let view = |addr, len| unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
    let hdr = view(base, 64);
    return_if!(!hdr.starts_with(b"\x7fELF") || hdr[54..56] != [56, 0], None);
    let ph_len = u16::from_le_bytes([hdr[56], hdr[57]]) as usize * 56;
    let ph_raw = view(base.wrapping_add(at64(hdr, 32)?), ph_len);
    let phdrs = ph_raw.as_chunks::<56>().0;
    let is_load = |ph: &&[u8; 56]| ph[..4] == 1u32.to_le_bytes() && at64(*ph, 8) == Some(0);
    Some((base, view(base, at64(phdrs.iter().find(is_load)?, 32)?)))
}

#[cfg(test)]
#[test]
fn lookup_failures_preserve_errno() {
    let missing = c"/proc/self/exe/missing";
    errno_slot().set(123);
    assert_eq!(id(missing), None);
    assert_eq!(with_ro_file(missing, 64, |_| 1usize), None);
    assert_eq!(errno(), 123);
}
