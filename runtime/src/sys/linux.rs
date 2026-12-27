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
pub unsafe fn raw(nr: usize, [a, b, c, d, e, f]: [usize; 6]) -> isize {
    let rc: isize;
    unsafe {
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("syscall", inlateout("rax") nr => rc, in("rdi") a,
            in("rsi") b, in("rdx") c, in("r10") d, in("r8") e, in("r9") f,
            lateout("rcx") _, lateout("r11") _);
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("svc #0", in("x8") nr, inlateout("x0") a => rc,
            in("x1") b, in("x2") c, in("x3") d, in("x4") e, in("x5") f);
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("ecall", in("a7") nr, inlateout("a0") a => rc,
            in("a1") b, in("a2") c, in("a3") d, in("a4") e, in("a5") f);
    }
    rc
}

macro_rules! raw_fn {
    () => {};
    ($(#[$m:meta])* pub fn $n:ident($($a:ident: $t:ty),*) -> $r:ty => $s:ident($($e:expr),*); $($x:tt)*) => {
        $(#[$m])* pub fn $n($($a: $t),*) -> $r { unsafe { crate::sys!($s $(,$e)*) as $r } }
        raw_fn!($($x)*);
    };
    ($(#[$m:meta])* pub unsafe fn $n:ident($($a:ident: $t:ty),*) -> $r:ty => $s:ident($($e:expr),*); $($x:tt)*) => {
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
    /// `[p, p + len)` must be a live mapping owned by the caller.
    pub unsafe fn munmap(p: *mut u8, len: usize) -> i32 => SYS_MUNMAP(p, len);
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
    pub fn readlink(path: &CStr, buf: &mut [u8]) -> isize => SYS_READLINKAT(AT_FDCWD, path.as_ptr(), buf.as_mut_ptr(), buf.len());
}
pub fn readlink_exe(buf: &mut [u8]) -> usize {
    readlink(EXE, buf).max(0) as usize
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
    let nr = [SYS_PROCESS_VM_READV, SYS_PROCESS_VM_WRITEV][usize::from(wr)];
    let (lp, rp) = (loc.as_ptr() as usize, rem.as_ptr() as usize);
    unsafe { raw(nr as usize, [pid as usize, lp, loc.len(), rp, 1, 0]) }.max(0) as usize
}
pub fn vm_read(pid: i32, addr: u64, buf: &mut [u8]) -> bool {
    let (p, n) = (buf.as_mut_ptr() as usize, buf.len());
    unsafe { vm_io(pid, &[[p, n]], [addr as usize, n], false) == n }
}
pub fn fcntl(fd: i32, cmd: usize, arg: isize) -> isize {
    // Restrict to scalar commands so callers cannot pass pointer-taking fcntl ops safely.
    let ok = [F_DUPFD_CLOEXEC, F_ADD_SEALS, F_GET_SEALS].map(|c| c as usize);
    return_if!(!ok.contains(&cmd), -EINVAL as isize);
    unsafe { crate::sys!(SYS_FCNTL, fd, cmd, arg) }
}
pub fn ppoll(fd: i32, events: i16) -> isize {
    let mut p = [fd, i32::from(events)]; // struct pollfd { fd, events, revents: 0 }
    unsafe { crate::sys!(SYS_PPOLL, &raw mut p, 1, [0i64; 2].as_ptr()) }
}
pub fn memfd_create(name: &CStr, flags: usize) -> Result<OwnedFd, i32> {
    let d = unsafe { crate::sys!(SYS_MEMFD_CREATE, name.as_ptr(), flags) } as i32;
    unsafe { OwnedFd::from_raw(d) }.ok_or(d)
}

unsafe extern "C" {
    pub fn raise(sig: i32) -> i32;
    pub fn sigaction(s: i32, a: *const core::ffi::c_void, o: *mut core::ffi::c_void) -> i32;
    #[cfg(target_arch = "aarch64")]
    fn __clear_cache(begin: usize, end: usize);
    #[cfg(target_arch = "riscv64")]
    fn __riscv_flush_icache(start: usize, end: usize, flags: usize) -> i32;
}

/// # Safety
/// `attr` must contain a valid `perf_event_attr` whose `size` field (0 = 64) fits in `attr`.
pub unsafe fn perf_event_open(attr: &[u64], p: i32, c: i32, g: i32, f: usize) -> isize {
    let sz = (attr.first().copied().unwrap_or(0) >> 32) as usize;
    let bad = attr.is_empty() || if sz == 0 { 64 } else { sz } > size_of_val(attr);
    return_if!(bad, -EINVAL as isize);
    unsafe { crate::sys!(SYS_PERF_EVENT_OPEN, attr.as_ptr(), p, c, g, f) }
}
/// RISC-V needs the Linux all-hart flush; generic `__clear_cache` can be a no-op.
/// # Safety
/// `[addr, addr + len)` must be a valid, mapped instruction range.
pub unsafe fn flush_icache(_a: usize, _n: usize) {
    #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
    if let Some(end) = _a.checked_add(_n) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            __clear_cache(_a, end)
        };
        #[cfg(target_arch = "riscv64")]
        unsafe {
            __riscv_flush_icache(_a, end, 0)
        };
    }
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
        unsafe { Self::from_raw(fd as i32) }
    }
    pub fn entries(&self, mut visit: impl FnMut(&CStr)) {
        let (mut buf, ro, no) = ([0u8; 4096], DIRENT64_RECLEN_OFF, DIRENT64_NAME_OFF);
        let p = buf.as_mut_ptr();
        while let n @ 1.. = unsafe { crate::sys!(SYS_GETDENTS64, self.0, p, 4096) } {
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
    /// # Safety
    /// Fixed mappings must not replace live storage. Page zero is a valid trampoline.
    pub unsafe fn map(addr: usize, len: usize, prot: i32, flags: i32, fd: i32) -> Option<Self> {
        unsafe { Self::try_map(addr, len, prot, flags, fd, 0) }.ok()
    }
    /// # Safety
    /// As for [Self::map], preserving the kernel error for retries.
    pub unsafe fn try_map(a: usize, n: usize, p: i32, m: i32, d: i32, o: usize) -> Res<Self> {
        let r = unsafe { crate::sys!(SYS_MMAP, a, n, p, m, d, o) };
        (r >= 0).then_some(Self(r as usize, n)).ok_or(r as i32)
    }
    pub fn writable(len: usize) -> Result<Self, i32> {
        let (p, m) = (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS);
        let r = unsafe { Self::map(0, len, p, m, -1) };
        r.filter(|m| m.0 != 0).ok_or(-ENOMEM)
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.0 as *mut u8
    }
    pub fn leak(self) -> usize {
        core::mem::ManuallyDrop::new(self).0
    }
    /// # Safety
    /// Non-null `*ptr` with `*len` must come from `leak` and be reclaimed once.
    pub unsafe fn take(ptr: &mut Addr, len: &mut usize) -> Option<Self> {
        let p = core::mem::replace(ptr, core::ptr::null_mut()) as usize;
        let n = core::mem::replace(len, 0);
        (p != 0).then_some(Self(p, n))
    }
}
impl Drop for MappedRegion {
    fn drop(&mut self) {
        unsafe { munmap(self.0 as *mut u8, self.1) };
    }
}

pub fn read(fd: i32, buf: &mut [u8]) -> usize {
    let (p, n) = (buf.as_mut_ptr(), buf.len());
    loop {
        match unsafe { crate::sys!(SYS_READ, fd, p, n) } {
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
    let f = flags | [0, AT_EMPTY_PATH][usize::from(fd >= 0 && path.is_empty())];
    let mut st = [0; STAT_WORDS];
    let rc = unsafe { crate::sys!(SYS_NEWFSTATAT, fd, path.as_ptr(), st.as_mut_ptr(), f) };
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
fn map_ro(fd: i32, min: usize, max: usize, err: i32) -> Result<MappedRegion, i32> {
    let len = stat(fd, c"").ok_or(err)?[5] as usize;
    return_if!(!(min..=max).contains(&len), Err(err));
    unsafe { MappedRegion::map(0, len, PROT_READ, MAP_PRIVATE, fd) }.ok_or(-ENOMEM)
}
pub fn symbol(path: &CStr, base: usize, name: &CStr) -> Option<usize> {
    // The private view outlives the file but not its mapping.
    let map = map_ro(
        OwnedFd::open(path, 0)?.as_raw(),
        64,
        isize::MAX as usize,
        -EINVAL,
    )
    .ok()?;
    let bytes =
        (map.0 != 0).then(|| unsafe { core::slice::from_raw_parts(map.as_ptr(), map.1) })?;
    let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
    bias.checked_add(crate::elf::lookup(bytes, name.to_bytes_with_nul(), false)?)
}
/// Allocate a private zero-filled anonymous page-aligned buffer for the scope of `f`.
pub fn with_anon<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> Res<R> {
    let mem = MappedRegion::writable(len)?;
    // SAFETY: anonymous mmap is page-aligned, zero-filled, and exclusively owned here.
    Ok(f(unsafe {
        core::slice::from_raw_parts_mut(mem.as_ptr(), len)
    }))
}
/// Pin fd, check shrink/grow/write seals before stat, and map a sealed memfd read-only for `f`.
pub fn with_sealed_map<R>(fd: i32, max: usize, f: impl FnOnce(&[u8]) -> R) -> Res<R> {
    let err = -ENOSYS as i32;
    let d = fcntl(fd, F_DUPFD_CLOEXEC as usize, 0) as i32;
    let pin = unsafe { OwnedFd::from_raw(d) }.ok_or(err)?;
    return_if!(
        fcntl(pin.as_raw(), F_GET_SEALS as usize, 0) & 15 != 15,
        Err(err)
    );
    let mem = map_ro(pin.as_raw(), 1, max, err)?;
    // SAFETY: `pin` is sealed against shrink/grow/write before stat, so [0..len) is immutable.
    Ok(f(unsafe {
        core::slice::from_raw_parts(mem.as_ptr(), mem.1)
    }))
}

// Resolve Linux vDSO entry points from the kernel's native ELF64 image.
pub(crate) fn vdso() -> [usize; 2] {
    use crate::elf::{program, word};
    use core::slice::from_raw_parts as slice;
    let base = crate::sys::os::getauxval(AT_SYSINFO_EHDR) as *const u8;
    return_if!(base.is_null(), [0, 0]);
    // SAFETY: `base` comes solely from kernel `getauxval(AT_SYSINFO_EHDR)`, pointing
    // to the immutable kernel-mapped vDSO ELF64 image and its program/dynamic tables.
    unsafe {
        let h: &[u8; 64] = &*base.cast();
        let mut p = slice(base.add(word(h, 32, 8)).cast(), word(h, 56, 2))
            .iter()
            .map(program);
        let load = some_or_return!(p.clone().find(|p| p.kind == 1 && p.offset == 0), [0, 0]);
        let ph = some_or_return!(p.find(|p| p.kind == 2), [0, 0]);
        let addr = |va: usize| {
            let off = va.wrapping_sub(load.vaddr);
            (off < load.filesz).then_some(base.wrapping_add(off))
        };
        let dyn_ = slice(base.add(ph.offset).cast::<[usize; 2]>(), ph.filesz / 16);
        let get = |t| addr(dyn_.iter().find(|d| d[0] == t)?[1]);
        let ((hash, strs), syms) = some_or_return!(get(4).zip(get(5)).zip(get(6)), [0, 0]);
        let n = hash.cast::<u32>().add(1).read() as usize;
        let mut out = [0; 2];
        for s in slice(syms.cast::<[usize; 3]>(), n) {
            let i = match CStr::from_ptr(strs.add(s[0] as u32 as usize).cast()).to_bytes() {
                b"__vdso_clock_gettime" | b"__kernel_clock_gettime" => 0,
                b"__vdso_getcpu" | b"__kernel_getcpu" => 1,
                _ => continue,
            };
            out[i] = addr(s[1]).map_or(out[i], |p| p as usize);
        }
        out
    }
}

#[cfg(test)]
#[test]
fn lookup_failures_preserve_errno() {
    let missing = c"/proc/self/exe/missing";
    errno_slot().set(123);
    assert_eq!(id(missing), None);
    assert_eq!(symbol(missing, 0, c"missing"), None);
    assert_eq!(errno(), 123);
}
