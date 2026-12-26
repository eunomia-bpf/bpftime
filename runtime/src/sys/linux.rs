// SPDX-License-Identifier: MIT
//! Layer-0 Linux raw syscall and OS primitives (zero upward runtime imports).
use crate::{Addr, Path};
use core::ffi::CStr;

pub type Id = [u64; 3];
pub const O_CLOEXEC: i32 = 0x80000;
pub const ENOENT: i32 = 2;
pub const EIO: i32 = 5;
pub const ENOMEM: i32 = 12;
pub const EBUSY: i32 = 16;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const ENOSPC: i32 = 28;
pub const ENOSYS: i64 = 38;
pub const EOPNOTSUPP: i32 = 95;
pub const EXE: &CStr = c"/proc/self/exe";

pub use super::os::{getenv, getpagesize, getpid, sysconf};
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
pub fn pid() -> i32 {
    unsafe { crate::linux!(39, 172, 0, 0, 0, 0, 0, 0) as i32 }
}
pub fn euid() -> u32 {
    unsafe { crate::linux!(107, 175, 0, 0, 0, 0, 0, 0) as u32 }
}
pub fn tid() -> i32 {
    unsafe { crate::linux!(186, 178, 0, 0, 0, 0, 0, 0) as i32 }
}
pub fn nofile_limit() -> Option<usize> {
    let mut lim = [0usize; 2];
    (unsafe { crate::linux!(97, 163, 7, lim.as_mut_ptr(), 0, 0, 0, 0) } == 0).then_some(lim[0])
}
/// Raw `process_vm_readv`/`writev` keeps faults out of host errno.
/// # Safety
/// Local iovecs must be valid for the direction of transfer.
pub(crate) unsafe fn vm_io(pid: i32, loc: &[[usize; 2]], rem: [usize; 2], wr: bool) -> usize {
    let nr = usize::from(wr)
        + if cfg!(target_arch = "x86_64") {
            310
        } else {
            270
        };
    let (lp, rp) = (loc.as_ptr() as usize, rem.as_ptr() as usize);
    unsafe { raw(nr, [pid as usize, lp, loc.len(), rp, 1, 0]) }.max(0) as usize
}
pub fn vm_read(pid: i32, addr: u64, buf: &mut [u8]) -> bool {
    let (p, n) = (buf.as_mut_ptr() as usize, buf.len());
    unsafe { vm_io(pid, &[[p, n]], [addr as usize, n], false) == n }
}
/// Change protections without writing the host thread's errno.
/// # Safety
/// The caller owns the page-aligned range and must restore host permissions
/// before giving up exclusive access to the code being patched.
pub unsafe fn mprotect(addr: Addr, len: usize, prot: i32) -> i32 {
    unsafe { crate::linux!(10, 226, addr, len, prot, 0, 0, 0) as i32 }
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
/// `arg` must satisfy the kernel ABI for `req` (including valid pointee memory
/// if `req` treats `arg` as a pointer).
pub unsafe fn ioctl_arg(fd: i32, req: usize, arg: usize) -> i32 {
    unsafe { crate::linux!(16, 29, fd, req, arg, 0, 0, 0) as i32 }
}

/// # Safety
/// `attr` must contain a valid `perf_event_attr` whose `size` field
/// (zero meaning `PERF_ATTR_SIZE_VER0`, 64 bytes) fits within the slice.
pub unsafe fn perf_event_open(attr: &[u64], p: i32, c: i32, g: i32, f: usize) -> isize {
    return_if!(attr.is_empty(), -EINVAL as isize);
    let sz = (attr[0] >> 32) as usize;
    return_if!(
        if sz == 0 { 64 } else { sz } > size_of_val(attr),
        -EINVAL as isize
    );
    unsafe { crate::linux!(298, 241, attr.as_ptr(), p, c, g, f, 0) }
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
        let (p, f) = (path.as_ptr(), flags | O_CLOEXEC);
        unsafe { Self::from_raw(crate::linux!(257, 56, -100isize, p, f, 0, 0, 0) as i32) }
    }
    pub fn entries(&self, mut visit: impl FnMut(&CStr)) {
        let mut buf = [0u8; 4096];
        let (p, cap) = (buf.as_mut_ptr(), buf.len());
        while let n @ 1.. = unsafe { crate::linux!(217, 61, self.0, p, cap, 0, 0, 0) } {
            let mut data = buf.get(..n as usize).unwrap_or_default();
            // linux_dirent64: reclen at 16, d_name at 19.
            core::iter::from_fn(|| {
                let len = u16::from_ne_bytes(data.get(16..18)?.try_into().ok()?);
                CStr::from_bytes_until_nul(data.split_off(..usize::from(len))?.get(19..)?).ok()
            })
            .for_each(&mut visit);
        }
    }
    pub fn read(&self, buf: &mut [u8]) -> usize {
        read(self.0, buf)
    }
}
impl Drop for OwnedFd {
    fn drop(&mut self) {
        unsafe { crate::linux!(3, 57, self.0, 0, 0, 0, 0, 0) };
    }
}

pub struct MappedRegion(*mut u8, usize);
// SAFETY: MappedRegion owns a mapping whose pointer dereferences remain
// caller-synchronized; munmap is thread-safe.
unsafe impl Send for MappedRegion {}
unsafe impl Sync for MappedRegion {}
impl MappedRegion {
    /// # Safety
    /// Fixed mappings must not replace live storage. Page zero is a valid trampoline.
    pub unsafe fn map(addr: usize, len: usize, prot: i32, flags: i32, fd: i32) -> Option<Self> {
        unsafe { Self::try_map(addr, len, prot, flags, fd, 0) }.ok()
    }
    /// # Safety
    /// As for [Self::map], preserving the kernel error for retries.
    pub unsafe fn try_map(
        at: usize,
        n: usize,
        p: i32,
        m: i32,
        fd: i32,
        o: usize,
    ) -> Result<Self, i32> {
        let r = unsafe { crate::linux!(9, 222, at, n, p, m, fd, o) };
        return_if!(r < 0, Err(r as i32));
        Ok(Self(r as *mut u8, n))
    }
    pub fn writable(len: usize) -> Result<Self, i32> {
        let m = unsafe { Self::map(0, len, 3, 0x22, -1) };
        m.filter(|m| !m.0.is_null()).ok_or(-ENOMEM)
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.0
    }
    pub fn leak(self) -> usize {
        core::mem::ManuallyDrop::new(self).0 as usize
    }
    /// # Safety
    /// Non-null `*ptr` with `*len` must come from `leak` and be reclaimed once.
    pub unsafe fn take(ptr: &mut Addr, len: &mut usize) -> Option<Self> {
        let p = core::mem::replace(ptr, core::ptr::null_mut());
        let n = core::mem::replace(len, 0);
        (!p.is_null()).then_some(Self(p.cast(), n))
    }
}
impl Drop for MappedRegion {
    fn drop(&mut self) {
        unsafe { crate::linux!(11, 215, self.0, self.1, 0, 0, 0, 0) };
    }
}
pub fn read(fd: i32, buf: &mut [u8]) -> usize {
    let (p, n) = (buf.as_mut_ptr(), buf.len());
    loop {
        match unsafe { crate::linux!(0, 63, fd, p, n, 0, 0, 0) } {
            k if k > 0 => return k as usize,
            -4 => continue, // EINTR
            _ => return 0,
        }
    }
}
pub fn readlink_exe(buf: &mut [u8]) -> usize {
    let (p, dst, n) = (EXE.as_ptr(), buf.as_mut_ptr(), buf.len());
    unsafe { crate::linux!(267, 78, -100isize, p, dst, n, 0, 0) }.max(0) as usize
}

// Most maps records fit in the stack window. Only long paths and map_files
// resolution need a separate mapping.
#[derive(Default)]
pub struct LongPath(Option<MappedRegion>);
impl LongPath {
    pub fn get(&mut self) -> Option<&mut Path> {
        if self.0.is_none() {
            self.0 = MappedRegion::writable(size_of::<Path>()).ok();
        }
        // Private anonymous storage, borrowed only until the next mutable access.
        unsafe { self.0.as_ref()?.as_ptr().cast::<Path>().as_mut() }
    }
}

// LP64 newfstatat: dev, ino and size are at byte offsets 0, 8 and 48.
pub fn stat(fd: i32, path: &CStr) -> Option<[u64; 18]> {
    let (mut st, f) = ([0u64; 18], if fd >= 0 { 0x1000 } else { 0 }); // AT_EMPTY_PATH
    let rc = unsafe { crate::linux!(262, 79, fd, path.as_ptr(), st.as_mut_ptr(), f, 0, 0) };
    (rc == 0).then_some(st)
}
pub fn id(path: &CStr) -> Option<Id> {
    // QEMU user mode redirects open of /proc/self/exe to the guest, but a
    // pathname stat can identify the emulator. O_PATH needs no read access.
    let st = if path == EXE {
        stat(OwnedFd::open(path, 0x200000)?.as_raw(), c"")? // O_PATH
    } else {
        stat(-100, path)?
    };
    Some(stat_id(&st))
}
pub fn stat_id(&[d, ino, ..]: &[u64; 18]) -> Id {
    let major = (d >> 8 & 0xfff) | (d >> 32 & 0xfffff000);
    [ino, major, (d & 0xff) | (d >> 12 & 0xffffff00)]
}
pub fn symbol(path: &CStr, base: usize, name: &CStr) -> Option<usize> {
    // The private view outlives the file but not its mapping.
    let fd = OwnedFd::open(path, 0)?;
    let len = stat(fd.as_raw(), c"")?[6] as usize;
    return_if!(!(64..=isize::MAX as usize).contains(&len), None);
    let map = unsafe { MappedRegion::map(0, len, 1, 2, fd.as_raw()) }?;
    drop(fd);
    let ptr = core::ptr::NonNull::new(map.as_ptr())?;
    let bytes = unsafe { core::slice::from_raw_parts(ptr.as_ptr(), len) };
    let bias = if bytes.get(16) == Some(&2) { 0 } else { base };
    bias.checked_add(crate::elf::lookup(bytes, name.to_bytes_with_nul(), false)?)
}

// Resolve Linux vDSO entry points from the kernel's native ELF64 image.
pub(crate) fn vdso() -> [usize; 2] {
    use crate::elf::{program, word};
    let base = crate::sys::os::getauxval(33) as *const u8; // AT_SYSINFO_EHDR
    return_if!(base.is_null(), [0, 0]);
    // SAFETY: `base` comes solely from kernel `getauxval(AT_SYSINFO_EHDR)`, which
    // points to the immutable kernel-mapped vDSO ELF64 image and its program table.
    let headers = unsafe {
        let h: &[u8; 64] = &*base.cast();
        core::slice::from_raw_parts(base.add(word(h, 32, 8)).cast(), word(h, 56, 2))
    };
    // The PT_LOAD covering the ELF header can already be relocated.
    // Translate virtual addresses relative to it, including symbol values.
    let mut progs = headers.iter().map(program);
    let (Some(load), Some(ph)) = (
        progs.clone().find(|p| p.kind == 1 && p.offset == 0),
        progs.find(|p| p.kind == 2),
    ) else {
        return [0, 0];
    };
    let addr = |va: usize| {
        let off = va.wrapping_sub(load.vaddr);
        (off < load.filesz).then_some(base.wrapping_add(off))
    };
    let dyn_ = unsafe {
        core::slice::from_raw_parts(base.add(ph.offset).cast::<[usize; 2]>(), ph.filesz / 16)
    };
    let [Some(hash), Some(strs), Some(syms)] =
        [4, 5, 6].map(|t| addr(dyn_.iter().find(|d| d[0] == t)?[1]))
    else {
        return [0, 0];
    };
    let syms = unsafe {
        core::slice::from_raw_parts(
            syms.cast::<[usize; 3]>(),
            hash.cast::<u32>().add(1).read() as usize,
        )
    };
    let mut out = [0; 2];
    for sym in syms {
        let name = unsafe { CStr::from_ptr(strs.add(sym[0] as u32 as usize).cast()) }.to_bytes();
        let i = match name {
            b"__vdso_clock_gettime" | b"__kernel_clock_gettime" => 0,
            b"__vdso_getcpu" | b"__kernel_getcpu" => 1,
            _ => continue,
        };
        if let Some(p) = addr(sym[1]) {
            out[i] = p as usize;
        }
    }
    out
}

pub fn getrandom(buf: &mut [u8]) -> isize {
    unsafe { crate::linux!(318, 278, buf.as_mut_ptr(), buf.len(), 0, 0, 0, 0) }
}
pub fn fcntl(fd: i32, cmd: usize, arg: isize) -> isize {
    // Restrict to scalar commands so callers cannot pass pointer-taking fcntl ops safely.
    crate::return_if!(!matches!(cmd, 1030 | 1033 | 1034), -22);
    unsafe { crate::linux!(72, 25, fd, cmd, arg, 0, 0, 0) }
}
pub fn pwrite(fd: i32, data: &[u8], off: usize) -> isize {
    unsafe { crate::linux!(18, 68, fd, data.as_ptr(), data.len(), off, 0, 0) }
}
pub fn pidfd_send_signal(fd: i32, sig: i32) -> isize {
    unsafe { crate::linux!(424, 424, fd, sig, 0, 0, 0, 0) }
}
pub fn ppoll(fd: i32, events: i16) -> isize {
    let mut p = [fd, i32::from(events)]; // struct pollfd { fd, events, revents: 0 }
    unsafe { crate::linux!(271, 73, &raw mut p, 1, [0i64; 2].as_ptr(), 0, 0, 0) }
}
pub fn memfd_create(name: &CStr, flags: usize) -> Result<OwnedFd, i32> {
    let d = unsafe { crate::linux!(319, 279, name.as_ptr(), flags, 0, 0, 0, 0) } as i32;
    unsafe { OwnedFd::from_raw(d) }.ok_or(d)
}
pub fn dup_cloexec(fd: i32) -> Result<OwnedFd, i32> {
    let d = fcntl(fd, 1030, 0) as i32; // F_DUPFD_CLOEXEC
    unsafe { OwnedFd::from_raw(d) }.ok_or(d)
}
/// Allocate a private zero-filled anonymous page-aligned buffer for the scope of `f`.
pub fn with_anon<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> Result<R, i32> {
    let mem = MappedRegion::writable(len)?;
    // SAFETY: anonymous mmap is page-aligned, zero-filled, and exclusively owned here.
    Ok(f(unsafe {
        core::slice::from_raw_parts_mut(mem.as_ptr(), len)
    }))
}
/// Check shrink/grow/write seals before stat and map a sealed memfd read-only for `f`.
pub fn with_sealed_map<R>(fd: &OwnedFd, max: usize, f: impl FnOnce(&[u8]) -> R) -> Result<R, i32> {
    crate::return_if!((fcntl(fd.as_raw(), 1034, 0) & 0x0f) != 0x0f, Err(-38)); // F_GET_SEALS
    let len = stat(fd.as_raw(), c"").ok_or(-38)?[6] as usize;
    crate::return_if!(len == 0 || len > max, Err(-38));
    let mem = unsafe { MappedRegion::map(0, len, 1, 2, fd.as_raw()) }.ok_or(-12)?;
    // SAFETY: `fd` is sealed against shrink/grow/write before stat, so [0..len) is immutable.
    Ok(f(unsafe { core::slice::from_raw_parts(mem.as_ptr(), len) }))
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
