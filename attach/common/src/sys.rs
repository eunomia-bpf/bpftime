// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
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

// Linux syscall numbers on x86-64 and asm-generic (arm64, riscv64).
#[macro_export]
macro_rules! linux {
    ($x:literal, $a:literal, $($arg:expr),+) => {
        $crate::sys::raw(if cfg!(target_arch="x86_64") {$x} else {$a}, [$($arg as usize),+])
    };
}

#[inline]
pub fn pid() -> i32 {
    unsafe { linux!(39, 172, 0, 0, 0, 0, 0, 0) as i32 }
}

#[inline]
pub fn euid() -> u32 {
    unsafe { linux!(107, 175, 0, 0, 0, 0, 0, 0) as u32 }
}

#[inline]
pub fn tid() -> i32 {
    unsafe { linux!(186, 178, 0, 0, 0, 0, 0, 0) as i32 }
}

#[inline]
pub fn nofile_limit() -> Option<usize> {
    let mut limit = [0usize; 2];
    let rc = unsafe { linux!(97, 163, 7, limit.as_mut_ptr(), 0, 0, 0, 0) };
    (rc == 0).then_some(limit[0])
}

#[inline]
pub fn vm_read(pid: i32, addr: u64, buf: &mut [u8]) -> bool {
    let len = buf.len();
    let [local, remote] = [buf.as_mut_ptr() as usize, addr as usize].map(|base| [base, len]);
    let n = unsafe { linux!(310, 270, pid, local.as_ptr(), 1, remote.as_ptr(), 1, 0) };
    n == len as isize
}

#[inline]
pub fn perf_event_open(tid: i32, attr: &[u64; 12]) -> Result<OwnedFd, i32> {
    if attr[0] >> 32 > core::mem::size_of_val(attr) as u64 {
        return Err(-EINVAL);
    }
    let fd = unsafe { linux!(298, 241, attr.as_ptr(), tid, -1isize, -1isize, 8, 0) } as i32;
    unsafe { OwnedFd::from_raw(fd) }.ok_or(fd)
}

// Both ends of the trampoline use the same ten-word C ABI.
#[macro_export]
macro_rules! syscall_entry {
    ($(#[$attr:meta])* $name:ident($call:ident) $body:block) => {
        $(#[$attr])*
        extern "C" fn $name(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64,
                            ip: i64, sp: i64, bp: i64) -> i64 {
            let $call = [nr, a, b, c, d, e, f, ip, sp, bp];
            $body
        }
    };
}

pub type Hook = Option<extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64>;

/// # Safety
/// The pointer must be null or a live syscall hook with the trampoline ABI.
#[inline]
pub unsafe fn invoke(ptr: *mut (), call: &[i64; 10]) -> i64 {
    let [nr, a, b, c, d, e, f, ip, sp, bp] = *call;
    let hook = unsafe { core::mem::transmute::<*mut (), Hook>(ptr) };
    hook.map_or(-ENOSYS, |hook| hook(nr, a, b, c, d, e, f, ip, sp, bp))
}

pub const ENOENT: i32 = 2;
pub const EIO: i32 = 5;
pub const ENOMEM: i32 = 12;
pub const EBUSY: i32 = 16;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const ENOSPC: i32 = 28;
pub const ENOSYS: i64 = 38;
pub const EOPNOTSUPP: i32 = 95;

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
}
impl Drop for OwnedFd {
    fn drop(&mut self) {
        unsafe { linux!(3, 57, self.0, 0, 0, 0, 0, 0) };
    }
}

pub struct MappedRegion(*mut u8, usize);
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
        prot: i32,
        mode: i32,
        fd: i32,
        off: usize,
    ) -> Result<Self, i32> {
        let p = unsafe { linux!(9, 222, at, n, prot, mode, fd, off) };
        return_if!(p < 0, Err(p as i32));
        Ok(Self(p as *mut u8, n))
    }
    pub fn writable(len: usize) -> Result<Self, i32> {
        unsafe { Self::map(0, len, 3, 0x22, -1) }
            .filter(|m| !m.0.is_null())
            .ok_or(-ENOMEM)
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.0
    }
    pub fn leak(self) -> usize {
        core::mem::ManuallyDrop::new(self).0 as usize
    }
}
impl Drop for MappedRegion {
    fn drop(&mut self) {
        unsafe { linux!(11, 215, self.0, self.1, 0, 0, 0, 0) };
    }
}
