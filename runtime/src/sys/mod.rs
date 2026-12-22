// SPDX-License-Identifier: MIT
//! Platform calls and raw views of preallocated shared storage.
mod atomic;
mod bpf;
extern "C" {
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    pub(crate) fn errno() -> *const i32;
}
pub(crate) mod helpers;
pub(crate) mod lock;
pub(crate) mod platform;
pub(crate) use atomic::*;
pub(crate) use bpf::*;

// Helper memory transfers and procfs lookups must return kernel errors
// directly, including on the first call from a host callback.
#[cfg(target_os = "linux")]
#[inline(always)]
pub(crate) unsafe fn raw(nr: usize, [a, b, c, d, e, f]: [usize; 6]) -> isize {
    // build.rs rejects unsupported targets before compiling this module.
    let rc: isize;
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
    rc
}
#[cfg(not(target_os = "linux"))]
pub(crate) fn bloom_seed() -> u32 {
    extern "C" {
        fn arc4random() -> u32;
    }
    unsafe { arc4random() }
}

// Keep raw syscall numbers and registers out of other Linux targets.
#[cfg(target_os = "linux")]
pub(crate) fn bloom_seed() -> u32 {
    let mut seed = 0u32;
    unsafe {
        const GRND_NONBLOCK: usize = 1;
        let nr = if crate::sys::helpers::X86 { 318 } else { 278 };
        let rc = raw(nr, [&raw mut seed as usize, 4, GRND_NONBLOCK, 0, 0, 0]);
        return_if!(rc == 4, seed);
    }
    // Reuse the clock, sequence and stack mix when nonblocking entropy is unavailable.
    crate::prog::helpers::algorithms::seed(seed.into(), &raw mut seed as usize as u64) as u32
}

// Linux UAPI errno values returned through the C ABI, never host errno.
pub const EPERM: i64 = 1;
pub const ENOENT: i64 = 2;
pub const E2BIG: i64 = 7;
pub const EBADF: i32 = 9;
pub const EAGAIN: i64 = 11;
pub const ENOMEM: i64 = 12;
pub const EBUSY: i64 = 16;
pub const ECANCELED: i32 = if cfg!(target_os = "macos") { 89 } else { 125 };
pub const ENAMETOOLONG: i32 = if cfg!(target_os = "macos") { 63 } else { 36 };
pub const EEXIST: i64 = 17;
pub const EINVAL: i64 = 22;
pub const ENOSPC: i64 = 28;
pub const ENOTSUP: i64 = if cfg!(target_os = "macos") { 45 } else { 95 };
pub const EOPNOTSUPP: i64 = if cfg!(target_os = "macos") { 102 } else { 95 };

pub(crate) mod shm;
pub(crate) mod tail;
pub(crate) mod task;
