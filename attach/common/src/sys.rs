// SPDX-License-Identifier: MIT
/// Return kernel errors without touching the host thread's errno.
/// # Safety
/// Arguments and pointed-to storage must satisfy the selected syscall's ABI.
#[inline(always)]
pub unsafe fn raw(nr: usize, [a, b, c, d, e, f]: [usize; 6]) -> isize {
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

// Linux syscall numbers on x86-64 and asm-generic (arm64, riscv64).
#[macro_export]
macro_rules! linux {
    ($x:literal, $a:literal, $($arg:expr),+) => {
        $crate::sys::raw(if cfg!(target_arch="x86_64") {$x} else {$a}, [$($arg as usize),+])
    };
}

#[inline]
pub fn tid() -> i32 {
    unsafe { linux!(186, 178, 0, 0, 0, 0, 0, 0) as i32 }
}
