// SPDX-License-Identifier: MIT
// Return kernel errors directly without touching the host thread's errno.
#[inline(always)]
pub(super) unsafe fn raw(nr: usize, [a, b, c, d, e, f]: [usize; 6]) -> isize {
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
macro_rules! linux {
    ($x:literal, $a:literal, $($arg:expr),+) => {
        crate::linux::raw(if cfg!(target_arch="x86_64") {$x} else {$a}, [$($arg as usize),+])
    };
}

// Module scans also visit virtual paths (e.g. linux-vdso.so.1).
// Keep failed stat calls out of the host's errno during late attachment.
#[cfg(feature = "uprobe")]
#[no_mangle]
unsafe extern "C" fn __wrap_bpftime_file_id(path: super::Args, id: &mut [u64; 3]) -> bool {
    let mut st = [0u64; 18]; // LP64 newfstatat starts with st_dev and st_ino.
    let out = st.as_mut_ptr();
    if linux!(262, 79, -100isize, path, out, 0, 0, 0) != 0 {
        return false;
    }
    let dev = st[0];
    let major = (dev >> 8 & 0xfff) | (dev >> 32 & 0xfffff000);
    let minor = (dev & 0xff) | (dev >> 12 & 0xffffff00);
    *id = [st[1], major, minor];
    true
}
