// SPDX-License-Identifier: MIT
#![no_std]

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux;

#[export_name = "bpftime_perf_event_raw"]
unsafe extern "C" fn raw(nr: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let rc;
        core::arch::asm!("syscall", inlateout("rax") nr => rc, in("rdi") a,
            in("rsi") b, in("rdx") c, in("r10") d, in("r8") e, in("r9") f,
            lateout("rcx") _, lateout("r11") _);
        rc
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        let rc;
        core::arch::asm!("svc #0", in("x8") nr, inlateout("x0") a => rc,
            in("x1") b, in("x2") c, in("x3") d, in("x4") e, in("x5") f);
        rc
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        let _ = (nr, a, b, c, d, e, f);
        if cfg!(target_os = "macos") {
            -78
        } else {
            -38
        }
    }
}
#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}
