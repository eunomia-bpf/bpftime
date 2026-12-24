// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// Rust stable has no extern thread_local. Match attach_callback.h's initial-exec
// accesses so the first callback never needs a dynamic TLS allocation.
#[macro_export]
macro_rules! tls {
    ($name:literal, $ty:ty) => {{
        let ptr: *mut $ty;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        core::arch::asm!("mov {p}, qword ptr fs:0", concat!("add {p}, qword ptr [rip + ", $name, "@gottpoff]"),
            p=out(reg) ptr, options(nostack, readonly));
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        core::arch::asm!(concat!("adrp {p}, :gottprel:",$name),
            concat!("ldr {p}, [{p}, #:gottprel_lo12:",$name,"]"),
            "mrs {t}, tpidr_el0", "add {p}, {p}, {t}", p=out(reg) ptr, t=out(reg) _, options(nostack,readonly));
        #[cfg(all(target_os = "linux", target_arch = "riscv64"))]
        core::arch::asm!(concat!("la.tls.ie {0}, ", $name), "add {0}, {0}, tp",out(reg) ptr,options(nostack,readonly));
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        core::arch::asm!(concat!("mov rdi, [rip + _", $name, "@TLVP]"), "call [rdi]",
            lateout("rax") ptr, clobber_abi("C"));
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        core::arch::asm!(concat!("adrp x0, _", $name, "@TLVPPAGE"),
            concat!("ldr x0, [x0, _", $name, "@TLVPPAGEOFF]"),
            "ldr x8, [x0]", "blr x8", lateout("x0") ptr, clobber_abi("C"));
        ptr
    }}
}

// Native clients can supply the suppression flag declared in attach_callback.h.
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".pushsection .bss",
    ".weak process_attach_callbacks_suppressed",
    "process_attach_callbacks_suppressed: .zero 1",
    ".popsection"
);
#[cfg(target_os = "macos")]
core::arch::global_asm!(
    ".zerofill __DATA,__bss,_process_attach_callbacks_suppressed,1,0",
    ".globl _process_attach_callbacks_suppressed"
);
extern "C" {
    pub static process_attach_callbacks_suppressed: core::sync::atomic::AtomicBool;
}
