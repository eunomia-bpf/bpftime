// SPDX-License-Identifier: MIT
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
