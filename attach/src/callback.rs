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

#[repr(C)]
struct Override {
    set: Option<unsafe extern "C" fn(*mut core::ffi::c_void, u64, u64)>,
    data: *mut core::ffi::c_void,
}

// Shared with attach/base_attach_impl/attach_callback.h. The runtime owns the storage.
#[repr(C)]
struct Callbacks {
    override_cb: Override,
    ip: usize,
    depth: u32,
    suppressed: bool,
    generation: u64,
    signal: *mut core::ffi::c_void,
    signal_depth: u32,
    cpu_context: *const u64,
    next_callback: *mut core::ffi::c_void,
}

extern "C" {
    pub static process_attach_callbacks_suppressed: core::sync::atomic::AtomicBool;
    fn bpftime_callback_state() -> *mut Callbacks;
}

#[allow(dead_code)]
unsafe fn enter() -> Option<*mut Callbacks> {
    if process_attach_callbacks_suppressed.load(core::sync::atomic::Ordering::Acquire) {
        return None;
    }
    let state = bpftime_callback_state();
    if (*state).suppressed || (*state).depth != 0 {
        return None;
    }
    (*state).depth = 1;
    (*state).generation = (*state).generation.wrapping_add(1);
    Some(state)
}
