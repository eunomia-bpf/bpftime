// SPDX-License-Identifier: MIT
#![no_std]
use core::sync::atomic::AtomicBool;
type Ptr = *mut core::ffi::c_void;
#[cfg(target_os = "linux")]
#[path = "../src/sys.rs"]
pub mod linux;
include!("../src/callback.rs");
extern "C" {
    pub static process_attach_callbacks_suppressed: AtomicBool;
    fn bpftime_set_hooks(kind: i32, hooks: *const Ptr);
}

// Native clients can supply the inline storage from attach_callback.h.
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
macro_rules! slot {
    ($name:literal,$n:literal) => {
        #[cfg(target_os = "linux")]
        core::arch::global_asm!(
            ".pushsection .tbss,\"awT\",%nobits",
            ".balign 8",
            concat!(".weak ", $name),
            concat!($name, ": .zero ", $n),
            ".popsection"
        );
        #[cfg(target_os = "macos")]
        core::arch::global_asm!(
            concat!(".tbss _", $name, "$init, ", $n, ", 3"),
            ".section __DATA,__thread_vars,thread_local_variables",
            ".p2align 3",
            concat!(".globl _", $name),
            concat!("_", $name, ": .quad __tlv_bootstrap, 0, _", $name, "$init"),
            ".text"
        );
    };
}
slot!("current_thread_attach_callbacks_suppressed", 1);
slot!("current_thread_attach_callback_depth", 4);
slot!("current_thread_attach_event_generation", 8);
slot!("current_thread_attach_func_ip", 8);
slot!("curr_thread_override_return_callback", 16);

unsafe extern "C" fn active() -> bool {
    *tls!("current_thread_attach_callback_depth", u32) != 0
}
unsafe extern "C" fn generation() -> u64 {
    *tls!("current_thread_attach_event_generation", u64)
}
unsafe extern "C" fn ip(signal: *mut bool) -> u64 {
    *signal = false;
    #[cfg(target_os = "linux")]
    {
        *signal = !(*tls!("trap_slot", Ptr)).is_null() && active();
    }
    *tls!("current_thread_attach_func_ip", u64)
}
unsafe extern "C" fn set(ctx: u64, value: u64) -> u64 {
    let slot = tls!("curr_thread_override_return_callback", Override);
    let Some(f) = (*slot).set else {
        return -22i64 as u64;
    };
    f((*slot).data, ctx, value);
    0
}
/// # Safety
/// Install under the session lock before publishing any callbacks.
pub unsafe fn install_callbacks() {
    static mut HOOKS: [Ptr; 4] = [active as Ptr, generation as Ptr, ip as Ptr, set as Ptr];
    bpftime_set_hooks(3, (&raw const HOOKS).cast());
}
#[cfg(target_os = "linux")]
mod trap {
    use super::*;
    slot!("trap_slot", 8);
    #[no_mangle]
    unsafe extern "C" fn bpftime_trap_tls(_: i32) -> *mut Ptr {
        tls!("trap_slot", Ptr)
    }
    type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
    #[repr(C)]
    struct Call(Run, Ptr, usize);
    type Replace = unsafe extern "C" fn(u64, u64);
    #[no_mangle]
    unsafe extern "C" fn bpftime_trap_invoke(
        cb: &Call,
        regs: Ptr,
        ip: u64,
        replace: Option<Replace>,
        use_result: bool,
    ) -> i32 {
        unsafe extern "C" fn set(data: Ptr, ctx: u64, value: u64) {
            (*data.cast::<Replace>())(ctx, value)
        }
        if !enter() {
            return 0;
        }
        let addr = tls!("current_thread_attach_func_ip", u64);
        let saved = addr.replace(ip);
        let slot = tls!("curr_thread_override_return_callback", Override);
        let old = slot.replace(Override {
            set: replace.map(|_| set as _),
            data: (&raw const replace).cast_mut().cast(),
        });
        let mut result = 0;
        let rc = (cb.0)(cb.1, regs, cb.2, &mut result);
        if use_result && rc >= 0 {
            super::set(0, result);
        }
        slot.write(old);
        *addr = saved;
        *tls!("current_thread_attach_callback_depth", u32) = 0;
        rc
    }
}
