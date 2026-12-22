// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(target_os = "linux")]
type Ptr = *mut core::ffi::c_void;
#[cfg(target_os = "linux")]
pub use bpftime_attach_common::linux;
include!("../common/callback.rs");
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
/// # Safety
/// Restore the previous value when leaving the loader scope.
pub unsafe fn suppress_callbacks(value: bool) -> bool {
    (&raw mut (*bpftime_callback_state()).suppressed).replace(value)
}

#[cfg(target_os = "linux")]
pub mod trap {
    use super::*;
    core::arch::global_asm!(
        ".pushsection .tbss,\"awT\",%nobits",
        ".balign 8",
        "trap_slot: .zero 8",
        ".popsection"
    );
    /// # Safety
    /// Balance depth changes on the same thread.
    pub unsafe fn tls_slot(delta: i32) -> *mut Ptr {
        let state = bpftime_callback_state();
        (*state).signal_depth = (*state).signal_depth.wrapping_add_signed(delta);
        tls!("trap_slot", Ptr)
    }
    type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
    #[repr(C)]
    struct Call(Run, Ptr, usize);
    type Replace = unsafe extern "C" fn(u64, u64);
    /// # Safety
    /// Supply the live callback record and registers of the active trap.
    pub unsafe fn invoke<T>(
        cb: Ptr,
        regs: *const T,
        ip: usize,
        replace: Option<Replace>,
        use_result: bool,
    ) -> i32 {
        unsafe extern "C" fn set(data: Ptr, ctx: u64, value: u64) {
            (*data.cast::<Replace>())(ctx, value)
        }
        let Some(state) = enter() else {
            return 0;
        };
        let cb = &*cb.cast::<Call>();
        let addr = &raw mut (*state).ip;
        let saved = addr.replace(ip);
        let slot = &raw mut (*state).override_cb;
        let old = slot.replace(Override {
            set: replace.map(|_| set as _),
            data: (&raw const replace).cast_mut().cast(),
        });
        let mut result = 0;
        let rc = (cb.0)(cb.1, regs.cast_mut().cast(), cb.2, &mut result);
        if use_result && rc >= 0 {
            if let Some(f) = replace {
                f(0, result);
            }
        }
        slot.write(old);
        *addr = saved;
        (*state).depth = 0;
        rc
    }
}
