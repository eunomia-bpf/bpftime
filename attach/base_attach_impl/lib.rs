// SPDX-License-Identifier: MIT
#![no_std]
#[cfg(target_os = "linux")]
pub use bpftime_attach_common::linux;
pub use bpftime_attach_common::tls;
mod callback;
mod ops;
use bpftime_runtime::bpftime_callback_state;
pub use callback::{enter, process_attach_callbacks_suppressed};
pub use ops::{register_helpers, release, Helper};
#[allow(unsafe_code)]
mod suppression {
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
}
/// # Safety
/// Restore the previous value when leaving the loader scope.
#[allow(unsafe_code)]
pub unsafe fn suppress_callbacks(value: bool) -> bool {
    let state = bpftime_callback_state();
    state.is_null() || unsafe { (&raw mut (*state).suppressed).replace(value) }
}
