// SPDX-License-Identifier: MIT

use bpftime_runtime::{bpftime_callback_state, Callbacks};
extern "C" {
    pub static process_attach_callbacks_suppressed: core::sync::atomic::AtomicBool;
}

/// # Safety
/// Reset the thread's depth after the outermost callback returns.
#[inline]
#[allow(unsafe_code)]
pub unsafe fn enter() -> Option<*mut Callbacks> {
    if unsafe { process_attach_callbacks_suppressed.load(core::sync::atomic::Ordering::Acquire) } {
        return None;
    }
    let state = bpftime_callback_state();
    if state.is_null() || unsafe { (*state).suppressed } || unsafe { (*state).depth } != 0 {
        return None;
    }
    unsafe { (*state).depth = 1 };
    unsafe { (*state).generation = (*state).generation.wrapping_add(1) };
    Some(state)
}
