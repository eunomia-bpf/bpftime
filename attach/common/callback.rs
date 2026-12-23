// SPDX-License-Identifier: MIT
include!("tls.rs");

#[allow(unused_imports)]
use bpftime_runtime::{bpftime_callback_state, Callbacks, Override};
extern "C" {
    pub static process_attach_callbacks_suppressed: core::sync::atomic::AtomicBool;
}

/// # Safety
/// Reset the thread's depth after the outermost callback returns.
#[inline]
pub unsafe fn enter() -> Option<*mut Callbacks> {
    if process_attach_callbacks_suppressed.load(core::sync::atomic::Ordering::Acquire) {
        return None;
    }
    let state = bpftime_callback_state();
    if state.is_null() || (*state).suppressed || (*state).depth != 0 {
        return None;
    }
    (*state).depth = 1;
    (*state).generation = (*state).generation.wrapping_add(1);
    Some(state)
}
