// SPDX-License-Identifier: MIT
use std::cell::UnsafeCell;
#[export_name = "process_attach_callbacks_suppressed"]
static SUPPRESSED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[export_name = "bpftime_callback_state"]
extern "C" fn state() -> *mut crate::Callbacks {
    std::thread_local! {
        static STATE: UnsafeCell<crate::Callbacks> = const { UnsafeCell::new(unsafe { core::mem::zeroed() }) };
    }
    STATE.with(UnsafeCell::get)
}
