// SPDX-License-Identifier: MIT
use super::*;

#[no_mangle]
unsafe extern "C" fn rocprofiler_configure(version: u32, _: Args, _: u32, client: Ptr) -> Ptr {
    extern "C" {
        fn getenv(key: Args) -> Args;
        fn configure_rocm_profiler(
            v: u32,
            client: Ptr,
            init: extern "C" fn() -> bool,
            fini: extern "C" fn(),
        ) -> Ptr;
    }
    extern "C" fn init() -> bool {
        if state() == IDLE {
            unsafe { start_preload() }
        }
        matches!(state(), READY | UPDATING)
    }
    extern "C" fn fini() {
        unsafe {
            update_session(DETACH, null());
        }
    }
    let flag = getenv(c"BPFTIME_ROCM_ATTACH".as_ptr());
    if flag.is_null() || CStr::from_ptr(flag) != c"1" {
        return null_mut();
    }
    if state() == IDLE {
        configure_logger(log_target(null()));
    }
    configure_rocm_profiler(version, client, init, fini)
}
