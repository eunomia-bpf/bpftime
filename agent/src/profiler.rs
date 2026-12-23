// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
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
            start_preload()
        }
        matches!(state(), READY | UPDATING)
    }
    extern "C" fn fini() {
        unsafe {
            update_session(DETACH, null());
        }
    }
    return_if!(
        unsafe { bytes(getenv(c"BPFTIME_ROCM_ATTACH".as_ptr())) } != b"1",
        null_mut()
    );
    unsafe { configure_rocm_profiler(version, client, init, fini) }
}
