// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;

#[no_mangle]
unsafe extern "C" fn rocprofiler_configure(version: u32, _: Args, _: u32, client: Ptr) -> Ptr {
    extern "C" {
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
        update_session(DETACH, &[]);
    }
    return_if!(
        !env(c"BPFTIME_ROCM_ATTACH", |v| v == Some(b"1")),
        null_mut()
    );
    unsafe { configure_rocm_profiler(version, client, init, fini) }
}
