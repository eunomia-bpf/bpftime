// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use bpftime_runtime::bpftime_callback_state;
static CALLS: AtomicU32 = AtomicU32::new(0);

macro_rules! wrap {
    ($wrapper:ident, $real:ident, ($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        #[no_mangle]
        unsafe extern "C" fn $wrapper($($arg: $ty),*) -> $ret {
            extern "C" { fn $real($($arg: $ty),*) -> $ret; }
            let state = bpftime_callback_state();
            if !state.is_null() && unsafe { (*state).signal_depth.load(Relaxed) != 0 } {
                CALLS.fetch_add(1, SeqCst);
            }
            unsafe { $real($($arg),*) }
        }
    };
}
wrap!(__wrap_malloc, __real_malloc, (n: usize) -> Ptr);
wrap!(__wrap_calloc, __real_calloc, (n: usize, size: usize) -> Ptr);
wrap!(__wrap_realloc, __real_realloc, (p: Ptr, n: usize) -> Ptr);
wrap!(__wrap_free, __real_free, (p: Ptr) -> ());
wrap!(__wrap_pthread_mutex_lock, __real_pthread_mutex_lock, (p: Ptr) -> i32);
wrap!(__wrap___tls_get_addr, __real___tls_get_addr, (p: Ptr) -> Ptr);

#[no_mangle]
unsafe extern "C" fn audit_calls(control: bool) -> u32 {
    if control {
        extern "C" {
            fn malloc(n: usize) -> Ptr;
            fn free(p: Ptr);
        }
        let state = bpftime_callback_state();
        bpftime_runtime::return_if!(state.is_null(), 0);
        let depth = unsafe { &(*state).signal_depth };
        depth.fetch_add(1, Relaxed);
        compiler_fence(SeqCst);
        let p = core::hint::black_box(unsafe { malloc(32) });
        compiler_fence(SeqCst);
        depth.fetch_sub(1, Relaxed);
        unsafe { free(p) };
    }
    CALLS.swap(0, SeqCst)
}
