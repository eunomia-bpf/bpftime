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
            if unsafe { bpftime_callback_state().as_ref() }.is_some_and(|s| s.signal_depth != 0) {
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
        unsafe { (*state).signal_depth += 1 };
        let p = core::hint::black_box(unsafe { malloc(32) });
        unsafe { (*state).signal_depth -= 1 };
        unsafe { free(p) };
    }
    CALLS.swap(0, SeqCst)
}

#[no_mangle]
unsafe extern "C" fn bpftime_trap_arm(
    _: Ptr,
    run: unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32,
    data: Ptr,
    addr: Ptr,
    ty: i32,
) -> i32 {
    return_if!(data.is_null(), -os::EINVAL);
    static mut FIXTURE: Option<(unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32, Ptr)> =
        None;
    FIXTURE = Some((run, data));
    fn call(_: usize, buf: &mut [u8]) -> Result<u64, i32> {
        let (f, d) = some_or_return!(unsafe { FIXTURE }, Err(-os::EINVAL));
        let mut out = 0;
        let rc = unsafe { f(d, buf.as_mut_ptr().cast(), buf.len(), &mut out) };
        (rc >= 0).then_some(out).ok_or(rc)
    }
    with_attach_writer(|g| {
        BACKEND
            .attach(g, Callback::Fn(call, 0), addr as usize, ty)
            .unwrap_or_else(|e| e)
    })
    .unwrap_or(-os::EBUSY)
}

#[no_mangle]
extern "C" fn bpftime_trap_remove(_: Ptr, id: i32) -> i32 {
    with_attach_writer(|g| BACKEND.detach(g, id)).unwrap_or(-os::EBUSY)
}

#[export_name = "bpftime_trap_get_func_arg"]
unsafe extern "C" fn get_arg(_: u64, n: u64, out: u64, _: u64, _: u64) -> u64 {
    unsafe {
        (out as *mut u64).write(some_or_return!(
            signal::value(Some(n as u32)),
            -os::EINVAL as u64
        ))
    };
    0
}

#[export_name = "bpftime_trap_get_func_ret"]
unsafe extern "C" fn get_ret(_: u64, out: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe {
        (out as *mut u64).write(some_or_return!(signal::value(None), -os::EOPNOTSUPP as u64))
    };
    0
}
