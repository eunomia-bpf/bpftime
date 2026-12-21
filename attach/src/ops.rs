// SPDX-License-Identifier: MIT
type Run = unsafe extern "C" fn(Addr, Addr, usize, *mut u64) -> i32;
include!("helpers.rs");

// runtime/include/bpftime_attach_ops.h
#[repr(C)]
struct Ops {
    attach: unsafe extern "C" fn(Addr, Run, Addr, Addr, i32) -> i32,
    detach: unsafe extern "C" fn(Addr, i32) -> i32,
    parse: unsafe extern "C" fn(Addr, Str, *mut Addr) -> i32,
    free: unsafe extern "C" fn(Addr),
    mapped: Option<unsafe extern "C" fn(Addr, Str) -> bool>,
    destroy: unsafe extern "C" fn(Addr),
    signal: bool,
    helpers: Option<unsafe extern "C" fn(Addr, Register, Addr) -> i32>,
    stack: Option<unsafe extern "C" fn(Addr, *mut u64, usize) -> i32>,
}

extern "C" {
    fn bpftime_register_backend(ctx: Addr, ids: *const i32, n: usize, ops: &Ops, obj: Addr) -> i32;
}
extern "C" fn release(_: Addr) {}
impl Ops {
    unsafe fn register(&self, ctx: Addr, ids: &[i32], obj: Addr) -> i32 {
        bpftime_register_backend(ctx, ids.as_ptr(), ids.len(), self, obj)
    }
}
