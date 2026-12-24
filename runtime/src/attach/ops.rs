// SPDX-License-Identifier: MIT
//! Shared C layout for backends built separately from the runtime.
type Ptr = *mut core::ffi::c_void;
type Name = *const core::ffi::c_char;
pub type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
pub type Register = unsafe extern "C" fn(Ptr, u32, Name, Ptr) -> i32;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Ops {
    pub attach: Option<unsafe extern "C" fn(Ptr, Run, Ptr, Ptr, i32) -> i32>,
    pub detach: Option<unsafe extern "C" fn(Ptr, i32) -> i32>,
    pub parse: Option<unsafe extern "C" fn(Ptr, Name, *mut Ptr) -> i32>,
    pub free: Option<unsafe extern "C" fn(Ptr)>,
    pub mapped: Option<unsafe extern "C" fn(Ptr, Name) -> bool>,
    pub destroy: Option<unsafe extern "C" fn(Ptr)>,
    pub signal: bool,
    pub helpers: Option<unsafe extern "C" fn(Ptr, Register, Ptr) -> i32>,
    pub stack: Option<unsafe extern "C" fn(Ptr, *mut u64, usize) -> i32>,
}
