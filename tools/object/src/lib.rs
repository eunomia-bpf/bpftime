// SPDX-License-Identifier: MIT
//! Borrow program names and instructions directly from the open ELF.
#![no_std]

use core::ffi::{c_char, c_void, CStr};
use core::ptr::null;

type Handle = *mut c_void;
extern "C" {
    fn bpf_object__open(path: *const c_char) -> Handle;
    fn bpf_object__close(obj: Handle);
    fn bpf_object__next_program(obj: Handle, prev: *const c_void) -> Handle;
    fn bpf_program__name(p: Handle) -> *const c_char;
    fn bpf_program__insns(p: Handle) -> *const u8;
    fn bpf_program__insn_cnt(p: Handle) -> usize;
}

pub struct Object(Handle);

#[allow(unsafe_code)]
impl Object {
    pub fn open(path: &CStr) -> Option<Self> {
        let obj = unsafe { bpf_object__open(path.as_ptr()) };
        (!obj.is_null()).then(|| Self(obj))
    }

    pub fn programs(&self) -> impl Iterator<Item = (&CStr, &[[u8; 8]])> {
        let mut prev = null();
        core::iter::from_fn(move || unsafe {
            let p = bpf_object__next_program(self.0, prev);
            if p.is_null() {
                return None;
            }
            prev = p;
            let name = bpf_program__name(p);
            let data = bpf_program__insns(p);
            let count = bpf_program__insn_cnt(p);
            if data.is_null() || name.is_null() || count > isize::MAX as usize / 8 {
                return None;
            }
            Some((
                CStr::from_ptr(name),
                core::slice::from_raw_parts(data.cast(), count),
            ))
        })
    }
}

#[allow(unsafe_code)]
impl Drop for Object {
    fn drop(&mut self) {
        unsafe { bpf_object__close(self.0) }
    }
}

// The C consumers only need the first or a named program. Keep the ELF
// alive until the caller has copied the borrowed instructions.
#[repr(C)]
pub struct Program {
    name: *const c_char,
    insns: *const u8,
    count: usize,
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_object_open(path: *const c_char) -> Handle {
    if path.is_null() {
        return core::ptr::null_mut();
    }
    unsafe { bpf_object__open(path) }
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_object_close(obj: Handle) {
    unsafe { bpf_object__close(obj) }
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_object_program(obj: Handle, name: *const c_char) -> Program {
    if !obj.is_null() {
        let elf = core::mem::ManuallyDrop::new(Object(obj));
        for (label, code) in elf.programs() {
            if name.is_null() || label == unsafe { CStr::from_ptr(name) } {
                return Program {
                    name: label.as_ptr(),
                    insns: code.as_ptr().cast(),
                    count: code.len(),
                };
            }
        }
    }
    Program {
        name: null(),
        insns: null(),
        count: 0,
    }
}
