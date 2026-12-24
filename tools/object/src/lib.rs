// SPDX-License-Identifier: MIT
//! Borrow program names and instructions directly from the open ELF.
#![no_std]

use core::ffi::{c_char, c_void, CStr};
use core::ptr::NonNull;

type Handle = NonNull<c_void>;
type Text = *const c_char;
extern "C" {
    fn bpf_object__open(path: Text) -> Option<Handle>;
    fn bpf_object__close(obj: Option<Handle>);
    fn bpf_object__next_program(obj: Handle, prev: Option<Handle>) -> Option<Handle>;
    fn bpf_program__name(p: Handle) -> Option<NonNull<c_char>>;
    fn bpf_program__insns(p: Handle) -> Option<NonNull<[u8; 8]>>;
    fn bpf_program__insn_cnt(p: Handle) -> usize;
}

// The C consumers only need the first or a named program. Keep the ELF
// alive until the caller has copied the borrowed instructions.
#[repr(C)]
#[derive(Default)]
pub struct Program {
    name: Text,
    insns: *const u8,
    count: usize,
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_object_open(path: Text) -> Option<Handle> {
    NonNull::new(path.cast_mut())?;
    unsafe { bpf_object__open(path) }
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_object_close(obj: Option<Handle>) {
    unsafe { bpf_object__close(obj) }
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_object_program(obj: Option<Handle>, wanted: Text) -> Program {
    // Walk the public programs directly. libbpf's named lookup sets errno on a miss.
    let lookup = |obj| unsafe {
        let mut prev = None;
        loop {
            let p = bpf_object__next_program(obj, prev)?;
            let name = bpf_program__name(p)?.as_ptr();
            let insns = bpf_program__insns(p)?.as_ptr().cast();
            let count = bpf_program__insn_cnt(p);

            if wanted.is_null() || CStr::from_ptr(name) == CStr::from_ptr(wanted) {
                return Some(Program { name, insns, count });
            }
            prev = Some(p);
        }
    };

    obj.and_then(lookup).unwrap_or_default()
}
