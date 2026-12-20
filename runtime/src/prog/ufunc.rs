/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, eunomia-bpf.org. All rights reserved.
 */
//! Fixed-capacity ufunc dispatch table mirroring `bpftime_ufunc.hpp`/`ufunc.cpp`:
//! flat zero-initialized `.bss`, no allocation/lock/panic (raw pointers only).
use core::ffi::{c_char, c_int, c_void, CStr};
use core::ops::RangeInclusive;

pub(crate) const MAX_FUNC_NAME_LEN: usize = 64;
pub(crate) const MAX_ARGS_COUNT: usize = 6;
pub(crate) const MAX_UFUNC_FUNCS: usize = 8192 * 4;
const INT_TYPES: RangeInclusive<c_int> = 2..=9; // INT8..UINT64
const TYPE_DOUBLE: c_int = 11;
const TYPE_POINTER: c_int = 12;
const SIGNED_TYPES: &[c_int] = &[2, 4, 6, 8]; // INT8,INT16,INT32,INT64

/// Five raw pointer arguments, matching the C++ `ufunc_func` signature.
pub(crate) type UfuncFunc = Option<
    unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> *mut c_void,
>;
/// Byte-identical to the C++ `ebpf_ufunc_func_info` (field order matters).
#[repr(C)]
pub(crate) struct EbpfUfuncFuncInfo {
    pub name: [u8; MAX_FUNC_NAME_LEN],
    pub func: UfuncFunc,
    pub ret_type: c_int,
    pub arg_types: [c_int; MAX_ARGS_COUNT],
    pub num_args: c_int,
    pub id: c_int,
    pub is_attached: bool,
}
#[repr(C)]
struct ArgList {
    args: [u64; MAX_ARGS_COUNT],
}
#[repr(C)]
union ArgVal {
    uint64: u64,
    int64: i64,
    double: f64,
    ptr: *mut c_void,
}
#[repr(C)]
struct UfuncCtx {
    funcs: [EbpfUfuncFuncInfo; MAX_UFUNC_FUNCS],
    func_cnt: usize,
}
static mut TABLE: UfuncCtx = unsafe { core::mem::zeroed() };
const ZERO_ARG: ArgVal = ArgVal { uint64: 0 };

/// Raw table base; never forms a reference to the mutable static.
unsafe fn table() -> *mut EbpfUfuncFuncInfo {
    core::ptr::addr_of_mut!(TABLE.funcs) as *mut EbpfUfuncFuncInfo
}
#[forbid(unsafe_code)]
fn to_arg_val(ty: c_int, val: u64) -> ArgVal {
    if SIGNED_TYPES.contains(&ty) {
        ArgVal { int64: val as i64 }
    } else if INT_TYPES.contains(&ty) {
        ArgVal { uint64: val }
    } else if ty == TYPE_DOUBLE {
        ArgVal {
            double: f64::from_bits(val),
        }
    } else if ty == TYPE_POINTER {
        ArgVal {
            ptr: val as *mut c_void,
        }
    } else {
        ZERO_ARG
    }
}
fn from_arg_val(ty: c_int, val: ArgVal) -> u64 {
    unsafe {
        if SIGNED_TYPES.contains(&ty) {
            val.int64 as u64
        } else if INT_TYPES.contains(&ty) {
            val.uint64
        } else if ty == TYPE_DOUBLE {
            val.double.to_bits()
        } else if ty == TYPE_POINTER {
            val.ptr as u64
        } else {
            0
        }
    }
}
/// Find the ufunc id from the function name; -1 when absent or name is null.
pub(crate) fn __ebpf_call_find_ufunc_id(func_name: *const u8) -> i64 {
    if func_name.is_null() {
        return -1;
    }
    let wanted = unsafe { CStr::from_ptr(func_name as *const c_char) }.to_bytes();
    unsafe {
        let base = table();
        for i in 0..TABLE.func_cnt {
            if CStr::from_ptr((*base.add(i)).name.as_ptr() as *const c_char).to_bytes() == wanted {
                return i as i64;
            }
        }
    }
    -1
}
pub(crate) fn bpftime_runtime_rs_ufunc_register(id: u64, info: *const u8) {
    if id as usize >= MAX_UFUNC_FUNCS || info.is_null() {
        return;
    }
    unsafe {
        table()
            .add(id as usize)
            .write(core::ptr::read(info.cast::<EbpfUfuncFuncInfo>()));
    }
}
/// Resolve the address through `resolver` and append; -1 on missing/full.
pub(crate) fn bpftime_runtime_rs_ufunc_resolve(info: *const u8, resolver: *const u8) -> i32 {
    if info.is_null() || resolver.is_null() {
        return -1;
    }
    let src = unsafe { &*info.cast::<EbpfUfuncFuncInfo>() };
    let resolver = unsafe {
        core::mem::transmute::<*const u8, unsafe extern "C" fn(*const u8) -> *mut c_void>(resolver)
    };
    let addr = unsafe { resolver(src.name.as_ptr()) };
    unsafe {
        if addr.is_null() || TABLE.func_cnt == MAX_UFUNC_FUNCS - 1 {
            return -1;
        }
        let cnt = TABLE.func_cnt;
        let slot = table().add(cnt);
        slot.write(core::ptr::read(info.cast::<EbpfUfuncFuncInfo>()));
        (*slot).func = Some(core::mem::transmute::<
            *mut c_void,
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
            ) -> *mut c_void,
        >(addr));
        TABLE.func_cnt = cnt + 1;
    }
    0
}
/// Invoke the ufunc at `id`. id overflow/too many args -> -1, missing/attached -> 0.
pub(crate) fn __ebpf_call_ufunc_dispatcher(id: u64, arg_list: u64) -> u64 {
    if id as usize >= MAX_UFUNC_FUNCS {
        return u64::MAX;
    }
    let info = unsafe { &*table().add(id as usize) };
    let Some(func) = info.func else {
        return 0;
    };
    if info.is_attached {
        return 0;
    }
    if info.num_args as usize > MAX_ARGS_COUNT {
        return u64::MAX;
    }
    let raw = arg_list as *const ArgList;
    let mut args = [ZERO_ARG; MAX_ARGS_COUNT];
    for i in 0..info.num_args as usize {
        // Bounds validated above; unchecked keeps this path panic free.
        unsafe {
            *args.get_unchecked_mut(i) = to_arg_val(
                *info.arg_types.get_unchecked(i),
                *(*raw).args.get_unchecked(i),
            );
        }
    }
    let ret = ArgVal {
        ptr: unsafe {
            let ap = args.as_ptr();
            func(
                (*ap.add(0)).ptr,
                (*ap.add(1)).ptr,
                (*ap.add(2)).ptr,
                (*ap.add(3)).ptr,
                (*ap.add(4)).ptr,
            )
        },
    };
    from_arg_val(info.ret_type, ret)
}
