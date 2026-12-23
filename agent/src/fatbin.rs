// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;

#[no_mangle]
unsafe extern "C" fn __cudaRegisterFatBinary(fatbin: Ptr) -> Ptr {
    let orig = next(c"__cudaRegisterFatBinary");
    return_if!(orig.is_null(), null_mut());
    unsafe { core::mem::transmute::<Ptr, unsafe extern "C" fn(Ptr) -> Ptr>(orig)(fatbin) }
}
