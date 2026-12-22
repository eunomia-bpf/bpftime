// SPDX-License-Identifier: MIT
use super::*;

#[no_mangle]
unsafe extern "C" fn __cudaRegisterFatBinary(fatbin: Ptr) -> Ptr {
    let orig = next(c"__cudaRegisterFatBinary");
    if orig.is_null() {
        return null_mut();
    }
    core::mem::transmute::<Ptr, unsafe extern "C" fn(Ptr) -> Ptr>(orig)(fatbin)
}
