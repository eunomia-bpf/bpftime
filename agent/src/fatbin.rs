// SPDX-License-Identifier: MIT
use super::*;

#[no_mangle]
unsafe extern "C" fn __cudaRegisterFatBinary(fatbin: Ptr) -> Ptr {
    let orig = dlsym(usize::MAX as Ptr, c"__cudaRegisterFatBinary".as_ptr());
    if orig.is_null() {
        return null_mut();
    }
    core::mem::transmute::<Ptr, unsafe extern "C" fn(Ptr) -> Ptr>(orig)(fatbin)
}
