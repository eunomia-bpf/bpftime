// SPDX-License-Identifier: MIT
use super::*;

extern "C" {
    fn libbpf_get_error(p: Ptr) -> i64;
    fn btf__free(b: Ptr);
    fn btf__new_empty() -> Ptr;
    fn btf__add_struct(b: Ptr, name: *const c_char, size: u32) -> i32;
    fn btf__add_ptr(b: Ptr, ty: i32) -> i32;
    fn btf__add_int(b: Ptr, name: *const c_char, size: usize, encoding: i32) -> i32;
    fn btf__add_func_proto(b: Ptr, ret: i32) -> i32;
    fn btf__add_func_param(b: Ptr, name: *const c_char, ty: i32) -> i32;
    fn btf__add_func(b: Ptr, name: *const c_char, linkage: i32, proto: i32) -> i32;
    fn btf__raw_data(b: Ptr, size: *mut u32) -> Ptr;
    fn bpf_btf_load(data: Ptr, size: u32, opts: *const c_void) -> i32;
}
struct Btf(Ptr);
impl Drop for Btf {
    fn drop(&mut self) {
        unsafe { btf__free(self.0) }
    }
}
impl Btf {
    unsafe fn new(p: Ptr) -> Option<Self> {
        if p.is_null() || libbpf_get_error(p) != 0 {
            None
        } else {
            Some(Self(p))
        }
    }
}

// Return the BTF descriptor and (instruction offset, type id) records.
pub(super) fn transport(callback: u32) -> Option<(Fd, [[u32; 2]; 2])> {
    unsafe {
        let owner = Btf::new(btf__new_empty())?;
        let b = owner.0;
        let dynptr = btf__add_ptr(b, btf__add_struct(b, c"bpf_dynptr".as_ptr(), 0));
        let ptr = btf__add_ptr(b, 0);
        let long = btf__add_int(b, c"long".as_ptr(), 8, 1);
        let int = btf__add_int(b, c"int".as_ptr(), 4, 1);
        let proto = btf__add_func_proto(b, long);
        btf__add_func_param(b, c"dynptr".as_ptr(), dynptr);
        btf__add_func_param(b, c"context".as_ptr(), ptr);
        let cb = btf__add_func(b, c"transporter_cb".as_ptr(), 0, proto);
        let proto = btf__add_func_proto(b, int);
        btf__add_func_param(b, c"ctx".as_ptr(), ptr);
        let main = btf__add_func(b, c"transporter".as_ptr(), 1, proto);
        let mut size = 0;
        let data = btf__raw_data(b, &mut size);
        if data.is_null() || main < 0 || cb < 0 {
            return None;
        }
        let fd = Fd::new(bpf_btf_load(data, size, null())).ok()?;
        Some((fd, [[0, main as u32], [callback, cb as u32]]))
    }
}
