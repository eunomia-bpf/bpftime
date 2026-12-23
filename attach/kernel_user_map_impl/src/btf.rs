// SPDX-License-Identifier: MIT
use super::*;
use bpftime_runtime::return_if;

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

// Return the BTF descriptor and (instruction offset, type id) records.
pub(super) fn transport(callback: u32) -> Option<(Fd, [[u32; 2]; 2])> {
    unsafe {
        let b = btf__new_empty();
        return_if!(b.is_null() || libbpf_get_error(b) != 0, None);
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
        // The raw data belongs to b until the load completes.
        let loaded =
            (!data.is_null() && main >= 0 && cb >= 0).then(|| bpf_btf_load(data, size, null()));
        btf__free(b);
        let fd = Fd::new(loaded?).ok()?;
        Some((fd, [[0, main as u32], [callback, cb as u32]]))
    }
}
