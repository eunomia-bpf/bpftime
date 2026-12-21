// SPDX-License-Identifier: MIT
use super::*;
use core::ffi::CStr;

#[repr(C)]
struct Type {
    name: u32,
    info: u32,
    size: u32,
}
#[repr(C)]
struct Member {
    name: u32,
    ty: i32,
    offset: u32,
}

extern "C" {
    fn btf__parse_raw(path: *const c_char) -> Ptr;
    fn libbpf_get_error(p: Ptr) -> i64;
    fn btf__free(b: Ptr);
    fn btf__type_cnt(b: Ptr) -> u32;
    fn btf__type_by_id(b: Ptr, id: u32) -> *const Type;
    fn btf__resolve_type(b: Ptr, id: i32) -> i32;
    fn btf__name_by_offset(b: Ptr, off: u32) -> *const c_char;
    fn btf__resolve_size(b: Ptr, id: i32) -> i64;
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
    fn name(&self, off: u32) -> Option<&CStr> {
        unsafe {
            let p = btf__name_by_offset(self.0, off);
            (!p.is_null()).then(|| CStr::from_ptr(p))
        }
    }
    // The kernel BTF owns the variable-length member list immediately
    // following each struct/union record, including anonymous aggregates.
    fn member(&self, id: i32, name: &CStr) -> Option<(i64, i32)> {
        unsafe {
            let t = btf__type_by_id(self.0, id as u32);
            let info = t.as_ref()?.info;
            if !matches!((info >> 24) & 31, 4 | 5) {
                return None;
            }
            let members =
                core::slice::from_raw_parts(t.add(1).cast::<Member>(), (info & 0xffff) as usize);
            for m in members {
                let bits = if info >> 31 == 0 {
                    m.offset
                } else {
                    m.offset & 0xffffff
                };
                let offset = i64::from(bits / 8);
                let ty = btf__resolve_type(self.0, m.ty);
                match self.name(m.name) {
                    Some(s) if s == name => return Some((offset, ty)),
                    Some(s) if !s.is_empty() => continue,
                    _ => {
                        if let Some((inner, ty)) = self.member(ty, name) {
                            return Some((offset + inner, ty));
                        }
                    }
                }
            }
            None
        }
    }
}

pub(super) unsafe extern "C" fn layout(
    size: *mut usize,
    tp: *mut i64,
    pid: *mut i64,
    tgid: *mut i64,
) -> bool {
    let Some(b) = Btf::new(btf__parse_raw(c"/sys/kernel/btf/vmlinux".as_ptr())) else {
        return false;
    };
    #[cfg(target_arch = "x86_64")]
    let path = [c"thread", c"fsbase"];
    #[cfg(not(target_arch = "x86_64"))]
    let path = [c"thread", c"uw", c"tp_value"];
    let mut found = false;
    for id in 1..btf__type_cnt(b.0) {
        let Some(t) = btf__type_by_id(b.0, id).as_ref() else {
            continue;
        };
        if (t.info >> 24) & 31 != 4
            || t.info & 0xffff == 0
            || b.name(t.name) != Some(c"task_struct")
        {
            continue;
        }
        found = true;
        let id = id as i32;
        let n = btf__resolve_size(b.0, id);
        if n >= size_of::<Ptr>() as i64 {
            *size = n as usize;
        }
        for (name, out) in [(c"pid", pid), (c"tgid", tgid)] {
            *out = b
                .member(id, name)
                .filter(|&(off, ty)| off as usize + 4 <= *size && btf__resolve_size(b.0, ty) == 4)
                .map_or(-1, |(off, _)| off);
        }
        *tp = path
            .iter()
            .try_fold((0, id), |(off, ty), field| {
                let (delta, ty) = b.member(ty, field)?;
                Some((off + delta, ty))
            })
            .map_or(-1, |(off, _)| off);
        if *tp >= 0 {
            break;
        }
    }
    found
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
