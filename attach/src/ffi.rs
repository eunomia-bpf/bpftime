use std::ffi::{c_char, c_void, CStr, CString};
use crate::syscall_parse::Lookup;
fn text(p: *const u8, n: usize) -> &'static str {
    if p.is_null() { "" } else { std::str::from_utf8(unsafe { std::slice::from_raw_parts(p, n) }).unwrap_or("") }
}
fn cstr(p: *const c_char) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}
fn cstring(s: String) -> *mut c_char { CString::new(s).map(CString::into_raw).unwrap_or(std::ptr::null_mut()) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_free_string(p: *mut c_char) { if !p.is_null() { unsafe { drop(CString::from_raw(p)); } } }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_executable_path() -> *mut c_char { cstring(crate::proc_maps::target_path("")) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_unescape_proc_path(s: *const c_char) -> *mut c_char { cstring(crate::proc_maps::unescape(&cstr(s))) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_resolve_mapped_module_path(s: *const c_char) -> *mut c_char {
    match crate::proc_maps::resolve_map_file(&cstr(s)) { Some(p) => cstring(p), None => std::ptr::null_mut() }
}
#[no_mangle] pub extern "C" fn bpftime_attach_rs_resolve_exec_vma_by_file_offset(s: *const c_char, offset: u64) -> *mut c_void {
    crate::proc_maps::exec_vma(&cstr(s), offset).map_or(std::ptr::null_mut(), |a| a as *mut c_void)
}
#[no_mangle] pub extern "C" fn bpftime_attach_rs_get_module_base_addr(s: *const c_char) -> *mut c_void { crate::uprobe_elf::base_addr(&cstr(s)) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_resolve_function_addr_by_module_offset(p: *const u8, n: usize, offset: u64) -> *mut c_void {
    crate::uprobe_elf::offset_addr(text(p, n), offset)
}
#[no_mangle] pub extern "C" fn bpftime_attach_rs_find_function_addr_by_name(s: *const c_char) -> *mut c_void {
    if s.is_null() { std::ptr::null_mut() } else { crate::uprobe_elf::function_by_name(&cstr(s)) }
}
#[no_mangle] pub extern "C" fn bpftime_attach_rs_find_module_export_by_name(m: *const c_char, s: *const c_char) -> *mut c_void {
    if s.is_null() { std::ptr::null_mut() } else { crate::uprobe_elf::export(&cstr(m), &cstr(s)) }
}
#[no_mangle] pub extern "C" fn bpftime_attach_rs_module_mapped_extent(p: *const u8, n: usize) -> u64 { crate::proc_maps::extent(text(p, n)) }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_module_contains_address(p: *const u8, n: usize, a: u64) -> i32 { crate::proc_maps::contains(text(p, n), a) as i32 }
#[no_mangle] pub extern "C" fn bpftime_attach_rs_is_module_mapped(s: *const c_char) -> i32 {
    let name = cstr(s);
    (name.is_empty() || !crate::uprobe_elf::base_addr(&name).is_null()) as i32
}
#[no_mangle] pub extern "C" fn bpftime_attach_rs_synthetic_id_for_event(p: *const u8, n: usize, lookup: Lookup) -> i32 {
    crate::syscall_parse::synthetic_id(text(p, n), lookup)
}
#[no_mangle] pub extern "C" fn bpftime_attach_rs_parse_syscall(p: *const u8, n: usize, lookup: Lookup, out: *mut i32) -> i32 {
    if out.is_null() { return -22; }
    let mut parsed = [0; 4];
    let input = if p.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } };
    let result = crate::syscall_parse::parse(input, lookup, &mut parsed);
    unsafe { std::ptr::copy_nonoverlapping(parsed.as_ptr(), out, 4); }
    result
}
