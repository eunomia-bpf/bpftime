// SPDX-License-Identifier: MIT
use super::{entry::_frida_g_object_unref, null_mut, Ptr, Str};
use core::ffi::CStr;

core::arch::global_asm!(
    ".private_extern _find_function_addr_by_name, _get_module_base_addr",
    ".private_extern _module_contains_address, _module_mapped_extent",
    ".private_extern _resolve_function_addr_by_module_offset, _is_module_mapped",
);

type Range = [usize; 2]; // GumMemoryRange: base address, size.
type Visit = unsafe extern "C" fn(&*const Range, Ptr) -> i32;
extern "C" {
    #[cfg_attr(target_arch = "x86_64", link_name = "stat$INODE64")]
    fn stat(path: Str, st: &mut [u64; 18]) -> i32;
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(index: u32) -> Str;
    fn gum_find_function(name: Str) -> Ptr;
    fn gum_module_find_global_export_by_name(name: Str) -> usize;
    fn gum_process_get_main_module() -> Ptr;
    fn gum_module_get_path(module: Ptr) -> Str;
    fn gum_module_load(name: Str, error: Ptr) -> Ptr;
    fn gum_process_find_module_by_name(name: Str) -> Ptr;
    fn gum_module_get_range(module: Ptr) -> *const Range;
    fn gum_module_enumerate_ranges(m: Ptr, prot: u32, visit: Visit, data: Ptr);
}

unsafe fn same_file(a: Str, b: Str) -> bool {
    // Both Darwin LP64 stat layouts have dev_t at byte 0 and ino64_t at 8.
    let (mut x, mut y) = ([0; 18], [0; 18]);
    !b.is_null()
        && (CStr::from_ptr(a) == CStr::from_ptr(b)
            || stat(a, &mut x) == 0
                && stat(b, &mut y) == 0
                && x[0] as u32 == y[0] as u32
                && x[1] == y[1])
}

unsafe fn main_path() -> Str {
    gum_module_get_path(gum_process_get_main_module())
}

unsafe fn empty_name(name: Str) -> bool {
    matches!(name.as_ref(), None | Some(0))
}

unsafe fn path(name: Str) -> Str {
    if empty_name(name) {
        main_path()
    } else {
        name
    }
}

enum Query {
    Extent(usize, usize),
    Contains(usize, bool),
}

unsafe extern "C" fn visit(details: &*const Range, data: Ptr) -> i32 {
    let [base, size] = **details;
    match &mut *data.cast::<Query>() {
        Query::Contains(addr, found) => {
            *found = *addr >= base && *addr - base < size;
            i32::from(!*found)
        }
        Query::Extent(lo, hi) => {
            *lo = (*lo).min(base);
            *hi = (*hi).max(base.saturating_add(size));
            1
        }
    }
}

unsafe fn scan(name: Str, mut query: Query) -> usize {
    let name = path(name);
    let mut m = gum_process_find_module_by_name(name);
    if m.is_null() {
        // Some images are indexed only by basename.
        let bytes = CStr::from_ptr(name).to_bytes();
        if let Some(i) = bytes.iter().rposition(|&b| b == b'/') {
            m = gum_process_find_module_by_name(name.add(i + 1));
        }
    }
    if !m.is_null() {
        gum_module_enumerate_ranges(m, 1, visit, (&raw mut query).cast());
        _frida_g_object_unref(m);
    }
    match query {
        Query::Contains(_, found) => found as usize,
        Query::Extent(lo, hi) => hi.saturating_sub(lo),
    }
}

#[no_mangle]
unsafe extern "C" fn find_function_addr_by_name(name: Str) -> Ptr {
    let p = gum_find_function(name);
    if p.is_null() {
        gum_module_find_global_export_by_name(name) as Ptr
    } else {
        p
    }
}

#[no_mangle]
unsafe extern "C" fn get_module_base_addr(name: Str) -> Ptr {
    let name = path(name);
    let mut m = gum_module_load(name, null_mut());
    if m.is_null() {
        m = gum_process_find_module_by_name(name);
    }
    if m.is_null() {
        return null_mut();
    }
    let base = gum_module_get_range(m).as_ref().map_or(0, |r| r[0]);
    _frida_g_object_unref(m);
    base as Ptr
}

#[no_mangle]
unsafe extern "C" fn module_contains_address(name: Str, address: usize) -> bool {
    scan(name, Query::Contains(address, false)) != 0
}

#[no_mangle]
unsafe extern "C" fn module_mapped_extent(name: Str) -> usize {
    scan(name, Query::Extent(usize::MAX, 0))
}

#[no_mangle]
unsafe extern "C" fn resolve_function_addr_by_module_offset(name: Str, offset: usize) -> Ptr {
    let exe = main_path();
    let name = if empty_name(name) || same_file(name, exe) {
        exe
    } else {
        name
    };
    let base = get_module_base_addr(name) as usize;
    base.checked_add(offset)
        .filter(|&p| base != 0 && module_contains_address(name, p))
        .unwrap_or(0) as Ptr
}

#[no_mangle]
unsafe extern "C" fn is_module_mapped(name: Str) -> bool {
    empty_name(name) || (0.._dyld_image_count()).any(|i| same_file(name, _dyld_get_image_name(i)))
}

type Addr = Ptr;
fn symbolic(_: &CStr, _: &CStr) -> Option<usize> {
    None
}
fn bpftime_uprobe_path(p: Str, _: *mut [u8; 4096]) -> Str {
    p
}
include!("../../common/uprobe.rs");
