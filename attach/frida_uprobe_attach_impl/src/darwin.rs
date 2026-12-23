// SPDX-License-Identifier: MIT
use super::{entry::_frida_g_object_unref, null_mut, Manager, Ptr};
use bpftime_attach_common::{target, Str};
use bpftime_runtime::return_if;
use core::{ffi::CStr, ptr::NonNull};

type Module = NonNull<core::ffi::c_void>;
type Range = [usize; 2]; // GumMemoryRange: base address, size.
type Visit = extern "C" fn(&&Range, &mut Query) -> i32;
extern "C" {
    #[cfg_attr(target_arch = "x86_64", link_name = "stat$INODE64")]
    fn stat(path: Str, st: &mut [u64; 18]) -> i32;
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(index: u32) -> Str;
    fn gum_find_function(name: Str) -> Option<NonNull<core::ffi::c_void>>;
    #[link_name = "gum_module_find_global_export_by_name"]
    fn global_export(name: Str) -> usize;
    fn gum_process_get_main_module() -> Option<Module>;
    fn gum_module_get_path(module: Module) -> Str;
    fn gum_module_load(name: Str, error: Ptr) -> Option<Module>;
    fn gum_process_find_module_by_name(name: Str) -> Option<Module>;
    fn gum_module_get_range(module: Module) -> *const Range;
    fn gum_module_enumerate_ranges(m: Module, prot: u32, visit: Visit, data: &mut Query);
}

// A non-null p must point to an immutable C string valid for 'a.
unsafe fn nonempty<'a>(p: Str) -> Option<&'a CStr> {
    (!p.is_null())
        .then(|| unsafe { CStr::from_ptr(p) })
        .filter(|s| !s.is_empty())
}

fn same_file(a: &CStr, b: &CStr) -> bool {
    // Both Darwin LP64 stat layouts have dev_t at byte 0 and ino64_t at 8.
    let (mut x, mut y) = ([0; 18], [0; 18]);
    a == b
        || unsafe { stat(a.as_ptr(), &mut x) == 0 && stat(b.as_ptr(), &mut y) == 0 }
            && x[0] as u32 == y[0] as u32
            && x[1] == y[1]
}

#[repr(C)]
enum Query {
    Extent(usize, usize),
    Contains(usize, bool),
}

extern "C" fn visit(details: &&Range, query: &mut Query) -> i32 {
    let [base, size] = **details;
    match query {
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

impl Manager {
    pub fn find_function(&self, name: &CStr) -> Option<NonNull<core::ffi::c_void>> {
        return_if!(name.is_empty(), None);
        let name = name.as_ptr();
        unsafe { gum_find_function(name).or_else(|| NonNull::new(global_export(name) as Ptr)) }
    }

    pub fn main_range(&self) -> Option<(usize, usize)> {
        // The main module is borrowed from Gum for the process lifetime.
        unsafe {
            let module = gum_process_get_main_module()?;
            let base = gum_module_get_range(module).as_ref()?[0];
            let mut ranges = Query::Extent(usize::MAX, 0);
            gum_module_enumerate_ranges(module, 1, visit, &mut ranges);
            match ranges {
                Query::Extent(lo, hi) if base != 0 && hi > lo => Some((base, hi - lo)),
                _ => None,
            }
        }
    }
}

// Resolve and validate against the same retained image. Looking it up again
// by basename could select a different image with the same file name.
unsafe fn resolve(name: Str, key: &CStr) -> Result<usize, i32> {
    let offset = target::decimal(key.to_bytes()).ok_or(-22)?;
    let main = unsafe { gum_process_get_main_module().ok_or(-2) }?;
    let exe = unsafe { nonempty(gum_module_get_path(main)) }.ok_or(-2)?;
    let path = unsafe { nonempty(name) }
        .filter(|n| !same_file(n, exe))
        .unwrap_or(exe)
        .as_ptr();
    let m = unsafe { gum_module_load(path, null_mut()) }
        .or_else(|| unsafe { gum_process_find_module_by_name(path) })
        .ok_or(-2)?;
    let address = unsafe { gum_module_get_range(m).as_ref() }
        .filter(|r| r[0] != 0)
        .and_then(|r| r[0].checked_add(offset))
        .filter(|&pc| {
            let mut query = Query::Contains(pc, false);
            unsafe { gum_module_enumerate_ranges(m, 1, visit, &mut query) };
            matches!(query, Query::Contains(_, true))
        });
    unsafe { _frida_g_object_unref(m.as_ptr()) };
    address.ok_or(-2)
}

pub(super) unsafe extern "C" fn bpftime_uprobe_mapped(_: Ptr, name: Str) -> bool {
    unsafe { nonempty(name) }.is_none_or(|n| {
        (0..unsafe { _dyld_image_count() })
            .filter_map(|i| unsafe { nonempty(_dyld_get_image_name(i)) })
            .any(|path| same_file(n, path))
    })
}

/// # Safety
/// Supply a valid C string and writable address slot.
pub unsafe extern "C" fn bpftime_uprobe_parse(_: Ptr, arg: Str, out: *mut Ptr) -> i32 {
    return_if!(arg.is_null() || out.is_null(), -22);
    let result = target::parse(
        unsafe { CStr::from_ptr(arg) },
        &mut [0; 4096],
        |module, key| unsafe { resolve(module.as_ptr().cast(), key) },
    );
    unsafe { *out = result.unwrap_or(0) as Ptr };
    result.err().unwrap_or(0)
}
