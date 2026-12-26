// SPDX-License-Identifier: MIT
use super::{entry::Handle, *};
use bpftime_attach_common::{target, Str};
use core::ffi::CStr;

type Range = [usize; 2]; // GumMemoryRange: base address, size.
type Visit = extern "C" fn(&&Range, &mut [usize; 3]) -> i32;
extern "C" {
    #[cfg_attr(target_arch = "x86_64", link_name = "stat$INODE64")]
    fn stat(path: Str, st: &mut [u64; 18]) -> i32;
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(index: u32) -> Str;
    fn gum_process_get_main_module() -> Option<Handle>;
    fn gum_module_get_path(module: Handle) -> Str;
    fn gum_module_load(name: Str, error: Ptr) -> Option<Object>;
    #[link_name = "gum_process_find_module_by_name"]
    fn find_module(name: Str) -> Option<Object>;
    fn gum_module_get_range(module: Handle) -> Option<NonNull<Range>>;
    fn gum_module_enumerate_ranges(m: Handle, prot: u32, visit: Visit, data: &mut [usize; 3]);
}

// A non-null p must point to an immutable C string valid for 'a.
unsafe fn nonempty<'a>(p: Str) -> Option<&'a CStr> {
    unsafe { p.as_ref().map(|_| CStr::from_ptr(p)) }.filter(|s| !s.is_empty())
}

fn same_file(a: &CStr, b: &CStr) -> bool {
    // Both Darwin LP64 stat layouts have dev_t at byte 0 and ino64_t at 8.
    let id = |p: &CStr| {
        let mut st = [0; 18];
        (unsafe { stat(p.as_ptr(), &mut st) } == 0).then_some((st[0] as u32, st[1]))
    };
    a == b || id(a).is_some_and(|x| id(b) == Some(x))
}

// target == 0 accumulates [lo, hi); target != 0 checks containment in hi.
extern "C" fn visit(&&[base, size]: &&Range, [target, lo, hi]: &mut [usize; 3]) -> i32 {
    if *target == 0 {
        (*lo, *hi) = ((*lo).min(base), (*hi).max(base.saturating_add(size)));
        return 1;
    }
    *hi = usize::from(*target >= base && *target - base < size);
    i32::from(*hi == 0)
}

// Resolve and validate against the same retained image. Looking it up again
// by basename could select a different image with the same file name.
fn scan(target: Option<(&CStr, usize)>) -> Option<(usize, usize)> {
    let main = unsafe { gum_process_get_main_module() }?;
    let mut owned = None;
    if let Some((name, _)) = target.filter(|(n, _)| !n.is_empty()) {
        if !same_file(name, unsafe { nonempty(gum_module_get_path(main)) }?) {
            let p = name.as_ptr();
            owned = Some(
                unsafe { gum_module_load(p, null_mut()) }.or_else(|| unsafe { find_module(p) })?,
            );
        }
    }
    let m = owned.as_ref().map_or(main, |o| o.0);
    let base = unsafe { gum_module_get_range(m)?.as_ref() }[0];
    return_if!(base == 0, None);
    let mut q = match target {
        Some((_, off)) => [base.checked_add(off)?, 0, 0],
        None => [0, usize::MAX, 0],
    };
    unsafe { gum_module_enumerate_ranges(m, 1, visit, &mut q) };
    let [pc, lo, hi] = q;
    (hi > lo).then_some((if pc != 0 { pc } else { base }, hi - lo))
}

impl Manager {
    pub fn main_range(&self) -> Option<(usize, usize)> {
        scan(None)
    }
}

pub(super) unsafe extern "C" fn bpftime_uprobe_mapped(_: Ptr, name: Str) -> bool {
    unsafe { nonempty(name) }.is_none_or(|name| {
        (0..unsafe { _dyld_image_count() }).any(|i| {
            unsafe { nonempty(_dyld_get_image_name(i)) }.is_some_and(|p| same_file(name, p))
        })
    })
}

/// # Safety
/// Supply a valid C string and writable address slot.
pub unsafe extern "C" fn bpftime_uprobe_parse(_: Ptr, arg: Str, out: *mut Ptr) -> i32 {
    return_if!(arg.is_null() || out.is_null(), -22);
    let (arg, out) = unsafe { (CStr::from_ptr(arg), &mut *out) };
    let result = target::parse(arg, &mut [0; 4096], |module, key| {
        let offset = target::decimal(key.to_bytes()).ok_or(-22)?;
        let name = CStr::from_bytes_until_nul(module).map_err(|_| -22)?;
        scan(Some((name, offset))).map(|(pc, _)| pc).ok_or(-2)
    });
    *out = result.unwrap_or(0) as Ptr;
    result.err().unwrap_or(0)
}
