// SPDX-License-Identifier: MIT
use super::{entry::Handle, null_mut, Manager, Object, Ptr};
use bpftime_attach_common::{target, Str};
use bpftime_runtime::{return_if, some_or_return};
use core::{ffi::CStr, ptr::NonNull};

type Range = [usize; 2]; // GumMemoryRange: base address, size.
extern "C" {
    #[cfg_attr(target_arch = "x86_64", link_name = "stat$INODE64")]
    fn stat(path: Str, st: &mut [u64; 18]) -> i32;
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(index: u32) -> Str;
    fn gum_process_get_main_module() -> Option<Handle>;
    fn gum_module_get_path(module: Handle) -> Str;
    fn gum_module_load(name: Str, error: Ptr) -> Option<Object>;
    fn gum_process_find_module_by_name(name: Str) -> Option<Object>;
    fn gum_module_get_range(module: Handle) -> Option<NonNull<Range>>;
    fn gum_module_enumerate_ranges(m: Handle, prot: u32, visit: Ptr, data: Ptr);
}

/// # Safety
/// A non-null `p` must point to an immutable C string valid for `'a`.
unsafe fn nonempty<'a>(p: Str) -> Option<&'a CStr> {
    unsafe { p.as_ref().map(|_| CStr::from_ptr(p)) }.filter(|s| !s.is_empty())
}

fn same_file(a: &CStr, b: &CStr) -> bool {
    // Both Darwin LP64 stat layouts have dev_t at byte 0 and ino64_t at 8.
    let (mut x, mut y) = ([0; 18], [0; 18]);
    a == b
        || unsafe { stat(a.as_ptr(), &mut x) == 0 && stat(b.as_ptr(), &mut y) == 0 }
            && (x[0] as u32, x[1]) == (y[0] as u32, y[1])
}

fn scan<F: FnMut(usize, usize) -> bool>(module: Handle, mut cb: F) {
    extern "C" fn visit<F: FnMut(usize, usize) -> bool>(&&[addr, len]: &&Range, cb: &mut F) -> i32 {
        i32::from(cb(addr, len))
    }
    unsafe { gum_module_enumerate_ranges(module, 1, visit::<F> as Ptr, (&raw mut cb).cast()) };
}

impl Manager {
    pub fn main_range(&self) -> Option<(usize, usize)> {
        // The main module is borrowed from Gum for the process lifetime.
        let (m, base) = unsafe {
            let m = gum_process_get_main_module()?;
            (m, gum_module_get_range(m)?.as_ref()[0])
        };
        let (mut lo, mut hi) = (usize::MAX, 0);
        scan(m, |start, size| {
            (lo, hi) = (lo.min(start), hi.max(start.saturating_add(size)));
            true
        });
        (base != 0 && hi > lo).then_some((base, hi - lo))
    }
}

// Resolve and validate against the same retained image. Looking it up again
// by basename could select a different image with the same file name.
fn resolve(module: &mut [u8], key: &CStr) -> Result<usize, i32> {
    let offset = target::decimal(key.to_bytes()).ok_or(-22)?;
    let name = CStr::from_bytes_until_nul(module).map_err(|_| -22)?;
    let (base, m) = unsafe {
        let main = gum_process_get_main_module().ok_or(-2)?;
        let exe = nonempty(gum_module_get_path(main)).ok_or(-2)?;
        let p = [exe, name][usize::from(!name.is_empty() && !same_file(name, exe))].as_ptr();
        let m = gum_module_load(p, null_mut()).or_else(|| gum_process_find_module_by_name(p));
        let m = m.ok_or(-2)?;
        (gum_module_get_range(m.0).ok_or(-2)?.as_ref()[0], m)
    };
    let pc = base.checked_add(offset).filter(|_| base != 0).ok_or(-2)?;
    let mut found = false;
    scan(m.0, |start, size| {
        found = pc >= start && pc - start < size;
        !found
    });
    found.then_some(pc).ok_or(-2)
}

/// # Safety
/// `name` must be null or a valid NUL-terminated C string.
pub(super) unsafe extern "C" fn bpftime_uprobe_mapped(_: Ptr, name: Str) -> bool {
    unsafe {
        let name = some_or_return!(nonempty(name), true);
        (0.._dyld_image_count())
            .filter_map(|i| nonempty(_dyld_get_image_name(i)))
            .any(|path| same_file(name, path))
    }
}

/// # Safety
/// Supply a valid C string and writable address slot.
pub unsafe extern "C" fn bpftime_uprobe_parse(_: Ptr, arg: Str, out: *mut Ptr) -> i32 {
    return_if!(arg.is_null() || out.is_null(), -22);
    unsafe {
        let r = target::parse(CStr::from_ptr(arg), &mut [0; 4096], resolve);
        *out = r.unwrap_or(0) as Ptr;
        r.err().unwrap_or(0)
    }
}
