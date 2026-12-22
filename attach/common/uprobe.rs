// SPDX-License-Identifier: MIT
/// # Safety
/// A non-null name must be a valid C string.
pub unsafe extern "C" fn bpftime_uprobe_mapped(_: Addr, name: Str) -> bool {
    name.is_null() || *name == 0 || is_module_mapped(name)
}
fn decimal(bytes: &[u8]) -> Option<usize> {
    bytes.first()?.is_ascii_digit().then_some(())?;
    core::str::from_utf8(bytes).ok()?.parse().ok()
}
/// # Safety
/// Supply a valid C string and writable address slot.
pub unsafe extern "C" fn bpftime_uprobe_parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    if arg.is_null() || out.is_null() {
        return -22;
    }
    #[cfg(target_os = "linux")]
    {
        let bytes = cstr(arg).to_bytes();
        let mut small = [0; 256];
        // A map_files name can expand to a full pathname.
        if bytes.len() < small.len() && !bytes.starts_with(b"/proc/") {
            return bpftime_uprobe_target(arg, small.as_mut_ptr(), out);
        }
        let mut large = bpftime_attach_common::LongPath::default();
        let Some(path) = large.get() else {
            if !out.is_null() {
                *out = core::ptr::null_mut();
            }
            return -12;
        };
        bpftime_uprobe_target(arg, path.as_mut_ptr(), out)
    }
    #[cfg(target_os = "macos")]
    bpftime_uprobe_target(arg, [0; 4096].as_mut_ptr(), out)
}
/// # Safety
/// Supply disjoint input, address slot and space for the terminated module
/// name (4096 bytes for map_files, which may expand during resolution).
#[no_mangle]
pub unsafe extern "C" fn bpftime_uprobe_target(arg: Str, path: *mut u8, out: *mut Addr) -> i32 {
    if arg.is_null() || path.is_null() || out.is_null() {
        return -22;
    }
    *out = core::ptr::null_mut();
    let bytes = CStr::from_ptr(arg).to_bytes();
    let Some(i) = bytes.iter().rposition(|&b| b == b':') else {
        let Some(pc) = decimal(bytes) else { return -22 };
        *out = pc as Addr;
        return 0;
    };
    if i >= 4096 || i + 1 == bytes.len() {
        return -22;
    }
    let module = core::slice::from_raw_parts_mut(path, i + 1);
    let Some((nul, dst)) = module.split_last_mut() else { return -22 };
    dst.copy_from_slice(&bytes[..i]);
    *nul = 0;
    let module = bpftime_uprobe_path(path.cast(), path.cast());
    if module.is_null() {
        return -2;
    }
    let key = CStr::from_ptr(arg.add(i + 1));
    let addr = if key.to_bytes().first().is_some_and(u8::is_ascii_digit) {
        decimal(key.to_bytes()).map(|n| resolve_function_addr_by_module_offset(module, n))
    } else {
        symbolic(CStr::from_ptr(module), key).map(|pc| pc as Addr)
    };
    let Some(addr) = addr else { return -22 };
    *out = addr;
    if addr.is_null() {
        return -2;
    }
    0
}
