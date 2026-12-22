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
    bpftime_uprobe_target(arg, &mut [0; 4096], out)
}
/// # Safety
/// The string and writable address slot must not overlap the path buffer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_uprobe_target(arg: Str, path: &mut [u8; 4096], out: *mut Addr) -> i32 {
    if arg.is_null() || out.is_null() {
        return -22;
    }
    *out = core::ptr::null_mut();
    let bytes = CStr::from_ptr(arg).to_bytes();
    let Some(i) = bytes.iter().rposition(|&b| b == b':') else {
        let Some(pc) = decimal(bytes) else { return -22 };
        *out = pc as Addr;
        return 0;
    };
    let Some((dst, [nul, ..])) = path.split_at_mut_checked(i) else {
        return -22;
    };
    if i + 1 == bytes.len() {
        return -22;
    }
    dst.copy_from_slice(&bytes[..i]);
    *nul = 0;
    let buf = path.as_mut_ptr();
    let module = bpftime_uprobe_path(buf.cast(), buf.cast());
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
