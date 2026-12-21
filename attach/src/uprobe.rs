// SPDX-License-Identifier: MIT
#[no_mangle]
unsafe extern "C" fn bpftime_uprobe_mapped(_: Addr, name: Str) -> bool {
    if name.is_null() || *name == 0 {
        return true;
    }
    let mut buf = [0; 4096];
    let p = bpftime_uprobe_path(name, &mut buf);
    !p.is_null() && is_module_mapped(p)
}
fn decimal(bytes: &[u8]) -> Option<usize> {
    if !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    core::str::from_utf8(bytes).ok()?.parse().ok()
}
#[no_mangle]
unsafe extern "C" fn bpftime_uprobe_parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    bpftime_uprobe_target(arg, &mut [0; 4096], out)
}
#[no_mangle]
unsafe extern "C" fn bpftime_uprobe_target(arg: Str, path: &mut [u8; 4096], out: *mut Addr) -> i32 {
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
    if i >= path.len() || i + 1 == bytes.len() {
        return -22;
    }
    let buf = path.as_mut_ptr();
    core::ptr::copy_nonoverlapping(arg.cast::<u8>(), buf, i);
    *buf.add(i) = 0;
    let module = bpftime_uprobe_path(buf.cast(), buf.cast());
    if module.is_null() {
        return -2;
    }
    let key = CStr::from_ptr(arg.add(i + 1));
    *out = match decimal(key.to_bytes()) {
        Some(n) => resolve_function_addr_by_module_offset(module, n),
        None if !key.to_bytes().first().is_some_and(u8::is_ascii_digit) => {
            let Some(pc) = symbolic(CStr::from_ptr(module), key) else {
                return -22;
            };
            pc as Addr
        }
        None => return -22,
    };
    if (*out).is_null() {
        return -2;
    }
    0
}
