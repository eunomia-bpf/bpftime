// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt::Write;
use std::slice::from_raw_parts;

mod patch;
pub use patch::{compile, kernel, process, reads};

pub fn headers(ptx: &str, keep_first: bool) -> String {
    let prefixes = [".version", ".target", ".address_size", "//"];
    let mut seen = [!keep_first; 4];
    let mut out = String::with_capacity(ptx.len());
    for line in ptx.split_terminator('\n') {
        let dup = prefixes
            .iter()
            .position(|p| line.starts_with(p))
            .is_some_and(|i| std::mem::replace(&mut seen[i], true));
        if !dup {
            let _ = writeln!(out, "{line}");
        }
    }
    out
}

fn compiled(ptx: &str) -> String {
    let body = headers(ptx, false);
    let mut out = String::with_capacity(body.len());
    // Only discard complete helper declarations. Keep text preceding an
    // extern in the same statement, including labels and directives.
    for stmt in body.split_inclusive(';') {
        let (prefix, decl) = stmt.split_once(".extern").unwrap_or((stmt, ""));
        let helper = decl.ends_with(';')
            && decl.split_whitespace().next() == Some(".func")
            && decl.contains("func_retval0")
            && decl.contains("_bpf_helper_ext_");
        out.push_str(if helper { prefix } else { stmt });
    }
    out
}

type EmitFn = unsafe extern "C" fn(*mut c_void, *const u8, usize);

#[allow(unsafe_code)]
pub(crate) fn emit(ir: &CStr, sm: &CStr, name: &CStr, sites: &str) -> Option<String> {
    extern "C" {
        fn ptx_emit(
            ir: *const c_char,
            sm: *const c_char,
            name: *const c_char,
            sites: *const u8,
            len: usize,
            out: *mut c_void,
            write: EmitFn,
        );
    }
    extern "C" fn receive(out: *mut c_void, data: *const u8, len: usize) {
        let bytes = unsafe { from_raw_parts(data, len) };
        if let Ok(s) = std::str::from_utf8(bytes) {
            unsafe { *out.cast::<String>() = compiled(s) };
        }
    }
    let mut ptx = String::new();
    let [ir, sm, name] = [ir, sm, name].map(CStr::as_ptr);
    let dst = (&raw mut ptx).cast();
    unsafe { ptx_emit(ir, sm, name, sites.as_ptr(), sites.len(), dst, receive) };
    (!ptx.is_empty()).then_some(ptx)
}

/// # Safety
/// `data` must point to `n` eBPF instructions, `sm`/`name` must be NUL-terminated,
/// and `write` must accept `out`.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn ptx_compile(
    data: *const u64,
    n: usize,
    sm: *const c_char,
    name: *const c_char,
    out: *mut c_void,
    write: EmitFn,
) -> bool {
    if data.is_null() || sm.is_null() || name.is_null() || n > isize::MAX as usize / 8 {
        return false;
    }
    let w = unsafe { from_raw_parts(data, n) };
    let (s, nm) = (unsafe { CStr::from_ptr(sm) }, unsafe {
        CStr::from_ptr(name)
    });
    let Some(p) = compile(w, s, nm, "") else {
        return false;
    };
    unsafe { write(out, p.as_ptr(), p.len()) };
    true
}

fn pass_bytes(id: usize, ptx: &[u8], target: &[u8], words: &[u64]) -> Result<Option<String>, ()> {
    let p = std::str::from_utf8(ptx).map_err(|_| ())?;
    let t = std::str::from_utf8(target).map_err(|_| ())?;
    match process(id, p, t, words) {
        Some((text, true)) => Ok(Some(text)),
        Some((_, false)) => Ok(None),
        None => Err(()),
    }
}

/// Direct in-process pass entrypoint: returns 0 (unmodified), 1 (modified), or -1 (error).
///
/// # Safety
/// `ptx`/`target`/`words` must be readable for their lengths and `write` must accept `out`.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn ptx_pass(
    id: usize,
    ptx: *const u8,
    ptx_len: usize,
    target: *const u8,
    target_len: usize,
    words: *const u64,
    words_len: usize,
    out: *mut c_void,
    write: EmitFn,
) -> i32 {
    if ptx.is_null() || target.is_null() || words_len > isize::MAX as usize / 8 {
        return -1;
    }
    if words_len > 0 && words.is_null() {
        return -1;
    }
    let pb = unsafe { from_raw_parts(ptx, ptx_len) };
    let tb = unsafe { from_raw_parts(target, target_len) };
    let ws = if words_len == 0 {
        &[]
    } else {
        unsafe { from_raw_parts(words, words_len) }
    };
    match pass_bytes(id, pb, tb, ws) {
        Ok(Some(text)) => {
            unsafe { write(out, text.as_ptr(), text.len()) };
            1
        }
        Ok(None) => 0,
        Err(()) => -1,
    }
}
