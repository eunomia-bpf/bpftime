// SPDX-License-Identifier: MIT
use super::*;
use std::{ptr, slice};

// Inputs are borrowed for one call. Owned strings and configurations must
// be released by the same library that created them.
unsafe fn text<'a>(s: *const c_char) -> Option<&'a str> {
    if s.is_null() {
        None
    } else {
        CStr::from_ptr(s).to_str().ok()
    }
}

fn owned(s: String) -> *mut c_char {
    CString::new(s).map_or(ptr::null_mut(), CString::into_raw)
}

#[no_mangle]
unsafe extern "C" fn ptx_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s))
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_parse(raw: *const c_char) -> Option<Box<Config>> {
    text(raw).and_then(Config::parse).map(Box::new)
}

#[no_mangle]
unsafe extern "C" fn ptx_matches(cfg: &Config, kind: i32, point: *const c_char) -> bool {
    cfg.matches(kind, CStr::from_ptr(point))
}

#[no_mangle]
extern "C" fn ptx_drop(_cfg: Option<Box<Config>>) {}

#[no_mangle]
unsafe extern "C" fn ptx_response(raw: *const c_char, modified: &mut bool) -> *mut c_char {
    let Some((out, flag)) = text(raw).and_then(protocol::parse_response) else {
        return ptr::null_mut();
    };
    *modified = flag;
    owned(out)
}

#[no_mangle]
unsafe extern "C" fn ptx_compile(
    data: *const u64,
    n: usize,
    sm: *const c_char,
    name: *const c_char,
    guard: bool,
    args: bool,
) -> *mut c_char {
    let words = if n == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, n)
    };
    patch::compile(
        words,
        CStr::from_ptr(sm),
        CStr::from_ptr(name),
        guard,
        args,
        "",
    )
    .map_or(ptr::null_mut(), owned)
}

// Match snprintf truncation. The host retries incomplete JSON in a larger buffer.
unsafe fn copy(s: &str, len: i32, out: *mut c_char) {
    if len > 0 && !out.is_null() {
        let n = s.len().min(len as usize - 1);
        ptr::copy_nonoverlapping(s.as_ptr(), out.cast(), n);
        *out.add(n) = 0;
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_config(id: i32, len: i32, out: *mut c_char) {
    if let Some(cfg) = CONFIGS.get(id as usize) {
        copy(cfg, len, out)
    }
}

#[no_mangle]
unsafe extern "C" fn ptx_process(id: i32, input: *const c_char, len: i32, out: *mut c_char) -> i32 {
    if input.is_null() || out.is_null() || len <= 0 {
        return 65;
    }
    let Some(raw) = text(input) else { return 64 };
    match patch::process(id as usize, raw) {
        Ok(s) => {
            copy(&s, len, out);
            0
        }
        Err(e) => e,
    }
}
