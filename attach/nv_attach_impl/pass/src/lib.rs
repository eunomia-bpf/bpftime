// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt::Write;
use std::slice::from_raw_parts;

mod patch;
pub use patch::{compile, kernel, process, reads};

pub fn headers(ptx: &str, keep_first: bool) -> String {
    let mut seen = [!keep_first; 4];
    let mut out = String::with_capacity(ptx.len());
    for line in ptx.split_terminator('\n') {
        let dup = [".version", ".target", ".address_size", "//"]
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
    let mut out = String::with_capacity(ptx.len());
    // Only discard complete helper declarations. Keep text preceding an
    // extern in the same statement, including labels and directives.
    for stmt in headers(ptx, false).split_inclusive(';') {
        let (prefix, decl) = stmt.split_once(".extern").unwrap_or((stmt, ""));
        let helper = decl.ends_with(';')
            && decl.split_whitespace().next() == Some(".func")
            && decl.contains("func_retval0")
            && decl.contains("_bpf_helper_ext_");
        out.push_str(if helper { prefix } else { stmt });
    }
    out
}

type Str = *const c_char;
type EmitFn = unsafe extern "C" fn(*mut c_void, *const u8, usize);

extern "C" {
    fn ptx_emit(ir: Str, sm: Str, nm: Str, s: *const u8, n: usize, o: *mut c_void, w: EmitFn);
}

// Validate C-ABI non-nullness, alignment, and isize::MAX slice length bounds.
#[allow(unsafe_code)]
unsafe fn slice<'a, T>(ptr: *const T, len: usize, null_ok: bool) -> Option<&'a [T]> {
    let max = isize::MAX as usize / size_of::<T>().max(1);
    let ok = !ptr.is_null() && ptr.is_aligned() && len <= max;
    (ok || (null_ok && len == 0)).then(|| match len {
        0 => &[],
        _ => unsafe { from_raw_parts(ptr, len) },
    })
}

#[allow(unsafe_code)]
pub(crate) fn emit(ir: &CStr, sm: &CStr, name: &CStr, sites: &str) -> Option<String> {
    extern "C" fn receive(out: *mut c_void, data: *const u8, len: usize) {
        let text = unsafe { slice(data, len, false) }.and_then(|raw| std::str::from_utf8(raw).ok());
        if let Some(ptx) = text {
            unsafe { *out.cast::<String>() = compiled(ptx) };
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
unsafe extern "C" fn ptx_compile(
    data: *const u64,
    n: usize,
    sm: Str,
    name: Str,
    out: *mut c_void,
    write: EmitFn,
) -> bool {
    let Some(words) = (!sm.is_null() && !name.is_null())
        .then(|| unsafe { slice(data, n, false) })
        .flatten()
    else {
        return false;
    };
    let (sm_str, fn_name) = unsafe { (CStr::from_ptr(sm), CStr::from_ptr(name)) };
    compile(words, sm_str, fn_name, "")
        .inspect(|ptx| unsafe { write(out, ptx.as_ptr(), ptx.len()) })
        .is_some()
}

/// Direct in-process pass entrypoint: returns 0 (unmodified), 1 (modified), or -1 (error).
///
/// # Safety
/// `ptx`/`target`/`words` must be readable for their lengths and `write` must accept `out`.
#[allow(unsafe_code)]
#[no_mangle]
unsafe extern "C" fn ptx_pass(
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
    let utf8 = |ptr, len| std::str::from_utf8(unsafe { slice(ptr, len, false)? }).ok();
    let Some(((ptx_str, tgt_str), insns)) = utf8(ptx, ptx_len)
        .zip(utf8(target, target_len))
        .zip(unsafe { slice(words, words_len, true) })
    else {
        return -1;
    };
    match process(id, ptx_str, tgt_str, insns) {
        Some((text, true)) => (unsafe { write(out, text.as_ptr(), text.len()) }, 1).1,
        Some((_, false)) => 0,
        None => -1,
    }
}
