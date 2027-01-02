// SPDX-License-Identifier: MIT
#![no_std]
#![deny(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![cfg_attr(not(test), deny(clippy::expect_used))]
extern crate alloc;

use alloc::string::String;
use core::ffi::{c_char, c_void, CStr};
use core::fmt::Write;
use core::ptr::NonNull;
use core::slice::from_raw_parts;

mod patch;
pub use patch::{compile, kernel, process, reads};

pub fn headers(ptx: &str, keep_first: bool) -> String {
    let mut seen = [!keep_first; 4];
    let mut out = String::with_capacity(ptx.len());
    for line in ptx.split_terminator('\n') {
        let dup = [".version", ".target", ".address_size", "//"]
            .iter()
            .position(|prefix| line.starts_with(prefix))
            .is_some_and(|idx| core::mem::replace(&mut seen[idx], true));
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

type Sym = NonNull<c_char>;
type Ptr<T = c_void> = NonNull<T>;
type Opt<T = c_void> = Option<Ptr<T>>;
type EmitFn = unsafe extern "C" fn(Opt, Ptr<u8>, usize);
type RecvFn = unsafe extern "C" fn(Ptr, Opt<u8>, usize);

extern "C" {
    fn ptx_emit(ir: Sym, sm: Sym, nm: Sym, sites: Ptr<u8>, len: usize, out: Ptr, write: RecvFn);
}

fn buf<T>(val: &[T]) -> NonNull<T> {
    NonNull::from(val).cast()
}

// Validate C-ABI non-nullness, alignment, and isize::MAX slice length bounds in safe Rust.
fn valid<T>(ptr: Opt<T>, len: usize, null_ok: bool) -> Option<Opt<T>> {
    let max = isize::MAX as usize / size_of::<T>().max(1);
    let ok = ptr.is_some_and(|addr| addr.as_ptr().is_aligned() && len <= max);
    (ok || (null_ok && len == 0)).then_some(ptr)
}

#[allow(unsafe_code)]
pub(crate) fn emit(ir: &CStr, sm: &CStr, name: &CStr, sites: &str) -> Option<String> {
    extern "C" fn receive(out: Ptr, data: Opt<u8>, len: usize) {
        let raw = valid(data, len, false).flatten();
        let bytes = raw.map(|ptr| unsafe { from_raw_parts(ptr.as_ptr(), len) });
        if let Some(ptx) = bytes.and_then(|slice| core::str::from_utf8(slice).ok()) {
            unsafe { *out.cast::<String>().as_mut() = compiled(ptx) };
        }
    }
    let mut ptx = String::new();
    let [ir, sm, nm] = [ir, sm, name].map(|val| buf(val.to_bytes_with_nul()).cast());
    let (sp, dst) = (buf(sites.as_bytes()), NonNull::from(&mut ptx).cast());
    unsafe { ptx_emit(ir, sm, nm, sp, sites.len(), dst, receive) };
    (!ptx.is_empty()).then_some(ptx)
}

/// # Safety
/// `data` must point to `len` eBPF instructions, `sm`/`name` must be NUL-terminated,
/// and `write` must accept `out`.
#[allow(unsafe_code)]
#[no_mangle]
unsafe extern "C" fn ptx_compile(
    data: Opt<u64>,
    len: usize,
    sm: Opt<c_char>,
    name: Opt<c_char>,
    out: Opt,
    write: EmitFn,
) -> bool {
    let (Some(sm), Some(nm), Some(wp)) = (sm, name, valid(data, len, false).flatten()) else {
        return false;
    };
    let words = unsafe { from_raw_parts(wp.as_ptr(), len) };
    let (sm_s, nm_s) = unsafe { (CStr::from_ptr(sm.as_ptr()), CStr::from_ptr(nm.as_ptr())) };
    let emit = |ptx: &String| unsafe { write(out, buf(ptx.as_bytes()), ptx.len()) };
    compile(words, sm_s, nm_s, "").inspect(emit).is_some()
}

/// Direct in-process pass entrypoint: returns 0 (unmodified), 1 (modified), or -1 (error).
///
/// # Safety
/// `ptx`/`target`/`words` must be readable for their lengths and `write` must accept `out`.
#[allow(unsafe_code)]
#[no_mangle]
unsafe extern "C" fn ptx_pass(
    id: usize,
    ptx: Opt<u8>,
    ptx_len: usize,
    target: Opt<u8>,
    target_len: usize,
    words: Opt<u64>,
    words_len: usize,
    out: Opt,
    write: EmitFn,
) -> i32 {
    let text = |raw, len| {
        core::str::from_utf8(unsafe { from_raw_parts(valid(raw, len, false)??.as_ptr(), len) }).ok()
    };
    let insns = |ptr: Ptr<u64>| unsafe { from_raw_parts(ptr.as_ptr(), words_len) };
    let res = (|| {
        let code = valid(words, words_len, true)?.map_or(&[][..], insns);
        process(id, text(ptx, ptx_len)?, text(target, target_len)?, code)
    })();
    res.map_or(-1, |(body, changed)| {
        if changed {
            unsafe { write(out, buf(body.as_bytes()), body.len()) };
        }
        i32::from(changed)
    })
}
