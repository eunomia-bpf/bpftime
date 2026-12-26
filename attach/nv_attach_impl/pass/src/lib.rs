// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt::Write;

mod patch;
pub use patch::{compile, kernel, process, reads};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rules {
    pub require_entry: bool,
    pub require_ret: bool,
    pub ptx_version_min: Option<f64>,
}

const DEFAULT_RULES: Rules = Rules {
    require_entry: false,
    require_ret: false,
    ptx_version_min: None,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassSpec {
    pub id: usize,
    pub name: &'static str,
    pub attach_type: i32,
    pub includes: &'static [&'static str],
    pub excludes: &'static [&'static str],
    pub stub: Option<&'static str>,
    pub rules: Rules,
}

impl PassSpec {
    pub fn matches(&self, attach_type: i32, point: &str) -> bool {
        self.attach_type == attach_type
            && self.includes.iter().any(|p| point.starts_with(p))
            && !self.excludes.contains(&point)
    }
}

pub const PASSES: [PassSpec; 3] = [
    PassSpec {
        id: 0,
        name: "kprobe_entry",
        attach_type: 8,
        includes: &["kprobe/"],
        excludes: &["kprobe/__memcapture"],
        stub: Some("__bpftime_cuda__kernel_trace"),
        rules: DEFAULT_RULES,
    },
    PassSpec {
        id: 1,
        name: "kretprobe",
        attach_type: 9,
        includes: &["kretprobe/"],
        excludes: &[],
        stub: None,
        rules: DEFAULT_RULES,
    },
    PassSpec {
        id: 2,
        name: "kprobe_memcapture",
        attach_type: 8,
        includes: &["kprobe/__memcapture"],
        excludes: &[],
        stub: None,
        rules: DEFAULT_RULES,
    },
];

pub fn validate(ptx: &str, rules: &Rules) -> bool {
    if rules.require_entry && !ptx.contains(".visible .entry")
        || rules.require_ret && !ptx.contains("\n    ret;") && !ptx.contains("\n\tret;")
    {
        return false;
    }
    let version = |s: &str| s.split_whitespace().next()?.parse::<f64>().ok();
    let have = ptx
        .lines()
        .find_map(|l| l.strip_prefix(".version"))
        .and_then(version);
    !matches!((have, rules.ptx_version_min), (Some(a), Some(b)) if a < b)
}

pub fn headers(ptx: &str, keep_first: bool) -> String {
    let prefixes = [".version", ".target", ".address_size", "//"];
    let mut seen = [!keep_first; 4];
    let mut out = String::with_capacity(ptx.len());
    for line in ptx.split_terminator('\n') {
        let duplicate = prefixes
            .iter()
            .position(|p| line.starts_with(p))
            .is_some_and(|i| std::mem::replace(&mut seen[i], true));
        if !duplicate {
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
    for statement in body.split_inclusive(';') {
        let (prefix, decl) = statement.split_once(".extern").unwrap_or((statement, ""));
        let helper = decl.ends_with(';')
            && decl.split_whitespace().next() == Some(".func")
            && decl.contains("func_retval0")
            && decl.contains("_bpf_helper_ext_");
        out.push_str(if helper { prefix } else { statement });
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
            length: usize,
            out: *mut c_void,
            write: EmitFn,
        );
    }
    extern "C" fn receive(out: *mut c_void, data: *const u8, len: usize) {
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        if let Ok(s) = std::str::from_utf8(bytes) {
            unsafe { *out.cast::<String>() = compiled(s) };
        }
    }
    let mut ptx = String::new();
    let [ir, sm, name] = [ir, sm, name].map(CStr::as_ptr);
    let out = (&raw mut ptx).cast();
    unsafe { ptx_emit(ir, sm, name, sites.as_ptr(), sites.len(), out, receive) }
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
    let words = unsafe { std::slice::from_raw_parts(data, n) };
    let sm = unsafe { CStr::from_ptr(sm) };
    let name = unsafe { CStr::from_ptr(name) };
    let Some(ptx) = compile(words, sm, name, "") else {
        return false;
    };
    unsafe { write(out, ptx.as_ptr(), ptx.len()) };
    true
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
    if ptx.is_null()
        || target.is_null()
        || (words_len > 0 && words.is_null())
        || words_len > isize::MAX as usize / 8
    {
        return -1;
    }
    let (Ok(ptx), Ok(target)) = (
        std::str::from_utf8(unsafe { std::slice::from_raw_parts(ptx, ptx_len) }),
        std::str::from_utf8(unsafe { std::slice::from_raw_parts(target, target_len) }),
    ) else {
        return -1;
    };
    let words = if words_len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(words, words_len) }
    };
    match process(id, ptx, target, words) {
        Some((text, true)) => {
            unsafe { write(out, text.as_ptr(), text.len()) };
            1
        }
        Some((_, false)) => 0,
        None => -1,
    }
}
