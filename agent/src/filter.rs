//! Stack-only process admission before logging, SHM, or attach initialization.
use core::ffi::{c_char, CStr};

fn bytes(s: *const c_char) -> &'static [u8] {
    if s.is_null() {
        &[]
    } else {
        unsafe { CStr::from_ptr(s) }.to_bytes()
    }
}
mod admission {
    #![forbid(unsafe_code)]
    pub fn name_in_list(name: &[u8], list: &[u8]) -> bool {
        !name.is_empty()
            && list.split(|c| *c == b',').any(|token| {
                let mut start = 0;
                let mut end = token.len();
                while matches!(token.get(start), Some(b' ' | b'\t')) {
                    start += 1;
                }
                while end > start && matches!(token.get(end - 1), Some(b' ' | b'\t')) {
                    end -= 1;
                }
                name.iter().eq(token.iter().skip(start).take(end - start))
            })
    }
    pub fn skips(deny: &[u8], allow: &[u8], argv0: &[u8], exe: &[u8]) -> bool {
        name_in_list(argv0, deny)
            || name_in_list(exe, deny)
            || (!allow.is_empty() && !name_in_list(argv0, allow) && !name_in_list(exe, allow))
    }
    pub fn deleted_marker_start(path: &[u8]) -> Option<usize> {
        path.strip_suffix(b" (deleted)").map(|prefix| prefix.len())
    }
}

#[no_mangle]
pub extern "C" fn bpftime_agent_process_name_in_list(
    name: *const c_char,
    list: *const c_char,
) -> bool {
    admission::name_in_list(bytes(name), bytes(list))
}
#[no_mangle]
pub extern "C" fn bpftime_agent_strip_deleted_marker(buf: *mut c_char) {
    if let Some(at) = admission::deleted_marker_start(bytes(buf)) {
        unsafe {
            *buf.add(at) = 0;
        }
    }
}
#[no_mangle]
pub extern "C" fn bpftime_agent_process_filter_skips(
    deny: *const c_char,
    allow: *const c_char,
    argv0: *const c_char,
    exe: *const c_char,
) -> bool {
    admission::skips(bytes(deny), bytes(allow), bytes(argv0), bytes(exe))
}

#[cfg(target_os = "linux")]
extern "C" {
    static program_invocation_short_name: *const c_char;
    fn readlink(path: *const c_char, buf: *mut c_char, size: usize) -> isize;
}
#[cfg(target_os = "macos")]
extern "C" {
    fn getprogname() -> *const c_char;
}

/// The libc-start interposer supplies argv[0] because musl initializes its
/// program-name symbol only after entering the real libc startup path.
#[no_mangle]
pub extern "C" fn bpftime_agent_should_skip_process(
    invalid: bool,
    deny: *const c_char,
    allow: *const c_char,
    argv0: *const c_char,
) -> bool {
    if invalid {
        return true;
    }
    if (deny.is_null() || bytes(deny).is_empty()) && (allow.is_null() || bytes(allow).is_empty()) {
        return false;
    }
    #[cfg(target_os = "linux")]
    let argv0 = if argv0.is_null() {
        unsafe { program_invocation_short_name }
    } else {
        argv0
    };
    #[cfg(target_os = "macos")]
    let argv0 = if argv0.is_null() {
        unsafe { getprogname() }
    } else {
        argv0
    };
    let mut exe_buf = [0u8; 4096];
    let mut exe: *const c_char = core::ptr::null();
    #[cfg(target_os = "linux")]
    {
        let n = unsafe {
            readlink(
                b"/proc/self/exe\0".as_ptr().cast(),
                exe_buf.as_mut_ptr().cast(),
                exe_buf.len() - 1,
            )
        };
        if n > 0 {
            let n = (n as usize).min(exe_buf.len() - 1);
            if let Some(last) = exe_buf.get_mut(n) {
                *last = 0;
            }
            bpftime_agent_strip_deleted_marker(exe_buf.as_mut_ptr().cast());
            let slash = exe_buf
                .get(..n)
                .and_then(|s| s.iter().rposition(|c| *c == b'/'))
                .map_or(0, |i| i + 1);
            exe = unsafe { exe_buf.as_ptr().add(slash).cast() };
        }
    }
    bpftime_agent_process_filter_skips(deny, allow, argv0, exe)
}
