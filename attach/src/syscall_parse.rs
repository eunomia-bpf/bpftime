use std::ffi::{c_char, CString};
pub type Lookup = Option<extern "C" fn(i32, i32, *const c_char, *mut c_char, usize) -> i32>;
const ENOENT: i32 = -2; const EINVAL: i32 = -22; const EEXIST: i32 = -17; const BASE: i32 = 0x40000000;
fn nr(lookup: Lookup, name: &str) -> Option<i32> {
    if name.is_empty() { return None; }
    let name = CString::new(name).ok()?; let id = lookup?(0, 0, name.as_ptr(), std::ptr::null_mut(), 0);
    (id >= 0).then_some(id)
}
fn tracepoint(lookup: Lookup, id: i32) -> Option<String> {
    let f = lookup?;
    let len = f(1, id, std::ptr::null(), std::ptr::null_mut(), 0);
    if len <= 0 { return None; } let mut buf = vec![0; len as usize];
    (f(1, id, std::ptr::null(), buf.as_mut_ptr().cast(), buf.len()) > 0)
        .then(|| String::from_utf8_lossy(&buf[..buf.len() - 1]).into_owned())
}
fn decimal(s: &str) -> Option<i32> {
    let digits = s.strip_prefix('-').unwrap_or(s);
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse().ok()).flatten()
}
pub fn synthetic_id(event: &str, lookup: Lookup) -> i32 {
    match event {
        "raw_syscalls/sys_enter" => return BASE, "raw_syscalls/sys_exit" => return BASE + 1, _ => {}
    }
    let (enter, name) = if let Some(n) = event.strip_prefix("syscalls/sys_enter_") { (true, n) }
        else if let Some(n) = event.strip_prefix("syscalls/sys_exit_") { (false, n) } else { return 0; };
    match nr(lookup, name) {
        Some(n) if n < (i32::MAX - BASE) / 2 - 1 => BASE + 2 * (n + 1) + !enter as i32, _ => 0,
    }
}
// Existing C++ enum values and -ENOENT/-EINVAL/-EEXIST errors are retained.
pub fn parse(input: &[u8], lookup: Lookup, out: &mut [i32; 4]) -> i32 {
    out.copy_from_slice(&[-1, 1, 0, 0]); // sys_nr, enter, event, ABI
    let Ok(s) = std::str::from_utf8(input) else { return EINVAL; };
    let mut name = "";
    if let Some(n) = s.strip_prefix("__x64_sys_").or_else(|| s.strip_prefix("__arm64_sys_")) { name = n; }
    else if s == "__sys_connect" { name = "connect"; out[3] = 3; }
    else if s == "__sys_accept4" { name = "accept4"; out[3] = 4; }
    else if let Some(n) = s.strip_prefix("do_") {
        name = n;
        if n == "mmap" { out[3] = 1; }
        if n == "munmap" { out[3] = 2; }
    }
    if !name.is_empty() {
        return match nr(lookup, name) { Some(n) => { out[0] = n; 0 }, None => ENOENT };
    }
    let Some(id) = decimal(s) else { return EINVAL; };
    if id >= BASE {
        let (offset, n) = (id - BASE, (id - BASE) / 2 - 1);
        if n >= 0 && !lookup.is_some_and(|f| f(2, n, std::ptr::null(), std::ptr::null_mut(), 0) != 0) { return EINVAL; }
        out[0] = n; out[1] = (offset % 2 == 0) as i32;
        return 0;
    }
    let Some(tp) = tracepoint(lookup, id) else { return EEXIST; };
    match tp.as_str() {
        "sched_process_fork" => { out[2] = 1; return 0; }
        "sched_process_exec" => { out[2] = 2; return 0; }
        "sched_process_exit" => { out[2] = 3; return 0; }
        "*SYS_ENTER" => return 0,
        "*SYS_EXIT" => { out[1] = 0; return 0; }, _ => {}
    }
    let (enter, name) = if let Some(n) = tp.strip_prefix("sys_enter_") { (1, n) }
        else if let Some(n) = tp.strip_prefix("sys_exit_") { (0, n) } else { return EEXIST; };
    match nr(lookup, name) { Some(n) => { out[0] = n; out[1] = enter; 0 }, None => EEXIST }
}
