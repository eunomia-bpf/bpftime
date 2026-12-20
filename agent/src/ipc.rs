use core::ffi::{c_char, c_void, CStr};
use core::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use crate::ffi::*;
use crate::core::{bpftime_agent_perform_detach, refresh_session};
const MAX_REQUEST: usize = 16384;
static STARTED: AtomicBool = AtomicBool::new(false); static STOP: AtomicBool = AtomicBool::new(false);
static FD: AtomicI32 = AtomicI32::new(-1);

#[cfg(target_os = "linux")]
extern "C" {
    fn socket(domain: i32, kind: i32, protocol: i32) -> i32;
    fn bind(fd: i32, addr: *const SockaddrUn, len: u32) -> i32;
    fn connect(fd: i32, addr: *const SockaddrUn, len: u32) -> i32;
    fn listen(fd: i32, backlog: i32) -> i32;
    fn accept4(fd: i32, addr: *mut c_void, len: *mut u32, flags: i32) -> i32;
    fn recv(fd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    fn send(fd: i32, buf: *const u8, len: usize, flags: i32) -> isize;
    fn shutdown(fd: i32, how: i32) -> i32; fn close(fd: i32) -> i32;
    fn getsockopt(fd: i32, level: i32, name: i32, value: *mut Ucred, len: *mut u32) -> i32;
    fn setsockopt(fd: i32, level: i32, name: i32, value: *const Timeval, len: u32) -> i32;
    fn pthread_create(thread: *mut usize, attr: *const c_void, f: extern "C" fn(*mut c_void) -> *mut c_void, arg: *mut c_void) -> i32;
    fn pthread_detach(thread: usize) -> i32; fn usleep(usec: u32) -> i32;
    fn __errno_location() -> *mut i32;
    fn dl_iterate_phdr(f: unsafe extern "C" fn(*mut DlPhdrInfo, usize, *mut c_void) -> i32, data: *mut c_void) -> i32;
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> i32;
}
#[cfg(target_os = "macos")] extern "C" { fn close(fd: i32) -> i32; }
#[repr(C)] struct Timeval { sec: i64, usec: i64 }
#[repr(C)] struct Ucred { pid: u32, uid: u32, gid: u32 }
#[repr(C)] struct SockaddrUn { family: u16, path: [u8; 108] }
#[cfg(target_os = "linux")] #[repr(C)] struct DlPhdrInfo { addr: usize, name: *const c_char }
#[cfg(target_os = "linux")] #[repr(C)] struct DlInfo { fname: *const c_char, base: *mut c_void, sname: *const c_char, saddr: *mut c_void }

fn put(buf: &mut [u8], n: &mut usize, b: u8) { if let Some(slot) = buf.get_mut(*n) { *slot = b; *n += 1; } }
fn put_bytes(buf: &mut [u8], n: &mut usize, src: &[u8]) { for &b in src { put(buf, n, b); } }
fn decimal(buf: &mut [u8], pos: &mut usize, mut value: u64) {
    let (mut tmp, mut n) = ([0u8; 20], 0);
    while let Some(slot) = tmp.get_mut(n) {
        *slot = b'0' + (value % 10) as u8; n += 1; value /= 10; if value == 0 { break; }
    }
    while n > 0 { n -= 1; if let Some(&b) = tmp.get(n) { put(buf, pos, b); } }
}
#[cfg(target_os = "linux")] fn address(pid: i32) -> (SockaddrUn, u32) {
    let mut addr = SockaddrUn { family: 1, path: [0; 108] };
    let mut at = 1;
    put_bytes(&mut addr.path, &mut at, b"bpftime-agent-");
    decimal(&mut addr.path, &mut at, pid as u64);
    (addr, (2 + at) as u32)
}
#[cfg(target_os = "linux")] fn set_timeout(fd: i32) {
    let tv = Timeval { sec: 1, usec: 0 };
    let len = core::mem::size_of::<Timeval>() as u32;
    unsafe { setsockopt(fd, 1, 20, &tv, len); setsockopt(fd, 1, 21, &tv, len); }
}

#[no_mangle] pub extern "C" fn bpftime_agent_try_forward(data: *const c_char) -> bool {
    #[cfg(not(target_os = "linux"))] { let _ = data; false }
    #[cfg(target_os = "linux")] {
        let len = if data.is_null() { 0 } else { unsafe { CStr::from_ptr(data) }.to_bytes().len() };
        if len > MAX_REQUEST - 8 { return false; }
        let mut req = [0u8; MAX_REQUEST];
        let mut at = 0; put_bytes(&mut req, &mut at, b"refresh ");
        if len > 0 { unsafe { core::ptr::copy_nonoverlapping(data.cast::<u8>(), req.as_mut_ptr().add(8), len) }; }
        let (addr, addr_len) = address(unsafe { getpid() });
        let fd = unsafe { socket(1, 1 | 0o2000000, 0) };
        if fd < 0 { return false; }
        set_timeout(fd);
        let mut ok = unsafe { connect(fd, &addr, addr_len) == 0 };
        let (total, mut off) = (8 + len, 0);
        while ok && off < total {
            let n = unsafe { send(fd, req.as_ptr().add(off), total - off, 0x4000) };
            if n > 0 { off += n as usize; }
            else if n < 0 && unsafe { *__errno_location() } == 4 { continue; }
            else { ok = false; }
        }
        if ok { unsafe { shutdown(fd, 1); } }
        unsafe { close(fd); } ok
    }
}

type ControlFn = unsafe extern "C" fn(*const c_char);
#[cfg(target_os = "linux")] unsafe extern "C" fn iterate(info: *mut DlPhdrInfo, _: usize, data: *mut c_void) -> i32 {
    let ctx = &mut *(data as *mut FindCtx);
    if info.is_null() || (*info).name.is_null() || *(*info).name == 0 { return 0; }
    if !ctx.self_name.is_null() && CStr::from_ptr((*info).name).to_bytes() == CStr::from_ptr(ctx.self_name).to_bytes() { return 0; }
    let handle = dlopen((*info).name, RTLD_NOLOAD | RTLD_NOW);
    if handle.is_null() { return 0; }
    let sym = dlsym(handle, b"bpftime_agent_control\0".as_ptr().cast());
    if !sym.is_null() {
        let f: ControlFn = core::mem::transmute(sym);
        if !core::ptr::fn_addr_eq(f, ctx.current) { ctx.found = Some(f); dlclose(handle); return 1; }
    }
    dlclose(handle); 0
}
pub fn find_other(current: ControlFn) -> Option<ControlFn> {
    let sym = unsafe { dlsym(RTLD_NEXT, b"bpftime_agent_control\0".as_ptr().cast()) };
    if !sym.is_null() {
        let f: ControlFn = unsafe { core::mem::transmute(sym) };
        if !core::ptr::fn_addr_eq(f, current) { return Some(f); }
    }
    #[cfg(target_os = "linux")] {
        let mut self_info = core::mem::MaybeUninit::<DlInfo>::zeroed();
        let mut self_name = core::ptr::null();
        if unsafe { dladdr(current as *const c_void, self_info.as_mut_ptr()) } != 0 { self_name = unsafe { (*self_info.as_ptr()).fname }; }
        let mut ctx = FindCtx { self_name, found: None, current };
        unsafe { dl_iterate_phdr(iterate, (&mut ctx as *mut FindCtx).cast()); }
        ctx.found
    }
    #[cfg(not(target_os = "linux"))] { None }
}
#[cfg(target_os = "linux")] struct FindCtx { self_name: *const c_char, found: Option<ControlFn>, current: ControlFn }

/// Iterate `k=v` pairs separated by semicolons, spaces, or tabs.
pub fn for_each_kv(data: *const c_char, mut f: impl FnMut(&[u8], &[u8]) -> bool) {
    if data.is_null() { return; }
    let s = unsafe { CStr::from_ptr(data) }.to_bytes();
    for item in s.split(|c| matches!(c, b';' | b' ' | b'\t')) {
        if item.is_empty() { continue; }
        if let Some(eq) = item.iter().position(|c| *c == b'=') {
            if let (Some(key), Some(value)) = (item.get(..eq), item.get(eq + 1..)) { if !f(key, value) { return; } }
        }
    }
}
#[no_mangle] pub extern "C" fn bpftime_agent_parse_force_reinit(data: *const c_char) -> bool {
    let mut result = false;
    for_each_kv(data, |key, value| {
        if key == b"force_reinit" { result = value == b"1" || value == b"true" || value == b"yes"; return false; }
        true
    });
    result
}
#[no_mangle] pub extern "C" fn bpftime_agent_apply_kv_overrides(data: *const c_char) {
    for_each_kv(data, |key, value| {
        let name: &[u8] = if key == b"cuda_late_ptx_dir" { b"BPFTIME_CUDA_LATE_PTX_DIR\0" }
        else if key == b"cuda_disable_cuobjdump" { b"BPFTIME_CUDA_DISABLE_CUOBJDUMP\0" }
        else { return true; };
        if value.len() >= 4096 {
            unsafe { bpftime_agent_backend_log(0, b"bpftime-agent: ignoring oversized CUDA override\0".as_ptr()) };
            return true;
        }
        let mut buf = [0u8; 4096];
        let mut at = 0; put_bytes(&mut buf, &mut at, value);
        unsafe { setenv(name.as_ptr().cast(), buf.as_ptr().cast(), 1); }
        true
    });
}

#[cfg(target_os = "linux")]
fn response(buf: &mut [u8], rc: i32, op: &[u8]) -> usize {
    let mut n = 0;
    if rc == 0 { put_bytes(buf, &mut n, b"ok\n"); return n; }
    put_bytes(buf, &mut n, b"err ");
    put_bytes(buf, &mut n, op);
    put(buf, &mut n, b' ');
    if rc < 0 { put(buf, &mut n, b'-'); }
    decimal(buf, &mut n, rc.unsigned_abs() as u64);
    put(buf, &mut n, b'\n'); n
}
#[cfg(target_os = "linux")]
extern "C" fn worker(_: *mut c_void) -> *mut c_void {
    let (mut req, mut resp) = ([0u8; MAX_REQUEST + 2], [0u8; 64]);
    loop {
        if STOP.load(Ordering::Acquire) { return core::ptr::null_mut(); }
        let cfd = unsafe { accept4(FD.load(Ordering::Acquire), core::ptr::null_mut(), core::ptr::null_mut(), 0o2000000) };
        if cfd < 0 {
            if unsafe { *__errno_location() } == 4 { continue; }
            if STOP.load(Ordering::Acquire) { return core::ptr::null_mut(); }
            unsafe { usleep(10_000); } continue;
        }
        let mut cred = Ucred { pid: 0, uid: 0, gid: 0 };
        let mut clen = core::mem::size_of::<Ucred>() as u32;
        if unsafe { getsockopt(cfd, 1, 17, &mut cred, &mut clen) } != 0 || (cred.uid != 0 && cred.uid != unsafe { geteuid() }) {
            unsafe { close(cfd); } continue;
        }
        set_timeout(cfd);
        let mut len = 0usize;
        while len <= MAX_REQUEST {
            let n = unsafe { recv(cfd, req.as_mut_ptr().add(len), MAX_REQUEST + 1 - len, 0) };
            if n > 0 { len += n as usize; continue; }
            if n < 0 && unsafe { *__errno_location() } == 4 { continue; }
            break;
        }
        if len > MAX_REQUEST {
            unsafe {
                send(cfd, b"err too_large\n".as_ptr(), 14, 0x4000); shutdown(cfd, 1);
                for _ in 0..16 { if recv(cfd, req.as_mut_ptr(), req.len(), 0x40) <= 0 { break; } }
                close(cfd);
            }
            continue;
        }
        while len > 0 && matches!(req.get(len - 1), Some(b'\n' | b'\r' | 0)) { len -= 1; }
        if let Some(slot) = req.get_mut(len) { *slot = 0; }
        let out_len = if len >= 8 && req.get(..8) == Some(b"refresh ") {
            response(&mut resp, refresh_session(unsafe { req.as_ptr().add(8).cast() }), b"refresh")
        } else if len == 6 && req.get(..6) == Some(b"detach") {
            response(&mut resp, bpftime_agent_perform_detach(), b"detach")
        } else if len == 6 && req.get(..6) == Some(b"status") {
            let epoch = unsafe { bpftime_agent_backend_epoch() };
            let mut n = 0;
            if epoch == u64::MAX - 1 {
                put_bytes(&mut resp, &mut n, b"epoch_seq=missing\n"); n
            } else {
                put_bytes(&mut resp, &mut n, b"epoch_seq=");
                decimal(&mut resp, &mut n, epoch); put(&mut resp, &mut n, b'\n'); n
            }
        } else { let mut n = 0; put_bytes(&mut resp, &mut n, b"unknown\n"); n };
        unsafe { send(cfd, resp.as_ptr(), out_len, 0x4000); close(cfd); }
    }
}
#[cfg(target_os = "linux")] extern "C" fn stop_server() {
    STOP.store(true, Ordering::Release);
    let fd = FD.swap(-1, Ordering::AcqRel);
    if fd >= 0 { unsafe { close(fd); } }
}
#[no_mangle] pub extern "C" fn bpftime_agent_start_ipc(injected: bool, enabled: bool) {
    #[cfg(not(target_os = "linux"))] { let _ = (injected, enabled); }
    #[cfg(target_os = "linux")] {
        if !injected && !enabled || STARTED.swap(true, Ordering::AcqRel) { return; }
        let (addr, len) = address(unsafe { getpid() });
        let fd = unsafe { socket(1, 1 | 0o2000000, 0) };
        if fd < 0 { unsafe { bpftime_agent_backend_ipc_error(0); } return; }
        if unsafe { bind(fd, &addr, len) } != 0 { unsafe { bpftime_agent_backend_ipc_error(1); close(fd); } return; }
        if unsafe { listen(fd, 8) } != 0 { unsafe { bpftime_agent_backend_ipc_error(2); close(fd); } return; }
        FD.store(fd, Ordering::Release); STOP.store(false, Ordering::Release);
        let mut tid = 0usize;
        if unsafe { pthread_create(&mut tid, core::ptr::null(), worker, core::ptr::null_mut()) } != 0 {
            STOP.store(true, Ordering::Release); FD.store(-1, Ordering::Release);
            unsafe { close(fd); } return;
        }
        unsafe { pthread_detach(tid); atexit(stop_server); }
    }
}
