// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Sole unsafe FFI boundary for `bpftime` and `bpftimetool`.
use crate::{shm_json, Result};
use bpftime_runtime::*;
use std::ffi::{c_char, CStr, CString, OsStr};
use std::os::unix::{ffi::OsStrExt, process::CommandExt};
use std::{io, process::Command, ptr::*, sync::atomic::*};

pub use bpftime_runtime::{Addr as Ptr, Str as Text};
#[cfg(frida)]
#[repr(C)]
struct GErr(u32, i32, Text);
pub static ACTIVE_PID: AtomicI32 = AtomicI32::new(0);

extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn signal(sig: i32, h: usize) -> usize;
    #[cfg(target_os = "linux")]
    static mut environ: *mut *mut c_char;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn syscall(nr: i64, ...) -> i64;
    #[cfg(target_os = "macos")]
    #[link_name = "_NSGetEnviron"]
    fn env_slot() -> *mut *mut *mut c_char;
}
#[cfg(frida)]
extern "C" {
    fn frida_init();
    fn frida_deinit();
    fn frida_injector_new() -> Ptr;
    fn frida_injector_close_sync(i: Ptr, c: Ptr, e: *mut *mut GErr);
    fn frida_unref(o: Ptr);
    #[cfg_attr(target_os = "linux", link_name = "_frida_g_error_free")]
    fn g_error_free(e: *mut GErr);
}
#[cfg(all(frida, target_os = "linux"))]
extern "C" {
    #[link_name = "frida_injector_inject_library_blob_sync"]
    fn f_inj(i: Ptr, p: i32, l: Ptr, en: Text, d: Text, c: Ptr, e: *mut *mut GErr) -> u32;
    fn _frida_g_bytes_new_static(d: *const u8, n: usize) -> Ptr;
    fn _frida_g_bytes_unref(b: Ptr);
    #[cfg(target_arch = "x86_64")]
    fn frida_injector_new_inprocess() -> Ptr;
    #[cfg(target_arch = "x86_64")]
    fn frida_get_main_context() -> Ptr;
    #[cfg(target_arch = "x86_64")]
    fn _frida_g_main_context_invoke(c: Ptr, f: extern "C" fn(Ptr) -> i32, d: Ptr);
}
#[cfg(all(frida, target_os = "macos"))]
extern "C" {
    #[link_name = "frida_injector_inject_library_file_sync"]
    fn f_inj(i: Ptr, p: i32, l: Ptr, en: Text, d: Text, c: Ptr, e: *mut *mut GErr) -> u32;
}

// Process, signal, and async-signal-safe pre_exec hooks.
pub fn kill_pid(pid: i32, sig: i32) -> i32 {
    unsafe { kill(pid, sig) }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn wait_status(pid: i32) -> Option<i32> {
    let mut raw = 0i32;
    loop {
        match unsafe { sys!(SYS_WAIT4, pid, &raw mut raw) } {
            r if r == -sys::abi::EINTR => {}
            r => return (r == pid as isize).then_some(raw),
        }
    }
}
pub fn set_signal(sig: i32, h: usize) -> io::Result<usize> {
    match unsafe { signal(sig, h) } {
        usize::MAX => Err(io::Error::last_os_error()),
        p => Ok(p),
    }
}

// Preserve SIGPIPE, swap raw envp, and optionally enable trace (mode=2) or detach (mode=1) before exec.
pub fn spawn_setup(cmd: &mut Command, env: Vec<CString>, keep_pipe: bool, mode: u8) {
    let mut envp: Vec<usize> = env.iter().map(|e| e.as_ptr() as usize).chain([0]).collect();
    let hook = move || {
        let (_keep, _, ptr) = (&env, mode, envp.as_mut_ptr().cast());
        if keep_pipe {
            set_signal(13, 1)?;
        }
        #[cfg(target_os = "linux")]
        {
            unsafe { environ = ptr };
            // Allow same-UID `bpftime detach` (including child helpers) under Yama ptrace_scope=1.
            if mode == 1 {
                let _ = unsafe { sys!(SYS_PRCTL, 0x5961_6d61, usize::MAX) };
            }
            #[cfg(target_arch = "x86_64")]
            if mode == 2 {
                _ = pt(0, 0, 0, 0);
            }
        }
        #[cfg(target_os = "macos")]
        unsafe {
            *env_slot() = ptr;
        }
        Ok(())
    };
    // SAFETY: signal, environ swap, prctl, and ptrace(TRACEME) are async-signal-safe; env stays live.
    unsafe { cmd.pre_exec(hook) };
}

// Shared-memory session lifecycle and CLI program execution boundary.
pub fn shm_ctl(mode: i32) {
    match mode {
        -2 => unsafe { bpftime_destroy_global_shm() },
        open_mode => unsafe { bpftime_initialize_global_shm(open_mode) },
    }
}
type RunOut = std::result::Result<(u64, u64), i32>;
pub(crate) fn run_prog(fd: i32, buf: &mut [u8], rep: u32, mode: u8) -> RunOut {
    // SAFETY: `bpftimetool run` executes a user-selected program from the opened global SHM.
    unsafe { run_program(fd, buf, rep, mode) }
}

// C ABI JSON snapshot entrypoints exported in `libbpftimetool.a`.
unsafe fn c_os<'a>(p: Text) -> Option<&'a OsStr> {
    (!p.is_null()).then(|| OsStr::from_bytes(unsafe { CStr::from_ptr(p) }.to_bytes()))
}
fn c_json(s: Option<&OsStr>, f: impl FnOnce(&OsStr) -> Result<()>) -> i32 {
    let Err(e) = s.ok_or_else(|| "null input".into()).and_then(f) else {
        return 0;
    };
    let io = e.downcast_ref::<io::Error>();
    errno_slot().set(io.and_then(io::Error::raw_os_error).unwrap_or(22));
    -1
}
/// # Safety
/// Pass a valid NUL-terminated path while the registry is quiescent.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_import_global_shm_from_json(file: Text) -> i32 {
    c_json(unsafe { c_os(file) }, shm_json::import_file)
}
/// # Safety
/// Pass a valid NUL-terminated path while handlers remain live.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_export_global_shm_to_json(file: Text) -> i32 {
    c_json(unsafe { c_os(file) }, |s| shm_json::export(s, |_| {}))
}
/// # Safety
/// Pass a valid NUL-terminated JSON string while the registry is quiescent.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_import_shm_handler_from_json(fd: i32, json: Text) -> i32 {
    c_json(unsafe { c_os(json) }, |s| shm_json::import_one(fd, s))
}

// Frida injector and GLib main-context FFI.
#[cfg(frida)]
pub fn frida_with<T>(work: impl FnOnce() -> T) -> T {
    unsafe { frida_init() };
    let res = work();
    unsafe { frida_deinit() };
    res
}
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
pub fn frida_invoke(cb: extern "C" fn(Ptr) -> i32) {
    unsafe { _frida_g_main_context_invoke(frida_get_main_context(), cb, null_mut()) };
}
#[cfg(frida)]
pub fn frida_inject(pid: i32, blob: &[u8], dat: &CStr, inproc: bool) -> Result<u32> {
    let inj = match inproc {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        true => unsafe { frida_injector_new_inprocess() },
        _ => unsafe { frida_injector_new() },
    };
    #[cfg(target_os = "linux")]
    let (lib, ep) = (
        unsafe { _frida_g_bytes_new_static(blob.as_ptr(), blob.len()) },
        c"bpftime_frida_bootstrap",
    );
    #[cfg(target_os = "macos")]
    let (lib, ep) = (blob.as_ptr().cast_mut().cast(), c"bpftime_agent_main");
    let (e, d, mut err) = (ep.as_ptr(), dat.as_ptr(), null_mut());
    let id = unsafe { f_inj(inj, pid, lib, e, d, null_mut(), &mut err) };
    unsafe {
        #[cfg(target_os = "linux")]
        _frida_g_bytes_unref(lib);
        frida_injector_close_sync(inj, null_mut(), null_mut());
        frida_unref(inj);
    }
    return_if!(err.is_null(), Ok(id));
    let m = unsafe { c_os((*err).2) }.map(|s| s.to_string_lossy().into_owned());
    unsafe { g_error_free(err) };
    Err(m.unwrap_or_else(|| "Frida injection failed".into()).into())
}

// Linux x86-64 ptrace syscall and linker `--wrap=ptrace` TCB guard.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn pt(pid: i32, op: i32, a: usize, d: usize) -> bool {
    unsafe { syscall(101, op as i64, pid as i64, a, d) == 0 }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn peek(pid: i32, req: i32, a: usize) -> Option<usize> {
    let mut w = 0usize;
    pt(pid, req, a, &raw mut w as usize).then_some(w)
}
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
fn finish_ptrace(req: i32, pid: i32, a: usize, regs: Option<&mut [usize; 27]>) -> Option<i64> {
    if let Some(t) = regs.filter(|r| r[21] == 0) {
        let mut cur = [0usize; 27];
        if pt(pid, 12, 0, cur.as_mut_ptr() as usize) && cur[21] != 0 {
            t[21] = cur[21];
        }
    }
    matches!(req, 1..=3).then(|| peek(pid, req, a).map_or(-1, |w| w as i64))
}
/// Preserve injected libc `FS_BASE` while Frida restores exec-stop registers.
/// # Safety
/// Invoked by linker `--wrap=ptrace` with valid `ptrace(2)` arguments.
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
#[no_mangle]
pub unsafe extern "C" fn __wrap_ptrace(req: i32, pid: i32, a: Ptr, d: Ptr) -> i64 {
    let (au, du) = (a as usize, d as usize);
    let active = pid == ACTIVE_PID.load(Ordering::Acquire) && !d.is_null();
    let p = match (req, active) {
        (13, true) => d.cast(),
        (0x4205, true) if au == 1 => match unsafe { *d.cast::<(*mut [usize; 27], usize)>() } {
            (p, n) if n >= size_of::<[usize; 27]>() => p,
            _ => null_mut(),
        },
        _ => null_mut(),
    };
    finish_ptrace(req, pid, au, unsafe { p.as_mut() })
        .unwrap_or_else(|| unsafe { syscall(101, req as i64, pid as i64, au, du) })
}
