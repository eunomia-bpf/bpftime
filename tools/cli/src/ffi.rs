// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Sole unsafe FFI boundary for `bpftime` and `bpftimetool`.
use crate::{shm_json, Result};
use bpftime_runtime::*;
use std::ffi::{c_char, c_void, CStr, CString, OsStr};
use std::os::unix::{ffi::OsStrExt, process::CommandExt};
use std::{fs, io, path::Path, process::Command, ptr::*, sync::atomic::*};

pub type Ptr = *mut c_void;
pub type Text = *const c_char;
#[repr(C)]
struct GErr(u32, i32, Text);
pub static ACTIVE_PID: AtomicI32 = AtomicI32::new(0);

extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, st: *mut i32, f: i32) -> i32;
    fn signal(sig: i32, h: usize) -> usize;
    #[cfg(target_os = "linux")]
    fn geteuid() -> u32;
    #[cfg(target_os = "linux")]
    fn prctl(opt: i32, ...) -> i32;
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    fn errno() -> *mut i32;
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
    #[cfg_attr(
        target_os = "linux",
        link_name = "frida_injector_inject_library_blob_sync"
    )]
    #[cfg_attr(
        target_os = "macos",
        link_name = "frida_injector_inject_library_file_sync"
    )]
    fn f_inj(i: Ptr, p: i32, l: Ptr, en: Text, d: Text, c: Ptr, e: *mut *mut GErr) -> u32;
}
#[cfg(all(frida, target_os = "linux"))]
extern "C" {
    fn _frida_g_bytes_new_static(d: *const u8, n: usize) -> Ptr;
    fn _frida_g_bytes_unref(b: Ptr);
    #[cfg(target_arch = "x86_64")]
    fn frida_injector_new_inprocess() -> Ptr;
    #[cfg(target_arch = "x86_64")]
    fn frida_get_main_context() -> Ptr;
    #[cfg(target_arch = "x86_64")]
    fn _frida_g_main_context_invoke(c: Ptr, f: extern "C" fn(Ptr) -> i32, d: Ptr);
}

// Process, signal, uid, and async-signal-safe pre_exec hooks.
#[cfg(target_os = "linux")]
pub fn euid() -> u32 {
    unsafe { geteuid() }
}
pub fn kill_pid(pid: i32, sig: i32) -> i32 {
    unsafe { kill(pid, sig) }
}
pub fn wait_raw(pid: i32, st: &mut i32) -> i32 {
    unsafe { waitpid(pid, st, 0) }
}
pub fn set_signal(sig: i32, h: usize) -> io::Result<usize> {
    match unsafe { signal(sig, h) } {
        usize::MAX => Err(io::Error::last_os_error()),
        p => Ok(p),
    }
}

// Preserve SIGPIPE, swap raw envp, and optionally enable trace/detach before exec.
pub fn spawn_setup(
    cmd: &mut Command,
    keep_pipe: bool,
    env: Vec<CString>,
    trace: bool,
    detach: bool,
) {
    let mut envp: Vec<usize> = env.iter().map(|e| e.as_ptr() as usize).chain([0]).collect();
    let hook = move || {
        let (_keep, _, _) = (&env, trace, detach);
        if keep_pipe {
            set_signal(13, 1)?;
        }
        #[cfg(target_os = "linux")]
        unsafe {
            environ = envp.as_mut_ptr().cast()
        };
        #[cfg(target_os = "macos")]
        unsafe {
            *env_slot() = envp.as_mut_ptr().cast()
        };
        // Allow same-UID `bpftime detach` (including child helpers) under Yama ptrace_scope=1.
        #[cfg(target_os = "linux")]
        if detach {
            unsafe { prctl(0x5961_6d61, usize::MAX, 0usize, 0usize, 0usize) };
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if trace {
            _ = pt(0, 0, 0, 0);
        }
        Ok(())
    };
    // SAFETY: signal, environ swap, prctl, and ptrace(TRACEME) are async-signal-safe; env stays live.
    unsafe { cmd.pre_exec(hook) };
}

// Shared-memory lifecycle, handler snapshot, publication, and standalone VM execution FFI.
pub fn shm_ctl(mode: i32) {
    match mode {
        -1 => unsafe { bpftime_remove_global_shm() },
        -2 => unsafe { bpftime_destroy_global_shm() },
        m => unsafe { bpftime_initialize_global_shm(m) },
    }
}
pub fn shm_name() -> Vec<u8> {
    // Startup populates the NUL-terminated SHM name before main.
    let p = unsafe { (*agent_config()).global_shm_name.as_ptr() };
    unsafe { CStr::from_ptr(p) }.to_bytes().to_vec()
}
pub fn shm_pids(srv: bool) -> Option<Vec<i32>> {
    let s = unsafe { pid_slots(srv) }?;
    Some(
        s.iter()
            .map(|a| a.load(Ordering::Acquire))
            .filter(|&p| p > 0)
            .collect(),
    )
}
// Copy descriptor, bytecode, and name while the registry is quiescent.
pub(crate) fn snapshot(fd: i32, k: i32, miss: &str) -> Result<(Handler, Vec<u64>, Option<String>)> {
    let h = handler_fields(fd, k, Handler::snapshot).ok_or(miss)?;
    let mut w = Vec::new();
    if h.kind == 3 {
        let ok = h.aux != 0 && h.aux.checked_mul(8) == Some(h.len) && !h.data().is_null();
        ensure!(ok, "bad insns");
        w.resize(h.aux, 0);
        // The validated instruction byte span in SHM may be unaligned.
        unsafe {
            h.data()
                .copy_to_nonoverlapping(w.as_mut_ptr().cast(), h.len)
        };
    }
    let p = bpftime_handler_name(fd);
    let nm = (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_str().map(str::to_owned));
    Ok((h, w, nm.transpose()?))
}
pub(crate) fn publish_raw(fd: i32, def: &shm_json::Definition) -> i32 {
    use shm_json::Definition::*;
    match def {
        Map(n, a) => unsafe { bpftime_maps_create(fd, n.as_ptr(), *a) },
        Program(n, t, c) => unsafe {
            bpftime_progs_create(fd, c.as_ptr(), c.len() / 8, n.as_ptr(), *t)
        },
        Event(t, id, n, v, aux, _) => {
            let np = n.as_ref().map_or(null(), |s| s.as_ptr());
            unsafe { probe_event(fd, *id, np, *v, *t, *aux) }
        }
        Link(..) => -22,
    }
}
pub fn exec_prog(
    id: i32,
    h: &Handler,
    w: &mut [u64],
    d: &mut [u8],
    n: i32,
    m: &str,
) -> Result<u64> {
    let (mut val, mut st) = (0u64, std::mem::MaybeUninit::<ProgState>::zeroed());
    let p = unsafe { st.assume_init_mut() };
    (p.owner, p.name, p.data) = (
        (&raw const *p).cast(),
        h.name.as_ptr(),
        w.as_mut_ptr().cast(),
    );
    (p.count, p.cuda, p.rocm) = (w.len(), cfg!(feature = "cuda"), cfg!(feature = "rocm"));
    // Borrow AOT bytes only after standalone VM setup; all modes share one unload.
    let vm = unsafe { bpftime_init_standalone(p) };
    let ld = match m {
        "AOT" => {
            let a = unsafe { bpftime_aot(id, null(), 0) };
            (!a.is_null()).then(|| unsafe { bpftime_rs_prog_aot(p, a, h.aot_len as usize) })
        }
        _ => Some(unsafe { rs_load(p, false, if m == "JIT" { vm } else { null() }) }),
    };
    let (dp, dl) = (d.as_mut_ptr().cast(), d.len());
    let mut run = || unsafe { rs_exec(p, dp, dl, &mut val, false, null()) } >= 0;
    let ok = matches!(ld, Some(0..)) && (0..n).all(|_| run());
    unsafe { rs_prog_unload(p, true) };
    ensure!(ld.is_some(), "AOT instructions not found");
    ensure!(
        matches!(ld, Some(0..)),
        "Failed to load eBPF program in {m} mode"
    );
    ensure!(ok, "Failed to execute eBPF program");
    Ok(val)
}

// C ABI JSON snapshot entrypoints exported in `libbpftimetool.a`.
fn c_json(p: Text, f: impl FnOnce(&OsStr) -> Result<()>) -> i32 {
    let r = (!p.is_null()).then(|| unsafe { CStr::from_ptr(p).to_bytes() });
    let res = r
        .ok_or_else(|| "null input".into())
        .and_then(|b| f(OsStr::from_bytes(b)));
    let Err(e) = res else { return 0 };
    let c = e
        .downcast_ref::<io::Error>()
        .and_then(io::Error::raw_os_error)
        .unwrap_or(22);
    unsafe { *errno() = c };
    -1
}
/// # Safety
/// Pass a valid NUL-terminated path while the registry is quiescent.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_import_global_shm_from_json(file: Text) -> i32 {
    c_json(file, |s| {
        shm_json::import(&fs::read_to_string(Path::new(s))?, None)
    })
}
/// # Safety
/// Pass a valid NUL-terminated path while handlers remain live.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_export_global_shm_to_json(file: Text) -> i32 {
    c_json(file, |s| shm_json::export(Path::new(s), |_| {}))
}
/// # Safety
/// Pass a valid NUL-terminated JSON string while the registry is quiescent.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_import_shm_handler_from_json(fd: i32, json: Text) -> i32 {
    c_json(json, |s| {
        shm_json::import(s.to_str().ok_or("invalid JSON")?, Some(fd))
    })
}

// Frida injector and GLib main-context FFI.
#[cfg(frida)]
pub fn frida_with<T>(f: impl FnOnce() -> T) -> T {
    unsafe { frida_init() };
    let r = f();
    unsafe { frida_deinit() };
    r
}
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
pub fn frida_invoke(cb: extern "C" fn(Ptr) -> i32) {
    unsafe { _frida_g_main_context_invoke(frida_get_main_context(), cb, null_mut()) };
}
#[cfg(frida)]
pub fn frida_inject(
    inproc: bool,
    pid: i32,
    blob: &[u8],
    ent: &CStr,
    dat: &CStr,
) -> std::result::Result<u32, String> {
    let (e, d, mut err) = (ent.as_ptr(), dat.as_ptr(), null_mut());
    let inj = match inproc {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        true => unsafe { frida_injector_new_inprocess() },
        _ => unsafe { frida_injector_new() },
    };
    #[cfg(target_os = "linux")]
    let lib = unsafe { _frida_g_bytes_new_static(blob.as_ptr(), blob.len()) };
    #[cfg(target_os = "macos")]
    let lib = blob.as_ptr().cast_mut().cast();
    let id = unsafe { f_inj(inj, pid, lib, e, d, null_mut(), &mut err) };
    #[cfg(target_os = "linux")]
    unsafe {
        _frida_g_bytes_unref(lib)
    };
    unsafe { frida_injector_close_sync(inj, null_mut(), null_mut()) };
    unsafe { frida_unref(inj) };
    if err.is_null() {
        return Ok(id);
    }
    let mp = unsafe { (*err).2 };
    let m = (!mp.is_null()).then(|| unsafe { CStr::from_ptr(mp) }.to_string_lossy().into());
    unsafe { g_error_free(err) };
    Err(m.unwrap_or_else(|| "Frida injection failed".into()))
}

// Linux x86-64 ptrace syscall and linker `--wrap=ptrace` TCB guard.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn pt(pid: i32, op: i32, a: usize, d: usize) -> bool {
    unsafe { syscall(101, op as i64, pid as i64, a, d) == 0 }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn peek(pid: i32, addr: usize) -> Option<usize> {
    let mut w = 0usize;
    pt(pid, 2, addr, &raw mut w as usize).then_some(w)
}
/// Preserve injected libc `FS_BASE` while Frida restores exec-stop registers.
/// # Safety
/// Invoked by linker `--wrap=ptrace` with valid `ptrace(2)` arguments.
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
#[no_mangle]
pub unsafe extern "C" fn __wrap_ptrace(req: i32, pid: i32, a: Ptr, d: Ptr) -> i64 {
    if pid == ACTIVE_PID.load(Ordering::Acquire) && !d.is_null() {
        let regs = match req {
            13 => unsafe { d.cast::<[usize; 27]>().as_mut() },
            0x4205 if a as usize == 1 => {
                let (p, n) = unsafe { *d.cast::<(*mut [usize; 27], usize)>() };
                if n >= size_of::<[usize; 27]>() {
                    unsafe { p.as_mut() }
                } else {
                    None
                }
            }
            _ => None,
        };
        let mut cur = [0usize; 27];
        if let Some(t) = regs.filter(|r| r[21] == 0) {
            if pt(pid, 12, 0, cur.as_mut_ptr() as usize) && cur[21] != 0 {
                t[21] = cur[21];
            }
        }
    }
    if matches!(req, 1..=3) {
        let mut w = 0i64;
        return if pt(pid, req, a as usize, &raw mut w as usize) {
            w
        } else {
            -1
        };
    }
    unsafe { syscall(101, req as i64, pid as i64, a as usize, d as usize) }
}
