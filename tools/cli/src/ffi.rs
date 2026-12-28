// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Sole unsafe FFI boundary for `bpftime` and `bpftimetool`.
use crate::{shm_json, Result};
use bpftime_runtime::*;
use std::os::unix::{ffi::OsStrExt, process::CommandExt};
use std::{ffi::*, io, process::Command, ptr::*, sync::atomic::*};

#[cfg(frida)]
#[repr(C)]
struct GErr(u32, i32, Str);
#[cfg(frida)]
type ErrOut = *mut *mut GErr;
pub static ACTIVE_PID: AtomicI32 = AtomicI32::new(0);

extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn signal(sig: i32, func: usize) -> usize;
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
    fn frida_injector_new() -> Addr;
    fn frida_injector_close_sync(inj: Addr, cancel: Addr, err: ErrOut);
    fn frida_unref(obj: Addr);
    #[cfg_attr(target_os = "linux", link_name = "_frida_g_error_free")]
    fn g_error_free(err: *mut GErr);
    #[cfg(target_os = "macos")]
    #[link_name = "frida_injector_inject_library_file_sync"]
    fn f_inj(inj: Addr, pid: i32, lib: Addr, ep: Str, dat: Str, can: Addr, err: ErrOut) -> u32;
}
#[cfg(all(frida, target_os = "linux"))]
extern "C" {
    #[link_name = "frida_injector_inject_library_blob_sync"]
    fn f_inj(inj: Addr, pid: i32, lib: Addr, ep: Str, dat: Str, can: Addr, err: ErrOut) -> u32;
    fn _frida_g_bytes_new_static(dat: *const u8, len: usize) -> Addr;
    fn _frida_g_bytes_unref(buf: Addr);
    #[cfg(target_arch = "x86_64")]
    fn frida_injector_new_inprocess() -> Addr;
    #[cfg(target_arch = "x86_64")]
    fn frida_get_main_context() -> Addr;
    #[cfg(target_arch = "x86_64")]
    fn _frida_g_main_context_invoke(ctx: Addr, cb: extern "C" fn(Addr) -> i32, dat: Addr);
}

// Process, signal, and async-signal-safe pre_exec hooks.
pub fn kill_pid(pid: i32, sig: i32) -> i32 {
    unsafe { kill(pid, sig) }
}
pub fn set_signal(sig: i32, func: usize) -> io::Result<usize> {
    match unsafe { signal(sig, func) } {
        usize::MAX => Err(io::Error::last_os_error()),
        prev => Ok(prev),
    }
}
pub fn on_signals(sigs: &[i32], func: extern "C" fn(i32)) {
    sigs.iter()
        .for_each(|&sig| _ = set_signal(sig, func as usize));
}

// Preserve SIGPIPE, swap raw envp, and optionally enable trace (mode=2) or detach (mode=1) before exec.
pub fn spawn_setup(cmd: &mut Command, env: Vec<CString>, keep_pipe: bool, mode: u8) {
    let mut envp: Vec<_> = env.iter().map(|it| it.as_ptr() as usize).collect();
    envp.push(0);
    let hook = move || {
        let (_keep, ptr) = (&env, envp.as_mut_ptr().cast());
        if keep_pipe {
            set_signal(13, 1)?;
        }
        #[cfg(target_os = "linux")]
        {
            unsafe { environ = ptr };
            // Allow same-UID `bpftime detach` (including child helpers) under Yama ptrace_scope=1.
            if mode == 1 {
                _ = unsafe { sys!(SYS_PRCTL, 0x5961_6d61, usize::MAX) };
            }
            #[cfg(target_arch = "x86_64")]
            if mode == 2 {
                _ = raw_pt(0, 0, 0, 0);
            }
        }
        #[cfg(target_os = "macos")]
        let _ = unsafe { *env_slot() = ptr };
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
unsafe fn c_os<'a>(ptr: Str) -> Option<&'a OsStr> {
    (!ptr.is_null()).then(|| OsStr::from_bytes(unsafe { CStr::from_ptr(ptr) }.to_bytes()))
}
fn c_json(txt: Option<&OsStr>, func: impl FnOnce(&OsStr) -> Result<()>) -> i32 {
    let Err(err) = txt.ok_or_else(|| "null input".into()).and_then(func) else {
        return 0;
    };
    let io_err = err.downcast_ref::<io::Error>();
    errno_slot().set(io_err.and_then(io::Error::raw_os_error).unwrap_or(22));
    -1
}
/// # Safety
/// Pass a valid NUL-terminated path while the registry is quiescent.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_import_global_shm_from_json(file: Str) -> i32 {
    c_json(unsafe { c_os(file) }, shm_json::import_file)
}
/// # Safety
/// Pass a valid NUL-terminated path while handlers remain live.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_export_global_shm_to_json(file: Str) -> i32 {
    c_json(unsafe { c_os(file) }, |path| shm_json::export(path, |_| {}))
}
/// # Safety
/// Pass a valid NUL-terminated JSON string while the registry is quiescent.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_import_shm_handler_from_json(fd: i32, json: Str) -> i32 {
    c_json(unsafe { c_os(json) }, |raw| shm_json::import_one(fd, raw))
}

// Frida injector and GLib main-context FFI.
#[cfg(frida)]
pub fn frida_with<T>(work: impl FnOnce() -> T) -> T {
    unsafe { frida_init() };
    let res = work();
    unsafe { frida_deinit() };
    res
}
// Dispatch `work` onto Frida's GLib main thread so ptrace ownership stays on one thread.
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
pub fn frida_on_main<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    use std::sync::{mpsc, Mutex};
    static JOB: Mutex<Option<Box<dyn FnOnce() + Send>>> = Mutex::new(None);
    extern "C" fn invoke(_: Addr) -> i32 {
        if let Some(job) = JOB.lock().unwrap().take() {
            job();
        }
        0
    }
    frida_with(|| {
        let (tx, rx) = mpsc::channel();
        *JOB.lock().unwrap() = Some(Box::new(move || _ = tx.send(work())));
        unsafe { _frida_g_main_context_invoke(frida_get_main_context(), invoke, null_mut()) };
        rx.recv().unwrap()
    })
}
#[cfg(frida)]
pub fn frida_inject(pid: i32, blob: &[u8], dat: &CStr, inproc: bool) -> Result<u32> {
    let inj = match inproc {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        true => unsafe { frida_injector_new_inprocess() },
        _ => unsafe { frida_injector_new() },
    };
    #[cfg(target_os = "linux")]
    let lib = unsafe { _frida_g_bytes_new_static(blob.as_ptr(), blob.len()) };
    #[cfg(target_os = "linux")]
    let ep = c"bpftime_frida_bootstrap";
    #[cfg(target_os = "macos")]
    let (lib, ep) = (blob.as_ptr().cast_mut().cast(), c"bpftime_agent_main");
    let (ep_p, dat_p, mut err) = (ep.as_ptr(), dat.as_ptr(), null_mut());
    let id = unsafe { f_inj(inj, pid, lib, ep_p, dat_p, null_mut(), &mut err) };
    #[cfg(target_os = "linux")]
    let _ = unsafe { _frida_g_bytes_unref(lib) };
    unsafe { frida_injector_close_sync(inj, null_mut(), null_mut()) };
    unsafe { frida_unref(inj) };
    return_if!(err.is_null(), Ok(id));
    let txt = unsafe { c_os((*err).2) }.map(|it| it.to_string_lossy().into_owned());
    unsafe { g_error_free(err) };
    Err(txt.as_deref().unwrap_or("Frida injection failed").into())
}

// Linux x86-64 wait/ptrace syscalls and linker `--wrap=ptrace` TCB guard.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod ptrace_x86 {
    use super::*;
    type Regs = [usize; 27];
    pub fn wait_status(pid: i32) -> Option<i32> {
        let mut raw = 0i32;
        loop {
            match unsafe { sys!(SYS_WAIT4, pid, from_mut(&mut raw)) } {
                res if res == -sys::abi::EINTR => {}
                res => return (res == pid as isize).then_some(raw),
            }
        }
    }
    pub(super) fn raw_pt(pid: i32, op: i32, addr: usize, dat: usize) -> bool {
        unsafe { syscall(101, op as i64, pid as i64, addr, dat) == 0 }
    }
    pub fn pt(pid: i32, op: i32, addr: usize, dat: usize) -> bool {
        matches!(op, 5 | 7 | 17) && raw_pt(pid, op, addr, dat)
    }
    pub fn pt_regs(pid: i32, set: bool, regs: &mut Regs) -> bool {
        raw_pt(pid, 12 + i32::from(set), 0, regs.as_mut_ptr() as usize)
    }
    pub fn pt_siginfo(pid: i32, info: &mut [i32; 32]) -> bool {
        raw_pt(pid, 0x4202, 0, info.as_mut_ptr() as usize)
    }
    pub fn pt_xstate(pid: i32, buf: &mut [u8], set: bool) -> Option<usize> {
        let (op, mut iov) = (0x4204 + i32::from(set), io::IoSliceMut::new(buf));
        raw_pt(pid, op, 0x202, from_mut(&mut iov) as usize).then_some(iov.len())
    }
    pub fn peek(pid: i32, req: i32, addr: usize) -> Option<usize> {
        let mut word = 0usize;
        let ok = matches!(req, 1..=3) && raw_pt(pid, req, addr, from_mut(&mut word) as usize);
        ok.then_some(word)
    }
    #[cfg(frida)]
    fn finish_ptrace(req: i32, pid: i32, addr: usize, regs: Option<&mut Regs>) -> Option<i64> {
        if let Some(dst) = regs.filter(|reg| reg[21] == 0) {
            let mut cur = [0; 27];
            if pt_regs(pid, false, &mut cur) && cur[21] != 0 {
                dst[21] = cur[21];
            }
        }
        matches!(req, 1..=3).then(|| peek(pid, req, addr).map_or(-1, |val| val as i64))
    }
    #[cfg(frida)]
    fn iov_regs((base, len): (*mut Regs, usize)) -> *mut Regs {
        return_if!(len < size_of::<Regs>(), null_mut());
        base
    }
    /// Preserve injected libc `FS_BASE` while Frida restores exec-stop registers.
    /// # Safety
    /// Invoked by linker `--wrap=ptrace` with valid `ptrace(2)` arguments.
    #[cfg(frida)]
    #[no_mangle]
    pub unsafe extern "C" fn __wrap_ptrace(req: i32, pid: i32, addr: Addr, dat: Addr) -> i64 {
        let (au, du) = (addr as usize, dat as usize);
        let active = pid == ACTIVE_PID.load(Ordering::Acquire) && !dat.is_null();
        let reg_ptr = match (req, active) {
            (13, true) => dat.cast(),
            (0x4205, true) if au == 1 => iov_regs(unsafe { *dat.cast() }),
            _ => null_mut(),
        };
        finish_ptrace(req, pid, au, unsafe { reg_ptr.as_mut() })
            .unwrap_or_else(|| unsafe { syscall(101, req as i64, pid as i64, au, du) })
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use ptrace_x86::*;
