// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Sole unsafe FFI boundary for `bpftime` and `bpftimetool`.
use crate::{shm_json, Result};
use bpftime_runtime::*;
use std::os::unix::{ffi::OsStrExt, process::CommandExt};
use std::ptr::NonNull;
use std::{ffi::*, io, process::Command};

type Text = Option<NonNull<c_char>>;
#[cfg(frida)]
type Ptr = Option<NonNull<c_void>>;
#[cfg(frida)]
#[repr(C)]
struct GErr(u32, i32, Text);
#[cfg(frida)]
type Err = Option<NonNull<GErr>>;

#[cfg(target_os = "linux")]
pub fn kill_pid(pid: i32, sig: i32) -> i32 {
    bpftime_runtime::linux::kill(pid, sig) as i32
}
#[cfg(target_os = "macos")]
pub fn kill_pid(pid: i32, sig: i32) -> i32 {
    let rc = bpftime_runtime::sys::os::kill(pid, sig);
    if rc < 0 {
        -host_errno()
    } else {
        0
    }
}

#[cfg(frida)]
unsafe extern "C" {
    safe fn frida_init();
    safe fn frida_deinit();
    safe fn frida_injector_new() -> Ptr;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    safe fn frida_injector_new_inprocess() -> Ptr;
}
extern "C" {
    fn signal(sig: i32, func: usize) -> usize;
    #[cfg(target_os = "linux")]
    static mut environ: usize;
    #[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
    fn syscall(nr: i64, ...) -> i64;
    #[cfg(target_os = "macos")]
    #[link_name = "_NSGetEnviron"]
    fn env_slot() -> NonNull<usize>;
}
#[cfg(frida)]
extern "C" {
    fn frida_injector_close_sync(inj: Ptr, cancel: Ptr, err: Option<&mut Err>);
    fn frida_unref(obj: Ptr);
    #[cfg_attr(target_os = "linux", link_name = "_frida_g_error_free")]
    fn g_error_free(err: NonNull<GErr>);
    #[cfg(target_os = "macos")]
    #[link_name = "frida_injector_inject_library_file_sync"]
    fn f_inj(inj: Ptr, pid: i32, lib: Ptr, ep: Text, dat: Text, can: Ptr, err: &mut Err) -> u32;
}
#[cfg(all(frida, target_os = "linux"))]
extern "C" {
    #[link_name = "frida_injector_inject_library_blob_sync"]
    fn f_inj(inj: Ptr, pid: i32, lib: Ptr, ep: Text, dat: Text, can: Ptr, err: &mut Err) -> u32;
    fn _frida_g_bytes_new_static(dat: NonNull<u8>, len: usize) -> Ptr;
    fn _frida_g_bytes_unref(buf: Ptr);
    #[cfg(target_arch = "x86_64")]
    fn frida_get_main_context() -> Ptr;
    #[cfg(target_arch = "x86_64")]
    fn _frida_g_main_context_invoke(ctx: Ptr, cb: extern "C" fn(Ptr) -> i32, dat: Ptr);
}

// Process, signal, and async-signal-safe pre_exec hooks.
pub fn set_signal(sig: i32, ignore: bool, func: Option<extern "C" fn(i32)>) -> io::Result<bool> {
    let raw = func.map_or(usize::from(ignore), |cb| cb as usize);
    let prev = unsafe { signal(sig, raw) };
    return_if!(prev == usize::MAX, Err(io::Error::last_os_error()));
    Ok(prev == 1)
}

// Preserve SIGPIPE, swap raw envp, and enable trace (mode=2) or detach (mode=1) before exec.
pub fn spawn_setup(cmd: &mut Command, env: Vec<CString>, keep_pipe: bool, mode: u8) {
    let mut envp: Vec<_> = env.iter().map(|it| it.as_ptr() as usize).collect();
    envp.push(0);
    let hook = move || {
        let (_keep, addr) = ((&env, mode), NonNull::from(envp.as_slice()).addr().get());
        keep_pipe.then(|| set_signal(13, true, None)).transpose()?;
        #[cfg(target_os = "linux")]
        {
            unsafe { environ = addr };
            // Allow same-UID `bpftime detach` (including child helpers) under Yama ptrace_scope=1.
            match mode {
                1 => _ = unsafe { sys!(SYS_PRCTL, sys::abi::PR_SET_PTRACER, usize::MAX) },
                #[cfg(all(frida, target_arch = "x86_64"))]
                2 => _ = ptrace_x86::pt(0, 0, 0, 0),
                _ => {}
            }
        }
        #[cfg(target_os = "macos")]
        let () = unsafe { env_slot().write(addr) };
        Ok(())
    };
    // SAFETY: signal, environ swap, prctl, and ptrace(TRACEME) are async-signal-safe; env lives.
    unsafe { cmd.pre_exec(hook) };
}

// Shared-memory session lifecycle and CLI program execution boundary.
pub fn shm_ctl(mode: i32) {
    match mode {
        -2 => _ = unsafe { detach_global_shm() },
        open_mode => _ = unsafe { initialize_global_shm(open_mode, false) },
    }
}
type RunOut = std::result::Result<(u64, u64), i32>;
pub(crate) fn run_prog(fd: i32, buf: &mut [u8], rep: u32, mode: u8) -> RunOut {
    // SAFETY: `bpftimetool run` executes a user-selected program from the opened global SHM.
    unsafe { run_program(fd, buf, rep, mode) }
}

// C ABI JSON snapshot entrypoints exported in `libbpftimetool.a`.
fn c_json(txt: Option<&CStr>, func: impl FnOnce(&OsStr) -> Result<()>) -> i32 {
    let os = txt.map(|raw| OsStr::from_bytes(raw.to_bytes()));
    let Err(err) = os.ok_or_else(|| "null input".into()).and_then(func) else {
        return 0;
    };
    let io_err = err.downcast_ref::<io::Error>();
    errno_slot().set(io_err.and_then(io::Error::raw_os_error).unwrap_or(22));
    -1
}
/// # Safety
/// Pass NULL or a valid NUL-terminated path while the registry is quiescent.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_import_global_shm_from_json(file: Text) -> i32 {
    let raw = file.map(|ptr| unsafe { CStr::from_ptr(ptr.as_ptr()) });
    c_json(raw, shm_json::import_file)
}
/// # Safety
/// Pass NULL or a valid NUL-terminated path while handlers remain live.
#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn bpftime_export_global_shm_to_json(file: Text) -> i32 {
    let raw = file.map(|ptr| unsafe { CStr::from_ptr(ptr.as_ptr()) });
    c_json(raw, |path| shm_json::export(path, |_| {}))
}

// Frida injector and GLib main-context FFI.
#[cfg(frida)]
pub fn frida_with<T>(work: impl FnOnce() -> T) -> T {
    frida_init();
    let res = work();
    frida_deinit();
    res
}
// Dispatch `work` onto Frida's GLib main thread so ptrace ownership stays on one thread.
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
pub fn frida_on_main<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> std::result::Result<T, &'static str> {
    extern "C" fn run(dat: Ptr) -> i32 {
        if let Some(ptr) = dat {
            unsafe { Box::from_raw(ptr.as_ptr().cast::<Box<dyn FnOnce() + Send>>())() };
        }
        0
    }
    frida_with(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        let job: Box<dyn FnOnce() + Send> = Box::new(move || _ = tx.send(work()));
        let dat = NonNull::new(Box::into_raw(Box::new(job)).cast());
        unsafe { _frida_g_main_context_invoke(frida_get_main_context(), run, dat) };
        rx.recv().map_err(|_| "Frida main-context job canceled")
    })
}
#[cfg(frida)]
pub fn frida_inject(pid: i32, blob: &[u8], dat: &CStr, inproc: bool) -> Result<u32> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let inj = if inproc {
        frida_injector_new_inprocess()
    } else {
        frida_injector_new()
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let inj = {
        let _ = inproc;
        frida_injector_new()
    };
    #[cfg(target_os = "linux")]
    let lib = unsafe { _frida_g_bytes_new_static(NonNull::from(blob).cast(), blob.len()) };
    #[cfg(target_os = "linux")]
    let ep = c"bpftime_frida_bootstrap";
    #[cfg(target_os = "macos")]
    let (lib, ep) = (Some(NonNull::from(blob).cast()), c"bpftime_agent_main");
    let text = |val: &CStr| Some(NonNull::from(val.to_bytes_with_nul()).cast());
    let mut err: Err = None;
    let id = unsafe { f_inj(inj, pid, lib, text(ep), text(dat), None, &mut err) };
    #[cfg(target_os = "linux")]
    let () = unsafe { _frida_g_bytes_unref(lib) };
    unsafe { frida_injector_close_sync(inj, None, None) };
    unsafe { frida_unref(inj) };
    let Some(err_ptr) = err else { return Ok(id) };
    let txt = unsafe { err_ptr.as_ref().2.map(|ptr| CStr::from_ptr(ptr.as_ptr())) }
        .map(|msg| msg.to_string_lossy().into_owned());
    unsafe { g_error_free(err_ptr) };
    Err(txt.as_deref().unwrap_or("Frida injection failed").into())
}

// Linux x86-64 wait/ptrace syscalls and linker `--wrap=ptrace` TCB guard.
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
mod ptrace_x86 {
    use super::*;
    use std::sync::atomic::*;
    type Regs = [usize; 27];
    #[repr(C)]
    struct RegIov(Option<NonNull<Regs>>, usize);
    pub static ACTIVE_PID: AtomicI32 = AtomicI32::new(0);
    pub fn wait_status(pid: i32) -> Option<i32> {
        let mut raw = 0i32;
        loop {
            let res = unsafe { sys!(SYS_WAIT4, pid, NonNull::from(&mut raw).addr().get()) };
            if res != -sys::abi::EINTR {
                return (res == pid as isize).then_some(raw);
            }
        }
    }
    fn raw_pt(pid: i32, op: i32, addr: usize, dat: usize) -> i64 {
        unsafe { syscall(sys::abi::SYS_PTRACE, op as i64, pid as i64, addr, dat) }
    }
    pub fn pt(pid: i32, op: i32, addr: usize, dat: usize) -> bool {
        matches!(op, 0 | 5 | 7 | 17) && raw_pt(pid, op, addr, dat) == 0
    }
    pub fn pt_regs(pid: i32, set: bool, regs: &mut Regs) -> bool {
        let dst = NonNull::from(regs).addr().get();
        raw_pt(pid, 12 + i32::from(set), 0, dst) == 0
    }
    pub fn pt_siginfo(pid: i32, info: &mut [i32; 32]) -> bool {
        raw_pt(pid, 0x4202, 0, NonNull::from(info).addr().get()) == 0
    }
    pub fn pt_xstate(pid: i32, buf: &mut [u8], set: bool) -> Option<usize> {
        let (op, mut iov) = (0x4204 + i32::from(set), io::IoSliceMut::new(buf));
        (raw_pt(pid, op, 0x202, NonNull::from(&mut iov).addr().get()) == 0).then_some(iov.len())
    }
    pub fn peek(pid: i32, req: i32, addr: usize) -> Option<usize> {
        let mut word = 0usize;
        let dst = NonNull::from(&mut word).addr().get();
        (matches!(req, 1..=3) && raw_pt(pid, req, addr, dst) == 0).then_some(word)
    }
    fn finish_ptrace(req: i32, pid: i32, addr: usize, dat: Ptr, regs: Option<&mut Regs>) -> i64 {
        if let Some(dst) = regs.filter(|reg| reg[21] == 0) {
            let mut cur = [0; 27];
            if pt_regs(pid, false, &mut cur) && cur[21] != 0 {
                dst[21] = cur[21];
            }
        }
        if matches!(req, 1..=3) {
            return peek(pid, req, addr).map_or(-1, |val| val as i64);
        }
        raw_pt(pid, req, addr, dat.map_or(0, |ptr| ptr.addr().get()))
    }
    /// Preserve injected libc `FS_BASE` while Frida restores exec-stop registers.
    /// # Safety
    /// Invoked by linker `--wrap=ptrace` with valid `ptrace(2)` arguments.
    #[no_mangle]
    pub unsafe extern "C" fn __wrap_ptrace(req: i32, pid: i32, addr: usize, dat: Ptr) -> i64 {
        let live = dat.filter(|_| pid == ACTIVE_PID.load(Ordering::Acquire));
        let mut slot = live.filter(|_| req == 13).map(NonNull::cast::<Regs>);
        if let Some(ptr) = live.filter(|_| req == 0x4205 && addr == 1) {
            let iov: &RegIov = unsafe { ptr.cast().as_ref() };
            slot = iov.0.filter(|_| iov.1 >= size_of::<Regs>());
        }
        let regs = slot.map(|mut ptr| unsafe { ptr.as_mut() });
        finish_ptrace(req, pid, addr, dat, regs)
    }
}
#[cfg(all(frida, target_os = "linux", target_arch = "x86_64"))]
pub use ptrace_x86::*;
