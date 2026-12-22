// SPDX-License-Identifier: MIT
macro_rules! ensure {
    ($ok:expr, $($message:tt)+) => {
        if !$ok { return Err(format!($($message)+).into()); }
    };
}
#[cfg(feature = "bpftime_frida")]
use bpftime_frida as _;
#[cfg(feature = "bpftime_kernel_user_map")]
use bpftime_kernel_user_map as _;
#[cfg(feature = "bpftime_trap")]
use bpftime_trap as _;
#[cfg(feature = "cli")]
mod cli;
mod json;
mod shm_json;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

use bpftime_runtime_rs::*;
use shm_json::Definition::*;
use std::ffi::{c_char, CStr, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::{io, path::Path, ptr::null_mut};
type Name = *const c_char;

extern "C" {
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    fn errno() -> *mut i32;
}

pub(crate) fn capacity() -> i32 {
    bpftime_capacity() as i32
}
pub(crate) fn handler(fd: i32) -> Option<Handler> {
    unsafe { bpftime_handler(fd, 0).as_ref().copied() }
}
pub(crate) fn unpublish(fd: i32) {
    unsafe { bpftime_unpublish(fd) }
}
pub(crate) fn name(fd: i32) -> Result<String> {
    unsafe { Ok(text(bpftime_handler_name(fd))?.to_owned()) }
}
fn code(h: &Handler) -> Result<Vec<u64>> {
    ensure!(
        h.kind == 3 && h.aux != 0 && h.aux.checked_mul(8) == Some(h.len),
        "invalid instruction span"
    );
    let n = h.aux;
    let ptr = h.data();
    ensure!(!ptr.is_null(), "invalid instruction span");
    let mut data = vec![0u64; n];
    unsafe { ptr.copy_to_nonoverlapping(data.as_mut_ptr().cast(), n * 8) }
    Ok(data)
}

pub(crate) fn create(fd: i32, d: &shm_json::Definition) -> Result<()> {
    let rc = unsafe {
        match d {
            Map(n, a) => bpftime_maps_create(fd, n.as_ptr(), *a),
            Program(n, t, b) => bpftime_progs_create(fd, b.as_ptr(), b.len() / 8, n.as_ptr(), *t),
            Link(p, t) => {
                let mut args = [0u32; 12];
                args[0] = *p as u32;
                args[1] = *t as u32;
                bpftime_link_create(fd, args.as_mut_ptr().cast())
            }
            Event(ty, id, name, value, aux, enabled) => {
                let r = match *ty {
                    1 => bpftime_add_software_perf_event_at(fd, *id, *aux as i32, *value as i64),
                    2 => bpftime_tracepoint_create(fd, *id, *value as i32),
                    _ => bpftime_rs_probe(null_mut(), fd, *id, name.as_ptr(), *value, *ty, *aux),
                };
                if r == fd {
                    set_event_enabled(fd, *enabled);
                }
                r
            }
        }
    };
    if rc != fd {
        return Err(io::Error::from_raw_os_error(-rc).into());
    }
    Ok(())
}

unsafe fn os_str<'a>(p: Name) -> Result<&'a OsStr> {
    ensure!(!p.is_null(), "null input");
    Ok(OsStr::from_bytes(CStr::from_ptr(p).to_bytes()))
}

unsafe fn text<'a>(p: Name) -> Result<&'a str> {
    Ok(std::str::from_utf8(os_str(p)?.as_bytes())?)
}

// File's destructor ignores delayed write errors. Check close before renaming.
pub(crate) fn write_and_close(mut file: std::fs::File, data: &[u8]) -> io::Result<()> {
    use std::{io::Write, os::fd::IntoRawFd};
    extern "C" {
        fn close(fd: i32) -> i32;
    }
    file.write_all(data)?;
    if unsafe { close(file.into_raw_fd()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn status(r: Result<()>) -> i32 {
    let Err(e) = r else { return 0 };
    let code = e.downcast_ref::<io::Error>().and_then(|e| e.raw_os_error());
    unsafe { *errno() = code.unwrap_or(22) }
    -1
}
#[cfg_attr(not(test), no_mangle)]
/// # Safety
/// Pass a C path and quiesce the registry during import.
pub unsafe extern "C" fn bpftime_import_global_shm_from_json(path: Name) -> i32 {
    status(os_str(path).map(Path::new).and_then(shm_json::read))
}
#[cfg_attr(not(test), no_mangle)]
/// # Safety
/// Pass a C path and keep handlers live throughout export.
pub unsafe extern "C" fn bpftime_export_global_shm_to_json(path: Name) -> i32 {
    status(os_str(path).and_then(|s| shm_json::export(Path::new(s), |_| {})))
}
#[cfg_attr(not(test), no_mangle)]
/// # Safety
/// Pass a C string and quiesce the registry during import.
pub unsafe extern "C" fn bpftime_import_shm_handler_from_json(fd: i32, json: Name) -> i32 {
    status(text(json).and_then(|s| shm_json::import(s, Some(fd))))
}

#[cfg(feature = "cli")]
pub use executable::*;
#[cfg(feature = "cli")]
mod executable {
    use super::*;
    use std::ptr::null;
    use std::sync::atomic::Ordering;
    pub(crate) fn shm_path() -> std::ffi::OsString {
        let name = unsafe { CStr::from_ptr((*agent_config()).global_shm_name.as_ptr()) };
        let mut path = std::ffi::OsString::from("/dev/shm/");
        path.push(OsStr::from_bytes(name.to_bytes()));
        path
    }

    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    #[cfg_attr(not(test), no_mangle)]
    /// # Safety
    /// argv must contain argc valid NUL-terminated arguments.
    pub unsafe extern "C" fn main(argc: i32, argv: *const Name) -> i32 {
        if argc < 1 {
            return 1;
        }
        let args: Vec<_> = std::slice::from_raw_parts(argv, argc as usize)
            .iter()
            .map(|&p| OsStr::from_bytes(CStr::from_ptr(p).to_bytes()))
            .collect();
        crate::cli::main(
            args[0],
            &args[1..],
            bpftime_syscall_server_rs::bpftime_setup_cli_logging(),
        )
    }

    pub(crate) fn log(minimum: i32, level: i32, msg: std::fmt::Arguments) {
        if level >= minimum {
            let msg = msg.to_string();
            unsafe { log_emit(level, msg.as_bytes()) }
        }
    }

    pub(crate) fn open(create: bool) -> Result<()> {
        unsafe {
            bpftime_initialize_global_shm(if create { 3 } else { 1 });
            if !bpftime_global_shm_is_initialized() {
                let path = shm_path();
                let path = path.to_string_lossy();
                return Err(format!("Failed to access {path}. Check permissions and ensure the server is running.\nIf the segment is corrupt, stop all users before running rm -f {path} and restarting the server.").into());
            }
        }
        Ok(())
    }
    pub(crate) fn remove(fd: Option<i32>) -> Result<()> {
        let Some(fd) = fd else {
            unsafe { bpftime_remove_global_shm() };
            return Ok(());
        };
        open(false)?;
        unsafe {
            if let Some(slots) = pid_slots(true) {
                for slot in slots {
                    let pid = slot.load(Ordering::Acquire);
                    if pid > 0 && (kill(pid, 0) == 0 || *errno() == 1) {
                        return Err("Error: a bpftime loader is still running; program ids are its file descriptors, so stop it first".into());
                    }
                }
            }
            ensure!(
                !bpftime_handler(fd, 3).is_null(),
                "Error: {fd} is not a program id; list ids with bpftimetool export"
            );
            bpftime_close(fd)
        }
        Ok(())
    }

    pub(crate) fn run(fd: i32, mode: &str, data: &mut [u8], repeat: i32) -> Result<(u128, u64)> {
        ensure!(fd < capacity(), "Invalid id {fd} not exist");
        let h = handler(fd)
            .filter(|h| h.kind == 3)
            .ok_or_else(|| format!("Invalid id {fd} not a bpf program"))?;
        let mut words = code(&h)?;
        unsafe {
            let mut p: ProgState = std::mem::zeroed();
            p.owner = (&raw const p).cast();
            p.name = h.name.as_ptr();
            p.data = words.as_mut_ptr().cast();
            p.count = words.len();
            p.cuda = cfg!(feature = "cuda");
            p.rocm = cfg!(feature = "rocm");
            let vm = bpftime_init_standalone(&mut p);
            let rc = match mode {
                "AOT" => {
                    let aot = bpftime_aot(fd, null(), 0);
                    if aot.is_null() {
                        bpftime_rs_prog_unload(&mut p, true);
                        return Err("AOT instructions not found".into());
                    }
                    bpftime_rs_prog_aot(&mut p, aot, h.aot_len as usize)
                }
                "JIT" => bpftime_rs_load(&mut p, false, vm),
                _ => bpftime_rs_load(&mut p, false, null()),
            };
            let mut value = 0;
            let buf = data.as_mut_ptr().cast();
            let start = std::time::Instant::now();
            let mut status = rc;
            for _ in 0..repeat {
                if status < 0 {
                    break;
                }
                status = bpftime_rs_exec(&p, buf, data.len(), &mut value, false, null());
            }
            let nanos = start.elapsed().as_nanos() / repeat as u128;
            bpftime_rs_prog_unload(&mut p, true);
            ensure!(rc >= 0, "Failed to load eBPF program in {mode} mode");
            ensure!(status >= 0, "Failed to execute eBPF program");
            Ok((nanos, value))
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda(name: &OsStr, dims: &[i32; 7]) -> Result<i32> {
        extern "C" {
            fn bpftime_cuda_run(name: Name, dims: *const i32) -> i32;
        }
        let name = std::ffi::CString::new(name.as_bytes())?;
        Ok(unsafe { bpftime_cuda_run(name.as_ptr(), dims.as_ptr()) })
    }
}

#[cfg(feature = "verifier")]
pub(crate) fn with_maps(plan: &shm_json::Plan, publish: impl FnOnce() -> Result<()>) -> Result<()> {
    extern "C" {
        fn bpftime_snapshot_maps(rows: *const [u32; 5], n: usize) -> *mut std::ffi::c_void;
        fn bpftime_finish_maps(p: *mut std::ffi::c_void, commit: bool) -> bool;
    }
    let mut rows = Vec::new();
    for (&fd, d) in plan {
        if let Map(_, a) = d {
            rows.push([fd as u32, a.ty as u32, a.key_size, a.value_size, a.max_ents]);
        }
    }
    if rows.is_empty() {
        return publish();
    }
    let maps = unsafe { bpftime_snapshot_maps(rows.as_ptr(), rows.len()) };
    let oom = || io::Error::from_raw_os_error(12);
    let maps = std::ptr::NonNull::new(maps).ok_or_else(oom)?;
    let result = publish();
    if !unsafe { bpftime_finish_maps(maps.as_ptr(), result.is_ok()) } {
        return Err(oom().into());
    }
    result
}
