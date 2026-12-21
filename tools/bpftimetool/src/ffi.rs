// SPDX-License-Identifier: MIT
//! The runtime owns the mapped registry. Copy entries before returning
//! to safe code and keep private instruction storage live through unload.
use crate::abi::*;
use crate::shm_json::{self, Definition::*};
use crate::Result;
use std::ffi::{c_char, c_void, CStr, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::{io, path::Path, ptr::null_mut};
type Name = *const c_char;
type Ptr = *mut c_void;

extern "C" {
    fn bpftime_capacity() -> usize;
    fn bpftime_next_live(start: i32) -> i32;
    fn bpftime_handler(fd: i32, kind: i32) -> *const Handler;
    fn bpftime_handler_name(fd: i32) -> Name;
    fn bpftime_prog_insns(fd: i32, count: *mut usize) -> *const u8;
    fn bpftime_unpublish(fd: i32);
    fn bpftime_maps_create(fd: i32, name: Name, attr: MapAttr) -> i32;
    fn bpftime_progs_create(fd: i32, data: *const u8, count: usize, name: Name, ty: i32) -> i32;
    fn bpftime_link_create(fd: i32, args: *mut u32) -> i32;
    fn bpftime_add_software_perf_event_at(fd: i32, cpu: i32, sample: i32, config: i64) -> i32;
    fn bpftime_tracepoint_create(fd: i32, pid: i32, id: i32) -> i32;
    fn bpftime_rs_probe(p: Ptr, fd: i32, pid: i32, n: Name, val: u64, ty: i32, aux: usize) -> i32;
    fn bpftime_perf_event_enable(fd: i32) -> i32;
    fn bpftime_perf_event_disable(fd: i32) -> i32;
    fn bpftime_possible_cpus() -> i32;
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    fn errno() -> *mut i32;
}

pub(crate) fn capacity() -> i32 {
    unsafe { bpftime_capacity() as i32 }
}
pub(crate) fn next(start: i32) -> i32 {
    unsafe { bpftime_next_live(start) }
}
pub(crate) fn handler(fd: i32) -> Option<Handler> {
    unsafe { bpftime_handler(fd, 0).as_ref().copied() }
}
pub(crate) fn unpublish(fd: i32) {
    unsafe { bpftime_unpublish(fd) }
}
pub(crate) fn cpus() -> u32 {
    unsafe { bpftime_possible_cpus() as u32 }
}
pub(crate) fn name(fd: i32) -> Result<String> {
    unsafe { Ok(text(bpftime_handler_name(fd))?.to_owned()) }
}
pub(crate) fn code(fd: i32) -> Result<Vec<u64>> {
    let mut n = 0;
    let ptr = unsafe { bpftime_prog_insns(fd, &mut n) };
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
                bpftime_link_create(fd, args.as_mut_ptr())
            }
            Event(ty, id, name, value, aux, enabled) => {
                let r = match *ty {
                    1 => bpftime_add_software_perf_event_at(fd, *id, *aux as i32, *value as i64),
                    2 => bpftime_tracepoint_create(fd, *id, *value as i32),
                    _ => bpftime_rs_probe(null_mut(), fd, *id, name.as_ptr(), *value, *ty, *aux),
                };
                if r == fd && *enabled {
                    bpftime_perf_event_enable(fd);
                } else if r == fd {
                    bpftime_perf_event_disable(fd);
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
    use std::sync::atomic::{AtomicI32, Ordering};
    pub(crate) fn shm_path() -> std::ffi::OsString {
        let name = unsafe { CStr::from_ptr((*agent_config()).global_shm_name.as_ptr()) };
        let mut path = std::ffi::OsString::from("/dev/shm/");
        path.push(OsStr::from_bytes(name.to_bytes()));
        path
    }

    extern "C" {
        fn bpftime_setup_cli_logging() -> i32;
        fn bpftime_log_emit(level: i32, data: *const u8, len: usize);
        fn agent_config() -> *const BootstrapConfig;
        fn bpftime_initialize_global_shm(mode: i32);
        fn bpftime_global_shm_is_initialized() -> bool;
        fn bpftime_remove_global_shm();
        fn bpftime_pid_slots(server: bool) -> *const AtomicI32;
        fn kill(pid: i32, sig: i32) -> i32;
        fn bpftime_close(fd: i32);
        fn bpftime_init_standalone(p: *mut ProgState) -> Name;
        fn bpftime_rs_load(p: *mut ProgState, signal: bool, vm: Name) -> i32;
        fn bpftime_aot(fd: i32, src: *const u8, len: usize) -> *const u8;
        fn bpftime_rs_prog_aot(p: *mut ProgState, data: *const u8, n: usize) -> i32;
        fn bpftime_rs_exec(
            p: &ProgState,
            buf: Ptr,
            n: usize,
            out: &mut u64,
            signal: bool,
            link: *const c_void,
        ) -> i32;
        fn bpftime_rs_prog_unload(p: *mut ProgState, destroy: bool) -> i32;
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
        crate::cli::main(args[0], &args[1..], bpftime_setup_cli_logging())
    }

    pub(crate) fn log(minimum: i32, level: i32, msg: std::fmt::Arguments) {
        if level >= minimum {
            let msg = msg.to_string();
            unsafe { bpftime_log_emit(level, msg.as_ptr(), msg.len()) }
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
            let p = bpftime_pid_slots(true);
            if !p.is_null() {
                for slot in std::slice::from_raw_parts(p, 1024) {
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
        let mut words = code(fd)?;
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
        fn bpftime_snapshot_maps(rows: *const [u32; 5], n: usize) -> *mut c_void;
        fn bpftime_finish_maps(p: *mut c_void, commit: bool) -> bool;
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
