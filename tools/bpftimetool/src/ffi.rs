// SPDX-License-Identifier: MIT
//! The runtime owns the mapped registry. Copy entries before returning
//! to safe code and keep private instruction storage live through unload.
use crate::shm_json::{self, Definition::*};
use crate::Result;
use bpftime_runtime_rs as rt;
use std::ffi::{c_char, CStr, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::{io, path::Path};
type Name = *const c_char;

extern "C" {
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    fn errno() -> *mut i32;
    fn close(fd: i32) -> i32;
    #[cfg(feature = "cli")]
    fn bpftime_setup_cli_logging() -> i32;
    #[cfg(feature = "cli")]
    fn kill(pid: i32, sig: i32) -> i32;
    #[cfg(all(feature = "cli", feature = "cuda"))]
    fn bpftime_cuda_run(name: Name, dims: *const i32) -> i32;
    #[cfg(feature = "verifier")]
    fn bpftime_snapshot_maps(rows: *const [u32; 5], n: usize) -> *mut std::ffi::c_void;
    #[cfg(feature = "verifier")]
    fn bpftime_finish_maps(p: *mut std::ffi::c_void, commit: bool) -> bool;
}

pub(crate) fn capacity() -> i32 {
    unsafe { rt::capacity() }
}
pub(crate) fn next(start: i32) -> i32 {
    unsafe { rt::next(start) }
}
pub(crate) fn handler(fd: i32) -> Option<rt::Handler> {
    unsafe { rt::handler(fd) }
}
pub(crate) fn unpublish(fd: i32) {
    unsafe { rt::unpublish(fd) }
}
pub(crate) fn name(fd: i32) -> Result<String> {
    unsafe { Ok(text(rt::handler_name(fd))?.to_owned()) }
}
pub(crate) fn code(fd: i32) -> Result<Vec<u64>> {
    let mut n = 0;
    unsafe {
        let ptr = rt::instructions(fd, &mut n);
        ensure!(!ptr.is_null(), "invalid instruction span");
        let mut data = vec![0u64; n];
        ptr.copy_to_nonoverlapping(data.as_mut_ptr().cast(), n * 8);
        Ok(data)
    }
}

pub(crate) fn create(fd: i32, d: &shm_json::Definition) -> Result<()> {
    let rc = unsafe {
        match d {
            Map(n, a) => rt::create_map(fd, n, *a),
            Program(n, t, b) => rt::create_program(fd, n, *t, b),
            Link(p, t) => rt::link(fd, *p, *t),
            Event(ty, id, name, value, aux, enabled) => {
                let r = match *ty {
                    1 => rt::software(fd, *id, *aux as i32, *value as i64),
                    2 => rt::tracepoint(fd, *id, *value as i32),
                    _ => rt::probe(fd, *id, name, *value, *ty, *aux),
                };
                if r == fd {
                    rt::enable(fd, *enabled);
                }
                r
            }
        }
    };
    (rc == fd)
        .then_some(())
        .ok_or_else(|| io::Error::from_raw_os_error(-rc).into())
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
    use std::os::unix::ffi::OsStringExt;
    pub(crate) fn shm_path() -> std::ffi::OsString {
        let name = unsafe { CStr::from_ptr(rt::shm_name()) };
        std::ffi::OsString::from_vec([b"/dev/shm/", name.to_bytes()].concat())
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
            unsafe { rt::log(level, &msg.to_string()) }
        }
    }

    pub(crate) fn open(create: bool) -> Result<()> {
        if !unsafe { rt::open(create) } {
            let path = shm_path();
            let path = path.to_string_lossy();
            return Err(format!("Failed to access {path}. Check permissions and ensure the server is running.\nIf the segment is corrupt, stop all users before running rm -f {path} and restarting the server.").into());
        }
        Ok(())
    }
    pub(crate) fn remove(fd: Option<i32>) -> Result<()> {
        let Some(fd) = fd else {
            unsafe { rt::remove() };
            return Ok(());
        };
        open(false)?;
        if unsafe {
            rt::pids(true)
                .is_some_and(|mut pids| pids.any(|pid| kill(pid, 0) == 0 || *errno() == 1))
        } {
            return Err("Error: a bpftime loader is still running; program ids are its file descriptors, so stop it first".into());
        }
        ensure!(
            handler(fd).is_some_and(|h| h.kind == 3),
            "Error: {fd} is not a program id; list ids with bpftimetool export"
        );
        unsafe { rt::close(fd) }
        Ok(())
    }

    pub(crate) fn run(fd: i32, mode: &str, data: &mut [u8], repeat: i32) -> Result<(u128, u64)> {
        ensure!(fd < capacity(), "Invalid id {fd} not exist");
        let h = handler(fd)
            .filter(|h| h.kind == 3)
            .ok_or_else(|| format!("Invalid id {fd} not a bpf program"))?;
        let mut words = code(fd)?;
        unsafe {
            let mut p: rt::ProgState = std::mem::zeroed();
            p.owner = (&raw const p).cast();
            p.name = h.name.as_ptr();
            p.data = words.as_mut_ptr().cast();
            p.count = words.len();
            p.cuda = cfg!(feature = "cuda");
            p.rocm = cfg!(feature = "rocm");
            let vm = rt::init(&mut p);
            let rc = match mode {
                "AOT" => rt::load_aot(&mut p, fd),
                "JIT" => Some(rt::load(&mut p, vm)),
                _ => Some(rt::load(&mut p, std::ptr::null())),
            };
            let mut value = 0;
            let start = std::time::Instant::now();
            let ok = rc.is_some_and(|r| r >= 0)
                && (0..repeat).all(|_| rt::exec(&p, data, &mut value) >= 0);
            let nanos = start.elapsed().as_nanos() / repeat as u128;
            rt::unload(&mut p);
            ensure!(
                rc.ok_or("AOT instructions not found")? >= 0,
                "Failed to load eBPF program in {mode} mode"
            );
            ensure!(ok, "Failed to execute eBPF program");
            Ok((nanos, value))
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda(name: &OsStr, dims: &[i32; 7]) -> Result<i32> {
        let name = std::ffi::CString::new(name.as_bytes())?;
        Ok(unsafe { bpftime_cuda_run(name.as_ptr(), dims.as_ptr()) })
    }
}

#[cfg(feature = "verifier")]
pub(crate) fn with_maps(plan: &shm_json::Plan, publish: impl FnOnce() -> Result<()>) -> Result<()> {
    let mut rows = Vec::new();
    for (&fd, d) in plan {
        if let Map(_, a) = d {
            let (k, v) = (a.key_size(), a.value_size());
            rows.push([fd as u32, a.ty() as u32, k, v, a.max_ents()]);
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
