// SPDX-License-Identifier: MIT
#[cfg(feature = "verifier")]
use bpftime_verifier as _;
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
pub mod cli;
mod json;
mod shm_json;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

use bpftime_runtime::*;
use shm_json::Definition::*;
use std::ffi::{c_char, CStr, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::{io, path::Path, ptr::null};
type Name = *const c_char;

extern "C" {
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
    fn errno() -> *mut i32;
    fn close(fd: i32) -> i32;
}

// Copy the descriptor and any bytecode while the registry is quiescent.
fn snapshot(fd: i32, kind: i32, missing: impl FnOnce() -> String) -> Result<(Handler, Vec<u64>)> {
    unsafe {
        let h = *bpftime_handler(fd, kind).as_ref().ok_or_else(missing)?;
        if h.kind != 3 {
            return Ok((h, Vec::new()));
        }
        let code = h.data();
        let valid = h.aux != 0 && h.aux.checked_mul(8) == Some(h.len);
        ensure!(valid && !code.is_null(), "invalid instruction span");
        let mut words = vec![0u64; h.aux];
        code.copy_to_nonoverlapping(words.as_mut_ptr().cast(), h.len);
        Ok((h, words))
    }
}

fn name(fd: i32) -> Result<String> {
    unsafe {
        let p = bpftime_handler_name(fd);
        ensure!(!p.is_null(), "null input");
        Ok(std::str::from_utf8(CStr::from_ptr(p).to_bytes())?.to_owned())
    }
}

// None undoes an earlier publication in the same import.
fn publish(fd: i32, def: Option<&shm_json::Definition>) -> Result<()> {
    let rc = unsafe {
        let Some(d) = def else {
            bpftime_unpublish(fd);
            return Ok(());
        };
        match d {
            Map(n, a) => bpftime_maps_create(fd, n.as_ptr(), *a),
            Program(n, t, b) => bpftime_progs_create(fd, b.as_ptr(), b.len() / 8, n.as_ptr(), *t),
            Link(p, t) => bpftime_link_create(fd, [*p as u32, *t as u32, 0].as_mut_ptr().cast()),
            Event(ty, id, name, value, aux, enabled) => {
                // decode already sign-extends sample_type and tracepoint_id.
                let name = name.as_ref().map_or(null(), |s| s.as_ptr());
                let r = probe_event(fd, *id, name, *value, *ty, *aux);
                if r == fd {
                    set_event_enabled(fd, *enabled);
                }
                r
            }
        }
    };
    (rc == fd)
        .then_some(())
        .ok_or_else(|| io::Error::from_raw_os_error(-rc).into())
}

// File's destructor ignores delayed write errors. Check close before renaming.
fn write_and_close(mut file: std::fs::File, data: &[u8]) -> io::Result<()> {
    use std::{io::Write, os::fd::IntoRawFd};
    file.write_all(data)?;
    (unsafe { close(file.into_raw_fd()) } == 0)
        .then_some(())
        .ok_or_else(io::Error::last_os_error)
}

// Borrow the C string only for the duration of a synchronous operation.
macro_rules! json_entry {
    ($entry:ident($($arg:ident),*) |$input:ident| $action:expr) => {
        #[cfg_attr(not(test), no_mangle)]
        /// # Safety
        /// Pass a C string. Quiesce the registry for import and keep handlers live for export.
        pub unsafe extern "C" fn $entry($($arg: i32,)* $input: Name) -> i32 {
            let result: Result<()> = if $input.is_null() {
                Err("null input".into())
            } else {
                let $input = OsStr::from_bytes(CStr::from_ptr($input).to_bytes());
                $action
            };
            let Err(e) = result else { return 0 };
            let code = e.downcast_ref::<io::Error>().and_then(io::Error::raw_os_error);
            *errno() = code.unwrap_or(22);
            -1
        }
    };
}
json_entry! { bpftime_import_global_shm_from_json() |file| shm_json::read(Path::new(file)) }
json_entry! { bpftime_export_global_shm_to_json() |file| shm_json::export(Path::new(file), |_| {}) }
json_entry! { bpftime_import_shm_handler_from_json(fd) |json|
    std::str::from_utf8(json.as_bytes()).map_err(Into::into)
        .and_then(|s| shm_json::import(s, Some(fd)))
}

#[cfg(feature = "cli")]
mod executable {
    use super::*;
    use std::sync::atomic::Ordering;
    pub fn shm_path() -> std::ffi::OsString {
        let name = unsafe { CStr::from_ptr((*agent_config()).global_shm_name.as_ptr()) };
        std::ffi::OsString::from_iter([OsStr::new("/dev/shm/"), OsStr::from_bytes(name.to_bytes())])
    }

    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    pub fn log(minimum: i32, level: i32, msg: std::fmt::Arguments) {
        if level >= minimum {
            let text = msg.to_string();
            unsafe { log_emit(level, text.as_bytes()) }
        }
    }

    pub fn open(create: bool) -> Result<()> {
        unsafe { bpftime_initialize_global_shm(if create { 3 } else { 1 }) };
        if !bpftime_global_shm_is_initialized() {
            let path = shm_path();
            let path = path.to_string_lossy();
            return Err(format!("Failed to access {path}. Check permissions and ensure the server is running.\nIf the segment is corrupt, stop all users before running rm -f {path} and restarting the server.").into());
        }
        Ok(())
    }
    pub fn remove(fd: Option<i32>) -> Result<()> {
        unsafe {
            let Some(fd) = fd else {
                bpftime_remove_global_shm();
                return Ok(());
            };
            open(false)?;
            for slot in pid_slots(true).unwrap_or_default() {
                let pid = slot.load(Ordering::Acquire);
                if pid > 0 && (kill(pid, 0) == 0 || *errno() == 1) {
                    return Err("Error: a bpftime loader is still running; program ids are its file descriptors, so stop it first".into());
                }
            }
            ensure!(
                is_program(fd),
                "Error: {fd} is not a program id; list ids with bpftimetool export"
            );
            bpftime_close(fd)
        }
        Ok(())
    }

    pub fn run(fd: i32, mode: &str, data: &mut [u8], repeat: i32) -> Result<(u128, u64)> {
        ensure!(fd < bpftime_capacity() as i32, "Invalid id {fd} not exist");
        let (h, mut words) = snapshot(fd, 3, || format!("Invalid id {fd} not a bpf program"))?;
        let (rc, status, nanos, value) = unsafe {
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
            (rc, status, nanos, value)
        };
        ensure!(rc >= 0, "Failed to load eBPF program in {mode} mode");
        ensure!(status >= 0, "Failed to execute eBPF program");
        Ok((nanos, value))
    }

    #[cfg(feature = "cuda")]
    pub fn cuda(name: &OsStr, dims: &[i32; 7]) -> Result<i32> {
        let name = std::ffi::CString::new(name.as_bytes())?;
        Ok(unsafe { bpftime_nv_attach_impl::bpftime_cuda_run(name.as_ptr(), dims) })
    }
}

#[cfg(feature = "verifier")]
fn with_maps(plan: &shm_json::Plan, publish: impl FnOnce() -> Result<()>) -> Result<()> {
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
    let oom = || io::Error::from_raw_os_error(12);
    // finish consumes the snapshot on either outcome.
    unsafe {
        let maps = bpftime_snapshot_maps(rows.as_ptr(), rows.len());
        let maps = std::ptr::NonNull::new(maps).ok_or_else(oom)?;
        let result = publish();
        if !bpftime_finish_maps(maps.as_ptr(), result.is_ok()) {
            return Err(oom().into());
        }
        result
    }
}
