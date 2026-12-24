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
#[cfg(feature = "cuda")]
use bpftime_nv_attach_impl as _;
#[cfg(feature = "bpftime_trap")]
use bpftime_trap as _;
#[cfg(feature = "cli")]
pub mod cli;
use bpftime_host::Result;
mod shm_json;

pub use bpftime_runtime::bpftime_unpublish;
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
#[allow(unsafe_code)]
fn snapshot(fd: i32, kind: i32, missing: impl FnOnce() -> String) -> Result<(Handler, Vec<u64>)> {
    let h = handler_fields(fd, kind, Handler::snapshot).ok_or_else(missing)?;
    return_if!(h.kind != 3, Ok((h, Vec::new())));
    let code = h.data();
    let valid = h.aux != 0 && h.aux.checked_mul(8) == Some(h.len);
    ensure!(valid && !code.is_null(), "invalid instruction span");
    let mut words = vec![0u64; h.aux];
    // The validated byte span may be unaligned.
    unsafe { code.copy_to_nonoverlapping(words.as_mut_ptr().cast(), h.len) };
    Ok((h, words))
}

#[allow(unsafe_code)]
fn name(fd: i32) -> Result<String> {
    let p = bpftime_handler_name(fd);
    ensure!(!p.is_null(), "null input");
    Ok(unsafe { CStr::from_ptr(p) }.to_str()?.to_owned())
}

#[allow(unsafe_code)]
fn publish(plan: &shm_json::Plan) -> Result<()> {
    #[cfg(feature = "verifier")]
    let maps = {
        let mut rows = Vec::new();
        for (&fd, def) in plan {
            if let Map(_, a) = def {
                rows.push([fd as u32, a.ty as u32, a.key_size, a.value_size, a.max_ents]);
            }
        }
        (!rows.is_empty())
            .then(|| bpftime_verifier::snapshot_maps(&rows))
            .transpose()
            .map_err(|_| io::Error::from_raw_os_error(12))?
    };

    // Publish links last. Stable fd order lets rollback replay the same prefix.
    let rows = plan.iter();
    let link = |(_, d): &(_, &shm_json::Definition)| matches!(d, Link(..));
    let ordered = rows.clone().filter(|r| !link(r)).chain(rows.filter(link));
    for (i, (&fd, def)) in ordered.clone().enumerate() {
        let rc = match def {
            Map(n, a) => unsafe { bpftime_maps_create(fd, n.as_ptr(), *a) },
            Program(n, t, b) => unsafe {
                bpftime_progs_create(fd, b.as_ptr(), b.len() / 8, n.as_ptr(), *t)
            },
            // Both endpoints are live now. The runtime checks their kinds.
            Link(p, t) if *p >= 3 && *t >= 3 => attach_link(fd, *t, *p, None, 0),
            Link(..) => -22,
            Event(ty, id, name, value, aux, enabled) => {
                // decode already sign-extends sample_type and tracepoint_id.
                let name = name.as_ref().map_or(null(), |s| s.as_ptr());
                let rc = unsafe { probe_event(fd, *id, name, *value, *ty, *aux) };
                if rc == fd {
                    set_event_enabled(fd, *enabled);
                }
                rc
            }
        };
        if rc != fd {
            // Undo only earlier publications from this import.
            for (&id, _) in ordered.take(i) {
                bpftime_unpublish(id);
            }
            return Err(io::Error::from_raw_os_error(-rc).into());
        }
    }
    #[cfg(feature = "verifier")]
    if let Some(maps) = maps {
        bpftime_verifier::set_maps(maps);
    }
    Ok(())
}

// File's destructor ignores delayed write errors. Check close before renaming.
#[allow(unsafe_code)]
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
        #[allow(unsafe_code)]
        #[cfg_attr(not(test), no_mangle)]
        /// # Safety
        /// Pass a C string. Quiesce the registry for import and keep handlers live for export.
        pub unsafe extern "C" fn $entry($($arg: i32,)* $input: Name) -> i32 {
            let result: Result<()> = if $input.is_null() {
                Err("null input".into())
            } else {
                let $input = OsStr::from_bytes(unsafe { CStr::from_ptr($input) }.to_bytes());
                $action
            };
            let Err(e) = result else { return 0 };
            let code = e.downcast_ref::<io::Error>().and_then(io::Error::raw_os_error);
            unsafe { *errno() = code.unwrap_or(22) };
            -1
        }
    };
}
json_entry! { bpftime_import_global_shm_from_json() |file| shm_json::read(Path::new(file)) }
json_entry! { bpftime_export_global_shm_to_json() |file| shm_json::export(Path::new(file), |_| {}) }
json_entry! { bpftime_import_shm_handler_from_json(fd) |json|
    shm_json::load(fd, json)
}

#[cfg(feature = "cli")]
#[allow(unsafe_code)]
mod executable {
    use super::*;
    use std::sync::atomic::Ordering::Acquire;
    pub fn shm_path() -> std::ffi::OsString {
        let name = unsafe { CStr::from_ptr((*agent_config()).global_shm_name.as_ptr()) };
        std::ffi::OsString::from_iter([OsStr::new("/dev/shm/"), OsStr::from_bytes(name.to_bytes())])
    }

    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    pub(crate) fn log(minimum: i32, level: i32, msg: std::fmt::Arguments) {
        if level >= minimum {
            bpftime_standalone::message(level, msg.to_string().as_bytes());
        }
    }

    pub(crate) fn open(create: bool) -> Result<()> {
        unsafe { bpftime_initialize_global_shm(if create { 3 } else { 1 }) };
        return_if!(bpftime_global_shm_is_initialized(), Ok(()));
        let path = shm_path();
        let path = path.to_string_lossy();
        Err(format!("Failed to access {path}. Check permissions and ensure the server is running.\n\
            If the segment is corrupt, stop all users before running rm -f {path} and restarting the server.").into())
    }

    pub fn remove(fd: Option<i32>) -> Result<()> {
        unsafe {
            let Some(fd) = fd else {
                bpftime_remove_global_shm();
                return Ok(());
            };
            open(false)?;
            let slots = pid_slots(true).unwrap_or_default();
            let active = |pid| pid > 0 && (kill(pid, 0) == 0 || *errno() == 1);
            let busy = slots.iter().map(|s| s.load(Acquire)).any(active);
            ensure!(!busy, "Error: a bpftime loader is still running; program ids are its file descriptors, so stop it first");
            ensure!(
                is_program(fd),
                "Error: {fd} is not a program id; list ids with bpftimetool export"
            );
            bpftime_close(fd)
        }
        Ok(())
    }

    pub(crate) fn run(fd: i32, mode: &str, data: &mut [u8], repeat: i32) -> Result<(u128, u64)> {
        ensure!(fd < bpftime_capacity() as i32, "Invalid id {fd} not exist");
        let (h, mut words) = snapshot(fd, 3, || format!("Invalid id {fd} not a bpf program"))?;
        let loaded;
        let ready;
        let ok;
        let nanos;
        let mut value = 0;
        unsafe {
            let mut p: ProgState = std::mem::zeroed();
            p.owner = (&raw const p).cast();
            p.name = h.name.as_ptr();
            p.data = words.as_mut_ptr().cast();
            p.count = words.len();
            p.cuda = cfg!(feature = "cuda");
            p.rocm = cfg!(feature = "rocm");
            let vm = bpftime_init_standalone(&mut p);
            // Borrow AOT bytes only after VM setup. All modes share one unload.
            loaded = if mode == "AOT" {
                let aot = bpftime_aot(fd, null(), 0);
                (!aot.is_null()).then(|| bpftime_rs_prog_aot(&mut p, aot, h.aot_len as usize))
            } else {
                let backend = if mode == "JIT" { vm } else { null() };
                Some(rs_load(&mut p, false, backend))
            };

            let buf = data.as_mut_ptr().cast();
            let start = std::time::Instant::now();
            ready = matches!(loaded, Some(0..));
            ok = ready
                && (0..repeat)
                    .all(|_| rs_exec(&p, buf, data.len(), &mut value, false, null()) >= 0);
            nanos = start.elapsed().as_nanos() / repeat as u128;
            rs_prog_unload(&mut p, true);
        }
        ensure!(loaded.is_some(), "AOT instructions not found");
        ensure!(ready, "Failed to load eBPF program in {mode} mode");
        ensure!(ok, "Failed to execute eBPF program");
        Ok((nanos, value))
    }

    #[cfg(feature = "cuda")]
    pub fn cuda(name: &OsStr, dims: &[i32; 7]) -> Result<i32> {
        let name = std::ffi::CString::new(name.as_bytes())?;
        Ok(unsafe { bpftime_nv_attach_impl::bpftime_cuda_run(name.as_ptr(), dims) })
    }
}

#[cfg(feature = "verifier")]
#[test]
#[allow(unsafe_code)]
fn array_transactions() -> Result<()> {
    use bpftime_verifier::{maps, MapDescriptor};
    use std::{env, fs, process};
    // Keep the registry and its environment private to this test.
    let name = format!("bpftime-json-{}", process::id());
    if env::var("BPFTIME_TEST_CHILD").as_deref() != Ok("array_transactions") {
        let status = process::Command::new(env::current_exe()?)
            .args(["--exact", "array_transactions"])
            .env("BPFTIME_TEST_CHILD", "array_transactions")
            .env("BPFTIME_GLOBAL_SHM_NAME", name)
            .env("BPFTIME_SHM_MEMORY_MB", "4")
            .env("BPFTIME_MAX_FD_COUNT", "128")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    struct Session;
    impl Drop for Session {
        fn drop(&mut self) {
            unsafe {
                bpftime_destroy_global_shm();
                bpftime_remove_global_shm();
            }
        }
    }
    unsafe { bpftime_initialize_global_shm(4) };
    assert!(bpftime_global_shm_is_initialized());
    let _session = Session;
    let array = r#"{"type":"bpf_map_handler","name":"ordinary-array","attr":{"map_type":2,"key_size":4,"value_size":8,"max_entries":2}}"#;
    shm_json::load(8, OsStr::new(array))?;
    let original = MapDescriptor::from([8, 2, 4, 8, 2]);
    assert_eq!(maps(), [original]);

    // Exhaust the segment on the second map, then retry the same fds.
    let dir = env::temp_dir().join(name);
    fs::create_dir(&dir)?;
    let path = dir.join("input.json");
    let batch = |last: &str| format!(r#"{{"40":{array},"41":{last}}}"#);
    fs::write(
        &path,
        batch(&array.replace("entries\":2", "entries\":524289")),
    )?;
    assert!(shm_json::read(&path).is_err());
    assert_eq!(maps(), [original]);
    assert!(!has_handler(40, 0) && !has_handler(41, 0));
    fs::write(&path, batch(array))?;
    shm_json::read(&path)?;
    fs::remove_file(path)?;
    fs::remove_dir(dir)?;
    assert_eq!(
        maps(),
        [
            original,
            MapDescriptor { fd: 40, ..original },
            MapDescriptor { fd: 41, ..original }
        ]
    );
    Ok(())
}
