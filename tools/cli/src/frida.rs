// SPDX-License-Identifier: MIT
use super::*;
use std::ptr::null_mut;

pub type Handle = *mut c_void;
pub type Text = *const c_char;
#[repr(C)]
struct Error {
    domain: u32,
    code: i32,
    message: Text,
}

extern "C" {
    pub fn frida_init();
    pub fn frida_deinit();
    fn frida_injector_new() -> Handle;
    fn frida_injector_close_sync(injector: Handle, cancel: Handle, error: *mut *mut Error);
    fn frida_unref(obj: Handle);
    #[cfg_attr(target_os = "linux", link_name = "_frida_g_error_free")]
    fn g_error_free(error: *mut Error);
    #[cfg(target_os = "linux")]
    fn _frida_g_bytes_new_static(data: *const u8, len: usize) -> Handle;
    #[cfg(target_os = "linux")]
    fn _frida_g_bytes_unref(blob: Handle);
    #[cfg_attr(
        target_os = "linux",
        link_name = "frida_injector_inject_library_blob_sync"
    )]
    #[cfg_attr(
        target_os = "macos",
        link_name = "frida_injector_inject_library_file_sync"
    )]
    fn inject(
        obj: Handle,
        pid: i32,
        lib: Handle,
        entry: Text,
        data: Text,
        cancel: Handle,
        err: *mut *mut Error,
    ) -> u32;
}

pub struct Injector(pub Handle);
impl Drop for Injector {
    fn drop(&mut self) {
        unsafe {
            frida_injector_close_sync(self.0, null_mut(), null_mut());
            frida_unref(self.0);
        }
    }
}

pub unsafe fn call(
    injector: &Injector,
    pid: i32,
    entry: &CStr,
    data: &CStr,
    #[cfg(target_os = "macos")] path: &CStr,
) -> CliResult<u32> {
    #[cfg(target_os = "linux")]
    let lib = {
        let bytes = include_bytes!(env!("BPFTIME_FRIDA_BOOTSTRAP"));
        _frida_g_bytes_new_static(bytes.as_ptr(), bytes.len())
    };
    #[cfg(target_os = "macos")]
    let lib = path.as_ptr().cast_mut().cast();
    let mut err = null_mut();
    let (entry, data) = (entry.as_ptr(), data.as_ptr());
    let id = inject(injector.0, pid, lib, entry, data, null_mut(), &mut err);
    #[cfg(target_os = "linux")]
    _frida_g_bytes_unref(lib);
    let Some(error) = err.as_ref() else {
        return Ok(id);
    };
    let msg = if error.message.is_null() {
        "Frida injection failed".into()
    } else {
        CStr::from_ptr(error.message).to_string_lossy().into_owned()
    };
    g_error_free(err);
    Err(msg)
}

// Prefer a worker in a blocking system call to avoid malloc contention (#860).
#[cfg(target_os = "linux")]
fn wait_thread(pid: i32) -> i32 {
    let wait: &[i32] = match env::consts::ARCH {
        "x86_64" => &[
            271, 270, 35, 230, 281, 288, 61, 130, 441, 7, 23, 34, 232, 43,
        ],
        "aarch64" => &[73, 72, 101, 115, 22, 242, 260, 133, 441],
        _ => return pid,
    };
    entries(format!("/proc/{pid}/task"))
        .find_map(|e| {
            let line = fs::read_to_string(e.path().join("syscall")).ok()?;
            let call = line.split_whitespace().next()?.parse().ok()?;
            wait.contains(&call)
                .then(|| e.file_name().to_str()?.parse().ok())?
        })
        .unwrap_or(pid)
}

pub fn attach(pid: i32, path: &Path, arg: &OsStr) -> CliResult<()> {
    log!("info", "Injecting to {pid}");
    unsafe { frida_init() }
    let injector = Injector(unsafe { frida_injector_new() });
    let path = path.as_os_str().as_bytes();
    #[cfg(target_os = "linux")]
    let result = {
        let request =
            CString::new([format!("{}:", path.len()).as_bytes(), path, arg.as_bytes()].concat())
                .unwrap();
        let start = |tid| unsafe { call(&injector, tid, c"bpftime_frida_bootstrap", &request) };
        let tid = wait_thread(pid);
        match start(tid) {
            Err(_) if tid != pid && unsafe { kill(pid, 0) } == 0 => start(pid),
            result => result,
        }
    };
    #[cfg(target_os = "macos")]
    let result = unsafe {
        let path = CString::new(path).unwrap();
        let data = CString::new(arg.as_bytes()).unwrap();
        call(&injector, pid, c"bpftime_agent_main", &data, &path)
    };
    drop(injector);
    unsafe { frida_deinit() }
    let id = result.map_err(|e| format!("Failed to inject: {e}"))?;
    log!("info", "Successfully injected. ID: {id}");
    Ok(())
}
