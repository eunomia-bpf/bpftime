// SPDX-License-Identifier: MIT
//! The Linux bootstrap must have no TLS imports. Load bpftime with the
//! host's dynamic linker so its dependencies participate in the link map.
#![no_std]
use core::ffi::{c_char, c_void, CStr};
use core::{mem::transmute, ptr::null_mut};

type Text = *const c_char;
type Handle = *mut c_void;
type Entry = unsafe extern "C" fn(Text, *mut i32);

#[link(name = "dl")]
#[link(name = "c")]
extern "C" {
    fn dlopen(path: Text, flags: i32) -> Handle;
    fn dlclose(handle: Handle) -> i32;
    fn dlsym(handle: Handle, name: Text) -> Handle;
    #[cfg(target_arch = "x86_64")]
    static mut __environ: usize;
}

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

fn dec(bytes: &[u8]) -> Option<usize> {
    let mut val = 0usize;
    for &byte in bytes {
        let digit = byte.checked_sub(b'0').filter(|&dig| dig < 10)?;
        val = val.checked_mul(10)?.checked_add(digit as usize)?;
    }
    (!bytes.is_empty()).then_some(val)
}

fn open(path: &[u8], flags: i32, name: &CStr) -> (Handle, Handle) {
    if !path.iter().any(|&byte| byte == 0) {
        return (null_mut(), null_mut());
    }
    let handle = unsafe { dlopen(path.as_ptr().cast(), flags) };
    if handle.is_null() {
        return (null_mut(), null_mut());
    }
    (handle, unsafe { dlsym(handle, name.as_ptr()) })
}

// Dispatch dynamic agent injection (`<len>:<path><arg>`) or parse static ELF server
// bootstrap (`@<envp>:<slot>:<server_path>`) through one TLS-free entrypoint.
// Never write to target stdout/stderr from injected bootstrap code.
fn dispatch<'a>(bytes: &'a [u8], stay: &mut i32) -> Option<(usize, usize, &'a [u8])> {
    let bytes = matches!(bytes, [.., 0]).then_some(bytes)?;
    let sep = bytes.iter().position(|&byte| byte == b':')?;
    let (head, body) = (&bytes[..sep], &bytes[sep + 1..]);
    #[cfg(target_arch = "x86_64")]
    if let Some(env_str) = head.strip_prefix(b"@") {
        *stay = 1;
        let split = body.iter().position(|&byte| byte == b':')?;
        return Some((dec(env_str)?, dec(&body[..split])?, &body[split + 1..]));
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = stay;
    // Leave the terminating NUL in the argument, even when it is empty.
    let len = dec(head).filter(|&num| num > 0 && num < 4096 && num < body.len())?;
    let mut path = [0u8; 4096];
    path[..len].copy_from_slice(&body[..len]);
    let (arg, ctrl) = (&body[len..], c"bpftime_agent_control");
    let existing = unsafe { dlsym(null_mut(), ctrl.as_ptr()) };
    let is_main = existing.is_null() && !arg.starts_with(b"detach\0");
    let (handle, func) = match (existing.is_null(), is_main) {
        (false, _) => (null_mut(), existing),
        (true, false) => open(&path, 1 | 4, ctrl),
        (true, true) => open(&path, 1, c"bpftime_agent_main"),
    };
    let mut res = 0;
    if !func.is_null() && is_main {
        unsafe { transmute::<Handle, Entry>(func)(arg.as_ptr().cast(), &mut res) };
    } else if !func.is_null() {
        unsafe { transmute::<Handle, unsafe extern "C" fn(Text)>(func)(arg.as_ptr().cast()) };
    }
    // Release the handle on lookup failure or when the entry declines residency.
    if !handle.is_null() && res == 0 {
        unsafe { dlclose(handle) };
    }
    None
}

/// # Safety
/// `data` must be a valid NUL-terminated launcher payload (with valid `@<envp>:<slot>`
/// addresses when prefixed with `@`) and `stay_resident` must be null or writable.
#[no_mangle]
unsafe extern "C" fn bpftime_frida_bootstrap(data: Text, stay_resident: Option<&mut i32>) {
    let Some(stay) = stay_resident else { return };
    *stay = 0;
    if !data.is_null() {
        let _req = dispatch(CStr::from_ptr(data).to_bytes_with_nul(), stay);
        #[cfg(target_arch = "x86_64")]
        if let Some((envp, slot, srv)) = _req {
            __environ = envp;
            let entry = open(srv, 2, c"bpftime_syscall_server_main").1 as usize;
            if entry != 0 && slot != 0 {
                *(slot as *mut usize) = entry;
            }
        }
    }
}
