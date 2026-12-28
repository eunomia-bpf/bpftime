// SPDX-License-Identifier: MIT
//! The Linux bootstrap must have no TLS imports. Load bpftime with the
//! host's dynamic linker so its dependencies participate in the link map.
#![no_std]
use core::ffi::{c_char, c_void, CStr};
use core::{mem::transmute, ptr::NonNull};

type Text = Option<NonNull<c_char>>;
type Handle = Option<NonNull<c_void>>;
type Entry = unsafe extern "C" fn(NonNull<u8>, &mut i32);
type Ctrl = unsafe extern "C" fn(NonNull<u8>);
type Req<'a> = (usize, Option<NonNull<usize>>, &'a [u8]);

#[link(name = "dl")]
#[link(name = "c")]
extern "C" {
    fn dlopen(path: NonNull<u8>, flags: i32) -> Handle;
    fn dlclose(handle: NonNull<c_void>) -> i32;
    fn dlsym(handle: Handle, name: NonNull<u8>) -> Handle;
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

fn lookup(handle: Handle, name: &CStr) -> Handle {
    unsafe { dlsym(handle, NonNull::from(name.to_bytes_with_nul()).cast()) }
}

fn open(path: &[u8], flags: i32, name: &CStr) -> (Handle, Handle) {
    if !matches!(path, [.., 0]) {
        return (None, None);
    }
    let lib = unsafe { dlopen(NonNull::from(path).cast(), flags) };
    (lib, lib.and_then(|obj| lookup(Some(obj), name)))
}

// Dispatch dynamic agent injection (`<len>:<path><arg>`) or parse static ELF server
// bootstrap (`@<envp>:<slot>:<server_path>`) through one TLS-free entrypoint.
// Never write to target stdout/stderr from injected bootstrap code.
fn dispatch<'a>(raw: Option<&'a CStr>, stay: Option<&mut i32>) -> Option<Req<'a>> {
    let stay = stay?;
    *stay = 0;
    let bytes = raw?.to_bytes_with_nul();
    let sep = bytes.iter().position(|&byte| byte == b':')?;
    let (head, body) = (&bytes[..sep], &bytes[sep + 1..]);
    #[cfg(target_arch = "x86_64")]
    if let Some(env_str) = head.strip_prefix(b"@") {
        *stay = 1;
        let split = body.iter().position(|&byte| byte == b':')?;
        let slot = NonNull::new(core::ptr::with_exposed_provenance_mut(dec(&body[..split])?));
        return Some((dec(env_str)?, slot, &body[split + 1..]));
    }
    // Leave the terminating NUL in the argument, even when it is empty.
    let len = dec(head).filter(|&num| num > 0 && num < 4096 && num < body.len())?;
    let mut path = [0u8; 4096];
    path[..len].copy_from_slice(&body[..len]);
    let (arg, ctrl) = (&body[len..], c"bpftime_agent_control");
    let existing = lookup(None, ctrl);
    let is_main = existing.is_none() && !arg.starts_with(b"detach\0");
    let (handle, func) = match existing {
        Some(found) => (None, Some(found)),
        None if is_main => open(&path, 1, c"bpftime_agent_main"),
        None => open(&path, 1 | 4, ctrl),
    };
    let (mut res, ptr) = (0, NonNull::from(arg).cast());
    match (func, is_main) {
        (Some(call), true) => unsafe { transmute::<_, Entry>(call)(ptr, &mut res) },
        (Some(call), false) => unsafe { transmute::<_, Ctrl>(call)(ptr) },
        _ => {}
    }
    // Release the handle on lookup failure or when the entry declines residency.
    if let Some(lib) = handle.filter(|_| res == 0) {
        unsafe { dlclose(lib) };
    }
    None
}

/// # Safety
/// `data` must be NULL or a valid NUL-terminated launcher payload (with valid `@<envp>:<slot>`
/// addresses when prefixed with `@`) and `stay` must be NULL or writable.
#[no_mangle]
unsafe extern "C" fn bpftime_frida_bootstrap(data: Text, stay: Option<&mut i32>) {
    let _req = dispatch(data.map(|ptr| unsafe { CStr::from_ptr(ptr.as_ptr()) }), stay);
    #[cfg(target_arch = "x86_64")]
    if let Some((envp, dst, srv)) = _req {
        unsafe { __environ = envp };
        if let Some((val, ptr)) = open(srv, 2, c"bpftime_syscall_server_main").1.zip(dst) {
            unsafe { ptr.write(val.addr().get()) };
        }
    }
}
