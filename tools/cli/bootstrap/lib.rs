// SPDX-License-Identifier: MIT
//! The Linux bootstrap must have no TLS imports. Load bpftime with the
//! host's dynamic linker so its dependencies participate in the link map.
#![no_std]
use core::ffi::{c_char, c_void, CStr};

type Text = *const c_char;
type Handle = *mut c_void;
type Entry = unsafe extern "C" fn(Text, *mut i32);

#[link(name = "dl")]
#[link(name = "c")]
extern "C" {
    fn dlopen(p: Text, f: i32) -> Handle;
    fn dlclose(h: Handle) -> i32;
    fn dlerror() -> Text;
    fn dlsym(h: Handle, n: Text) -> Handle;
    fn dprintf(fd: i32, fmt: Text, ...) -> i32;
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

fn dec(bs: &[u8]) -> Option<usize> {
    let mut v = 0usize;
    for &b in bs {
        let d = b.checked_sub(b'0').filter(|&d| d < 10)?;
        v = v.checked_mul(10)?.checked_add(d as usize)?;
    }
    (!bs.is_empty()).then_some(v)
}

// Dispatch dynamic agent injection (`<len>:<path><arg>`) and static ELF server
// bootstrap (`@<envp>:<slot>:<server_path>`) through one TLS-free entrypoint.
unsafe fn dispatch(bs: &[u8], stay: &mut i32) -> Result<Option<&'static CStr>, ()> {
    *stay = 0;
    let sep = bs.iter().position(|&b| b == b':').ok_or(())?;
    let (head, body) = (&bs[..sep], &bs[sep + 1..]);
    let sym = |p: &[u8], f, s: &CStr| {
        let h = dlopen(p.as_ptr().cast(), f);
        (h, if h.is_null() { core::ptr::null_mut() } else { dlsym(h, s.as_ptr()) })
    };
    #[cfg(target_arch = "x86_64")]
    if let Some(ep) = head.strip_prefix(b"@") {
        *stay = 1;
        let i = body.iter().position(|&b| b == b':').ok_or(())?;
        let (envp, slot) = (dec(ep).ok_or(())?, dec(&body[..i]).ok_or(())?);
        __environ = envp;
        let (_, p) = sym(&body[i + 1..], 2, c"bpftime_syscall_server_main");
        if !p.is_null() && slot != 0 {
            *(slot as *mut usize) = p as usize;
        }
        return Ok(p.is_null().then_some(c"bpftime: static loader: %s\n"));
    }
    // Leave the terminating NUL in the argument, even when it is empty.
    let len = dec(head).filter(|&n| n > 0 && n < 4096 && n < body.len()).ok_or(())?;
    let mut path = [0u8; 4096];
    path[..len].copy_from_slice(&body[..len]);
    let arg = &body[len..];
    type Control = unsafe extern "C" fn(Text);
    let existing = dlsym(core::ptr::null_mut(), c"bpftime_agent_control".as_ptr());
    if !existing.is_null() {
        core::mem::transmute::<Handle, Control>(existing)(arg.as_ptr().cast());
        return Ok(None);
    }
    if arg.starts_with(b"detach\0") {
        let (h, p) = sym(&path, 1 | 4, c"bpftime_agent_control");
        if !p.is_null() {
            core::mem::transmute::<Handle, Control>(p)(arg.as_ptr().cast());
        }
        if !h.is_null() {
            dlclose(h);
        }
        return Ok(None);
    }
    let (h, p) = sym(&path, 1, c"bpftime_agent_main");
    let mut res = 0;
    if !p.is_null() {
        core::mem::transmute::<Handle, Entry>(p)(arg.as_ptr().cast(), &mut res);
    }
    // Release the handle on lookup failure or when the entry declines residency.
    if !h.is_null() && res == 0 {
        dlclose(h);
    }
    Ok(p.is_null().then_some(c"bpftime: %s\n"))
}

/// # Safety
/// `data` must be a valid NUL-terminated C string and `stay_resident` a writable pointer.
#[no_mangle]
unsafe extern "C" fn bpftime_frida_bootstrap(data: Text, stay_resident: *mut i32) {
    let Some(stay) = stay_resident.as_mut() else { return };
    let bs = if data.is_null() { &[] } else { CStr::from_ptr(data).to_bytes_with_nul() };
    match dispatch(bs, stay) {
        Ok(Some(fmt)) => _ = dprintf(2, fmt.as_ptr(), dlerror()),
        Err(()) => _ = dprintf(2, c"bpftime: invalid injection request\n".as_ptr()),
        Ok(None) => {}
    }
}
