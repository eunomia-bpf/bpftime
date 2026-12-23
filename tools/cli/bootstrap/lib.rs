// SPDX-License-Identifier: MIT
//! The Linux bootstrap must have no TLS imports. Load bpftime with the
//! host's dynamic linker so its dependencies participate in the link map.
#![no_std]
use core::ffi::{c_char, c_void, CStr};

type Text = *const c_char;
type Handle = *mut c_void;
#[link(name = "dl")]
#[link(name = "c")]
extern "C" {
    fn dlopen(path: Text, flags: i32) -> Handle;
    fn dlclose(handle: Handle) -> i32;
    fn dlerror() -> Text;
    fn dlsym(handle: Handle, name: Text) -> Handle;
    fn dprintf(fd: i32, format: Text, ...) -> i32;
}

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop()
    }
}

fn parse_request(data: &CStr) -> Option<(&[u8], &[u8])> {
    let mut parts = data.to_bytes_with_nul().splitn(2, |&b| b == b':');
    let digits = parts.next()?;
    let payload = parts.next()?;
    let len = digits.iter().try_fold(0usize, |n, &b| {
        let digit = b.checked_sub(b'0').filter(|&d| d < 10)?;
        let len = n * 10 + digit as usize;
        (len < 4096).then_some(len)
    })?;
    // Leave the terminating NUL in the argument, even when it is empty.
    (len > 0 && len < payload.len()).then(|| payload.split_at(len))
}

#[no_mangle]
unsafe extern "C" fn bpftime_frida_bootstrap(data: Text, stay: *mut i32) {
    let Some(stay) = stay.as_mut() else { return };
    *stay = 0;
    let request = (!data.is_null()).then(|| CStr::from_ptr(data));
    let Some((name, arg)) = request.and_then(parse_request) else {
        dprintf(2, c"bpftime: invalid injection request\n".as_ptr());
        return;
    };
    let mut path = [0u8; 4096];
    path[..name.len()].copy_from_slice(name);
    let library = dlopen(path.as_ptr().cast(), 1); // RTLD_LAZY
    if library.is_null() {
        dprintf(2, c"bpftime: %s\n".as_ptr(), dlerror());
        return;
    }
    struct Library(Handle);
    impl Drop for Library {
        fn drop(&mut self) {
            unsafe { dlclose(self.0) };
        }
    }
    let guard = Library(library);
    let entry = dlsym(library, c"bpftime_agent_main".as_ptr());
    if entry.is_null() {
        dprintf(2, c"bpftime: %s\n".as_ptr(), dlerror());
        return;
    }
    let start: unsafe extern "C" fn(Text, *mut i32) = core::mem::transmute(entry);
    let mut resident = 0;
    start(arg.as_ptr().cast(), &mut resident);
    if resident != 0 {
        core::mem::forget(guard);
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_static_loader_bootstrap(path: Text, stay: *mut i32) {
    *stay = 1;
    // RTLD_NOW
    if dlopen(path, 2).is_null() {
        dprintf(2, c"bpftime: static loader: %s\n".as_ptr(), dlerror());
    }
}
