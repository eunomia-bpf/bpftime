// SPDX-License-Identifier: MIT
//! Optional providers live beside the preload library. Resolve them
//! only when a request actually needs a compiler or a verifier.
use super::*;
fn provider(name: &CStr) -> Ptr {
    unsafe extern "C" {
        fn dlopen(name: Name, flags: i32) -> Ptr;
        fn dlclose(handle: Ptr) -> i32;
    }
    static MODULE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    // SAFETY: the winning dlopen reference lives for the process. Only
    // the redundant reference from a concurrent open is released.
    unsafe {
        let mut handle = MODULE.load(Acquire);
        if handle.is_null() {
            handle = dlopen(c"$ORIGIN/libbpftime-syscall-backends.so".as_ptr(), 2);
            if handle.is_null() {
                return null_mut();
            }
            if let Err(old) = MODULE.compare_exchange(null_mut(), handle, AcqRel, Acquire) {
                dlclose(handle);
                handle = old;
            }
        }
        dlsym(handle, name.as_ptr())
    }
}
#[cfg(feature = "llvm-aot")]
pub(super) unsafe fn compile(fd: i32, code: Ptr, n: usize, name: Name, ty: i32) -> i32 {
    type Publish = unsafe extern "C" fn(i32, *const u8, usize, Name, i32, *const u8, usize) -> i32;
    let p = provider(c"bpftime_compile_prog");
    let Some(compile) = symbol!(p, (i32, *const u8, usize, Name, i32, Publish) -> i32) else {
        return -ENOSYS;
    };
    compile(fd, code.cast(), n, name, ty, bpftime_publish_prog)
}

#[cfg(feature = "verifier")]
pub(super) unsafe fn verify(kind: i32, code: Ptr, count: usize) -> Result<(), i32> {
    let section = match kind {
        1 => c"uprobe",
        2 => c"kprobe/",
        5 => c"tracepoint",
        _ => return Ok(()),
    };
    let mode = (*bpftime_config()).verifier_mode;
    if mode == 2 {
        return Ok(());
    }
    type Helper = unsafe extern "C" fn(u32, usize, *mut i32) -> Name;
    type Map = extern "C" fn(i32, &mut [u32; 4]) -> bool;
    type Report = unsafe extern "C" fn(*const u8, usize);
    unsafe extern "C" fn helper(group: u32, i: usize, id: *mut i32) -> Name {
        let cfg = &*bpftime_config();
        let enabled = match group {
            1 => cfg.enable_kernel_helper_group,
            2 => cfg.enable_shm_maps_helper_group,
            3 => cfg.enable_ufunc_helper_group,
            _ => false,
        };
        if !enabled {
            return null();
        }
        let Some(h) = helper_entries(group).get(i) else {
            return null();
        };
        *id = h.id as i32;
        h.name
    }
    #[forbid(unsafe_code)]
    extern "C" fn map(fd: i32, out: &mut [u32; 4]) -> bool {
        let Ok((a, _)) = fd::info(fd) else {
            return false;
        };
        *out = [a.ty as u32, a.key_size, a.value_size, a.max_ents];
        true
    }
    unsafe extern "C" fn report(p: *const u8, n: usize) {
        let strict = (*bpftime_config()).verifier_mode == 1;
        let level = if strict { 4 } else { 3 };
        log_output::message(level, core::slice::from_raw_parts(p, n))
    }
    let p = provider(c"bpftime_verify_program");
    let Some(verify) = symbol!(p, (*const u64, usize, Name, Helper, Map, Report) -> bool) else {
        log_output::message(4, b"Verifier unavailable");
        return Err(-ENOSYS);
    };
    if !verify(code.cast(), count, section.as_ptr(), helper, map, report) && mode == 1 {
        return Err(-EINVAL);
    }
    Ok(())
}
