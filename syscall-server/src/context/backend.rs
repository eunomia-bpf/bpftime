// SPDX-License-Identifier: MIT
//! Optional providers live beside the preload library. Resolve them
//! only when a request actually needs a compiler or a verifier.
use super::*;
fn provider(name: &CStr) -> Ptr {
    unsafe extern "C" {
        fn dlopen(name: Name, flags: i32) -> Ptr;
    }
    static MODULE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    // SAFETY: the winning dlopen reference lives for the process. Only
    // the redundant reference from a concurrent open is released.
    unsafe {
        let mut handle = MODULE.load(Acquire);
        if handle.is_null() {
            handle = dlopen(c"$ORIGIN/libbpftime-syscall-backends.so".as_ptr(), 2);
            let Some(module) = bpftime_attach_common::linux::DlHandle::from_raw(handle) else {
                return null_mut();
            };
            match MODULE.compare_exchange(null_mut(), handle, AcqRel, Acquire) {
                Ok(_) => core::mem::forget(module),
                Err(old) => handle = old,
            }
        }
        dlsym(handle, name.as_ptr())
    }
}
#[cfg(feature = "llvm-aot")]
pub(super) unsafe fn compile(fd: i32, code: *const u8, n: usize, name: &CStr, ty: i32) -> i32 {
    type Publish = unsafe extern "C" fn(i32, *const u8, usize, Name, i32, *const u8, usize) -> i32;
    let p = provider(c"bpftime_compile_prog");
    let Some(compile) = (unsafe { symbol!(p, (i32, *const u8, usize, Name, i32, Publish) -> i32) })
    else {
        return -ENOSYS;
    };
    unsafe { compile(fd, code, n, name.as_ptr(), ty, bpftime_publish_prog) }
}

#[cfg(feature = "verifier")]
pub(super) unsafe fn verify(
    kind: i32,
    code: *const bpftime_vm::Insn,
    count: usize,
) -> Result<(), i32> {
    let section = match kind {
        1 => c"uprobe",
        2 => c"kprobe/",
        5 => c"tracepoint",
        _ => return Ok(()),
    };
    let mode = unsafe { (*bpftime_config()).verifier_mode };
    return_if!(mode == 2, Ok(()));
    type Helper = unsafe extern "C" fn(u32, usize, *mut i32) -> Name;
    type Map = unsafe extern "C" fn(i32, *mut [u32; 4]) -> bool;
    type Report = unsafe extern "C" fn(*const u8, usize);
    unsafe extern "C" fn helper(group: u32, i: usize, id: *mut i32) -> Name {
        let cfg = unsafe { &*bpftime_config() };
        let enabled = match group {
            1 => cfg.enable_kernel_helper_group,
            2 => cfg.enable_shm_maps_helper_group,
            3 => cfg.enable_ufunc_helper_group,
            _ => false,
        };
        return_if!(!enabled, null());
        let h = some_or_return!(helper_entries(group).get(i), null());
        unsafe { id.write(h.id as i32) };
        h.name
    }
    unsafe extern "C" fn map(fd: i32, out: *mut [u32; 4]) -> bool {
        let Ok((a, _)) = map_info(fd) else {
            return false;
        };
        unsafe { out.write([a.ty as u32, a.key_size, a.value_size, a.max_ents]) };
        true
    }
    unsafe extern "C" fn report(p: *const u8, n: usize) {
        let strict = unsafe { (*bpftime_config()).verifier_mode } == 1;
        let level = if strict { 4 } else { 3 };
        log_output::message(level, unsafe { core::slice::from_raw_parts(p, n) })
    }
    let p = provider(c"bpftime_verify_program");
    let Some(verify) =
        (unsafe { symbol!(p, (*const u64, usize, Name, Helper, Map, Report) -> bool) })
    else {
        log_output::message(4, b"Verifier unavailable");
        return Err(-ENOSYS);
    };
    if !unsafe { verify(code.cast(), count, section.as_ptr(), helper, map, report) } && mode == 1 {
        return Err(-EINVAL);
    }
    Ok(())
}
