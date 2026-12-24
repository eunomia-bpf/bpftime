// SPDX-License-Identifier: MIT
//! Optional providers live beside the preload library. Resolve them
//! only when a request actually needs a compiler or a verifier.
use super::*;
fn provider(name: &CStr) -> Ptr {
    use bpftime_attach_common::linux::DlHandle;
    static MODULE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    // SAFETY: the winning dlopen reference lives for the process. Only
    // the redundant reference from a concurrent open is released.
    let mut handle = MODULE.load(Acquire);
    if handle.is_null() {
        let path = c"$ORIGIN/libbpftime-syscall-backends.so";
        let module = some_or_return!(unsafe { DlHandle::open(path, 2) }, null_mut());
        handle = module.as_raw();
        match MODULE.compare_exchange(null_mut(), handle, AcqRel, Acquire) {
            Ok(_) => core::mem::forget(module),
            Err(old) => handle = old,
        }
    }
    unsafe { dlsym(handle, name.as_ptr()) }
}
#[cfg(feature = "llvm-aot")]
pub(super) unsafe fn compile(fd: i32, code: *const u8, n: usize, name: &CStr, ty: i32) -> i32 {
    type Publish = unsafe extern "C" fn(i32, *const u8, usize, Name, i32, *const u8, usize) -> i32;
    let p = provider(c"bpftime_compile_prog");
    let compile = unsafe { symbol!(p, (i32, *const u8, usize, Name, i32, Publish) -> i32) };
    let compile = some_or_return!(compile, -ENOSYS);
    unsafe { compile(fd, code, n, name.as_ptr(), ty, bpftime_publish_prog) }
}

#[cfg(feature = "verifier")]
pub(super) unsafe fn verify(kind: i32, code: *const Insn, count: usize) -> Result<(), i32> {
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
        let h = match group {
            1 if cfg.enable_kernel_helper_group => helper_entries(1),
            2 if cfg.enable_shm_maps_helper_group => helper_entries(2),
            3 if cfg.enable_ufunc_helper_group => helper_entries(3),
            _ => return null(),
        };
        let h = some_or_return!(h.get(i), null());
        unsafe { id.write(h.id as i32) };
        h.name
    }
    unsafe extern "C" fn map(fd: i32, out: *mut [u32; 4]) -> bool {
        let a = some_or_return!(handler_fields(fd, 1, |h| h.attr), false);
        unsafe { out.write([a.ty as u32, a.key_size, a.value_size, a.max_ents]) };
        true
    }
    unsafe extern "C" fn report(p: *const u8, n: usize) {
        let strict = unsafe { (*bpftime_config()).verifier_mode } == 1;
        let level = if strict { 4 } else { 3 };
        log_output::message(level, unsafe { core::slice::from_raw_parts(p, n) })
    }
    let p = provider(c"bpftime_verify_program");
    let verify = unsafe { symbol!(p, (*const u64, usize, Name, Helper, Map, Report) -> bool) };
    let Some(verify) = verify else {
        log_output::message(4, b"Verifier unavailable");
        return Err(-ENOSYS);
    };
    let valid = unsafe { verify(code.cast(), count, section.as_ptr(), helper, map, report) };
    (valid || mode != 1).then_some(()).ok_or(-EINVAL)
}
