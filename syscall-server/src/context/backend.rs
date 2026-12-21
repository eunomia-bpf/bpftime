// SPDX-License-Identifier: MIT
//! Optional C++ providers live beside the preload library. Resolve them
//! only when a request actually needs a compiler or a verifier.
use super::*;
unsafe fn provider(symbol: &CStr) -> Ptr {
    unsafe extern "C" {
        fn dlopen(name: Name, flags: i32) -> Ptr;
        fn dlclose(handle: Ptr) -> i32;
    }
    static MODULE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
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
    dlsym(handle, symbol.as_ptr())
}
#[cfg(feature = "llvm")]
pub(super) unsafe fn compile(fd: i32, code: Ptr, n: usize, name: Name, ty: i32) -> i32 {
    type Publish = unsafe extern "C" fn(i32, Ptr, usize, Name, i32, *const u8, usize) -> i32;
    type Compile = unsafe extern "C" fn(i32, Ptr, usize, Name, i32, Publish) -> i32;
    unsafe extern "C" {
        fn bpftime_publish_prog(
            fd: i32,
            code: Ptr,
            n: usize,
            name: Name,
            ty: i32,
            object: *const u8,
            len: usize,
        ) -> i32;
    }
    let sym = provider(c"bpftime_compile_prog");
    if sym.is_null() {
        return -ENOSYS;
    }
    transmute::<Ptr, Compile>(sym)(fd, code, n, name, ty, bpftime_publish_prog)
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
    type Map = unsafe extern "C" fn(i32, *mut [u32; 4]) -> bool;
    type Report = unsafe extern "C" fn(*const u8, usize);
    type Verify = unsafe extern "C" fn(Ptr, usize, Name, Helper, Map, Report) -> bool;
    unsafe extern "C" fn helper(group: u32, i: usize, id: *mut i32) -> Name {
        unsafe extern "C" {
            fn bpftime_rs_helpers(group: u32, count: *mut usize) -> *const HelperEntry;
        }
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
        let mut len = 0;
        let p = bpftime_rs_helpers(group, &mut len);
        if i >= len {
            return null();
        }
        *id = (*p.add(i)).id as i32;
        (*p.add(i)).name
    }
    unsafe extern "C" fn map(fd: i32, out: *mut [u32; 4]) -> bool {
        let Ok((a, _)) = fd::info(fd) else {
            return false;
        };
        *out = [a.ty as u32, a.key_size, a.value_size, a.max_ents];
        true
    }
    unsafe extern "C" fn report(p: *const u8, n: usize) {
        let level = if (*bpftime_config()).verifier_mode == 1 {
            4
        } else {
            3
        };
        log_output::message(level, core::slice::from_raw_parts(p, n))
    }
    let p = provider(c"bpftime_verify_program");
    if p.is_null() {
        log_output::message(4, b"Verifier unavailable");
        return Err(-ENOSYS);
    }
    if !transmute::<Ptr, Verify>(p)(code, count, section.as_ptr(), helper, map, report) && mode == 1
    {
        return Err(-EINVAL);
    }
    Ok(())
}
