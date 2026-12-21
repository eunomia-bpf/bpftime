// SPDX-License-Identifier: MIT
use std::ffi::{c_char, c_void, CStr};
use std::{io, ptr};

type Handle = *mut c_void;
extern "C" {
    fn bpftime_llvm_silence_logs();
    fn bpftime_initialize_global_shm(mode: i32);
    fn bpftime_global_shm_is_initialized() -> bool;
    fn bpftime_next_live(start: i32) -> i32;
    fn bpftime_handler_name(fd: i32) -> *const c_char;
    fn bpftime_prog_insns(fd: i32, count: *mut usize) -> *const u8;
    fn bpftime_aot(fd: i32, data: *const u8, size: usize) -> Handle;
    fn bpftime_aot_vm(code: *mut u64, count: usize) -> Handle;
    fn bpftime_llvm_instance(vm: Handle) -> Handle;
    fn bpftime_llvm_compile_aot(
        vm: Handle,
        emit_ir: bool,
        emit: unsafe extern "C" fn(Handle, *const u8, usize),
        ctx: Handle,
    );
    fn ebpf_destroy(vm: Handle);
    fn bpftime_run_aot(data: *const u8, size: usize, mem: Handle, len: usize, out: *mut u64)
        -> i32;
    fn libbpf_set_print(callback: Handle) -> Handle;
}

pub fn init(shared: bool) -> io::Result<()> {
    unsafe {
        bpftime_llvm_silence_logs();
        // SHM_OPEN_ONLY for compile/load, SHM_NO_CREATE for standalone execution.
        bpftime_initialize_global_shm(if shared { 1 } else { 2 });
        if shared && !bpftime_global_shm_is_initialized() {
            return Err(io::Error::other("Cannot open shared memory"));
        }
        libbpf_set_print(ptr::null_mut());
    }
    Ok(())
}

pub fn store(fd: i32, bytes: &[u8]) -> io::Result<()> {
    if unsafe { bpftime_aot(fd, bytes.as_ptr(), bytes.len()) }.is_null() {
        return Err(io::Error::other(format!("Cannot update program {fd}")));
    }
    Ok(())
}

pub fn programs() -> impl Iterator<Item = (i32, String, Vec<u64>)> {
    let mut start = 0;
    std::iter::from_fn(move || unsafe {
        loop {
            let fd = bpftime_next_live(start);
            if fd < 0 {
                return None;
            }
            start = fd + 1;
            let mut n = 0;
            let data = bpftime_prog_insns(fd, &mut n);
            let name = bpftime_handler_name(fd);
            if !data.is_null() && !name.is_null() {
                let mut code = vec![0u64; n];
                ptr::copy_nonoverlapping(data, code.as_mut_ptr().cast(), n * 8);
                return Some((
                    fd,
                    CStr::from_ptr(name).to_string_lossy().into_owned(),
                    code,
                ));
            }
        }
    })
}

pub fn compile<F: Fn(&[u8]) -> io::Result<()>>(
    mut code: Vec<u64>,
    emit_ir: bool,
    save: F,
) -> io::Result<()> {
    // The backend owns the bytes until emit returns. Write and publish
    // them synchronously, without allocating a second native object.
    unsafe extern "C" fn emit<F: Fn(&[u8]) -> io::Result<()>>(
        ctx: Handle,
        data: *const u8,
        len: usize,
    ) {
        let (save, result) = &mut *ctx.cast::<(F, Option<io::Result<()>>)>();
        *result = Some(save(std::slice::from_raw_parts(data, len)));
    }
    let mut ctx = (save, None);
    unsafe {
        let vm = bpftime_aot_vm(code.as_mut_ptr(), code.len());
        bpftime_llvm_compile_aot(
            bpftime_llvm_instance(vm),
            emit_ir,
            emit::<F>,
            ptr::from_mut(&mut ctx).cast(),
        );
        ebpf_destroy(vm);
    }
    ctx.1
        .unwrap_or_else(|| Err(io::Error::other("AOT compilation failed")))
}

pub fn run(data: &[u8], mem: &mut [u8]) -> io::Result<u64> {
    let mut out = 0;
    let ctx = if mem.is_empty() {
        ptr::null_mut()
    } else {
        mem.as_mut_ptr().cast()
    };
    if unsafe { bpftime_run_aot(data.as_ptr(), data.len(), ctx, mem.len(), &mut out) } < 0 {
        return Err(io::Error::other("Failed to run AOT object"));
    }
    Ok(out)
}
