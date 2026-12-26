#![allow(unsafe_code)]
//! Raw CUDA, kernel-map, PTX compiler, and libc FFI declarations.
//! Scalar/output-only calls are `safe` in `unsafe extern "C"`; handle/pointer calls stay in
//! plain `extern "C"`.
#[cfg(any(not(test), native))]
use crate::maps::{Data, Key};
use crate::{device::Handle, Addr, Str};
use std::ffi::{c_char, c_void};

pub type EmitFn = unsafe extern "C" fn(*mut c_void, *const u8, usize);

// Validated host slice direction for device-view transfers (read from device vs write to device).
pub enum Buf<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8]),
}

// SAFETY: scalar/output-only C functions that cannot dereference forged handles or caller buffers.
unsafe extern "C" {
    pub safe fn cuInit(flags: u32) -> i32;
    pub safe fn cuDeviceGetCount(count: &mut i32) -> i32;
    pub safe fn cuDeviceGet(dev: &mut i32, index: i32) -> i32;
    pub safe fn cuCtxGetDevice(dev: &mut i32) -> i32;
    pub safe fn cuDeviceGetAttribute(out: &mut i32, attr: i32, dev: i32) -> i32;
    pub safe fn cuCtxCreate_v2(ctx: &mut usize, flags: u32, dev: i32) -> i32;
    pub safe fn cuDevicePrimaryCtxRetain(ctx: &mut usize, dev: i32) -> i32;
    pub safe fn cuCtxGetCurrent(ctx: &mut usize) -> i32;
    pub safe fn cuCtxPopCurrent_v2(ctx: &mut usize) -> i32;
    pub safe fn cuCtxSynchronize() -> i32;
    pub safe fn cuStreamCreate(stream: &mut usize, flags: u32) -> i32;
    pub safe fn cuMemAlloc_v2(ptr: &mut u64, size: usize) -> i32;
    pub safe fn cuMemHostGetDevicePointer_v2(out: &mut u64, host: *mut u8, flags: u32) -> i32;
    pub safe fn cuEventCreate(event: &mut usize, flags: u32) -> i32;
    pub safe fn cudaHostAlloc(
        host: &mut *mut crate::mailbox::Mailbox,
        bytes: usize,
        flags: u32,
    ) -> i32;
    pub safe fn cudaHostGetDevicePointer(out: &mut usize, base: Addr, flags: u32) -> i32;
    pub safe fn cudaSetDeviceFlags(flags: u32) -> i32;
    pub safe fn cudaGetLastError() -> i32;
    pub safe fn bpf_map_get_fd_by_id(id: u32) -> i32;
    pub safe fn bpf_obj_get_info_by_fd(fd: i32, info: &mut [u32; 6], len: &mut u32) -> i32;
    pub safe fn getpagesize() -> i32;
    pub safe fn gettid() -> i32;
    pub safe fn atexit(func: extern "C" fn()) -> i32;
}

// Handle- and pointer-consuming FFI calls remain `unsafe` outside `unsafe extern`.
// Grouped by driver context/memory, kernel-map syscalls, module/event, and in-process PTX pass.
extern "C" {
    // Context, stream, allocation, IPC, and host-device transfer entrypoints.
    // All device pointers and handles are validated by the owning `View` or `Module`.
    pub fn cuDevicePrimaryCtxRelease_v2(dev: i32) -> i32;
    pub fn cuCtxSetCurrent(ctx: usize) -> i32;
    pub fn cuCtxPushCurrent_v2(ctx: usize) -> i32;
    pub fn cuStreamDestroy_v2(stream: usize) -> i32;
    pub fn cuStreamSynchronize(stream: usize) -> i32;
    pub fn cuMemFree_v2(ptr: u64) -> i32;
    pub fn cuMemsetD8_v2(ptr: u64, value: u8, len: usize) -> i32;
    pub fn cuIpcGetMemHandle(out: &mut Handle, ptr: u64) -> i32;
    pub fn cuIpcOpenMemHandle_v2(out: &mut u64, handle: Handle, flags: u32) -> i32;
    pub fn cuIpcCloseMemHandle(ptr: u64) -> i32;
    pub fn cuMemcpyDtoD_v2(dst: u64, src: u64, len: usize) -> i32;
    pub fn cuMemcpyDtoDAsync_v2(dst: u64, src: u64, len: usize, stream: usize) -> i32;
    pub fn cuMemcpyDtoH_v2(dst: *mut u8, src: u64, len: usize) -> i32;
    pub fn cuMemcpyHtoD_v2(dst: u64, src: *const u8, len: usize) -> i32;
    pub fn cuMemcpyDtoHAsync_v2(dst: *mut u8, src: u64, len: usize, stream: usize) -> i32;
    pub fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const u8, len: usize, stream: usize) -> i32;
    pub fn cuMemHostRegister_v2(base: usize, len: usize, flags: u32) -> i32;
    #[cfg(any(not(test), native))]
    pub fn cuMemHostUnregister(base: usize) -> i32;
    // Kernel-shared array map syscalls and host memory mapping entrypoints.
    #[cfg(any(not(test), native))]
    pub fn bpf_map_lookup_elem(fd: i32, key: &u32, value: Data) -> i32;
    #[cfg(any(not(test), native))]
    pub fn bpf_map_update_elem(fd: i32, key: &u32, value: Key, flags: u64) -> i32;
    #[cfg(any(not(test), native))]
    pub fn bpf_map_delete_elem(fd: i32, key: &u32) -> i32;
    pub fn mmap(addr: Addr, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> Addr;
    pub fn munmap(addr: Addr, len: usize) -> i32;
    pub fn cuModuleLoadData(module: &mut usize, image: *const u8) -> i32;
    pub fn cuModuleGetGlobal_v2(ptr: &mut u64, len: &mut usize, module: usize, name: Str) -> i32;
    pub fn cuModuleGetFunction(out: &mut usize, module: usize, name: Str) -> i32;
    pub fn cuEventRecord(event: usize, stream: usize) -> i32;
    pub fn cuEventQuery(event: usize) -> i32;
    pub fn cudaHostRegister(ptr: Addr, bytes: usize, flags: u32) -> i32;
    pub fn cudaHostUnregister(base: Addr) -> i32;
    pub fn cuPointerGetAttribute(out: Addr, attr: i32, ptr: u64) -> i32;
    pub fn nvPTXCompilerCreate(out: &mut usize, len: usize, ptx: Str) -> i32;
    pub fn nvPTXCompilerDestroy(handle: &mut usize) -> i32;
    pub fn nvPTXCompilerCompile(handle: usize, count: i32, args: *const Str) -> i32;
    pub fn nvPTXCompilerGetErrorLogSize(handle: usize, size: &mut usize) -> i32;
    pub fn nvPTXCompilerGetErrorLog(handle: usize, out: *mut u8) -> i32;
    pub fn nvPTXCompilerGetCompiledProgramSize(handle: usize, size: &mut usize) -> i32;
    pub fn nvPTXCompilerGetCompiledProgram(handle: usize, out: *mut u8) -> i32;
    pub fn ptx_compile(
        words: *const u64,
        n: usize,
        sm: Str,
        name: Str,
        out: *mut c_void,
        write: EmitFn,
    ) -> bool;
    pub fn ptx_pass(
        id: usize,
        ptx: *const u8,
        ptx_len: usize,
        target: *const u8,
        target_len: usize,
        words: *const u64,
        words_len: usize,
        out: *mut c_void,
        write: EmitFn,
    ) -> i32;
    pub fn setlocale(category: i32, locale: Str) -> *mut c_char;
    pub fn free(ptr: Addr);
    pub fn __cxa_demangle(name: Str, buf: Addr, len: *mut usize, status: *mut i32) -> *mut c_char;
}
