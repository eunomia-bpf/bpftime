#![allow(unsafe_code)]
//! Sole unsafe FFI boundary for CUDA driver/runtime, GDRCopy, PTX compiler,
//! kernel-map syscalls, dynamic loader, and inline-hook ABI bridges.
//! Scalar/output-only calls are `safe` in `unsafe extern "C"`; handle/pointer
//! calls stay private behind opaque typed Rust handles and `&Context` bridges.
use crate::{device::Handle, mailbox::Mailbox, maps, Addr, OnDrop};
use bpftime_attach_common::elf as host;
use bpftime_attach_common::linux::{dlsym, getpagesize, DlHandle, MappedRegion};
use bpftime_runtime::{
    bpftime_map_apply as map_apply, bpftime_map_lookup_elem_with_origin as map_lookup, config_ptr,
    log_emit, register_map_backend, return_if, some_or_return, state_mapping, sys, trace_printk,
    MapOp, MapResult, RuntimeConfig,
};
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{size_of_val, transmute, transmute_copy};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::{
    with_exposed_provenance, with_exposed_provenance_mut, without_provenance_mut, NonNull,
};
use std::sync::{atomic::AtomicU8, Once, OnceLock};
use std::{num::NonZeroUsize, slice::from_raw_parts};

type Sym = NonNull<c_char>;
type Buf = NonNull<u8>;
type Opt<T = c_void> = Option<NonNull<T>>;
type EmitFn = unsafe extern "C" fn(Opt, Buf, usize);
type GdrClose = unsafe extern "C" fn(usize) -> i32;
type GdrUnpin = unsafe extern "C" fn(usize, usize) -> i32;
type GdrPin = unsafe extern "C" fn(usize, u64, usize, u64, u32, &mut usize) -> i32;
type GdrPinV2 = unsafe extern "C" fn(usize, u64, usize, u32, &mut usize) -> i32;
type GdrMap = unsafe extern "C" fn(usize, usize, &mut usize, usize) -> i32;
type GdrUnmap = unsafe extern "C" fn(usize, usize, usize, usize) -> i32;
type GdrGetInfo = unsafe extern "C" fn(usize, usize, &mut [u64; 6]) -> i32;
type GdrCopy = unsafe extern "C" fn(usize, Buf, usize, usize) -> i32;

// SAFETY: scalar/output-only C functions that cannot dereference forged handles or caller buffers.
unsafe extern "C" {
    pub(crate) safe fn cuInit(flags: u32) -> i32;
    pub(crate) safe fn cuDeviceGetCount(count: &mut i32) -> i32;
    pub(crate) safe fn cuDeviceGet(dev: &mut i32, index: i32) -> i32;
    pub(crate) safe fn cuCtxGetDevice(dev: &mut i32) -> i32;
    pub(crate) safe fn cuDeviceGetAttribute(out: &mut i32, attr: i32, dev: i32) -> i32;
    pub(crate) safe fn cuCtxCreate_v2(ctx: &mut usize, flags: u32, dev: i32) -> i32;
    pub(crate) safe fn cuDevicePrimaryCtxRetain(ctx: &mut usize, dev: i32) -> i32;
    pub(crate) safe fn cuDevicePrimaryCtxRelease_v2(dev: i32) -> i32;
    pub(crate) safe fn cuCtxGetCurrent(ctx: &mut usize) -> i32;
    pub(crate) safe fn cuCtxPopCurrent_v2(ctx: &mut usize) -> i32;
    pub(crate) safe fn cuCtxSynchronize() -> i32;
    pub(crate) safe fn cuStreamCreate(stream: &mut usize, flags: u32) -> i32;
    pub(crate) safe fn cuMemAlloc_v2(ptr: &mut u64, size: usize) -> i32;
    pub(crate) safe fn cuEventCreate(event: &mut usize, flags: u32) -> i32;
    pub(crate) safe fn cudaHostAlloc(host: &mut usize, bytes: usize, flags: u32) -> i32;
    pub(crate) safe fn cudaSetDeviceFlags(flags: u32) -> i32;
    pub(crate) safe fn cudaGetLastError() -> i32;
    pub(crate) safe fn atexit(func: extern "C" fn()) -> i32;
}

// Handle- and pointer-consuming FFI entrypoints stay private behind sound Rust wrappers.
// Grouped by driver context/memory, module/event, PTX compiler, and libc helpers.
extern "C" {
    fn cuCtxSetCurrent(ctx: usize) -> i32;
    fn cuCtxPushCurrent_v2(ctx: usize) -> i32;
    fn cuStreamSynchronize(stream: usize) -> i32;
    fn cuMemsetD8_v2(ptr: u64, value: u8, len: usize) -> i32;
    fn cuIpcGetMemHandle(out: &mut Handle, ptr: u64) -> i32;
    fn cuIpcOpenMemHandle_v2(out: &mut u64, handle: Handle, flags: u32) -> i32;
    fn cuMemcpy(dst: u64, src: u64, len: usize) -> i32;
    fn cuMemcpyAsync(dst: u64, src: u64, len: usize, stream: usize) -> i32;
    fn cuMemHostRegister_v2(base: usize, len: usize, flags: u32) -> i32;
    fn cuMemHostGetDevicePointer_v2(out: &mut u64, host: usize, flags: u32) -> i32;
    fn cuModuleLoadData(module: &mut usize, image: Buf) -> i32;
    fn cuModuleGetGlobal_v2(ptr: &mut u64, len: &mut usize, module: usize, name: Sym) -> i32;
    fn cuModuleGetFunction(out: &mut usize, module: usize, name: Sym) -> i32;
    fn cuLaunchKernel(
        func: usize,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: usize,
        args: usize,
        extra: usize,
    ) -> i32;
    fn cuEventQuery(event: usize) -> i32;
    fn cudaHostGetDevicePointer(out: &mut usize, base: usize, flags: u32) -> i32;
    fn cudaHostRegister(ptr: usize, bytes: usize, flags: u32) -> i32;
    fn cudaHostUnregister(base: usize) -> i32;
    fn cuPointerGetAttribute(out: Buf, attr: i32, ptr: u64) -> i32;
    fn nvPTXCompilerCreate(out: &mut usize, len: usize, ptx: Buf) -> i32;
    fn nvPTXCompilerDestroy(handle: &mut usize) -> i32;
    fn nvPTXCompilerCompile(handle: usize, count: i32, args: NonNull<Sym>) -> i32;
    fn nvPTXCompilerGetErrorLogSize(handle: usize, size: &mut usize) -> i32;
    fn nvPTXCompilerGetErrorLog(handle: usize, out: Buf) -> i32;
    fn nvPTXCompilerGetCompiledProgramSize(handle: usize, size: &mut usize) -> i32;
    fn nvPTXCompilerGetCompiledProgram(handle: usize, out: Buf) -> i32;
    fn ptx_compile(code: NonNull<u64>, len: usize, sm: Sym, nm: Sym, out: Opt, cb: EmitFn) -> bool;
    fn ptx_pass(
        id: usize,
        ptx: Buf,
        ptx_len: usize,
        target: Buf,
        target_len: usize,
        words: NonNull<u64>,
        words_len: usize,
        out: Opt,
        write: EmitFn,
    ) -> i32;
    fn setlocale(category: i32, locale: Sym) -> Opt<c_char>;
    fn free(ptr: Addr);
    fn __cxa_demangle(name: Sym, buf: Opt, len: Opt<usize>, status: Opt<i32>) -> Opt<c_char>;
}
// Teardown-only driver/runtime symbols are omitted in CPU unit tests (which do not link CUDA).
#[cfg(any(not(test), native))]
extern "C" {
    fn cuStreamDestroy_v2(stream: usize) -> i32;
    fn cuMemFree_v2(ptr: u64) -> i32;
    fn cuIpcCloseMemHandle(ptr: u64) -> i32;
    fn cuMemHostUnregister(base: usize) -> i32;
    fn cudaFreeHost(host: usize) -> i32;
    fn cuModuleUnload(module: usize) -> i32;
    fn cuEventDestroy_v2(event: usize) -> i32;
}

fn cstr(val: &CStr) -> Sym {
    NonNull::from(val.to_bytes_with_nul()).cast()
}
fn ptr<T, U>(val: &[T]) -> NonNull<U> {
    NonNull::from(val).cast()
}
// CUDA out parameters are meaningful only when the driver returns CUDA_SUCCESS (0).
pub(crate) fn output<T: Default>(query: impl FnOnce(&mut T) -> i32) -> Option<T> {
    let mut value = T::default();
    (query(&mut value) == 0).then_some(value)
}
pub(crate) fn query<T: Default>(call: extern "C" fn(&mut T) -> i32) -> Option<T> {
    let mut value = T::default();
    (call(&mut value) == 0).then_some(value)
}
fn handle(call: impl FnOnce(&mut usize) -> i32) -> Option<usize> {
    output(call).filter(|&val| val != 0)
}
pub(crate) fn log(level: i32, text: &str) {
    log_emit(level, text.as_bytes());
}

// Runtime config and SHM slab header accessors stay inside the FFI boundary.
pub(crate) fn with_config<R>(read: impl FnOnce(&RuntimeConfig) -> R) -> R {
    read(unsafe { &*config_ptr() })
}
pub(crate) trait ShmHeader {}
impl ShmHeader for maps::Map {}
impl ShmHeader for maps::RingHeader {}
pub(crate) fn shm_prefix<T: ShmHeader>(storage: &[AtomicU8]) -> Option<(&T, &[AtomicU8])> {
    let (sz, raw) = (size_of::<T>(), storage.as_ptr().cast::<T>());
    (storage.len() >= sz && raw.is_aligned()).then(|| (unsafe { &*raw }, &storage[sz..]))
}
pub(crate) fn init_map(buf: &mut [u8], build: impl FnOnce() -> Result<maps::Map, i32>) -> i32 {
    let raw = buf.as_mut_ptr().cast::<maps::Map>();
    return_if!(buf.len() < size_of::<maps::Map>() || !raw.is_aligned(), -22);
    build().map_or_else(|err| err, |map| (unsafe { raw.write(map) }, 0).1)
}

// Dynamic loader and C++ symbol demangling.
fn sym_addr(scope: usize, name: &CStr) -> usize {
    unsafe { dlsym(scope as Addr, name.as_ptr()) as usize }
}
// SAFETY: caller guarantees exported symbol matches ABI `T` and keeps its library loaded.
unsafe fn sym<T: Copy>(scope: usize, name: &CStr) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<usize>()) };
    NonZeroUsize::new(sym_addr(scope, name)).map(|addr| unsafe { transmute_copy(&addr) })
}
// Visit loaded shared objects under the loader lock; returning `true` stops iteration.
pub(crate) fn for_each_module<F: FnMut(&host::Module, &CStr) -> bool>(mut cb: F) {
    extern "C" fn visit<F: FnMut(&host::Module, &CStr) -> bool>(
        item: &host::Module,
        _: usize,
        data: Addr,
    ) -> i32 {
        // The loader supplies a NUL-terminated name or a null/empty main image.
        let path = unsafe { item.name.as_ref().map(|_| CStr::from_ptr(item.name)) }.unwrap_or(c"");
        i32::from(unsafe { &mut *data.cast::<F>() }(item, path))
    }
    unsafe { host::dl_iterate_phdr(visit::<F>, NonNull::from(&mut cb).as_ptr().cast()) };
}
// Copy loader-owned storage before taking the runtime lock.
pub(crate) fn dynamic_symbol(addr: usize) -> Option<CString> {
    let (raw, mut info) = (addr as Addr, host::DlInfo::default());
    // dladdr fills info and owns the returned NUL-terminated name.
    let ok = addr != 0 && unsafe { host::dladdr(raw, &mut info) } != 0;
    return_if!(!ok || info.addr != raw || info.name.is_null(), None);
    let name = unsafe { CStr::from_ptr(info.name) };
    (!name.is_empty()).then(|| name.to_owned())
}
// __cxa_demangle returns a malloc-owned string.
pub(crate) fn demangle(name: &CStr) -> Option<CString> {
    let raw = unsafe { __cxa_demangle(cstr(name), None, None, None) }?;
    let _free = OnDrop(|| unsafe { free(raw.as_ptr().cast()) });
    Some(unsafe { CStr::from_ptr(raw.as_ptr()) }.to_owned())
}

// Private raw CUDA memory/pinning helpers — never exposed with raw caller addresses.
fn cuda_copy(dst: u64, src: u64, len: usize, stream: Option<usize>, sync: bool) -> bool {
    let ok = match stream {
        Some(st) => unsafe { cuMemcpyAsync(dst, src, len, st) == 0 },
        None => unsafe { cuMemcpy(dst, src, len) == 0 },
    };
    ok && (!sync || stream.is_none_or(|st| unsafe { cuStreamSynchronize(st) == 0 }))
}
fn host_dev_ptr(host: usize) -> u64 {
    output(|out| unsafe { cudaHostGetDevicePointer(out, host, 0) })
        .filter(|&addr| addr != 0)
        .unwrap_or_else(|| (cudaGetLastError(), 0).1) as u64
}
fn driver_dev_ptr(host: usize) -> u64 {
    output(|out| unsafe { cuMemHostGetDevicePointer_v2(out, host, 0) }).unwrap_or(0)
}

// Opaque driver-issued CUDA context and device-buffer handles (owning stream and teardown).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct CudaCtx(usize);
impl CudaCtx {
    pub(crate) fn current() -> Option<Self> {
        query(cuCtxGetCurrent).filter(|&val| val != 0).map(Self)
    }
    pub(crate) fn open(dev: i32, primary: bool) -> Option<Self> {
        handle(|out| match primary {
            true => cuDevicePrimaryCtxRetain(out, dev),
            false => cuCtxCreate_v2(out, 0, dev),
        })
        .map(Self)
    }
    pub(crate) fn set(ctx: Option<Self>) -> bool {
        unsafe { cuCtxSetCurrent(ctx.map_or(0, |item| item.0)) == 0 }
    }
    pub(crate) fn push(self) -> Option<impl Drop> {
        let ok = unsafe { cuCtxPushCurrent_v2(self.0) == 0 };
        ok.then(|| OnDrop(|| _ = cuCtxPopCurrent_v2(&mut 0)))
    }
}

// Device allocation or IPC import `(base, len, stream, imported)` with bounds-checked transfers.
#[cfg_attr(all(test, not(native)), allow(dead_code))]
pub(crate) struct CudaBuf(u64, usize, usize, bool);
#[cfg(any(not(test), native))]
impl Drop for CudaBuf {
    fn drop(&mut self) {
        let free_fn = [cuMemFree_v2, cuIpcCloseMemHandle][usize::from(self.3)];
        (self.2 != 0).then(|| unsafe { cuStreamDestroy_v2(self.2) });
        unsafe { free_fn(self.0) };
    }
}
impl CudaBuf {
    pub(crate) fn alloc(len: usize) -> Option<(Self, Handle)> {
        let base = output(|out| cuMemAlloc_v2(out, len)).filter(|&addr| addr != 0)?;
        let buf = Self(base, len, 0, false);
        return_if!(unsafe { cuMemsetD8_v2(base, 0, len) } != 0, None);
        Some((buf, output(|ipc| unsafe { cuIpcGetMemHandle(ipc, base) })?))
    }
    pub(crate) fn open_ipc(ipc: Handle, len: usize, with_stream: bool) -> Option<Self> {
        let base = output(|out| unsafe { cuIpcOpenMemHandle_v2(out, ipc, 1) })?;
        let mut buf = (base != 0).then_some(Self(base, len, 0, true))?;
        // A blocking default-stream copy can deadlock with an active kernel.
        if with_stream {
            buf.2 = handle(|out| cuStreamCreate(out, 1))?;
        }
        Some(buf)
    }
    pub(crate) fn base(&self) -> u64 {
        self.0
    }
    pub(crate) fn copy(&self, off: usize, src: Option<&[u8]>, dst: &mut [u8]) -> bool {
        let len = src.map_or(dst.len(), <[u8]>::len);
        return_if!(off.checked_add(len).is_none_or(|end| end > self.1), false);
        let addr = some_or_return!(self.0.checked_add(off as u64), false);
        let (to, from) = src.map_or((dst.as_mut_ptr() as u64, addr), |buf| {
            (addr, buf.as_ptr() as u64)
        });
        cuda_copy(to, from, len, (self.2 != 0).then_some(self.2), true)
    }
}

// External kernel BPF map handle: owns fd, optional atomic mmap, and lazy CUDA registration.
fn bpf_syscall(cmd: usize, attr: &mut [u64]) -> i32 {
    unsafe { sys!(SYS_BPF, cmd, attr.as_mut_ptr(), size_of_val(attr)) as i32 }
}
pub(crate) struct KernelMap(OwnedFd, Option<(MappedRegion, usize)>, OnceLock<bool>);
impl Drop for KernelMap {
    fn drop(&mut self) {
        #[cfg(any(not(test), native))]
        if let (Some((map, _)), Some(true)) = (&self.1, self.2.get()) {
            unsafe { cuMemHostUnregister(map.as_ptr() as usize) };
        }
    }
}
impl KernelMap {
    // Own the newly opened fd before any fallible query; read-only fds fall back to syscalls.
    pub(crate) fn open(id: u32, size: usize, count: usize) -> Result<Self, i32> {
        let raw = bpf_syscall(14, &mut [u64::from(id), 0]);
        return_if!(raw < 0, Err(raw));
        let (fd, mut info) = (unsafe { OwnedFd::from_raw_fd(raw) }, [0u32; 6]);
        let mut req = [u64::from(raw as u32) | (24 << 32), info.as_mut_ptr() as u64];
        let rc = bpf_syscall(15, &mut req);
        let ok = rc >= 0 && info[2] == 4 && info[3] as usize == size && info[4] as usize == count;
        return_if!(!ok, Err(if rc < 0 { rc } else { -22 }));
        let bytes = (|| {
            let step = size.checked_next_multiple_of(8)?.checked_mul(count)?;
            step.checked_next_multiple_of(getpagesize() as usize)
        })()
        .ok_or(-7)?;
        let map = unsafe { MappedRegion::map(0, bytes, 3, 1, fd.as_raw_fd()) };
        Ok(Self(fd, map.map(|region| (region, bytes)), OnceLock::new()))
    }
    #[cfg(test)]
    pub(crate) fn from_fd_for_test(fd: OwnedFd, len: usize) -> Option<(Self, usize)> {
        let map = unsafe { MappedRegion::map(0, len, 3, 1, fd.as_raw_fd()) }?;
        let base = map.as_ptr() as usize;
        Some((Self(fd, Some((map, len)), OnceLock::new()), base))
    }
    // Register the mapping once via Driver API; failed registrations stop retrying.
    pub(crate) fn device_address(&self) -> u64 {
        let (map, len) = some_or_return!(self.1.as_ref(), 0);
        let base = map.as_ptr() as usize;
        let reg = || unsafe { cuMemHostRegister_v2(base, *len, 3) == 0 };
        return_if!(!*self.2.get_or_init(reg), 0);
        driver_dev_ptr(base)
    }
    // Read or mutate one external kernel-map entry via mmap when mapped, or via bpf() syscalls.
    pub(crate) fn access<'a>(&self, dst: &'a [AtomicU8], idx: u32, op: MapOp<'_>) -> MapResult<'a> {
        let size = dst.len();
        if let Some((map, len)) = &self.1 {
            let off = (idx as usize).checked_mul(size).ok_or(-22)?;
            return_if!(off.checked_add(size).is_none_or(|end| end > *len), Err(-22));
            let slot = unsafe { from_raw_parts(map.as_ptr().wrapping_add(off).cast(), size) };
            if let MapOp::Update(Some(src), _) = op {
                maps::atomic_write(slot, Some(src.get(..size).ok_or(-22)?));
            } else if matches!(op, MapOp::Delete) {
                maps::atomic_write(slot, None);
            }
            return Ok(slot);
        }
        return_if!(cfg!(all(test, not(native))), Err(-95));
        let (cmd, val, flags) = match op {
            MapOp::Lookup => (1, dst.as_ptr() as u64, 0),
            MapOp::Update(Some(src), fl) if src.len() >= size => (2, src.as_ptr() as u64, fl),
            MapOp::Delete => (3, 0, 0),
            _ => return Err(-22),
        };
        let key = NonNull::from(&idx).as_ptr() as u64;
        let mut req = [self.0.as_raw_fd() as u32 as u64, key, val, flags];
        let rc = bpf_syscall(cmd, &mut req);
        (rc >= 0).then_some(dst).ok_or(i64::from(rc))
    }
}

// Optional GDRCopy library table (typed `gdrapi.h` signatures) and BAR mapping RAII handle.
struct GdrLib {
    _lib: DlHandle,
    open: extern "C" fn() -> usize,
    close: GdrClose,
    pin: GdrPin,
    pin_v2: Option<GdrPinV2>,
    unpin: GdrUnpin,
    map: GdrMap,
    unmap: GdrUnmap,
    info: GdrGetInfo,
    copy: GdrCopy,
}
// Zero-initialized `.bss` cache for the optional `libgdrapi` shared library.
static GDR_LIB: OnceLock<Option<GdrLib>> = OnceLock::new();
fn gdr_lib() -> Option<&'static GdrLib> {
    let load = |path| {
        let lib = unsafe { DlHandle::open(path, 1) }?;
        let raw = lib.as_raw() as usize;
        // SAFETY: `libgdrapi` exports match `gdrapi.h` while `_lib` stays loaded.
        Some(GdrLib {
            open: unsafe { sym(raw, c"gdr_open") }?,
            close: unsafe { sym(raw, c"gdr_close") }?,
            pin: unsafe { sym(raw, c"gdr_pin_buffer") }?,
            pin_v2: unsafe { sym(raw, c"gdr_pin_buffer_v2") },
            unpin: unsafe { sym(raw, c"gdr_unpin_buffer") }?,
            map: unsafe { sym(raw, c"gdr_map") }?,
            unmap: unsafe { sym(raw, c"gdr_unmap") }?,
            info: unsafe { sym(raw, c"gdr_get_info") }?,
            copy: unsafe { sym(raw, c"gdr_copy_from_mapping") }?,
            _lib: lib,
        })
    };
    let init = || load(c"libgdrapi.so").or_else(|| load(c"libgdrapi.so.2"));
    GDR_LIB.get_or_init(init).as_ref()
}
// Tuple fields: `(api, ctx, handle, bar, len, offset)`.
pub(crate) struct GdrRegion(&'static GdrLib, usize, usize, usize, usize, usize);
// Unmap BAR, unpin device memory, then close the GDRCopy context in reverse order.
impl Drop for GdrRegion {
    fn drop(&mut self) {
        let api = self.0;
        (self.3 != 0).then(|| unsafe { (api.unmap)(self.1, self.2, self.3, self.4) });
        (self.2 != 0).then(|| unsafe { (api.unpin)(self.1, self.2) });
        unsafe { (api.close)(self.1) };
    }
}
impl GdrRegion {
    pub(crate) fn open(buf: &CudaBuf) -> Option<Self> {
        let (api, base, len) = (gdr_lib()?, buf.0, buf.1);
        let ctx = NonZeroUsize::new((api.open)())?.get();
        let mut reg = Self(api, ctx, 0, 0, len, 0);
        let v2 = api
            .pin_v2
            .and_then(|pin| output(|out| unsafe { pin(ctx, base, len, 0, out) }));
        reg.2 = v2.or_else(|| output(|out| unsafe { (api.pin)(ctx, base, len, 0, 0, out) }))?;
        reg.3 = handle(|bar| unsafe { (api.map)(ctx, reg.2, bar, len) })?;
        let info = output(|out| unsafe { (api.info)(ctx, reg.2, out) })?;
        reg.5 = base.checked_sub(info[0])? as usize;
        (reg.5.checked_add(len)? <= info[1] as usize).then_some(reg)
    }
    pub(crate) fn copy(&self, off: usize, dst: &mut [u8]) -> bool {
        return_if!(off > self.4 || dst.len() > self.4 - off, false);
        let (va, len) = (self.3 + self.5 + off, dst.len());
        unsafe { (self.0.copy)(self.2, NonNull::from(dst).cast(), va, len) == 0 }
    }
}

// Pinned zeroed host mailbox allocation and global SHM CUDA registration helpers.
pub(crate) struct Pinned(usize);
impl Pinned {
    pub(crate) fn alloc_zeroed() -> Option<(Self, usize)> {
        let raw = handle(|out| cudaHostAlloc(out, size_of::<Mailbox>(), 2))?;
        let pinned = Self(raw);
        unsafe { with_exposed_provenance_mut::<Mailbox>(raw).write_bytes(0, 1) };
        let device = host_dev_ptr(raw) as usize;
        (device != 0).then_some((pinned, device))
    }
    pub(crate) fn get(&self) -> &Mailbox {
        unsafe { &*with_exposed_provenance(self.0) }
    }
}
#[cfg(any(not(test), native))]
impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { _ = cudaFreeHost(self.0) };
    }
}
// Fault and pin (or unpin) the process SHM segment so GPU kernels can dereference host maps.
pub(crate) fn shm_pin(register: bool) -> Option<usize> {
    let (base, len) = state_mapping()?;
    let addr = base as usize;
    if !register {
        return unsafe { cudaHostUnregister(addr) == 0 }.then_some(0);
    }
    (0..len)
        .step_by(4096)
        .for_each(|off| _ = unsafe { base.add(off).read_volatile() });
    if cudaSetDeviceFlags(8) == 708 {
        cudaGetLastError();
    }
    let ok = unsafe { cudaHostRegister(addr, len, 3) == 0 };
    ok.then(|| host_dev_ptr(addr) as usize)
        .or_else(|| (cudaGetLastError(), None).1)
}
pub(crate) fn slice_device_ptr(storage: &[AtomicU8], translate: bool) -> u64 {
    let addr = storage.as_ptr() as usize;
    return_if!(translate, driver_dev_ptr(addr));
    addr as u64
}
pub(crate) fn map_op(op: i32, fd: i32, key: &[AtomicU8], val: &[AtomicU8], flags: u64) -> u64 {
    let (kp, raw) = (key.as_ptr().cast(), val.as_ptr().cast_mut().cast());
    let vp = [without_provenance_mut(0), raw][usize::from(op == 2)];
    match op {
        1 => unsafe { map_lookup(fd, kp, false) as u64 },
        2 | 3 => unsafe { map_apply(fd, (op - 1) as u32, kp, vp, flags, false) as u64 },
        _ => 0,
    }
}
pub(crate) fn is_device_ptr(addr: u64) -> bool {
    let mut ty = 0u32;
    let ok = unsafe { cuPointerGetAttribute(NonNull::from(&mut ty).cast(), 2, addr) == 0 };
    ok && matches!(ty, 2 | 4)
}
#[cfg(all(test, native))]
pub(crate) fn has_cuda_ctx(addr: u64) -> bool {
    unsafe { cuPointerGetAttribute(NonNull::from(&mut 0usize).cast(), 1, addr) == 0 }
}
pub(crate) fn trace_printk_buf(fmt: &[AtomicU8], len: u64, args: [u64; 3]) -> u64 {
    unsafe { trace_printk(fmt.as_ptr() as u64, len, args[0], args[1], args[2]) }
}

// Loaded CUDA modules and their exported functions and globals.
// CPU tests use synthetic handles and do not link the driver.
pub(crate) struct Module(pub(crate) usize);
#[cfg(any(not(test), native))]
impl Drop for Module {
    fn drop(&mut self) {
        unsafe { cuModuleUnload(self.0) };
    }
}
fn launch_raw(func: usize, dims: [u32; 7], st: usize, args: usize, ext: usize) -> i32 {
    let [gx, gy, gz, bx, by, bz, sh] = dims;
    unsafe { cuLaunchKernel(func, gx, gy, gz, bx, by, bz, sh, st, args, ext) }
}
impl Module {
    // Only compiler-produced cubins reach this loader. The driver copies
    // both globals synchronously while the slices are still borrowed.
    pub(crate) fn load(image: &[u8], mailbox: usize, maps: &[maps::Info]) -> Option<Self> {
        return_if!(image.is_empty(), None);
        // Copy only the extent exported by the loaded module.
        let Some(raw) = handle(|out| unsafe { cuModuleLoadData(out, ptr(image)) }) else {
            return (log(4, "Cannot load patched CUDA module"), None).1;
        };
        let module = Self(raw);
        if mailbox != 0 {
            let copy = |name: &CStr, src: u64, len: usize| {
                let (dst, cap) = module.global(name)?;
                (cap <= len && cuda_copy(dst, src, cap, None, false)).then_some(())
            };
            let mailbox_ptr = NonNull::from(&mailbox).as_ptr() as u64;
            copy(c"constData", mailbox_ptr, size_of_val(&mailbox))?;
            copy(c"map_info", maps.as_ptr() as u64, size_of_val(maps))?;
        }
        Some(module)
    }
    pub(crate) fn launch_direct(&self, name: &CStr, dims: &[i32; 7]) -> bool {
        let [runs, gx, gy, gz, bx, by, bz] = dims.map(|val| val as u32);
        let step = |func| launch_raw(func, [gx, gy, gz, bx, by, bz, 0], 0, 0, 0) == 0;
        let run = |func| (0..runs).all(|_| step(func) && cuCtxSynchronize() == 0);
        self.function(name).is_some_and(run)
    }
    pub(crate) fn function(&self, name: &CStr) -> Option<usize> {
        handle(|out| unsafe { cuModuleGetFunction(out, self.0, cstr(name)) })
    }
    pub(crate) fn global(&self, name: &CStr) -> Option<(u64, usize)> {
        output(|(base, len)| unsafe { cuModuleGetGlobal_v2(base, len, self.0, cstr(name)) })
    }
}

// Each handle is constructed only after a successful acquisition.
// CPU tests use synthetic handles and do not link the driver.
pub(crate) struct Event(usize);
#[cfg(any(not(test), native))]
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cuEventDestroy_v2(self.0) };
    }
}
impl Event {
    pub(crate) fn pending(&self) -> bool {
        unsafe { cuEventQuery(self.0) == 600 }
    }
}

// Linux inline-hook and CUDA driver symbol/launch/graph-redirection FFI boundary.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) mod hook {
    use super::*;
    use verihook::{Context, Handler, Hook, HookConfig, IH_LIVE};

    // Read register or live stack arguments directly from the intercepted call frame.
    // On x86-64 [rsp] holds the return address so stack args start at sp+8; on aarch64 at sp+0.
    pub(crate) fn arg(ctx: &Context, idx: usize) -> usize {
        const REGS: usize = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
        const BASE: usize = if cfg!(target_arch = "x86_64") { 8 } else { 0 };
        return_if!(idx < REGS, ctx.args[idx] as usize);
        let off = BASE + (idx - REGS) * size_of::<usize>();
        let addr = some_or_return!((ctx.sp as usize).checked_add(off), 0);
        unsafe { with_exposed_provenance::<usize>(addr).read_unaligned() }
    }

    extern "C" {
        fn cudaStreamIsCapturing(stream: usize, status: &mut i32) -> i32;
        fn cuEventRecord(event: usize, stream: usize) -> i32;
    }

    type GetNameFn = unsafe extern "C" fn(&mut Option<NonNull<c_char>>, usize) -> i32;
    type GraphAddFn = unsafe extern "C" fn(usize, usize, usize, usize, NonNull<()>) -> i32;
    type GraphExecSetFn = unsafe extern "C" fn(usize, usize, NonNull<()>) -> i32;
    type GraphNodeSetFn = unsafe extern "C" fn(usize, NonNull<()>) -> i32;
    type NameQuery<'a> = &'a dyn Fn(usize, usize) -> Option<&'static [u8]>;

    static CUDA_SYMS: OnceLock<[Option<GetNameFn>; 2]> = OnceLock::new();
    fn query_name(func: usize, kern: usize) -> Option<&'static [u8]> {
        let syms = CUDA_SYMS.get()?;
        let (getter, target) = match (func, kern) {
            (0, 0) => return None,
            (0, id) => (syms[1]?, id),
            (id, _) => (syms[0]?, id),
        };
        // CUDA lends the queried name for the lifetime of the function.
        let name = output(|out| unsafe { getter(out, target) }).flatten()?;
        Some(unsafe { CStr::from_ptr(name.as_ptr()) }.to_bytes())
    }
    // Resolve and attach all CUDA registration/launch/graph hooks; roll back on required failures.
    pub(crate) fn attach_all<H: Handler<(&'static CStr, u8)>>(
        specs: &'static [(&'static CStr, u8)],
    ) -> Option<Vec<Hook<H, (&'static CStr, u8)>>> {
        // Keep global exports available through detach, including rollback.
        CUDA_SYMS.get_or_init(|| {
            std::mem::forget(unsafe { DlHandle::open(c"libcuda.so.1", 0x102) });
            [c"cuFuncGetName", c"cuKernelGetName"].map(|sym_nm| unsafe { sym(0, sym_nm) })
        });
        let mut hooks = Vec::new();
        for spec in specs {
            let (name, kind) = *spec;
            let mut addr = sym_addr([0, usize::MAX][usize::from(kind == 0)], name);
            if addr == 0 && kind != 0 {
                // Fall back to already-loaded RTLD_LOCAL objects (e.g. Python CUDA extensions).
                for_each_module(|_, path| {
                    return_if!(path.is_empty(), false);
                    // RTLD_LAZY (1) | RTLD_NOLOAD (4) borrows an already-loaded object.
                    addr = unsafe { DlHandle::open(path, 5) }
                        .map_or(0, |dl| sym_addr(dl.as_raw() as usize, name));
                    addr != 0
                });
            }
            if addr != 0 {
                let mut cfg = HookConfig::default();
                (cfg.entry, cfg.leave, cfg.flags) = (true, matches!(kind, 0 | 6..=8), IH_LIVE);
                match unsafe { Hook::attach(addr, spec, cfg) } {
                    Ok(item) => hooks.push(item),
                    // Duplicate target aliases (e.g. _ptsz) return -EEXIST (-17).
                    Err((part, rc)) => {
                        hooks.extend(part);
                        return_if!(kind < 10 && rc != -17, None);
                    }
                }
            }
        }
        Some(hooks)
    }
    // Forward intercepted `cudaMemcpy{To,From}Symbol{,Async}` using the live call frame's buffer.
    pub(crate) fn symbol_copy(ctx: &Context, kind: u8, base: u64, len: usize) -> i32 {
        let (write, off, copy_kind) = (kind < 18, arg(ctx, 3), arg(ctx, 4) as i32);
        let other = arg(ctx, usize::from(write)) as u64;
        let cnt = arg(ctx, 2).min(len.saturating_sub(off));
        let stream = (kind & 1 == 1).then(|| arg(ctx, 5));
        // Unified cuMemcpy covers HtoD, DtoH, DtoD, and default directions.
        let valid = matches!((copy_kind, write), (1 | 4, true) | (2 | 4, false) | (3, _));
        let dev = base.checked_add(off as u64).filter(|_| valid && cnt != 0);
        let dev = some_or_return!(dev, 999);
        let (dst, src) = [(other, dev), (dev, other)][usize::from(write)];
        [999, 0][usize::from(cuda_copy(dst, src, cnt, stream, false))]
    }
    // Re-invoke `cuLaunchKernel` under verihook ENTRY_GUARD with the intercepted call's parameters.
    pub(crate) fn relaunch(
        ctx: &Context,
        driver: bool,
        resolve: impl FnOnce(NameQuery<'_>) -> Option<usize>,
    ) -> Option<(i32, usize, Option<Event>)> {
        let at = |idx| arg(ctx, idx);
        let (dims, stream, args, extra) = if driver {
            let drv = core::array::from_fn(|idx| at(idx + 1) as u32);
            (drv, at(8), at(9), at(10))
        } else {
            let (grid, blk) = (at(1), at(3));
            let raw = [grid, grid >> 32, at(2), blk, blk >> 32, at(4), at(6)];
            (raw.map(|val| val as u32), at(7), at(5), 0)
        };
        let cap = (!driver).then(|| output(|st| unsafe { cudaStreamIsCapturing(stream, st) }));
        return_if!(cap.flatten().is_some_and(|val| val != 0), None);
        let rc = launch_raw(resolve(&query_name)?, dims, stream, args, extra);
        let ev = (rc == 0)
            .then(|| handle(|out| cuEventCreate(out, 2)))
            .flatten();
        let ev = ev
            .map(Event)
            .filter(|ev| unsafe { cuEventRecord(ev.0, stream) == 0 });
        Some((rc, stream, ev))
    }
    pub(crate) fn redirect_graph_call<Node: Copy>(
        ctx: &Context,
        param_arg: usize,
        rewrite: impl FnOnce(&mut Node, NameQuery<'_>) -> bool,
    ) -> Option<i32> {
        let node_ptr = NonNull::new(with_exposed_provenance_mut::<Node>(arg(ctx, param_arg)))?;
        let mut node = unsafe { node_ptr.read() };
        return_if!(!rewrite(&mut node, &query_name), None);
        let (ip, dst) = (ctx.ip as usize, NonNull::from(&node).cast());
        let get = |idx| arg(ctx, idx);
        // Under verihook ENTRY_GUARD, calling `ctx.ip` jumps straight to the original function.
        Some(match param_arg {
            4 => unsafe { transmute::<usize, GraphAddFn>(ip)(get(0), get(1), get(2), get(3), dst) },
            2 => unsafe { transmute::<usize, GraphExecSetFn>(ip)(get(0), get(1), dst) },
            _ => unsafe { transmute::<usize, GraphNodeSetFn>(ip)(get(0), dst) },
        })
    }
}

// Copy emitted UTF-8 PTX bytes synchronously into the caller-owned `String`.
extern "C" fn receive(out: Opt, data: Buf, len: usize) {
    let bytes = unsafe { from_raw_parts(data.as_ptr(), len) };
    if let (Some(dst), Ok(text)) = (out, std::str::from_utf8(bytes)) {
        unsafe { *dst.cast::<String>().as_mut() = text.to_owned() };
    }
}

// Query a size-prefixed output buffer (compiled cubin or diagnostic log) from `nvPTXCompiler`.
type SizeFn = unsafe extern "C" fn(usize, &mut usize) -> i32;
type ReadFn = unsafe extern "C" fn(usize, Buf) -> i32;
// Compile PTX directly via `libnvptxcompiler_static` (no separate compiler `.so`).
pub(crate) fn compile_cubin(source: &[u8], sm: &str, optimize: bool) -> Option<Vec<u8>> {
    static INIT_LOCALE: Once = Once::new();
    // Early character classification in nvPTXCompiler can fault before locale initialization.
    INIT_LOCALE.call_once(|| _ = unsafe { setlocale(6, cstr(c"")) });
    let arch = CString::new(format!("--gpu-name={sm}")).ok()?;
    let args = [cstr(&arch), cstr(c"--verbose"), cstr(c"-O3")];
    let comp = handle(|out| unsafe { nvPTXCompilerCreate(out, source.len(), ptr(source)) })?;
    let _drop = OnDrop(|| _ = unsafe { nvPTXCompilerDestroy(&mut { comp }) });
    let read = |sz: SizeFn, rd: ReadFn| {
        let mut buf = vec![0; output(|out| unsafe { sz(comp, out) }).filter(|&len| len != 0)?];
        (unsafe { rd(comp, NonNull::from(buf.as_mut_slice()).cast()) } == 0).then_some(buf)
    };
    let get_sz = nvPTXCompilerGetCompiledProgramSize;
    if unsafe { nvPTXCompilerCompile(comp, 2 + i32::from(optimize), ptr(&args)) } == 0 {
        let bin = read(get_sz, nvPTXCompilerGetCompiledProgram);
        return_if!(bin.is_some(), bin);
    }
    if let Some(mut msg) = read(nvPTXCompilerGetErrorLogSize, nvPTXCompilerGetErrorLog) {
        msg.truncate(msg.iter().position(|&byte| byte == 0).unwrap_or(msg.len()));
        log(4, &String::from_utf8_lossy(&msg));
    }
    None
}
pub(crate) fn compile_ptx(words: &[u64], sm: &CStr, name: &CStr) -> Option<String> {
    let mut body = String::new();
    let dst = Some(NonNull::from(&mut body).cast());
    let (wp, sm_c, nm_c) = (ptr(words), cstr(sm), cstr(name));
    let ok = unsafe { ptx_compile(wp, words.len(), sm_c, nm_c, dst, receive) };
    (ok && !body.is_empty()).then_some(body)
}
pub(crate) fn run_pass(id: usize, ptx: &str, sym: &str, code: &[u64]) -> Option<Option<String>> {
    let mut out = String::new();
    let dst = Some(NonNull::from(&mut out).cast());
    let (sp, kp, wp) = (ptr(ptx.as_bytes()), ptr(sym.as_bytes()), ptr(code));
    let (sl, kl, wl) = (ptx.len(), sym.len(), code.len());
    match unsafe { ptx_pass(id, sp, sl, kp, kl, wp, wl, dst, receive) } {
        1 => Some(Some(out)),
        0 => Some(None),
        _ => None,
    }
}

// Map-only static consumers link with -u bpftime_nv_init to pull this slot.
// Ordinary unit tests link without the CUDA driver.
#[cfg(any(not(test), native))]
#[used]
#[export_name = "bpftime_nv_init"]
#[cfg_attr(target_os = "linux", link_section = ".init_array.00102")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
static REGISTER: extern "C" fn() = {
    extern "C" fn init() {
        register();
    }
    init
};

pub fn register() -> bool {
    register_map_backend(true, &crate::maps::BACKEND)
}
