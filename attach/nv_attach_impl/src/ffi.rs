#![allow(unsafe_code)]
//! Raw CUDA, kernel-map, PTX compiler, and libc FFI declarations plus thin RAII/ABI boundaries.
//! Scalar/output-only calls are `safe` in `unsafe extern "C"`; handle/pointer calls stay in
//! plain `extern "C"`.
#[cfg(any(not(test), native))]
use crate::maps::{Data, Key};
use crate::{device::Handle, mailbox::Mailbox, maps::Info, Addr, OnDrop, Str};
use bpftime_attach_common::elf as host;
use bpftime_attach_common::linux::{dlsym, DlHandle};
use bpftime_runtime::{install_device_hooks, log_emit, return_if, tls, DeviceHooks, MapOps};
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString, OsStr};
use std::{mem::size_of_val, os::unix::ffi::OsStrExt, path::PathBuf, ptr::null_mut, sync::Once};

pub type EmitFn = unsafe extern "C" fn(*mut c_void, *const u8, usize);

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
    pub safe fn cuStreamCreate(stream: &mut usize, flags: u32) -> i32;
    pub safe fn cuMemAlloc_v2(ptr: &mut u64, size: usize) -> i32;
    pub safe fn cudaSetDeviceFlags(flags: u32) -> i32;
    pub safe fn cudaGetLastError() -> i32;
    pub safe fn bpf_map_get_fd_by_id(id: u32) -> i32;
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
    fn cuCtxSynchronize() -> i32;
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
    pub fn cuMemHostGetDevicePointer_v2(out: &mut u64, host: *mut u8, flags: u32) -> i32;
    // Kernel-shared array map syscalls and host memory mapping entrypoints.
    pub fn bpf_obj_get_info_by_fd(fd: i32, info: &mut [u32; 6], len: &mut u32) -> i32;
    #[cfg(all(test, native))]
    pub fn mmap(addr: Addr, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> Addr;
    fn cuModuleLoadData(module: &mut usize, image: *const u8) -> i32;
    fn cuModuleGetGlobal_v2(ptr: &mut u64, len: &mut usize, module: usize, name: Str) -> i32;
    fn cuModuleGetFunction(out: &mut usize, module: usize, name: Str) -> i32;
    pub fn cudaStreamIsCapturing(stream: usize, status: &mut i32) -> i32;
    pub fn cuLaunchKernel(
        f: usize,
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
    fn cuEventCreate(event: &mut usize, flags: u32) -> i32;
    fn cuEventRecord(event: usize, stream: usize) -> i32;
    fn cuEventQuery(event: usize) -> i32;
    pub fn cudaHostAlloc(host: &mut *mut Mailbox, bytes: usize, flags: u32) -> i32;
    pub fn cudaFreeHost(host: *mut Mailbox) -> i32;
    pub fn cudaHostGetDevicePointer(out: &mut usize, base: Addr, flags: u32) -> i32;
    pub fn cudaHostRegister(ptr: Addr, bytes: usize, flags: u32) -> i32;
    fn cudaHostUnregister(base: Addr) -> i32;
    pub fn cuPointerGetAttribute(out: Addr, attr: i32, ptr: u64) -> i32;
    fn nvPTXCompilerCreate(out: &mut usize, len: usize, ptx: Str) -> i32;
    fn nvPTXCompilerDestroy(handle: &mut usize) -> i32;
    fn nvPTXCompilerCompile(handle: usize, count: i32, args: *const Str) -> i32;
    fn nvPTXCompilerGetErrorLogSize(handle: usize, size: &mut usize) -> i32;
    fn nvPTXCompilerGetErrorLog(handle: usize, out: *mut u8) -> i32;
    fn nvPTXCompilerGetCompiledProgramSize(handle: usize, size: &mut usize) -> i32;
    fn nvPTXCompilerGetCompiledProgram(handle: usize, out: *mut u8) -> i32;
    fn ptx_compile(w: *const u64, n: usize, sm: Str, name: Str, out: Addr, emit: EmitFn) -> bool;
    fn ptx_pass(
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
    fn setlocale(category: i32, locale: Str) -> *mut c_char;
    fn mkdtemp(template: *mut u8) -> *mut u8;
    fn free(ptr: Addr);
    fn __cxa_demangle(name: Str, buf: Addr, len: *mut usize, status: *mut i32) -> *mut c_char;
}

#[cfg(any(not(test), native))]
extern "C" {
    pub fn cuMemHostUnregister(base: usize) -> i32;
    pub fn bpf_map_lookup_elem(fd: i32, key: &u32, value: Data) -> i32;
    pub fn bpf_map_update_elem(fd: i32, key: &u32, value: Key, flags: u64) -> i32;
    pub fn bpf_map_delete_elem(fd: i32, key: &u32) -> i32;
    fn cuModuleUnload(module: usize) -> i32;
    fn cuEventDestroy_v2(event: usize) -> i32;
}

// CUDA out parameters are meaningful only when the driver returns CUDA_SUCCESS (0).
pub(crate) fn output<T: Default>(query: impl FnOnce(&mut T) -> i32) -> Option<T> {
    let mut value = T::default();
    (query(&mut value) == 0).then_some(value)
}
fn handle(call: impl FnOnce(&mut usize) -> i32) -> Option<usize> {
    output(call).filter(|&h| h != 0)
}
pub(crate) fn log(level: i32, s: &str) {
    unsafe { log_emit(level, s.as_bytes()) }
}
pub(crate) fn temp() -> Option<PathBuf> {
    let mut template = *b"/tmp/bpftime-fatbin-work.XXXXXX\0";
    return_if!(unsafe { mkdtemp(template.as_mut_ptr()) }.is_null(), None);
    Some(OsStr::from_bytes(&template[..template.len() - 1]).into())
}
// SAFETY: caller ensures exported symbol matches ABI `T` and keeps `lib` loaded.
pub(crate) unsafe fn symbol<T: Copy>(lib: Addr, name: &CStr) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<Addr>()) }
    let ptr = unsafe { dlsym(lib, name.as_ptr()) };
    (!ptr.is_null()).then(|| unsafe { std::mem::transmute_copy(&ptr) })
}

// Reentrant callbacks during module loading must pass through to the driver.
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    "nv_entered: .zero 1",
    ".popsection"
);
pub(crate) fn enter() -> Option<impl Drop> {
    // This thread's static TLS byte is shared only through Cell.
    let slot = unsafe { &*tls!("nv_entered", Cell<u8>) };
    (slot.replace(1) == 0).then(|| OnDrop(move || slot.set(0)))
}

type ModCb<'a> = &'a mut dyn FnMut(&host::Module, &CStr) -> bool;
// Visit loaded shared objects under the loader lock; returning `true` stops iteration.
pub(crate) fn for_each_module(mut f: impl FnMut(&host::Module, &CStr) -> bool) {
    extern "C" fn visit(m: &host::Module, _: usize, d: Addr) -> i32 {
        // The loader supplies a NUL-terminated name or a null/empty main image.
        let path = unsafe { m.name.as_ref().map(|_| CStr::from_ptr(m.name)) }.unwrap_or(c"");
        i32::from(unsafe { &mut *d.cast::<ModCb<'_>>() }(m, path))
    }
    let mut cb: ModCb<'_> = &mut f;
    unsafe { host::dl_iterate_phdr(visit, (&raw mut cb).cast()) };
}

// Copy loader-owned storage before taking the runtime lock.
pub(crate) fn dynamic_symbol(addr: usize) -> Option<CString> {
    let (addr, mut info) = (addr as Addr, host::DlInfo::default());
    // dladdr fills info and owns the returned NUL-terminated name.
    let rc = unsafe { host::dladdr(addr, &mut info) };
    let ok = !addr.is_null() && rc != 0 && info.addr == addr && !info.name.is_null();
    return_if!(!ok, None);
    let name = unsafe { CStr::from_ptr(info.name) };
    (!name.is_empty()).then(|| name.to_owned())
}

// Resolve an exported symbol from RTLD_NEXT (`next`), RTLD_DEFAULT, or loaded RTLD_LOCAL DSOs.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn lookup_export(name: &CStr, next: bool) -> usize {
    let scope = if next { -1isize as Addr } else { null_mut() };
    if let Some(addr) = unsafe { symbol(scope, name) } {
        return addr;
    }
    return_if!(next, 0);
    let mut found = 0;
    // Fall back to already-loaded RTLD_LOCAL objects (e.g. Python CUDA extensions).
    for_each_module(|_, p| {
        return_if!(p.is_empty(), false);
        // RTLD_LAZY (1) | RTLD_NOLOAD (4) borrows an already-loaded object.
        if let Some(lib) = unsafe { DlHandle::open(p, 5) } {
            found = unsafe { symbol(lib.as_raw(), name) }.unwrap_or(0);
        }
        found != 0
    });
    found
}

// __cxa_demangle returns a malloc-owned string.
pub(crate) fn demangle(name: &CStr) -> Option<CString> {
    let raw = unsafe { __cxa_demangle(name.as_ptr(), null_mut(), null_mut(), null_mut()) };
    return_if!(raw.is_null(), None);
    let _free = OnDrop(|| unsafe { free(raw.cast()) });
    Some(unsafe { CStr::from_ptr(raw) }.to_owned())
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
impl Module {
    // Only compiler-produced cubins reach this loader. The driver copies
    // both globals synchronously while the slices are still borrowed.
    pub(crate) fn load(image: &[u8], mailbox: usize, maps: &[Info]) -> Option<Self> {
        return_if!(image.is_empty(), None);
        // Copy only the extent exported by the loaded module.
        let Some(raw) = handle(|p| unsafe { cuModuleLoadData(p, image.as_ptr()) }) else {
            log(4, "Cannot load patched CUDA module");
            return None;
        };
        let module = Self(raw);
        if mailbox != 0 {
            let copy = |name: &CStr, src, len| {
                let (ptr, n) = module.global(name)?;
                (n <= len && unsafe { cuMemcpyHtoD_v2(ptr, src, n) } == 0).then_some(())
            };
            let data = mailbox.to_ne_bytes();
            copy(c"constData", data.as_ptr(), data.len())?;
            copy(c"map_info", maps.as_ptr().cast(), size_of_val(maps))?;
        }
        Some(module)
    }
    pub(crate) fn launch_direct(&self, name: &CStr, dims: &[i32; 7]) -> bool {
        let [n, gx, gy, gz, bx, by, bz] = dims.map(|i| i as u32);
        self.function(name).is_some_and(|f| {
            (0..n).all(|_| {
                let rc = unsafe { cuLaunchKernel(f, gx, gy, gz, bx, by, bz, 0, 0, 0, 0) };
                rc == 0 && unsafe { cuCtxSynchronize() } == 0
            })
        })
    }
    pub(crate) fn function(&self, name: &CStr) -> Option<usize> {
        handle(|p| unsafe { cuModuleGetFunction(p, self.0, name.as_ptr()) })
    }
    pub(crate) fn global(&self, name: &CStr) -> Option<(u64, usize)> {
        output(|(base, len)| unsafe { cuModuleGetGlobal_v2(base, len, self.0, name.as_ptr()) })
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
    /// # Safety
    /// `stream` must be zero (default stream) or a live CUDA stream handle.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) unsafe fn record(stream: usize) -> Option<Self> {
        let e = Self(handle(|p| unsafe { cuEventCreate(p, 2) })?);
        (unsafe { cuEventRecord(e.0, stream) } == 0).then_some(e)
    }
    pub(crate) fn pending(&self) -> bool {
        unsafe { cuEventQuery(self.0) == 600 }
    }
}

// Copy emitted UTF-8 PTX bytes synchronously into the caller-owned `String`.
unsafe extern "C" fn receive_string(out: *mut c_void, data: *const u8, len: usize) {
    if let Ok(text) = std::str::from_utf8(unsafe { std::slice::from_raw_parts(data, len) }) {
        unsafe { *out.cast::<String>() = text.to_owned() };
    }
}
// Query a size-prefixed output buffer (compiled cubin or diagnostic log) from `nvPTXCompiler`.
type SizeFn = unsafe extern "C" fn(usize, &mut usize) -> i32;
type ReadFn = unsafe extern "C" fn(usize, *mut u8) -> i32;
// Compile PTX directly via `libnvptxcompiler_static` (no separate compiler `.so`).
pub(crate) fn compile_cubin(source: &[u8], sm: &str, optimize: bool) -> Option<Vec<u8>> {
    static INIT_LOCALE: Once = Once::new();
    // Early character classification in nvPTXCompiler can fault before locale initialization.
    INIT_LOCALE.call_once(|| _ = unsafe { setlocale(6, c"".as_ptr()) });
    let arch = CString::new(format!("--gpu-name={sm}")).ok()?;
    let args = [arch.as_ptr(), c"--verbose".as_ptr(), c"-O3".as_ptr()];
    let c = handle(|o| unsafe { nvPTXCompilerCreate(o, source.len(), source.as_ptr().cast()) })?;
    let _drop = OnDrop(|| _ = unsafe { nvPTXCompilerDestroy(&mut { c }) });
    let read = |sz: SizeFn, rd: ReadFn| {
        let mut buf = vec![0; output(|o| unsafe { sz(c, o) }).filter(|&n| n != 0)?];
        (unsafe { rd(c, buf.as_mut_ptr()) } == 0).then_some(buf)
    };
    if unsafe { nvPTXCompilerCompile(c, 2 + i32::from(optimize), args.as_ptr()) } == 0 {
        let bin = read(
            nvPTXCompilerGetCompiledProgramSize,
            nvPTXCompilerGetCompiledProgram,
        );
        if bin.is_some() {
            return bin;
        }
    }
    if let Some(mut msg) = read(nvPTXCompilerGetErrorLogSize, nvPTXCompilerGetErrorLog) {
        msg.truncate(msg.iter().position(|&b| b == 0).unwrap_or(msg.len()));
        log(4, &String::from_utf8_lossy(&msg));
    }
    None
}
pub(crate) fn compile_ptx(words: &[u64], sm: &CStr, name: &CStr) -> Option<String> {
    let mut body = String::new();
    let (ptr, len, dst) = (words.as_ptr(), words.len(), (&raw mut body).cast());
    let ok = unsafe { ptx_compile(ptr, len, sm.as_ptr(), name.as_ptr(), dst, receive_string) };
    (ok && !body.is_empty()).then_some(body)
}
pub(crate) fn run_pass(id: usize, src: &str, k: &str, w: &[u64]) -> Result<Option<String>, ()> {
    let mut out = String::new();
    let (ip, il, kp, kl) = (src.as_ptr(), src.len(), k.as_ptr(), k.len());
    let (wp, wl, dst) = (w.as_ptr(), w.len(), (&raw mut out).cast());
    match unsafe { ptx_pass(id, ip, il, kp, kl, wp, wl, dst, receive_string) } {
        1 => Ok(Some(out)),
        0 => Ok(None),
        _ => Err(()),
    }
}

// Quiesce the watcher and drop CUDA views before unmapping the shared-memory region.
unsafe fn before_unmap(base: *mut u8) {
    crate::mailbox::quiesce(|| _ = unsafe { cudaHostUnregister(base.cast()) });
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
    // SAFETY: the static callbacks pair map and mailbox creation with their own teardown.
    unsafe { install_device_hooks(&HOOKS) }
}
pub(crate) static HOOKS: DeviceHooks = DeviceHooks {
    maps: MapOps {
        alloc: None,
        free: None,
        lookup: Some(crate::maps::lookup),
        update: Some(crate::maps::update),
        delete: Some(crate::maps::delete),
        next: Some(crate::maps::next_key),
    },
    create: crate::maps::create,
    destroy: crate::maps::destroy,
    threads: crate::maps::thread_count,
    before_unmap,
    types: &[8, 9],
};
