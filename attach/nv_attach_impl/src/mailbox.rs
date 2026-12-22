//! One pinned mailbox per process. Its two flags transfer ownership between
//! the device and the watcher. Stop the watcher before releasing either mapping.
use crate::{device, log, Addr};
use std::{
    ptr,
    sync::{
        atomic::{fence, AtomicBool, AtomicI32, Ordering::*},
        Mutex, Once,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

const MAX: usize = 1 << 20;
#[repr(C)]
pub struct Mailbox {
    pub request: AtomicI32,
    pub response: AtomicI32,
    occupied: i32,
    pub op: i32,
    map: i64,
    key: [u8; MAX],
    value: [u8; MAX],
    flags: u64,
    result: u64,
    time: [u64; 8],
}
const _: () = assert!(
    std::mem::offset_of!(Mailbox, value) == 1048600
        && std::mem::offset_of!(Mailbox, result) == 2097184
);
pub struct Context {
    pub host: *mut Mailbox,
    pub device: usize,
}

extern "C" {
    fn cudaHostAlloc(host: *mut *mut Mailbox, bytes: usize, flags: u32) -> i32;
    fn cudaHostGetDevicePointer(out: *mut usize, base: Addr, flags: u32) -> i32;
    fn cudaFreeHost(host: *mut Mailbox) -> i32;
    fn cudaSetDeviceFlags(flags: u32) -> i32;
    fn cudaGetLastError() -> i32;
    fn cudaHostRegister(p: Addr, bytes: usize, flags: u32) -> i32;
    fn cudaHostUnregister(base: Addr) -> i32;
    pub fn cuPointerGetAttribute(out: Addr, attr: i32, ptr: u64) -> i32;
    pub fn bpftime_state_mapping(bytes: *mut usize) -> Addr;
    pub fn bpftime_global_shm_is_initialized() -> bool;
    pub fn bpftime_map_lookup_elem_with_origin(id: i32, key: *const u8, sys: bool) -> *mut u8;
    pub fn bpftime_map_update_elem_with_origin(
        id: i32,
        key: *const u8,
        value: *const u8,
        flags: u64,
        sys: bool,
    ) -> i64;
    fn bpftime_map_delete_elem_with_origin(id: i32, key: *const u8, sys: bool) -> i64;
    fn bpftime_trace_printk(fmt: u64, len: u64, a: u64, b: u64, c: u64) -> u64;
    fn gettid() -> i32;
    fn atexit(f: extern "C" fn()) -> i32;
}
#[derive(Clone, Copy)]
struct Segment {
    host: usize,
    device: usize,
    len: usize,
}
impl Segment {
    fn translate(self, p: usize) -> Option<usize> {
        let offset = p.checked_sub(self.host)?;
        if self.device == 0 || offset >= self.len {
            return None;
        }
        self.device.checked_add(offset)
    }
}
static SEGMENT: Mutex<Option<Segment>> = Mutex::new(None);
pub unsafe fn register() -> bool {
    let mut segment = SEGMENT.lock().unwrap();
    if segment.is_some() {
        return true;
    }
    let mut len = 0;
    let base = bpftime_state_mapping(&mut len);
    if base.is_null() {
        return false;
    }
    if cudaSetDeviceFlags(8) == 708 {
        cudaGetLastError();
    }
    for i in (0..len).step_by(4096) {
        base.cast::<u8>().add(i).read_volatile();
    }
    if cudaHostRegister(base, len, 3) != 0 {
        return false;
    }
    let mut device = 0;
    if cudaHostGetDevicePointer(&mut device, base, 0) != 0 {
        cudaGetLastError();
        device = 0;
    }
    *segment = Some(Segment {
        host: base as usize,
        device,
        len,
    });
    true
}
/// # Safety
/// Pass the registered mapping base after all device access has stopped
/// and before unmapping the region.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_unregister_host_memory(base: Addr) {
    if SEGMENT.lock().unwrap().take().is_some() {
        cudaHostUnregister(base);
    }
}

/// # Safety
/// Keep any registered shared memory mapped until unregistration. Release
/// each non-null result once with `bpftime_gpu_destroy_attach_state`.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_create_attach_state() -> *mut Context {
    let mut host = ptr::null_mut();
    if cudaHostAlloc(&mut host, size_of::<Mailbox>(), 2) != 0 {
        return ptr::null_mut();
    }
    let Some(slot) = ptr::NonNull::new(host) else {
        return ptr::null_mut();
    };
    slot.write_bytes(0, 1);
    let mut device = 0;
    if cudaHostGetDevicePointer(&mut device, host.cast(), 0) != 0 {
        cudaFreeHost(host);
        return ptr::null_mut();
    }
    if bpftime_global_shm_is_initialized() {
        register();
    }
    Box::into_raw(Box::new(Context { host, device }))
}
/// # Safety
/// Pass null or an owned state from `bpftime_gpu_create_attach_state` once
/// all device access to its mailbox has stopped.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_destroy_attach_state(ctx: *mut Context) {
    if !ctx.is_null() {
        stop();
        cudaFreeHost(Box::from_raw(ctx).host);
    }
}

unsafe fn serve(m: *mut Mailbox) {
    if (*m).request.load(Acquire) != 1 {
        return;
    }
    (*m).request.store(0, Release);
    let fd = (*m).map as i32;
    let key = (&raw const (*m).key).cast::<u8>();
    let result = match (*m).op {
        1 => {
            let p = bpftime_map_lookup_elem_with_origin(fd, key, false) as u64;
            let mut kind = 0i32;
            if p == 0
                || (cuPointerGetAttribute((&raw mut kind).cast(), 2, p) == 0
                    && matches!(kind, 2 | 4))
            {
                p
            } else {
                SEGMENT
                    .lock()
                    .unwrap()
                    .and_then(|s| s.translate(p as usize))
                    .unwrap_or(0) as u64
            }
        }
        2 => bpftime_map_update_elem_with_origin(
            fd,
            key,
            (&raw const (*m).value).cast(),
            (*m).flags,
            false,
        ) as u64,
        3 => bpftime_map_delete_elem_with_origin(fd, key, false) as u64,
        6 => {
            let len = key.add(1000).cast::<u32>().read();
            let args = key.add(1008).cast::<u64>();
            bpftime_trace_printk(key as u64, len as u64, *args, *args.add(1), *args.add(2))
        }
        14 => ((std::process::id() as u64) << 32) | gettid() as u64,
        501 => {
            let bytes = std::slice::from_raw_parts(key, 10000);
            if let Ok(text) = std::ffi::CStr::from_bytes_until_nul(bytes) {
                log(2, &text.to_string_lossy());
            }
            0
        }
        _ => 0,
    };
    (*m).result = result;
    fence(SeqCst);
    (*m).response.store(1, SeqCst);
    fence(SeqCst);
}
static STOP: AtomicBool = AtomicBool::new(false);
static WATCHER: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);
extern "C" fn stop() {
    let mut watcher = WATCHER.lock().unwrap();
    STOP.store(true, Release);
    if let Some(handle) = watcher.take() {
        if handle.thread().id() != thread::current().id() {
            let _ = handle.join();
        }
    }
}
/// # Safety
/// Keep `ctx` and its mailbox live until the watcher stops.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_start_watcher(ctx: &Context) {
    let mut watcher = WATCHER.lock().unwrap();
    if watcher.is_some() {
        return;
    }
    let host = ctx.host as usize;
    STOP.store(false, Release);
    *watcher = thread::Builder::new()
        .spawn(move || {
            while !STOP.load(Acquire) {
                serve(host as *mut Mailbox);
                thread::sleep(Duration::from_millis(1));
            }
        })
        .ok();
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        atexit(stop);
    });
}
#[no_mangle]
pub extern "C" fn bpftime_gpu_stop_watcher(_: Addr) {
    stop()
}
#[no_mangle]
pub extern "C" fn bpftime_gpu_before_shm_unmap() {
    stop();
    device::release_views();
}

#[test]
fn lookup_rebases_only_the_registered_segment() {
    let segment = Segment {
        host: 0x2000,
        device: 0x6000,
        len: 4096,
    };
    assert_eq!(segment.translate(0x2010), Some(0x6010));
    assert_eq!(segment.translate(0x1fff), None);
    assert_eq!(segment.translate(0x3000), None);
    assert_eq!(
        Segment {
            device: 0,
            ..segment
        }
        .translate(0x2000),
        None
    );
}
