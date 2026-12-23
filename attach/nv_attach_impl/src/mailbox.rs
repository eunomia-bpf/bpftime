#![allow(unsafe_code)]
//! One pinned mailbox per process. Its two flags transfer ownership between
//! the device and the watcher. Stop the watcher before releasing either mapping.
use crate::{device, log, Addr};
use bpftime_runtime::{
    bpftime_global_shm_is_initialized, bpftime_map_delete_elem_with_origin,
    bpftime_map_lookup_elem_with_origin, bpftime_map_update_elem_with_origin, state_mapping,
    trace_printk,
};
use bpftime_runtime::{return_if, some_or_return};
use std::{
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
    comm_lock: i32,
    pub op: i32,
    map: i64,
    key: [u8; MAX],
    value: [u8; MAX],
    flags: u64,
    result: u64,
    time: [u64; 8],
}
const _: () = assert!(
    std::mem::offset_of!(Mailbox, comm_lock) == 8
        && std::mem::offset_of!(Mailbox, key) == 24
        && std::mem::offset_of!(Mailbox, value) == 1048600
        && std::mem::offset_of!(Mailbox, result) == 2097184
);
pub struct Context {
    pub host: *mut Mailbox,
    pub device: usize,
}

extern "C" {
    fn cudaHostAlloc(host: &mut *mut Mailbox, bytes: usize, flags: u32) -> i32;
    fn cudaHostGetDevicePointer(out: &mut usize, base: Addr, flags: u32) -> i32;
    fn cudaFreeHost(host: *mut Mailbox) -> i32;
    fn cudaSetDeviceFlags(flags: u32) -> i32;
    fn cudaGetLastError() -> i32;
    fn cudaHostRegister(p: Addr, bytes: usize, flags: u32) -> i32;
    fn cudaHostUnregister(base: Addr) -> i32;
    pub fn cuPointerGetAttribute(out: Addr, attr: i32, ptr: u64) -> i32;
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
        return_if!(self.device == 0 || offset >= self.len, None);
        self.device.checked_add(offset)
    }
}
static SEGMENT: Mutex<Option<Segment>> = Mutex::new(None);
pub unsafe fn register() -> bool {
    let mut segment = SEGMENT.lock().unwrap();
    return_if!(segment.is_some(), true);
    let (base, len) = some_or_return!(state_mapping(), false);
    if unsafe { cudaSetDeviceFlags(8) } == 708 {
        unsafe { cudaGetLastError() };
    }
    for i in (0..len).step_by(4096) {
        unsafe { base.add(i).read_volatile() };
    }
    return_if!(unsafe { cudaHostRegister(base.cast(), len, 3) } != 0, false);
    let device = device::output(|p| unsafe { cudaHostGetDevicePointer(p, base.cast(), 0) })
        .unwrap_or_else(|| {
            unsafe { cudaGetLastError() };
            0
        });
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
        unsafe { cudaHostUnregister(base) };
    }
}

/// # Safety
/// Keep any registered shared memory mapped until unregistration. Release
/// each non-null result once with `bpftime_gpu_destroy_attach_state`.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_create_attach_state() -> Option<Box<Context>> {
    let host = device::output(|p| unsafe { cudaHostAlloc(p, size_of::<Mailbox>(), 2) });
    let host = host.filter(|p| !p.is_null())?;
    unsafe { host.write_bytes(0, 1) };
    let Some(device) = device::output(|p| unsafe { cudaHostGetDevicePointer(p, host.cast(), 0) })
    else {
        unsafe { cudaFreeHost(host) };
        return None;
    };
    if bpftime_global_shm_is_initialized() {
        unsafe { register() };
    }
    Some(Box::new(Context { host, device }))
}
/// # Safety
/// Pass null or an owned state from `bpftime_gpu_create_attach_state` once
/// all device access to its mailbox has stopped.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_destroy_attach_state(ctx: Option<Box<Context>>) {
    if let Some(ctx) = ctx {
        stop();
        unsafe { cudaFreeHost(ctx.host) };
    }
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
    return_if!(watcher.is_some());
    let host = ctx.host as usize;
    // Only this watcher may service this mailbox. Keep the raw pointer
    // inside the callback, scoped to the lifetime promised by the caller.
    let serve = move || {
        let m = host as *mut Mailbox;
        if unsafe { (*m).request.load(Acquire) } != 1 {
            return;
        }
        unsafe { (*m).request.store(0, Release) };
        let fd = (unsafe { (*m).map }) as i32;
        let bytes = unsafe { &(*m).key };
        let key = bytes.as_ptr();
        let result = match unsafe { (*m).op } {
            1 => {
                let p = (unsafe { bpftime_map_lookup_elem_with_origin(fd, key, false) }) as u64;
                let mut kind = 0i32;
                if p == 0
                    || ((unsafe { cuPointerGetAttribute((&raw mut kind).cast(), 2, p) }) == 0
                        && matches!(kind, 2 | 4))
                {
                    p
                } else {
                    let segment = SEGMENT.lock().unwrap();
                    segment.and_then(|s| s.translate(p as usize)).unwrap_or(0) as u64
                }
            }
            2 => {
                let value = unsafe { (*m).value.as_ptr() };
                (unsafe { bpftime_map_update_elem_with_origin(fd, key, value, (*m).flags, false) })
                    as u64
            }
            3 => (unsafe { bpftime_map_delete_elem_with_origin(fd, key, false) }) as u64,
            6 => {
                let len = u32::from_ne_bytes(*bytes[1000..].first_chunk().unwrap());
                let args = bytes[1008..].as_chunks::<8>().0;
                let arg = |i: usize| u64::from_ne_bytes(args[i]);
                unsafe { trace_printk(key as u64, len.into(), arg(0), arg(1), arg(2)) }
            }
            14 => ((std::process::id() as u64) << 32) | (unsafe { gettid() }) as u64,
            501 => {
                if let Ok(text) = std::ffi::CStr::from_bytes_until_nul(&bytes[..10000]) {
                    log(2, &text.to_string_lossy());
                }
                0
            }
            _ => 0,
        };
        unsafe { (*m).result = result };
        fence(SeqCst);
        unsafe { (*m).response.store(1, SeqCst) };
        fence(SeqCst);
    };
    STOP.store(false, Release);
    *watcher = thread::Builder::new()
        .spawn(move || {
            while !STOP.load(Acquire) {
                serve();
                thread::sleep(Duration::from_millis(1));
            }
        })
        .ok();
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        unsafe { atexit(stop) };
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
