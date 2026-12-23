#![allow(unsafe_code)]
//! One pinned mailbox per process. Its two flags transfer ownership between
//! the device and the watcher. Stop the watcher before releasing either mapping.
use crate::{device::output, log, Addr};
use bpftime_runtime::{
    bpftime_global_shm_is_initialized, bpftime_map_delete_elem_with_origin as delete,
    bpftime_map_lookup_elem_with_origin as lookup, bpftime_map_update_elem_with_origin as update,
    state_mapping, trace_printk,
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
struct Pinned(*mut Mailbox);
release_handle!(Pinned, cudaFreeHost);
pub struct Context {
    host: Pinned,
    pub device: usize,
}
impl Context {
    pub fn host(&self) -> *mut Mailbox {
        self.host.0
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        stop(); // Join before the pinned allocation is released.
    }
}

unsafe extern "C" {
    safe fn cudaHostAlloc(host: &mut *mut Mailbox, bytes: usize, flags: u32) -> i32;
    safe fn cudaHostGetDevicePointer(out: &mut usize, base: Addr, flags: u32) -> i32;
    fn cudaFreeHost(host: *mut Mailbox) -> i32;
    safe fn cudaSetDeviceFlags(flags: u32) -> i32;
    safe fn cudaGetLastError() -> i32;
    fn cudaHostRegister(p: Addr, bytes: usize, flags: u32) -> i32;
    fn cudaHostUnregister(base: Addr) -> i32;
    pub fn cuPointerGetAttribute(out: Addr, attr: i32, ptr: u64) -> i32;
    safe fn gettid() -> i32;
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
fn device_address(base: Addr) -> Option<usize> {
    output(|p| cudaHostGetDevicePointer(p, base, 0))
}
static SEGMENT: Mutex<Option<Segment>> = Mutex::new(None);
pub unsafe fn register() -> bool {
    let mut segment = SEGMENT.lock().unwrap();
    return_if!(segment.is_some(), true);
    let (base, len) = some_or_return!(state_mapping(), false);
    if cudaSetDeviceFlags(8) == 708 {
        cudaGetLastError();
    }
    for i in (0..len).step_by(4096) {
        unsafe { base.add(i).read_volatile() };
    }
    return_if!(unsafe { cudaHostRegister(base.cast(), len, 3) } != 0, false);
    let device = device_address(base.cast()).unwrap_or_else(|| {
        cudaGetLastError();
        0
    });
    *segment = Some(Segment {
        host: base as usize,
        device,
        len,
    });
    true
}
pub unsafe fn release(state: Addr) {
    drop(unsafe { Box::from_raw(state.cast::<Context>()) });
}

static STOP: AtomicBool = AtomicBool::new(false);
static WATCHER: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);
extern "C" fn stop() {
    let mut watcher = WATCHER.lock().unwrap();
    STOP.store(true, Release);
    let Some(handle) = watcher.take() else { return };
    if handle.thread().id() != thread::current().id() {
        let _ = handle.join();
    }
}
// The context owns the pinned mailbox until all patched kernels have drained.
pub unsafe fn create() -> Option<Box<Context>> {
    let host = output(|p| cudaHostAlloc(p, size_of::<Mailbox>(), 2))?;
    return_if!(host.is_null(), None);
    let host = Pinned(host);
    unsafe { host.0.write_bytes(0, 1) };
    let device = device_address(host.0.cast())?;
    if bpftime_global_shm_is_initialized() {
        unsafe { register() };
    }
    let ctx = Box::new(Context { host, device });
    let mut watcher = WATCHER.lock().unwrap();
    return_if!(watcher.is_some(), Some(ctx));
    let host = ctx.host() as usize;
    // Only this watcher may service this mailbox. Keep the raw pointer
    // inside the callback, scoped to the lifetime promised by the caller.
    let serve = move || {
        let m = host as *mut Mailbox;
        let request = unsafe { &(*m).request };
        return_if!(request.load(Acquire) != 1);
        request.store(0, Release);
        // Only the payload belongs to the watcher until response publication.
        let (op, fd, bytes) = unsafe { ((*m).op, (*m).map as i32, &(*m).key) };
        let key = bytes.as_ptr();
        let result = match op {
            1 => {
                let p = unsafe { lookup(fd, key, false) } as u64;
                let mut kind = 0i32;
                let attribute = (&raw mut kind).cast();
                if p == 0
                    || (unsafe { cuPointerGetAttribute(attribute, 2, p) } == 0
                        && matches!(kind, 2 | 4))
                {
                    p
                } else {
                    let segment = SEGMENT.lock().unwrap();
                    segment.and_then(|s| s.translate(p as usize)).unwrap_or(0) as u64
                }
            }
            2 => unsafe { update(fd, key, (*m).value.as_ptr(), (*m).flags, false) as u64 },
            3 => unsafe { delete(fd, key, false) as u64 },
            6 => {
                let len = u32::from_ne_bytes(*bytes[1000..].first_chunk().unwrap());
                let args = bytes[1008..].as_chunks::<8>().0;
                let arg = |i: usize| u64::from_ne_bytes(args[i]);
                unsafe { trace_printk(key as u64, len.into(), arg(0), arg(1), arg(2)) }
            }
            14 => ((std::process::id() as u64) << 32) | gettid() as u64,
            501 => {
                if let Ok(text) = std::ffi::CStr::from_bytes_until_nul(&bytes[..10000]) {
                    log(2, &text.to_string_lossy());
                }
                0
            }
            _ => 0,
        };
        unsafe {
            (*m).result = result;
            fence(SeqCst);
            (*m).response.store(1, SeqCst);
        }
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
    Some(ctx)
}
pub unsafe fn before_unmap(base: *mut u8) {
    stop();
    crate::device::release_views();
    if SEGMENT.lock().unwrap().take().is_some() {
        unsafe { cudaHostUnregister(base.cast()) };
    }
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
