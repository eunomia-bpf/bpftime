#![allow(unsafe_code)]
//! One pinned host-device mailbox per process. Two atomic flags hand ownership
//! between GPU kernels and the host watcher; stop the watcher before unmapping.
#[cfg(all(test, native))]
pub(crate) use crate::ffi::cuPointerGetAttribute;
use crate::{device::output, ffi::*, log};
use bpftime_runtime::*;
use std::ffi::CStr;
use std::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicUsize, Ordering::*};
use std::sync::{Mutex, Once};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const MAX: usize = 1 << 20;

// Shared ABI with the device trampoline (`default_trampoline.cu`).
#[repr(C)]
pub(crate) struct Mailbox {
    pub request: AtomicI32,
    pub response: AtomicI32,
    comm_lock: i32,
    pub op: i32,
    map: i64,
    key: [u8; MAX],
    value: [u8; MAX],
    flags: u64,
    result: u64,
}
const _: () = assert!(
    std::mem::offset_of!(Mailbox, comm_lock) == 8
        && std::mem::offset_of!(Mailbox, key) == 24
        && std::mem::offset_of!(Mailbox, value) == 1048600
        && std::mem::offset_of!(Mailbox, result) == 2097184
);

release_handle!(Pinned: *mut Mailbox, cudaFreeHost);

pub(crate) struct Context {
    host: Pinned,
    pub device: usize,
}
// SAFETY: `Context` is accessed exclusively under `Runtime`'s RwLock and Drop joins the watcher.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}
#[cfg(all(test, native))]
impl Context {
    pub(crate) fn host(&self) -> *mut Mailbox {
        self.host.raw
    }
}
// Join the watcher thread before dropping the pinned mailbox allocation.
impl Drop for Context {
    fn drop(&mut self) {
        stop();
    }
}

// Host mapping extents come from the runtime; only its device address is backend-local.
static DEVICE_BASE: AtomicUsize = AtomicUsize::new(0);
static REGISTERED: AtomicBool = AtomicBool::new(false);

fn translate(addr: usize, host: usize, len: usize, device: usize) -> Option<u64> {
    let offset = addr.checked_sub(host)?;
    (device != 0 && offset < len).then_some((device + offset) as u64)
}

static REGISTER_LOCK: Mutex<()> = Mutex::new(());
// Fault and pin the SHM segment once so GPU kernels can dereference host-backed maps.
pub(crate) fn register() -> bool {
    let _guard = REGISTER_LOCK.lock().unwrap();
    return_if!(REGISTERED.load(Acquire), true);
    let (base, len) = some_or_return!(state_mapping(), false);
    if cudaSetDeviceFlags(8) == 708 {
        cudaGetLastError();
    }
    for offset in (0..len).step_by(4096) {
        unsafe { base.add(offset).read_volatile() };
    }
    return_if!(unsafe { cudaHostRegister(base.cast(), len, 3) } != 0, false);
    let device = output(|out| cudaHostGetDevicePointer(out, base.cast(), 0)).unwrap_or_else(|| {
        cudaGetLastError();
        0
    });
    DEVICE_BASE.store(device, Release);
    REGISTERED.store(true, Release);
    true
}

static STOP: AtomicBool = AtomicBool::new(false);
static WATCHER: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);

extern "C" fn stop() {
    let mut watcher = WATCHER.lock().unwrap();
    STOP.store(true, Release);
    if let Some(handle) = watcher
        .take()
        .filter(|h| h.thread().id() != thread::current().id())
    {
        let _ = handle.join();
    }
}

// Service one device helper request; payload belongs to the watcher until response publish.
fn serve(mailbox: &mut Mailbox) {
    return_if!(mailbox.request.load(Acquire) != 1);
    mailbox.request.store(0, Release);
    let (op, fd, key) = (mailbox.op, mailbox.map as i32, mailbox.key.as_ptr());
    mailbox.result = match op {
        1 => {
            let ptr = unsafe { bpftime_map_lookup_elem_with_origin(fd, key, false) } as u64;
            let mem_type = output(|val: &mut u32| {
                let dst = (&raw mut *val).cast();
                unsafe { cuPointerGetAttribute(dst, 2, ptr) }
            });
            if ptr == 0 || matches!(mem_type, Some(2 | 4)) {
                ptr
            } else {
                state_mapping()
                    .and_then(|(base, len)| {
                        translate(ptr as usize, base as usize, len, DEVICE_BASE.load(Acquire))
                    })
                    .unwrap_or(0)
            }
        }
        2 if map_value_size(fd).is_ok_and(|size| size > 0 && size as usize <= MAX) => {
            let (v, f) = (mailbox.value.as_ptr(), mailbox.flags);
            (unsafe { bpftime_map_update_elem_with_origin(fd, key, v, f, false) }) as u64
        }
        3 => unsafe { bpftime_map_delete_elem_with_origin(fd, key, false) as u64 },
        6 => {
            let len = u32::from_ne_bytes(*mailbox.key[1000..].first_chunk().unwrap());
            let args = mailbox.key[1008..].as_chunks::<8>().0;
            let arg = |index: usize| u64::from_ne_bytes(args[index]);
            unsafe { trace_printk(key as u64, len.min(1000).into(), arg(0), arg(1), arg(2)) }
        }
        14 => {
            ((std::process::id() as u64) << 32) | bpftime_attach_common::linux::tid() as u32 as u64
        }
        501 => {
            if let Ok(text) = CStr::from_bytes_until_nul(&mailbox.key[..10000]) {
                log(2, &text.to_string_lossy());
            }
            0
        }
        _ => 0,
    };
    fence(SeqCst);
    mailbox.response.store(1, SeqCst);
    fence(SeqCst);
}

// Allocate the pinned mailbox, register SHM if live, and spawn the single watcher thread.
pub(crate) fn create() -> Option<Box<Context>> {
    let raw = output(|ptr| cudaHostAlloc(ptr, size_of::<Mailbox>(), 2)).filter(|p| !p.is_null())?;
    let host = Pinned { raw };
    unsafe { host.raw.write_bytes(0, 1) };
    let device = output(|ptr| cudaHostGetDevicePointer(ptr, host.raw.cast(), 0))?;
    if bpftime_global_shm_is_initialized() {
        register();
    }
    let ctx = Box::new(Context { host, device });
    let mut watcher = WATCHER.lock().unwrap();
    return_if!(watcher.is_some(), Some(ctx));
    // Only this watcher services this mailbox until `Context::drop` joins it.
    let mailbox_addr = ctx.host.raw as usize;
    STOP.store(false, Release);
    *watcher = thread::Builder::new()
        .spawn(move || {
            while !STOP.load(Acquire) {
                serve(unsafe { &mut *(mailbox_addr as *mut Mailbox) });
                thread::sleep(Duration::from_millis(1));
            }
        })
        .ok();
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        atexit(stop);
    });
    Some(ctx)
}

// Quiesce the watcher and drop CUDA views before unmapping the shared-memory region.
pub(crate) unsafe fn before_unmap(base: *mut u8) {
    stop();
    crate::device::release_views();
    let _guard = REGISTER_LOCK.lock().unwrap();
    if REGISTERED.swap(false, AcqRel) {
        unsafe { cudaHostUnregister(base.cast()) };
    }
    DEVICE_BASE.store(0, Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_rebases_only_the_registered_segment() {
        assert_eq!(translate(0x2010, 0x2000, 4096, 0x6000), Some(0x6010));
        assert_eq!(translate(0x1fff, 0x2000, 4096, 0x6000), None);
        assert_eq!(translate(0x3000, 0x2000, 4096, 0x6000), None);
        assert_eq!(translate(0x2000, 0x2000, 4096, 0), None);
    }
}
