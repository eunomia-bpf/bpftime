#![forbid(unsafe_code)]
//! One pinned host-device mailbox per process. Two atomic flags hand ownership
//! between GPU kernels and the host watcher; stop the watcher before unmapping.
use crate::ffi;
use bpftime_attach_common::linux::tid;
use bpftime_runtime::sys::os::atexit;
use bpftime_runtime::{
    bpftime_global_shm_is_initialized, map_value_size, return_if, some_or_return, state_mapping,
    BoundedLock, BoundedOnce,
};
use core::sync::atomic::{
    fence, AtomicBool, AtomicI32, AtomicI64, AtomicU64, AtomicU8, AtomicUsize, Ordering::*,
};

const MAX: usize = 1 << 20;

// Shared ABI with the device trampoline (`default_trampoline.cu`).
#[repr(C)]
pub(crate) struct Mailbox {
    pub request: AtomicI32,
    pub response: AtomicI32,
    comm_lock: AtomicI32,
    pub op: AtomicI32,
    map: AtomicI64,
    key: [AtomicU8; MAX],
    value: [AtomicU8; MAX],
    flags: AtomicU64,
    result: AtomicU64,
}
const _: () = assert!(
    core::mem::offset_of!(Mailbox, comm_lock) == 8
        && core::mem::offset_of!(Mailbox, key) == 24
        && core::mem::offset_of!(Mailbox, value) == 1048600
        && core::mem::offset_of!(Mailbox, result) == 2097184
);

pub(crate) struct Context {
    _pinned: ffi::Shared<ffi::Pinned>,
    pub device: usize,
}
#[cfg(all(test, native))]
impl Context {
    pub(crate) fn mailbox(&self) -> &Mailbox {
        self._pinned.get()
    }
}
// Join the watcher thread before dropping the pinned mailbox allocation.
impl Drop for Context {
    fn drop(&mut self) {
        stop();
    }
}

// Host mapping extents come from the runtime; only its device address is backend-local.
const UNSET: usize = usize::MAX;
static DEVICE_BASE: AtomicUsize = AtomicUsize::new(UNSET);

fn translate(addr: usize, host: usize, len: usize, device: usize) -> Option<u64> {
    let offset = addr.checked_sub(host)?;
    (device != 0 && device != UNSET && offset < len).then_some((device + offset) as u64)
}

static STOP: AtomicBool = AtomicBool::new(false);
static WATCHER: BoundedLock<Option<ffi::Thread>> = BoundedLock::new(None);

// Fault and pin the SHM segment once so GPU kernels can dereference host-backed maps.
pub(crate) fn register() -> bool {
    WATCHER
        .try_lock(|_| {
            return_if!(DEVICE_BASE.load(Acquire) != UNSET, true);
            DEVICE_BASE.store(some_or_return!(ffi::shm_pin(true), false), Release);
            true
        })
        .unwrap_or(false)
}

extern "C" fn stop() {
    let _ = WATCHER.try_lock(|watcher| {
        STOP.store(true, Release);
        if let Some(thread) = watcher.take().filter(|thread| !thread.is_current()) {
            let _ = thread.join();
        }
    });
}

fn bytes_at<const N: usize>(buf: &[AtomicU8], off: usize) -> [u8; N] {
    core::array::from_fn(|idx| buf.get(off + idx).map_or(0, |byte| byte.load(Relaxed)))
}

// Service one device helper request; payload belongs to the watcher until response publish.
fn serve(mb: &Mailbox) {
    return_if!(mb.request.load(Acquire) != 1);
    mb.request.store(0, Release);
    let (op, fd) = (mb.op.load(Relaxed), mb.map.load(Relaxed) as i32);
    let res = match op {
        1 => match ffi::map_op(1, fd, &mb.key, &mb.value, 0) {
            ptr if ptr == 0 || ffi::is_device_ptr(ptr) => ptr,
            ptr => state_mapping()
                .and_then(|(base, len)| {
                    translate(ptr as usize, base as usize, len, DEVICE_BASE.load(Acquire))
                })
                .unwrap_or(0),
        },
        2 if map_value_size(fd).is_ok_and(|sz| sz > 0 && sz as usize <= MAX) => {
            ffi::map_op(2, fd, &mb.key, &mb.value, mb.flags.load(Relaxed))
        }
        3 => ffi::map_op(3, fd, &mb.key, &mb.value, 0),
        6 => {
            let len = u32::from_ne_bytes(bytes_at(&mb.key, 1000)).min(1000) as u64;
            let args = [1008, 1016, 1024].map(|off| u64::from_ne_bytes(bytes_at(&mb.key, off)));
            ffi::trace_printk_buf(&mb.key, len, args)
        }
        14 => ((bpftime_runtime::sys::os::local_pid() as u64) << 32) | tid() as u32 as u64,
        501 => {
            let mut text = [0u8; 10000];
            let mut len = 0;
            for byte in mb.key.iter().take(text.len()).map(|b| b.load(Relaxed)) {
                if byte == 0 {
                    break;
                }
                if let Some(slot) = text.get_mut(len) {
                    *slot = byte;
                    len += 1;
                }
            }
            if let Some(msg) = text.get(..len).filter(|slice| slice.len() < text.len()) {
                ffi::log(2, msg);
            }
            0
        }
        _ => 0,
    };
    mb.result.store(res, Relaxed);
    fence(SeqCst);
    mb.response.store(1, SeqCst);
    fence(SeqCst);
}

// Allocate the pinned mailbox, register SHM if live, and spawn the single watcher thread.
pub(crate) fn create() -> Option<Context> {
    let (pinned, device) = ffi::Pinned::alloc_zeroed()?;
    let pinned = ffi::Shared::try_new(pinned)?;
    let context = Context {
        _pinned: pinned.clone(),
        device,
    };
    if bpftime_global_shm_is_initialized() {
        register();
    }
    WATCHER
        .try_lock(|watcher| -> Result<(), i32> {
            if watcher.is_some() {
                return Ok(());
            }
            STOP.store(false, Release);
            let watcher_pin = pinned.clone();
            let thread = ffi::Thread::spawn(move || {
                while !STOP.load(Acquire) {
                    serve(watcher_pin.get());
                    ffi::sleep_ms(1);
                }
            })
            .ok_or(-12)?;
            *watcher = Some(thread);
            static ONCE: BoundedOnce<()> = BoundedOnce::new();
            let _ = ONCE.get_or_init(|| _ = atexit(stop));
            Ok(())
        })
        .ok_or(-16)
        .ok()?
        .ok()?;
    Some(context)
}

// Quiesce the watcher and drop CUDA views before unmapping the shared-memory region.
pub(crate) fn quiesce() {
    stop();
    crate::device::release_views();
    let _ = WATCHER.try_lock(|_| {
        if DEVICE_BASE.swap(UNSET, AcqRel) != UNSET {
            let _ = ffi::shm_pin(false);
        }
    });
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
