#![allow(unsafe_code)]
//! CUDA IPC state is process-local. The slab contains only the export handle,
//! slot and generation. Never carry a context or stream across processes.
use crate::{gdr, maps::*, OnDrop};
use bpftime_runtime::{gpu::PER_THREAD, return_if, some_or_return};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering::*};

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Handle(pub [u8; 64]);

// SAFETY: the safe calls take scalar inputs and, where applicable, write
// one result to a borrowed slot without retaining it. Calls that consume
// live pointer handles or access buffer contents still require their owner.
unsafe extern "C" {
    safe fn cuCtxGetDevice(dev: &mut i32) -> i32;
    safe fn cuDeviceGetAttribute(out: &mut i32, attr: i32, dev: i32) -> i32;
    safe fn cuCtxCreate_v2(ctx: &mut usize, flags: u32, dev: i32) -> i32;
    pub safe fn cuInit(flags: u32) -> i32;
    safe fn cuDeviceGetCount(count: &mut i32) -> i32;
    safe fn cuDeviceGet(dev: &mut i32, index: i32) -> i32;
    pub safe fn cuDevicePrimaryCtxRetain(ctx: &mut usize, dev: i32) -> i32;
    pub fn cuDevicePrimaryCtxRelease_v2(dev: i32) -> i32;
    safe fn cuCtxGetCurrent(ctx: &mut usize) -> i32;
    pub fn cuCtxSetCurrent(ctx: usize) -> i32;
    fn cuCtxPushCurrent_v2(ctx: usize) -> i32;
    fn cuCtxPopCurrent_v2(ctx: &mut usize) -> i32;
    safe fn cuStreamCreate(stream: &mut usize, flags: u32) -> i32;
    pub fn cuStreamDestroy_v2(stream: usize) -> i32;
    pub fn cuStreamSynchronize(stream: usize) -> i32;
    safe fn cuMemAlloc_v2(ptr: &mut u64, size: usize) -> i32;
    pub fn cuMemFree_v2(ptr: u64) -> i32;
    pub fn cuMemsetD8_v2(ptr: u64, value: u8, len: usize) -> i32;
    pub fn cuIpcGetMemHandle(out: &mut Handle, ptr: u64) -> i32;
    pub fn cuIpcOpenMemHandle_v2(out: &mut u64, handle: Handle, flags: u32) -> i32;
    pub fn cuIpcCloseMemHandle(ptr: u64) -> i32;
    fn cuMemcpyDtoD_v2(dst: u64, src: u64, n: usize) -> i32;
    fn cuMemcpyDtoDAsync_v2(dst: u64, src: u64, n: usize, stream: usize) -> i32;
    fn cuMemcpyDtoH_v2(dst: Data, src: u64, len: usize) -> i32;
    pub fn cuMemcpyHtoD_v2(dst: u64, src: *const u8, len: usize) -> i32;
    fn cuMemcpyDtoHAsync_v2(dst: Data, src: u64, len: usize, stream: usize) -> i32;
    fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const u8, len: usize, stream: usize) -> i32;
    // Address translation only. This query does not access the host bytes.
    safe fn cuMemHostGetDevicePointer_v2(out: &mut u64, host: Data, flags: u32) -> i32;
}

// A map or symbol copy always has a device endpoint. Some(0) still
// requests the asynchronous entry point on the default stream.
pub(crate) unsafe fn copy(
    device: u64,
    other: u64,
    n: usize,
    write: bool,
    kind: i32,
    stream: Option<usize>,
) -> i32 {
    // The caller supplies live endpoints of the indicated kind through completion.
    // Host copies have a fixed direction. Only device-to-device copies
    // need to swap the two addresses for a read.
    let host = other as Data;
    match (kind, write, stream) {
        (1 | 4, true, Some(s)) => unsafe { cuMemcpyHtoDAsync_v2(device, host, n, s) },
        (1 | 4, true, None) => unsafe { cuMemcpyHtoD_v2(device, host, n) },
        (2 | 4, false, Some(s)) => unsafe { cuMemcpyDtoHAsync_v2(host, device, n, s) },
        (2 | 4, false, None) => unsafe { cuMemcpyDtoH_v2(host, device, n) },
        (3, true, Some(s)) => unsafe { cuMemcpyDtoDAsync_v2(device, other, n, s) },
        (3, false, Some(s)) => unsafe { cuMemcpyDtoDAsync_v2(other, device, n, s) },
        (3, true, None) => unsafe { cuMemcpyDtoD_v2(device, other, n) },
        (3, false, None) => unsafe { cuMemcpyDtoD_v2(other, device, n) },
        _ => 999,
    }
}

#[derive(Default)]
pub(crate) struct View {
    pub base: u64,
    ctx: usize,
    stream: usize,
    retained: i32,
    imported: bool,
    mapping: UnsafeCell<gdr::Mapping>,
}

impl Drop for View {
    fn drop(&mut self) {
        // Unit tests publish a synthetic address without linking the driver.
        return_if!(cfg!(all(test, not(native))));
        unsafe {
            let context = self.push();
            drop(std::mem::take(self.mapping.get_mut()));
            if self.stream != 0 {
                cuStreamDestroy_v2(self.stream);
            }
            match (self.base, self.imported) {
                (0, _) => 0,
                (p, true) => cuIpcCloseMemHandle(p),
                (p, false) => cuMemFree_v2(p),
            };
            drop(context);
            if self.retained != 0 {
                cuDevicePrimaryCtxRelease_v2(self.retained - 1);
            }
        }
    }
}

impl View {
    // Only a successful push needs a pop. A failed push still allows teardown.
    fn push(&self) -> Option<impl Drop> {
        return_if!(self.ctx == 0, None);
        return_if!(unsafe { cuCtxPushCurrent_v2(self.ctx) } != 0, None);
        Some(OnDrop(|| {
            unsafe { cuCtxPopCurrent_v2(&mut 0) };
        }))
    }

    fn import(&mut self, map: &Map) -> bool {
        if cfg!(all(test, not(native))) {
            unreachable!("unexpected device import");
        }
        let per_thread = map.kind == PER_THREAD;
        self.imported = true;
        return_if!(!per_thread && cuInit(0) != 0, false);
        let prev = current().unwrap_or_default();
        // Only try retained contexts and the caller's current context.
        // Restore the previous context before returning to the caller.
        unsafe {
            let open = || output(|p| cuIpcOpenMemHandle_v2(p, map.handle, 1)).filter(|&p| p != 0);
            self.ctx = prev;
            if per_thread || prev != 0 {
                self.base = open().unwrap_or(0);
                return_if!(per_thread, self.base != 0);
            }
            if self.base == 0 {
                self.ctx = 0;
                let preferred = preferred_device();
                let count = output(cuDeviceGetCount).unwrap_or(0).max(1);
                let rest = (0..count).filter(|&i| Some(i) != preferred);
                for (dev, ctx) in preferred.into_iter().chain(rest).filter_map(primary) {
                    if let Some(ptr) = (cuCtxSetCurrent(ctx) == 0).then(open).flatten() {
                        self.base = ptr;
                        self.ctx = ctx;
                        self.retained = dev + 1;
                        break;
                    }
                    cuCtxSetCurrent(prev);
                    cuDevicePrimaryCtxRelease_v2(dev);
                }
            }
            // A blocking default-stream copy can deadlock with an active kernel.
            if self.base != 0 {
                self.stream = output(|s| cuStreamCreate(s, 1)).unwrap_or_default();
            }
            cuCtxSetCurrent(prev);
        }
        self.stream != 0
    }

    // The runtime map lock serializes transfers, including lazy mapping setup.
    pub(super) unsafe fn transfer(&self, map: &Map, off: usize, host: Data, write: bool) -> bool {
        let len = map.stride;
        if !write && option_env!("NV_GDRCOPY") == Some("1") {
            let cfg = unsafe { &*bpftime_runtime::config_ptr() };
            let limit = cfg.gpu_gdrcopy_max_per_key_bytes;
            if cfg.enable_gpu_gdrcopy
                && (limit == 0 || len as u64 <= limit)
                && unsafe { (*self.mapping.get()).copy(map, self.base, off, host) }
            {
                return true;
            }
        }
        let addr = some_or_return!(self.base.checked_add(off as u64), false);
        let stream = (self.stream != 0).then_some(self.stream);
        let ok = unsafe {
            let context = self.push();
            return_if!(self.ctx != 0 && context.is_none(), false);
            copy(addr, host as u64, len, write, 4, stream) == 0
                && stream.is_none_or(|s| cuStreamSynchronize(s) == 0)
        };
        fence(if write { Release } else { Acquire });
        ok
    }
}

const BUSY: u64 = 1;
const CLOSING: u64 = 2;
pub(crate) const SLOTS: usize = 1 << 20;
struct Slot {
    token: AtomicU64,
    users: AtomicUsize,
    view: UnsafeCell<MaybeUninit<View>>,
}
// SAFETY: BUSY gives the initializer exclusive access. A published view owns
// one reference until release. Only the last reference can clear the view.
unsafe impl Sync for Slot {}
static VIEWS: [Slot; SLOTS] = [const {
    Slot {
        token: AtomicU64::new(0),
        users: AtomicUsize::new(0),
        view: UnsafeCell::new(MaybeUninit::uninit()),
    }
}; SLOTS];
impl Slot {
    // None means another generation owns this slot. Only the winner can
    // mutate the view, and the borrow ends before publication.
    fn initialize(&self, token: u64, init: impl FnOnce(&mut View) -> bool) -> Option<bool> {
        return_if!(token == 0 || token & (BUSY | CLOSING) != 0, Some(false));
        let busy = token | BUSY;
        self.token.compare_exchange(0, busy, AcqRel, Acquire).ok()?;
        // BUSY owns the storage until publication, including failed imports.
        let view = unsafe { (&mut *self.view.get()).write(View::default()) };
        let keep = init(view);
        self.users.store(1, Release);
        let publish = || self.token.compare_exchange(busy, token, Release, Relaxed);
        let published = keep && publish().is_ok();
        if !published {
            self.unpin();
        }
        Some(published)
    }

    fn unpin(&self) {
        if self.users.fetch_sub(1, AcqRel) == 1 {
            unsafe { (*self.view.get()).assume_init_drop() };
            self.token.store(0, Release);
        }
    }

    fn release(&self, token: u64) {
        return_if!(token == 0);
        let old = self.token.try_update(AcqRel, Acquire, |old| {
            (old == token || old == token | BUSY).then_some(old | CLOSING)
        });
        if old == Ok(token) {
            self.unpin();
        }
    }
}

pub(crate) fn allocate(map: &mut Map) -> bool {
    let token = map.token;
    let size = map.stride * map.entries;
    // A dup may keep an earlier allocation alive after its fd is reused.
    for i in 0..SLOTS {
        let index = (map.slot + i) % SLOTS;
        if let Some(ok) = VIEWS[index].initialize(token, |v| {
            map.slot = index;
            v.ctx = current().unwrap_or_default();
            let base = some_or_return!(output(|p| cuMemAlloc_v2(p, size)), false);
            v.base = base;
            // The allocation belongs to this view even if export fails.
            unsafe {
                cuMemsetD8_v2(base, 0, size) == 0 && cuIpcGetMemHandle(&mut map.handle, base) == 0
            }
        }) {
            return ok;
        }
    }
    false
}

impl Map {
    pub(super) fn release_view(&self, retire: bool) {
        return_if!(!self.device());
        if retire {
            self.retired.store(true, Release);
        }
        if let Some(s) = VIEWS.get(self.slot) {
            s.release(self.token)
        }
    }

    pub(super) fn view<T>(&self, import: bool, f: impl FnOnce(&View) -> T) -> Option<T> {
        let token = self.token;
        return_if!(token == 0 || token & (BUSY | CLOSING) != 0, None);
        let s = VIEWS.get(self.slot)?;
        let live = || {
            return_if!(!self.retired.load(Acquire), true);
            s.release(token);
            false
        };
        return_if!(!live(), None);
        let old = s.token.load(Acquire);
        if old != token {
            return_if!(!import || old & (BUSY | CLOSING) != 0, None);
            s.release(old);
            s.initialize(token, |v| v.import(self))?.then_some(())?;
        }
        // Pin before checking the generation again: close or reuse may have
        // raced the first load. Never resurrect a view whose last user left.
        s.users
            .try_update(Acquire, Relaxed, |n| (n != 0).then_some(n + 1))
            .ok()?;
        let _pin = OnDrop(|| s.unpin());
        return_if!(s.token.load(Acquire) != token, None);
        let result = f(unsafe { (*s.view.get()).assume_init_ref() });
        (live() && s.token.load(Acquire) == token).then_some(result)
    }
}
pub(crate) fn release_views() {
    for s in &VIEWS {
        s.release(s.token.load(Acquire) & !(BUSY | CLOSING));
    }
}

#[cfg(all(test, not(native)))]
#[test]
fn address_during_transfer_and_retirement() {
    let attr = test_map(bpftime_runtime::gpu::DEVICE, 8, 1, 1);
    let map = Map::new(7, 4, &attr).unwrap();
    let slot = &VIEWS[map.slot];
    let released = || slot.token.load(Acquire) == 0 && slot.users.load(Acquire) == 0;
    let publish = |v: &mut View| {
        v.base = 0x1000;
        true
    };
    assert!(slot.initialize(map.token, publish).unwrap());
    let address = || map.device_address(true);
    let result = map.view(false, |v| {
        std::thread::scope(|s| assert_eq!(s.spawn(address).join().unwrap(), 0x1000));
        map.release_view(true);
        assert_eq!(address(), 0);
        assert!(!released());
        assert_eq!(v.base, 0x1000);
    });
    assert_eq!(result, None);
    assert!(released());
}

// CUDA out parameters are meaningful only on success.
pub(crate) fn output<T: Default>(call: impl FnOnce(&mut T) -> i32) -> Option<T> {
    let mut value = T::default();
    (call(&mut value) == 0).then_some(value)
}

fn preferred_device() -> Option<i32> {
    let value = std::env::var("BPFTIME_CUDA_DEVICE").ok()?;
    value.parse().ok().filter(|&i| i >= 0)
}

fn primary(index: i32) -> Option<(i32, usize)> {
    let dev = output(|p| cuDeviceGet(p, index))?;
    output(|p| cuDevicePrimaryCtxRetain(p, dev)).map(|ctx| (dev, ctx))
}

fn current() -> Option<usize> {
    output(cuCtxGetCurrent)
}

pub(crate) fn ensure_context() {
    return_if!(current().is_some_and(|c| c != 0));
    return_if!(cuInit(0) != 0);
    if let Some((_, ctx)) = primary(preferred_device().unwrap_or(0)) {
        unsafe { cuCtxSetCurrent(ctx) };
    }
}

fn default_device() -> Option<i32> {
    (cuInit(0) == 0).then_some(())?;
    output(|p| cuDeviceGet(p, 0))
}

pub(crate) fn map_context() {
    static CTX: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
    let mut ctx = CTX.lock().unwrap();
    if *ctx == 0 {
        let create = |dev| output(|p| cuCtxCreate_v2(p, 0, dev));
        *ctx = default_device().and_then(create).unwrap_or_default();
    } else if current().is_some_and(|c| c != *ctx) {
        unsafe { cuCtxPushCurrent_v2(*ctx) };
    }
}

pub(crate) fn compute_capability() -> Option<i32> {
    let dev = output(cuCtxGetDevice).or_else(default_device)?;
    // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
    let attr = |id| output(|p| cuDeviceGetAttribute(p, id, dev));
    Some(10 * attr(75)? + attr(76)?)
}

pub(crate) fn device_pointer(host: Data) -> u64 {
    output(|p| cuMemHostGetDevicePointer_v2(p, host, 0)).unwrap_or(0)
}
