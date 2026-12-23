#![allow(unsafe_code)]
//! CUDA IPC state is process-local. The slab contains only the export handle,
//! slot and generation. Never carry a context or stream across processes.
use crate::{gdr, maps::Data, OnDrop};
use bpftime_runtime::{return_if, some_or_return};
use std::cell::UnsafeCell;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering::*};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Handle(pub [u8; 64]);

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
    fn cuMemcpyDtoH_v2(dst: *mut u8, src: u64, len: usize) -> i32;
    pub fn cuMemcpyHtoD_v2(dst: u64, src: *const u8, len: usize) -> i32;
    fn cuMemcpyDtoHAsync_v2(dst: *mut u8, src: u64, len: usize, stream: usize) -> i32;
    fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const u8, len: usize, stream: usize) -> i32;
    // Address translation only. This query does not access the host bytes.
    safe fn cuMemHostGetDevicePointer_v2(out: &mut u64, host: *mut u8, flags: u32) -> i32;
}

// A map or symbol copy always has a device endpoint. Some(0) still
// requests the asynchronous entry point on the default stream.
pub unsafe fn copy(
    device: u64,
    other: u64,
    n: usize,
    write: bool,
    kind: i32,
    stream: Option<usize>,
) -> i32 {
    let (dst, src) = match write {
        true => (device, other),
        false => (other, device),
    };
    // The caller supplies live endpoints of the indicated kind through completion.
    unsafe {
        match (kind, write, stream) {
            (3, _, Some(s)) => cuMemcpyDtoDAsync_v2(dst, src, n, s),
            (3, _, None) => cuMemcpyDtoD_v2(dst, src, n),
            (1 | 4, true, Some(s)) => cuMemcpyHtoDAsync_v2(dst, src as _, n, s),
            (1 | 4, true, None) => cuMemcpyHtoD_v2(dst, src as _, n),
            (2 | 4, false, Some(s)) => cuMemcpyDtoHAsync_v2(dst as _, src, n, s),
            (2 | 4, false, None) => cuMemcpyDtoH_v2(dst as _, src, n),
            _ => 999,
        }
    }
}

#[derive(Default)]
pub struct View {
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
            if self.base != 0 {
                if self.imported {
                    cuIpcCloseMemHandle(self.base);
                } else {
                    cuMemFree_v2(self.base);
                }
            }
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

    fn import(&mut self, handle: Handle, per_thread: bool) -> bool {
        if cfg!(all(test, not(native))) {
            unreachable!("unexpected device import");
        }
        self.imported = true;
        return_if!(!per_thread && cuInit(0) != 0, false);
        let prev = current().unwrap_or_default();
        // Only try retained contexts and the caller's current context.
        // Restore the previous context before returning to the caller.
        unsafe {
            let open = || output(|p| cuIpcOpenMemHandle_v2(p, handle, 1)).filter(|&p| p != 0);
            if per_thread {
                self.ctx = prev;
                self.base = open().unwrap_or(0);
                return self.base != 0;
            }
            if let Some(ptr) = (prev != 0).then(open).flatten() {
                self.base = ptr;
                self.ctx = prev;
            } else {
                let preferred = preferred_device();
                let count = output(|p| cuDeviceGetCount(p)).unwrap_or(0).max(1);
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
    pub unsafe fn transfer(
        &self,
        offset: usize,
        len: usize,
        host: Data,
        write: bool,
        total: usize,
        gdr_limit: u64,
    ) -> bool {
        if !write
            && gdr_limit != 0
            && len as u64 <= gdr_limit
            && unsafe { (*self.mapping.get()).copy(self.base, total, offset, host, len) }
        {
            return true;
        }
        let addr = some_or_return!(self.base.checked_add(offset as u64), false);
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
pub const SLOTS: usize = 1 << 20;
struct Slot {
    token: AtomicU64,
    users: AtomicUsize,
    view: UnsafeCell<View>,
}
// SAFETY: BUSY gives the initializer exclusive access. A published view owns
// one reference until release. Only the last reference can clear the view.
unsafe impl Sync for Slot {}
static VIEWS: [Slot; SLOTS] = [const {
    Slot {
        token: AtomicU64::new(0),
        users: AtomicUsize::new(0),
        view: UnsafeCell::new(View {
            base: 0,
            ctx: 0,
            stream: 0,
            retained: 0,
            imported: false,
            mapping: UnsafeCell::new(gdr::Mapping::EMPTY),
        }),
    }
}; SLOTS];
impl Slot {
    // None means another generation owns this slot. Only the winner can
    // mutate the view, and the borrow ends before publication.
    fn initialize(&self, token: u64, init: impl FnOnce(&mut View) -> bool) -> Option<bool> {
        self.token
            .compare_exchange(0, token | BUSY, AcqRel, Acquire)
            .ok()?;
        let keep = init(unsafe { &mut *self.view.get() });
        self.users.store(1, Release);
        let busy = token | BUSY;
        let publish = || self.token.compare_exchange(busy, token, Release, Relaxed);
        let published = keep && publish().is_ok();
        if !published {
            self.unpin();
        }
        Some(published)
    }
    fn unpin(&self) {
        if self.users.fetch_sub(1, AcqRel) == 1 {
            unsafe { *self.view.get() = View::default() };
            self.token.store(0, Release);
        }
    }
    fn release(&self, token: u64) {
        let old = self.token.try_update(AcqRel, Acquire, |old| {
            (old == token || old == token | BUSY).then_some(old | CLOSING)
        });
        if old == Ok(token) {
            self.unpin();
        }
    }
}
pub fn allocate(slot: &mut usize, token: u64, size: usize, handle: &mut Handle) -> bool {
    return_if!(token == 0 || token & (BUSY | CLOSING) != 0, false);
    // A dup may keep an earlier allocation alive after its fd is reused.
    for i in 0..SLOTS {
        let index = (*slot + i) % SLOTS;
        if let Some(ok) = VIEWS[index].initialize(token, |v| {
            *slot = index;
            v.ctx = current().unwrap_or_default();
            let base = some_or_return!(output(|p| cuMemAlloc_v2(p, size)), false);
            v.base = base;
            // The allocation belongs to this view even if export fails.
            unsafe { cuMemsetD8_v2(base, 0, size) == 0 && cuIpcGetMemHandle(handle, base) == 0 }
        }) {
            return ok;
        }
    }
    false
}
pub fn with_view<T>(
    slot: usize,
    token: u64,
    import: bool,
    handle: Handle,
    per_thread: bool,
    f: impl FnOnce(&View) -> T,
) -> Option<T> {
    return_if!(token == 0 || token & (BUSY | CLOSING) != 0, None);
    let s = VIEWS.get(slot)?;
    let old = s.token.load(Acquire);
    if old != token {
        return_if!(!import || old & (BUSY | CLOSING) != 0, None);
        if old != 0 {
            s.release(old);
        }
        s.initialize(token, |v| v.import(handle, per_thread))?
            .then_some(())?;
    }
    // Pin before checking the generation again: close or reuse may have
    // raced the first load. Never resurrect a view whose last user left.
    s.users
        .try_update(Acquire, Relaxed, |n| (n != 0).then_some(n + 1))
        .ok()?;
    let _pin = OnDrop(|| s.unpin());
    return_if!(s.token.load(Acquire) != token, None);
    let result = f(unsafe { &*s.view.get() });
    (s.token.load(Acquire) == token).then_some(result)
}
pub fn release(slot: usize, token: u64) {
    if let Some(s) = VIEWS.get(slot) {
        s.release(token)
    }
}
pub fn release_views() {
    for s in &VIEWS {
        let token = s.token.load(Acquire) & !(BUSY | CLOSING);
        if token != 0 {
            s.release(token)
        }
    }
}

#[cfg(all(test, not(native)))]
pub fn publish_test_view(slot: usize, token: u64, base: u64) {
    let s = &VIEWS[slot];
    assert!(s
        .initialize(token, |v| {
            v.base = base;
            true
        })
        .unwrap());
}

#[cfg(all(test, not(native)))]
pub fn view_released(slot: usize) -> bool {
    VIEWS[slot].token.load(Acquire) == 0 && VIEWS[slot].users.load(Acquire) == 0
}

// CUDA out parameters are meaningful only on success.
pub fn output<T: Default>(call: impl FnOnce(&mut T) -> i32) -> Option<T> {
    let mut value = T::default();
    (call(&mut value) == 0).then_some(value)
}

fn preferred_device() -> Option<i32> {
    let value = std::env::var("BPFTIME_CUDA_DEVICE").ok()?;
    value.parse().ok().filter(|&i| i >= 0)
}
fn primary(index: i32) -> Option<(i32, usize)> {
    let dev = output(|p| cuDeviceGet(p, index))?;
    let ctx = output(|p| cuDevicePrimaryCtxRetain(p, dev))?;
    Some((dev, ctx))
}
fn current() -> Option<usize> {
    output(|p| cuCtxGetCurrent(p))
}
pub fn ensure_context() {
    return_if!(current().is_some_and(|c| c != 0));
    let index = preferred_device().unwrap_or(0);
    return_if!(cuInit(0) != 0);
    if let Some((_, ctx)) = primary(index) {
        unsafe { cuCtxSetCurrent(ctx) };
    }
}

fn default_device() -> Option<i32> {
    (cuInit(0) == 0).then_some(())?;
    output(|p| cuDeviceGet(p, 0))
}
pub fn map_context() {
    static CTX: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
    let mut ctx = CTX.lock().unwrap();
    if *ctx == 0 {
        if let Some(dev) = default_device() {
            *ctx = output(|p| cuCtxCreate_v2(p, 0, dev)).unwrap_or_default();
        }
    } else if current().is_some_and(|c| c != *ctx) {
        unsafe { cuCtxPushCurrent_v2(*ctx) };
    }
}

pub fn compute_capability() -> Option<i32> {
    let dev = output(|p| cuCtxGetDevice(p)).or_else(default_device)?;
    // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
    let attr = |id| output(|p| cuDeviceGetAttribute(p, id, dev));
    Some(10 * attr(75)? + attr(76)?)
}

pub fn device_pointer(host: *mut u8) -> u64 {
    output(|p| cuMemHostGetDevicePointer_v2(p, host, 0)).unwrap_or(0)
}
