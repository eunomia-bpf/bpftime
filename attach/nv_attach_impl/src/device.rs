//! CUDA IPC state is process-local. The slab contains only the export handle,
//! slot and generation. Never carry a context or stream across processes.
use crate::gdr;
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
    pub fn cuCtxPushCurrent_v2(ctx: usize) -> i32;
    pub fn cuCtxPopCurrent_v2(ctx: &mut usize) -> i32;
    safe fn cuStreamCreate(stream: &mut usize, flags: u32) -> i32;
    pub fn cuStreamDestroy_v2(stream: usize) -> i32;
    pub fn cuStreamSynchronize(stream: usize) -> i32;
    safe fn cuMemAlloc_v2(ptr: &mut u64, size: usize) -> i32;
    pub fn cuMemFree_v2(ptr: u64) -> i32;
    pub fn cuMemsetD8_v2(ptr: u64, value: u8, len: usize) -> i32;
    pub fn cuIpcGetMemHandle(out: &mut Handle, ptr: u64) -> i32;
    pub fn cuIpcOpenMemHandle_v2(out: &mut u64, handle: Handle, flags: u32) -> i32;
    pub fn cuIpcCloseMemHandle(ptr: u64) -> i32;
    pub fn cuMemcpyDtoH_v2(dst: *mut u8, src: u64, len: usize) -> i32;
    pub fn cuMemcpyHtoD_v2(dst: u64, src: *const u8, len: usize) -> i32;
    pub fn cuMemcpyDtoHAsync_v2(dst: *mut u8, src: u64, len: usize, stream: usize) -> i32;
    pub fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const u8, len: usize, stream: usize) -> i32;
    // Address translation only. This query does not access the host bytes.
    safe fn cuMemHostGetDevicePointer_v2(out: &mut u64, host: *mut u8, flags: u32) -> i32;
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
        if cfg!(all(test, not(native))) {
            return;
        }
        unsafe {
            let pushed = self.ctx != 0 && cuCtxPushCurrent_v2(self.ctx) == 0;
            self.mapping.get_mut().clear();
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
            if pushed {
                cuCtxPopCurrent_v2(&mut self.ctx);
            }
            if self.retained != 0 {
                cuDevicePrimaryCtxRelease_v2(self.retained - 1);
            }
        }
    }
}

impl View {
    fn import(&mut self, handle: Handle, per_thread: bool) -> bool {
        if cfg!(all(test, not(native))) {
            unreachable!("unexpected device import");
        }
        self.imported = true;
        if !per_thread && cuInit(0) != 0 {
            return false;
        }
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
                for index in preferred
                    .into_iter()
                    .chain((0..count).filter(|&i| Some(i) != preferred))
                {
                    let Some((dev, ctx)) = primary(index) else {
                        continue;
                    };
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
        host: *mut u8,
        write: bool,
        total: usize,
        gdr_limit: u64,
    ) -> bool {
        if !write
            && gdr_limit != 0
            && len as u64 <= gdr_limit
            && (*self.mapping.get()).copy(self.base, total, offset, host, len)
        {
            return true;
        }
        let Some(addr) = self.base.checked_add(offset as u64) else {
            return false;
        };
        if self.ctx != 0 && cuCtxPushCurrent_v2(self.ctx) != 0 {
            return false;
        }
        let rc = match (write, self.stream) {
            (true, 0) => cuMemcpyHtoD_v2(addr, host, len),
            (false, 0) => cuMemcpyDtoH_v2(host, addr, len),
            (true, s) => cuMemcpyHtoDAsync_v2(addr, host, len, s),
            (false, s) => cuMemcpyDtoHAsync_v2(host, addr, len, s),
        };
        let ok = rc == 0 && (self.stream == 0 || cuStreamSynchronize(self.stream) == 0);
        if self.ctx != 0 {
            let mut previous = 0;
            cuCtxPopCurrent_v2(&mut previous);
        }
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
        if keep
            && self
                .token
                .compare_exchange(token | BUSY, token, Release, Relaxed)
                .is_ok()
        {
            return Some(true);
        }
        self.unpin();
        Some(false)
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
    if token == 0 || token & (BUSY | CLOSING) != 0 {
        return false;
    }
    // A dup may keep an earlier allocation alive after its fd is reused.
    for i in 0..SLOTS {
        let index = (*slot + i) % SLOTS;
        if let Some(ok) = VIEWS[index].initialize(token, |v| {
            *slot = index;
            v.ctx = current().unwrap_or_default();
            let Some(base) = output(|p| cuMemAlloc_v2(p, size)) else {
                return false;
            };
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
    if token == 0 || token & (BUSY | CLOSING) != 0 {
        return None;
    }
    let s = VIEWS.get(slot)?;
    let old = s.token.load(Acquire);
    if old != token {
        if !import || old & (BUSY | CLOSING) != 0 {
            return None;
        }
        if old != 0 {
            s.release(old);
        }
        if !s.initialize(token, |v| v.import(handle, per_thread))? {
            return None;
        }
    }
    // Pin before checking the generation again: close or reuse may have
    // raced the first load. Never resurrect a view whose last user left.
    s.users
        .try_update(Acquire, Relaxed, |n| (n != 0).then_some(n + 1))
        .ok()?;
    let result = (s.token.load(Acquire) == token).then(|| f(unsafe { &*s.view.get() }));
    let live = s.token.load(Acquire) == token;
    s.unpin();
    result.filter(|_| live)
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

#[forbid(unsafe_code)]
fn preferred_device() -> Option<i32> {
    let value = std::env::var("BPFTIME_CUDA_DEVICE").ok()?;
    value.parse().ok().filter(|&i| i >= 0)
}
#[forbid(unsafe_code)]
fn primary(index: i32) -> Option<(i32, usize)> {
    let dev = output(|p| cuDeviceGet(p, index))?;
    let ctx = output(|p| cuDevicePrimaryCtxRetain(p, dev))?;
    Some((dev, ctx))
}
fn current() -> Option<usize> {
    output(|p| cuCtxGetCurrent(p))
}
pub fn ensure_context() {
    if current().is_some_and(|c| c != 0) {
        return;
    }
    let index = preferred_device().unwrap_or(0);
    if cuInit(0) == 0 {
        if let Some((_, ctx)) = primary(index) {
            unsafe { cuCtxSetCurrent(ctx) };
        }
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

#[forbid(unsafe_code)]
pub fn compute_capability() -> Option<i32> {
    let dev = output(|p| cuCtxGetDevice(p)).or_else(default_device)?;
    // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
    let attr = |id| output(|p| cuDeviceGetAttribute(p, id, dev));
    Some(10 * attr(75)? + attr(76)?)
}

pub fn device_pointer(host: *mut u8) -> u64 {
    output(|p| cuMemHostGetDevicePointer_v2(p, host, 0)).unwrap_or(0)
}
