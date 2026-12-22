//! CUDA IPC state is process-local. The slab contains only the export handle,
//! slot and generation. Never carry a context or stream across processes.
use crate::gdr;
use std::cell::UnsafeCell;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering::*};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Handle(pub [u8; 64]);

extern "C" {
    pub fn cuInit(flags: u32) -> i32;
    pub fn cuDeviceGetCount(count: *mut i32) -> i32;
    pub fn cuDeviceGet(dev: *mut i32, index: i32) -> i32;
    pub fn cuDevicePrimaryCtxRetain(ctx: *mut usize, dev: i32) -> i32;
    pub fn cuDevicePrimaryCtxRelease_v2(dev: i32) -> i32;
    pub fn cuCtxGetCurrent(ctx: *mut usize) -> i32;
    pub fn cuCtxSetCurrent(ctx: usize) -> i32;
    pub fn cuCtxPushCurrent_v2(ctx: usize) -> i32;
    pub fn cuCtxPopCurrent_v2(ctx: *mut usize) -> i32;
    pub fn cuStreamCreate(stream: *mut usize, flags: u32) -> i32;
    pub fn cuStreamDestroy_v2(stream: usize) -> i32;
    pub fn cuStreamSynchronize(stream: usize) -> i32;
    pub fn cuMemAlloc_v2(ptr: *mut u64, size: usize) -> i32;
    pub fn cuMemFree_v2(ptr: u64) -> i32;
    pub fn cuMemsetD8_v2(ptr: u64, value: u8, len: usize) -> i32;
    pub fn cuIpcGetMemHandle(out: *mut Handle, ptr: u64) -> i32;
    pub fn cuIpcOpenMemHandle_v2(out: *mut u64, handle: Handle, flags: u32) -> i32;
    pub fn cuIpcCloseMemHandle(ptr: u64) -> i32;
    pub fn cuMemcpyDtoH_v2(dst: *mut u8, src: u64, len: usize) -> i32;
    pub fn cuMemcpyHtoD_v2(dst: u64, src: *const u8, len: usize) -> i32;
    pub fn cuMemcpyDtoHAsync_v2(dst: *mut u8, src: u64, len: usize, stream: usize) -> i32;
    pub fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const u8, len: usize, stream: usize) -> i32;
    pub fn cuMemHostGetDevicePointer_v2(out: *mut u64, host: *mut u8, flags: u32) -> i32;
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
    unsafe fn import(&mut self, handle: Handle, per_thread: bool) -> bool {
        if cfg!(all(test, not(native))) {
            unreachable!("unexpected device import");
        }
        self.imported = true;
        if !per_thread && cuInit(0) != 0 {
            return false;
        }
        let mut prev = 0;
        cuCtxGetCurrent(&mut prev);
        let open = |out: &mut u64| {
            let mut ptr = 0;
            if cuIpcOpenMemHandle_v2(&mut ptr, handle, 1) != 0 || ptr == 0 {
                return false;
            }
            *out = ptr;
            true
        };
        if per_thread {
            self.ctx = prev;
            return open(&mut self.base);
        }
        if prev != 0 && open(&mut self.base) {
            self.ctx = prev;
        } else {
            let preferred = std::env::var("BPFTIME_CUDA_DEVICE")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .filter(|&i| i >= 0);
            let mut count = 0;
            cuDeviceGetCount(&mut count);
            for index in preferred
                .into_iter()
                .chain((0..count.max(1)).filter(|&i| Some(i) != preferred))
            {
                let (mut ctx, mut dev) = (0, 0);
                if cuDeviceGet(&mut dev, index) != 0 || cuDevicePrimaryCtxRetain(&mut ctx, dev) != 0
                {
                    continue;
                }
                if cuCtxSetCurrent(ctx) == 0 && open(&mut self.base) {
                    self.ctx = ctx;
                    self.retained = dev + 1;
                    break;
                }
                cuCtxSetCurrent(prev);
                cuDevicePrimaryCtxRelease_v2(dev);
            }
        }
        // A blocking default-stream copy can deadlock with an active kernel.
        let ok = self.base != 0 && cuStreamCreate(&mut self.stream, 1) == 0 && self.stream != 0;
        cuCtxSetCurrent(prev);
        ok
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
    fn claim(&self, token: u64) -> bool {
        self.token
            .compare_exchange(0, token | BUSY, AcqRel, Acquire)
            .is_ok()
    }
    fn finish(&self, token: u64, keep: bool) -> bool {
        self.users.store(1, Release);
        if keep
            && self
                .token
                .compare_exchange(token | BUSY, token, Release, Relaxed)
                .is_ok()
        {
            return true;
        }
        self.unpin();
        false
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
pub unsafe fn allocate(slot: &mut usize, token: u64, size: usize, handle: &mut Handle) -> bool {
    // A dup may keep an earlier allocation alive after its fd is reused.
    for i in 0..SLOTS {
        let index = (*slot + i) % SLOTS;
        let s = &VIEWS[index];
        if !s.claim(token) {
            continue;
        }
        *slot = index;
        let v = &mut *s.view.get();
        cuCtxGetCurrent(&mut v.ctx);
        let ok = cuMemAlloc_v2(&mut v.base, size) == 0
            && cuMemsetD8_v2(v.base, 0, size) == 0
            && cuIpcGetMemHandle(handle, v.base) == 0;
        return s.finish(token, ok);
    }
    false
}
pub unsafe fn with_view<T>(
    slot: usize,
    token: u64,
    import: bool,
    handle: Handle,
    per_thread: bool,
    f: impl FnOnce(&View) -> T,
) -> Option<T> {
    let s = VIEWS.get(slot)?;
    let old = s.token.load(Acquire);
    if old != token {
        if !import || old & (BUSY | CLOSING) != 0 {
            return None;
        }
        if old != 0 {
            s.release(old);
        }
        if !s.claim(token) || !s.finish(token, (*s.view.get()).import(handle, per_thread)) {
            return None;
        }
    }
    // Pin before checking the generation again: close or reuse may have
    // raced the first load. Never resurrect a view whose last user left.
    s.users
        .try_update(Acquire, Relaxed, |n| (n != 0).then_some(n + 1))
        .ok()?;
    let result = (s.token.load(Acquire) == token).then(|| f(&*s.view.get()));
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
    assert!(s.claim(token));
    unsafe { (*s.view.get()).base = base };
    assert!(s.finish(token, true));
}

#[cfg(all(test, not(native)))]
pub fn view_released(slot: usize) -> bool {
    VIEWS[slot].token.load(Acquire) == 0 && VIEWS[slot].users.load(Acquire) == 0
}

extern "C" {
    fn cuCtxCreate_v2(ctx: *mut usize, flags: u32, dev: i32) -> i32;
}
pub unsafe fn ensure_context() {
    let (mut current, mut dev) = (0, 0);
    if cuCtxGetCurrent(&mut current) == 0 && current != 0 {
        return;
    }
    let index = std::env::var("BPFTIME_CUDA_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
        .max(0);
    if cuInit(0) == 0
        && cuDeviceGet(&mut dev, index) == 0
        && cuDevicePrimaryCtxRetain(&mut current, dev) == 0
    {
        cuCtxSetCurrent(current);
    }
}

pub unsafe fn map_context() {
    static CTX: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
    let mut ctx = CTX.lock().unwrap();
    let mut current = 0;
    if *ctx == 0 {
        let mut dev = 0;
        if cuInit(0) == 0 && cuDeviceGet(&mut dev, 0) == 0 {
            cuCtxCreate_v2(&mut *ctx, 0, dev);
        }
    } else if cuCtxGetCurrent(&mut current) == 0 && current != *ctx {
        cuCtxPushCurrent_v2(*ctx);
    }
}
