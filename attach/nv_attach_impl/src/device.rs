#![allow(unsafe_code)]
//! Process-local CUDA IPC and external kernel-map views.
//! Never carry a context, stream, or mapped fd across processes; the slab
//! stores only export handles, slots, and generations.
use crate::ffi::*;
use crate::maps::{atomic_write, Data, Map, PER_THREAD};
use crate::{gdr::Mapping, ptx, OnDrop};
use bpftime_attach_common::linux::{getpagesize, MappedRegion};
use bpftime_runtime::{return_if, some_or_return, sys, MapOp, MapResult};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{fence, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

// Exported CUDA IPC handle bytes shared through the map slab.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Handle(pub [u8; 64]);
impl Default for Handle {
    fn default() -> Self {
        Self([0; 64])
    }
}

/// # Safety
/// Both endpoints must remain live for `len` bytes through completion.
// Host copies fix direction; only DtoD swaps endpoints on read. `Some(0)` uses the default stream.
pub(crate) unsafe fn copy(dev: u64, h: u64, n: usize, w: bool, k: i32, s: Option<usize>) -> i32 {
    let (host, (dst, src)) = (h as *mut u8, if w { (dev, h) } else { (h, dev) });
    match (k, w, s) {
        (1 | 4, true, Some(s)) => unsafe { cuMemcpyHtoDAsync_v2(dev, host, n, s) },
        (1 | 4, true, None) => unsafe { cuMemcpyHtoD_v2(dev, host, n) },
        (2 | 4, false, Some(s)) => unsafe { cuMemcpyDtoHAsync_v2(host, dev, n, s) },
        (2 | 4, false, None) => unsafe { cuMemcpyDtoH_v2(host, dev, n) },
        (3, _, Some(s)) => unsafe { cuMemcpyDtoDAsync_v2(dst, src, n, s) },
        (3, _, None) => unsafe { cuMemcpyDtoD_v2(dst, src, n) },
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
    mapping: Mutex<Mapping>,
}

// Tear down GDRCopy mapping, stream, IPC/device allocation, and retained primary context in order.
impl Drop for View {
    fn drop(&mut self) {
        return_if!(cfg!(all(test, not(native))));
        let ctx = self.push();
        drop(std::mem::take(self.mapping.get_mut().unwrap()));
        if self.stream != 0 {
            unsafe { cuStreamDestroy_v2(self.stream) };
        }
        if self.base != 0 {
            let f = if self.imported {
                cuIpcCloseMemHandle
            } else {
                cuMemFree_v2
            };
            unsafe { f(self.base) };
        }
        drop(ctx);
        if self.retained != 0 {
            unsafe { cuDevicePrimaryCtxRelease_v2(self.retained - 1) };
        }
    }
}

impl View {
    // Only a successful push needs a pop; a failed push still allows teardown.
    fn push(&self) -> Option<impl Drop> {
        return_if!(
            self.ctx == 0 || unsafe { cuCtxPushCurrent_v2(self.ctx) } != 0,
            None
        );
        Some(OnDrop(|| _ = cuCtxPopCurrent_v2(&mut 0)))
    }

    // Open the slab's IPC handle on the caller's context or a retained primary context.
    fn import(&mut self, map: &Map) -> bool {
        return_if!(cfg!(all(test, not(native))), false);
        let per_thread = map.kind == PER_THREAD;
        self.imported = true;
        return_if!(!per_thread && cuInit(0) != 0, false);
        let prev = output_c(cuCtxGetCurrent).unwrap_or(0);
        let _restore = OnDrop(|| _ = unsafe { cuCtxSetCurrent(prev) });
        let open =
            || output(|p| unsafe { cuIpcOpenMemHandle_v2(p, map.handle, 1) }).filter(|&p| p != 0);
        self.ctx = prev;
        if per_thread || prev != 0 {
            self.base = open().unwrap_or(0);
            return_if!(per_thread, self.base != 0);
        }
        if self.base == 0 {
            self.ctx = 0;
            let pref = preferred_device();
            let count = output_c(cuDeviceGetCount).unwrap_or(0).max(1);
            let devs = pref
                .into_iter()
                .chain((0..count).filter(|&idx| Some(idx) != pref));
            for (dev, ctx) in devs.filter_map(primary) {
                if let Some(p) = (unsafe { cuCtxSetCurrent(ctx) } == 0).then(open).flatten() {
                    (self.base, self.ctx, self.retained) = (p, ctx, dev + 1);
                    break;
                }
                unsafe { cuDevicePrimaryCtxRelease_v2(dev) };
            }
        }
        return_if!(self.base == 0, false);
        // A blocking default-stream copy can deadlock with an active kernel.
        self.stream = output(|s| cuStreamCreate(s, 1)).unwrap_or(0);
        self.stream != 0
    }

    // Copy one entry between GPU memory and a validated host slice, using GDRCopy when enabled.
    pub(crate) fn transfer(
        &self,
        total: usize,
        off: usize,
        src: Option<&[u8]>,
        dst: &mut [u8],
    ) -> bool {
        let (host, len, write) = match src {
            Some(buf) => (buf.as_ptr() as u64, buf.len(), true),
            None => {
                if option_env!("NV_GDRCOPY") == Some("1") {
                    let mut gdr = self.mapping.lock().unwrap();
                    return_if!(gdr.copy(self.base, total, off, dst), true);
                }
                (dst.as_mut_ptr() as u64, dst.len(), false)
            }
        };
        return_if!(off.checked_add(len).is_none_or(|end| end > total), false);
        let addr = some_or_return!(self.base.checked_add(off as u64), false);
        let stream = (self.stream != 0).then_some(self.stream);
        let _ctx = self.push();
        return_if!(self.ctx != 0 && _ctx.is_none(), false);
        let ok = unsafe { copy(addr, host, len, write, 4, stream) } == 0
            && stream.is_none_or(|s| unsafe { cuStreamSynchronize(s) } == 0);
        fence(if write { Release } else { Acquire });
        ok
    }
}

pub(crate) struct KernelView {
    #[cfg_attr(all(test, not(native)), expect(dead_code))]
    fd: OwnedFd,
    region: Option<MappedRegion>,
    bytes: usize,
    registered: OnceLock<bool>,
}

// Unregister host mapping from CUDA before MappedRegion unmaps it so no stale device pointer survives.
impl Drop for KernelView {
    fn drop(&mut self) {
        #[cfg(any(not(test), native))]
        if let (Some(r), Some(true)) = (&self.region, self.registered.get()) {
            unsafe { cuMemHostUnregister(r.as_ptr() as usize) };
        }
    }
}

impl KernelView {
    // Own the newly opened fd before any fallible query; read-only fds fall back to syscalls.
    fn open(id: u32, size: usize, count: usize) -> Result<Self, i32> {
        let mut get_fd = [u64::from(id), 0];
        let raw_fd = unsafe { sys!(SYS_BPF, 14, get_fd.as_mut_ptr(), 16) } as i32;
        return_if!(raw_fd < 0, Err(raw_fd));
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut info = [0u32; 6];
        let mut attr = [
            u64::from(raw_fd as u32) | (24 << 32),
            info.as_mut_ptr() as u64,
        ];
        let rc = unsafe { sys!(SYS_BPF, 15, attr.as_mut_ptr(), 16) } as i32;
        return_if!(rc < 0, Err(rc));
        let ok = info[2] == 4 && info[3] as usize == size && info[4] as usize == count;
        return_if!(!ok, Err(-22));
        let align = size
            .checked_next_multiple_of(8)
            .and_then(|step| step.checked_mul(count))
            .ok_or(-7)?;
        let bytes = align
            .checked_next_multiple_of(getpagesize() as usize)
            .ok_or(-7)?;
        let region = unsafe { MappedRegion::map(0, bytes, 3, 1, fd.as_raw_fd()) };
        Ok(Self {
            fd,
            region,
            bytes,
            registered: OnceLock::new(),
        })
    }

    // Register the mapping once; failed registrations stop retrying without spinning.
    pub(crate) fn device_address(&self) -> u64 {
        let base = some_or_return!(self.region.as_ref(), 0).as_ptr() as usize;
        let ok = *self
            .registered
            .get_or_init(|| unsafe { cuMemHostRegister_v2(base, self.bytes, 3) == 0 });
        return_if!(!ok, 0);
        device_pointer(base as Data)
    }

    // Read or mutate one external kernel-map entry via mmap when mapped, or via bpf() syscalls.
    pub(crate) fn access<'a>(&self, dst: &'a [AtomicU8], idx: u32, op: MapOp<'_>) -> MapResult<'a> {
        let size = dst.len();
        if let Some(region) = &self.region {
            let off = (idx as usize).checked_mul(size).ok_or(-22)?;
            return_if!(off.checked_add(size).ok_or(-22)? > self.bytes, Err(-22));
            let ptr = region.as_ptr().wrapping_add(off);
            let slot = unsafe { std::slice::from_raw_parts(ptr.cast::<AtomicU8>(), size) };
            match op {
                MapOp::Update(Some(src), _) => {
                    atomic_write(slot, Some(src.get(..size).ok_or(-22)?))
                }
                MapOp::Delete => atomic_write(slot, None),
                _ => (),
            }
            return Ok(slot);
        }
        #[cfg(all(test, not(native)))]
        {
            let _ = (idx, op);
            Err(-95)
        }
        #[cfg(any(not(test), native))]
        {
            use MapOp::*;
            let (fd, key) = (self.fd.as_raw_fd(), (&raw const idx) as u64);
            let (cmd, val, fl) = match op {
                Lookup => (1, dst.as_ptr() as u64, 0),
                Update(Some(src), fl) if src.len() >= size => (2, src.as_ptr() as u64, fl),
                Delete => (3, 0, 0),
                _ => return Err(-22),
            };
            let mut attr = [u64::from(fd as u32), key, val, fl];
            let rc = unsafe { sys!(SYS_BPF, cmd, attr.as_mut_ptr(), 32) } as i32;
            (rc >= 0).then_some(dst).ok_or(i64::from(rc))
        }
    }
}

pub(crate) const SLOTS: usize = 1 << 20;

// A zero discriminant keeps the unified descriptor table in zero-fill `.bss` (`NOBITS`).
#[repr(u8)]
enum SlotState {
    Empty,
    Busy(u64),
    Device(u64, Arc<View>),
    Kernel(u64, Arc<KernelView>),
}

// Fixed per-slot `.bss` table indexed by `map.slot`: zero heap allocation and zero cross-map lock
// contention. Slot locks are always released before IPC import and CUDA copies.
static VIEWS: [Mutex<SlotState>; SLOTS] = [const { Mutex::new(SlotState::Empty) }; SLOTS];
static HIGH_SLOT: AtomicUsize = AtomicUsize::new(0);

// The allocation belongs to `view` so Drop frees it even if IPC export fails.
pub(crate) fn allocate(map: &mut Map) -> bool {
    let size = some_or_return!(map.stride.checked_mul(map.entries), false);
    let token = map.token;
    return_if!(token == 0, false);
    let mut view = View::default();
    view.ctx = output_c(cuCtxGetCurrent).unwrap_or(0);
    view.base = some_or_return!(output(|ptr| cuMemAlloc_v2(ptr, size)), false);
    return_if!(view.base == 0, false);
    let fail = unsafe { cuMemsetD8_v2(view.base, 0, size) } != 0
        || unsafe { cuIpcGetMemHandle(&mut map.handle, view.base) } != 0;
    return_if!(fail, false);
    for step in 0..SLOTS {
        let slot = (map.slot + step) % SLOTS;
        let mut entry = VIEWS[slot].lock().unwrap();
        if matches!(*entry, SlotState::Empty) {
            map.slot = slot;
            HIGH_SLOT.fetch_max(slot + 1, Release);
            *entry = SlotState::Device(token, Arc::new(view));
            return true;
        }
    }
    false
}

// Insert `Busy` before releasing the slot lock so racing importers never open the same IPC handle
// twice. Never resurrect a view after concurrent retirement removes its token.
pub(crate) fn with_view<T>(map: &Map, import: bool, action: impl FnOnce(&View) -> T) -> Option<T> {
    let (token, slot) = (map.token, VIEWS.get(map.slot)?);
    return_if!(token == 0, None);
    let existing = match &mut *slot.lock().unwrap() {
        SlotState::Device(t, v) if *t == token => Some(Arc::clone(v)),
        SlotState::Busy(t) if *t == token => return None,
        _ if !import => return None,
        entry => {
            HIGH_SLOT.fetch_max(map.slot + 1, Release);
            *entry = SlotState::Busy(token);
            None
        }
    };
    let view = existing.or_else(|| {
        let mut v = View::default();
        let ok = v.import(map);
        let mut entry = slot.lock().unwrap();
        return_if!(!matches!(*entry, SlotState::Busy(t) if t == token), None);
        let arc = ok.then(|| Arc::new(v));
        *entry = arc.as_ref().map_or(SlotState::Empty, |a| {
            SlotState::Device(token, Arc::clone(a))
        });
        arc
    })?;
    let result = action(&view);
    matches!(*slot.lock().unwrap(), SlotState::Device(t, _) if t == token).then_some(result)
}

// Reuse an open kernel-map view for this generation or open a new fd/mmap handle.
pub(crate) fn with_kernel<T>(map: &Map, action: impl FnOnce(&KernelView) -> T) -> Result<T, i32> {
    let (token, slot) = (map.token, VIEWS.get(map.slot).ok_or(-9)?);
    let view = match &mut *slot.lock().unwrap() {
        SlotState::Kernel(t, v) if *t == token => Arc::clone(v),
        entry => {
            let v = Arc::new(KernelView::open(map.id, map.stride, map.entries)?);
            HIGH_SLOT.fetch_max(map.slot + 1, Release);
            *entry = SlotState::Kernel(token, Arc::clone(&v));
            v
        }
    };
    Ok(action(&view))
}

// Remove a slot entry only when its generation token matches; drop the view outside the lock.
pub(crate) fn release(slot: usize, token: u64) {
    let slot = some_or_return!(VIEWS.get(slot).filter(|_| token != 0));
    let mut e = slot.lock().unwrap();
    let hit = matches!(*e, SlotState::Busy(t) | SlotState::Device(t, _) | SlotState::Kernel(t, _) if t == token);
    let old = hit.then(|| std::mem::replace(&mut *e, SlotState::Empty));
    drop((e, old));
}

// Drain populated slots on SHM teardown before unmapping host memory without faulting unused pages.
pub(crate) fn release_views() {
    for s in &VIEWS[..HIGH_SLOT.load(Acquire).min(SLOTS)] {
        let old = std::mem::replace(&mut *s.lock().unwrap(), SlotState::Empty);
        drop(old);
    }
}

fn preferred_device() -> Option<i32> {
    let s = ptx::setting("BPFTIME_CUDA_DEVICE")?;
    s.parse().ok().filter(|&id| id >= 0)
}
fn primary(index: i32) -> Option<(i32, usize)> {
    let dev = output(|o| cuDeviceGet(o, index))?;
    output(|c| cuDevicePrimaryCtxRetain(c, dev)).map(|c| (dev, c))
}
fn dev0() -> Option<i32> {
    (cuInit(0) == 0).then(|| output(|o| cuDeviceGet(o, 0)))?
}

// Lazily retain and bind the primary context of the preferred device when none is current.
pub(crate) fn ensure_context() {
    if output_c(cuCtxGetCurrent).unwrap_or(0) == 0 && cuInit(0) == 0 {
        if let Some((_, ctx)) = primary(preferred_device().unwrap_or(0)) {
            unsafe { cuCtxSetCurrent(ctx) };
        }
    }
}

// Keep a dedicated context for map allocations created before a user context exists.
pub(crate) fn map_context() {
    static CTX: Mutex<usize> = Mutex::new(0);
    let mut ctx = CTX.lock().unwrap();
    if *ctx == 0 {
        *ctx = dev0()
            .and_then(|d| output(|o| cuCtxCreate_v2(o, 0, d)))
            .unwrap_or(0);
    } else if output_c(cuCtxGetCurrent).is_some_and(|cur| cur != *ctx) {
        unsafe { cuCtxPushCurrent_v2(*ctx) };
    }
}

// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR (75) and MINOR (76).
pub(crate) fn compute_capability() -> Option<i32> {
    let dev = output_c(cuCtxGetDevice).or_else(dev0)?;
    let attr = |k| output(|o| cuDeviceGetAttribute(o, k, dev));
    Some(10 * attr(75)? + attr(76)?)
}

// Address translation only; does not read or write host bytes.
pub(crate) fn device_pointer(host: Data) -> u64 {
    output(|o| unsafe { cuMemHostGetDevicePointer_v2(o, host, 0) }).unwrap_or(0)
}

#[cfg(all(test, not(native)))]
pub(crate) use tests::{publish_test_view, view_released};

#[cfg(test)]
#[path = "tests/device.rs"]
mod tests;
