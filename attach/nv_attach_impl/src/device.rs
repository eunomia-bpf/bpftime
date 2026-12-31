#![forbid(unsafe_code)]
//! Process-local CUDA IPC and external kernel-map views.
//! Never carry a context, stream, or mapped fd across processes; the slab
//! stores only export handles, slots, and generations.
use crate::ffi::*;
use crate::maps::{Map, PER_THREAD};
use crate::ptx;
use bpftime_runtime::{return_if, some_or_return, with_config};
use core::mem::DropGuard;
use std::sync::atomic::{fence, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};

// Exported CUDA IPC handle bytes shared through the map slab.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct Handle(pub [[u8; 32]; 2]);

#[derive(Default)]
pub(crate) struct View {
    pub base: u64,
    buf: Option<CudaBuf>,
    ctx: Option<CudaCtx>,
    retained: i32,
    // Optional GDRCopy read path. Each device view owns its mapping exclusively,
    // lazily caching the BAR mapping attempt (None = unattempted, Some(None) = unavailable).
    mapping: Mutex<Option<Option<GdrRegion>>>,
}

// Tear down GDRCopy mapping, IPC/device allocation (with stream), and retained primary context.
impl Drop for View {
    fn drop(&mut self) {
        return_if!(cfg!(all(test, not(native))));
        // Only a successful push needs a pop; a failed push still allows teardown.
        let guard = self.ctx.and_then(CudaCtx::push);
        if let Ok(slot) = self.mapping.get_mut() {
            *slot = None;
        }
        self.buf = None;
        drop(guard);
        if self.retained != 0 {
            let _ = cuDevicePrimaryCtxRelease_v2(self.retained - 1);
        }
    }
}

impl View {
    // Open the slab's IPC handle on the caller's context or a retained primary context.
    fn import(map: &Map) -> Option<Self> {
        return_if!(cfg!(all(test, not(native))), None);
        let total = map.stride.checked_mul(map.entries)?;
        let per_thread = map.kind == PER_THREAD;
        return_if!(!per_thread && cuInit(0) != 0, None);
        let prev = CudaCtx::current();
        let _restore = DropGuard::new(prev, |prev| _ = CudaCtx::set(prev));
        let open = || CudaBuf::open_ipc(map.handle, total, !per_thread);
        let mut view = Self::default();
        view.ctx = prev;
        view.buf = (per_thread || prev.is_some()).then(open).flatten();
        if view.buf.is_none() && !per_thread {
            view.ctx = None;
            let pref = preferred_device();
            let mut count = 0;
            if cuDeviceGetCount(&mut count) != 0 || count < 1 {
                count = 1;
            }
            let rest = (0..count).filter(|&idx| Some(idx) != pref);
            for (dev, ctx) in pref.into_iter().chain(rest).filter_map(primary) {
                if let Some(buf) = CudaCtx::set(Some(ctx)).then(open).flatten() {
                    (view.buf, view.ctx, view.retained) = (Some(buf), Some(ctx), dev + 1);
                    break;
                }
                cuDevicePrimaryCtxRelease_v2(dev);
            }
        }
        view.base = view.buf.as_ref()?.base();
        Some(view)
    }

    // Copy one entry between GPU memory and a validated host slice, using GDRCopy when enabled.
    pub(crate) fn transfer(&self, off: usize, src: Option<&[u8]>, dst: &mut [u8]) -> bool {
        let buf = some_or_return!(self.buf.as_ref(), false);
        let gdr_ok = |cfg: &bpftime_runtime::RuntimeConfig| {
            let lim = cfg.gpu_gdrcopy_max_per_key_bytes;
            cfg.enable_gpu_gdrcopy && (lim == 0 || dst.len() as u64 <= lim)
        };
        let gdr = src.is_none() && option_env!("NV_GDRCOPY") == Some("1") && with_config(gdr_ok);
        if gdr {
            // Lazily pin and map `buf`, then copy `dst.len()` bytes from `off` into `dst`.
            let mut slot = crate::unpoison(self.mapping.lock());
            let reg = slot.get_or_insert_with(|| GdrRegion::open(buf));
            return_if!(
                reg.as_ref().is_some_and(|region| region.copy(off, dst)),
                true
            );
        }
        let _ctx = self.ctx.and_then(CudaCtx::push);
        return_if!(self.ctx.is_some() && _ctx.is_none(), false);
        let ok = buf.copy(off, src, dst);
        fence(if src.is_some() { Release } else { Acquire });
        ok
    }
}

pub(crate) const SLOTS: usize = 1 << 20;

// A zero discriminant keeps the unified descriptor table in zero-fill `.bss` (`NOBITS`).
#[derive(Default)]
#[repr(u8)]
enum SlotState {
    #[default]
    Empty,
    Busy(u64),
    Device(u64, Arc<View>),
    Kernel(u64, Arc<KernelMap>),
}

// Fixed per-slot `.bss` table indexed by `map.slot`: zero heap allocation and zero cross-map lock
// contention. Slot locks are always released before IPC import and CUDA copies.
static VIEWS: [Mutex<SlotState>; SLOTS] = [const { Mutex::new(SlotState::Empty) }; SLOTS];
static HIGH_SLOT: AtomicUsize = AtomicUsize::new(0);

// The allocation belongs to `view` so Drop frees it even if IPC export fails.
pub(crate) fn allocate(map: &mut Map) -> bool {
    let size = some_or_return!(map.stride.checked_mul(map.entries), false);
    return_if!(map.token == 0, false);
    // Export IPC handle and publish the creator view into the first free slot.
    let (buf, handle) = some_or_return!(CudaBuf::alloc(size), false);
    let mut view = View::default();
    (view.base, view.buf, view.ctx) = (buf.base(), Some(buf), CudaCtx::current());
    map.handle = handle;
    for step in 0..SLOTS {
        let slot = (map.slot + step) % SLOTS;
        let mut entry = crate::unpoison(VIEWS[slot].lock());
        if matches!(*entry, SlotState::Empty) {
            (map.slot, *entry) = (slot, SlotState::Device(map.token, Arc::new(view)));
            return {
                HIGH_SLOT.fetch_max(slot + 1, Release);
                true
            };
        }
    }
    false
}

// Insert `Busy` before releasing the slot lock so racing importers never open the same IPC handle
// twice. Never resurrect a view after concurrent retirement removes its token.
pub(crate) fn with_view<T>(map: &Map, import: bool, action: impl FnOnce(&View) -> T) -> Option<T> {
    let (token, slot) = (map.token, VIEWS.get(map.slot)?);
    return_if!(token == 0, None);
    let existing = match &mut *crate::unpoison(slot.lock()) {
        SlotState::Device(tok, view) if *tok == token => Some(Arc::clone(view)),
        SlotState::Busy(tok) if *tok == token => return None,
        _ if !import => return None,
        entry => {
            HIGH_SLOT.fetch_max(map.slot + 1, Release);
            {
                *entry = SlotState::Busy(token);
                None
            }
        }
    };
    let view = existing.or_else(|| {
        let fresh = View::import(map).map(Arc::new);
        let mut entry = crate::unpoison(slot.lock());
        let busy = matches!(*entry, SlotState::Busy(tok) if tok == token);
        return_if!(!busy, None);
        let next = |item: &Arc<View>| SlotState::Device(token, Arc::clone(item));
        *entry = fresh.as_ref().map_or(SlotState::Empty, next);
        fresh
    })?;
    let res = action(&view);
    matches!(*crate::unpoison(slot.lock()), SlotState::Device(tok, _) if tok == token)
        .then_some(res)
}

// Reuse an open kernel-map view for this generation or open a new fd/mmap handle.
pub(crate) fn with_kernel<T>(map: &Map, action: impl FnOnce(&KernelMap) -> T) -> Result<T, i32> {
    let (token, slot) = (map.token, VIEWS.get(map.slot).ok_or(-9)?);
    let view = match &mut *crate::unpoison(slot.lock()) {
        SlotState::Kernel(tok, view) if *tok == token => Arc::clone(view),
        entry => {
            let fresh = Arc::new(KernelMap::open(map.id, map.stride, map.entries)?);
            HIGH_SLOT.fetch_max(map.slot + 1, Release);
            {
                *entry = SlotState::Kernel(token, Arc::clone(&fresh));
                fresh
            }
        }
    };
    Ok(action(&view))
}

// Remove a slot entry only when its generation token matches; drop the view outside the lock.
pub(crate) fn release(slot: usize, token: u64) {
    let slot = some_or_return!(VIEWS.get(slot).filter(|_| token != 0));
    let mut entry = crate::unpoison(slot.lock());
    let tok = match *entry {
        SlotState::Busy(tok) | SlotState::Device(tok, _) | SlotState::Kernel(tok, _) => tok,
        SlotState::Empty => 0,
    };
    let old = (tok == token).then(|| std::mem::take(&mut *entry));
    drop((entry, old));
}

// Drain populated slots on SHM teardown before unmapping host memory without faulting unused pages.
pub(crate) fn release_views() {
    for slot in &VIEWS[..HIGH_SLOT.load(Acquire).min(SLOTS)] {
        drop(std::mem::take(&mut *crate::unpoison(slot.lock())));
    }
}

// Optional device index override when importing IPC handles without an active CUDA context.
fn preferred_device() -> Option<i32> {
    let raw = ptx::setting("BPFTIME_CUDA_DEVICE")?;
    raw.parse().ok().filter(|&id| id >= 0)
}
fn primary(index: i32) -> Option<(i32, CudaCtx)> {
    let dev = output(|out| cuDeviceGet(out, index))?;
    CudaCtx::open(dev, true).map(|ctx| (dev, ctx))
}
fn dev0() -> Option<i32> {
    (cuInit(0) == 0).then(|| output(|out| cuDeviceGet(out, 0)))?
}

// Lazily retain and bind the primary context of the preferred device when none is current.
pub(crate) fn ensure_context() {
    return_if!(CudaCtx::current().is_some() || cuInit(0) != 0);
    if let Some((_, ctx)) = primary(preferred_device().unwrap_or(0)) {
        CudaCtx::set(Some(ctx));
    }
}

// Keep a dedicated context for map allocations created before a user context exists.
pub(crate) fn map_context() {
    static CTX: Mutex<Option<CudaCtx>> = Mutex::new(None);
    let mut ctx = crate::unpoison(CTX.lock());
    *ctx = ctx.or_else(|| dev0().and_then(|dev| CudaCtx::open(dev, false)));
    if let Some(target) = ctx.filter(|&target| CudaCtx::current() != Some(target)) {
        std::mem::forget(target.push());
    }
}

// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR (75) and MINOR (76).
pub(crate) fn compute_capability() -> Option<i32> {
    let mut dev = 0;
    let dev = (cuCtxGetDevice(&mut dev) == 0)
        .then_some(dev)
        .or_else(dev0)?;
    let attr = |key| output(|out| cuDeviceGetAttribute(out, key, dev));
    Some(10 * attr(75)? + attr(76)?)
}

#[cfg(all(test, not(native)))]
pub(crate) use tests::{publish_test_view, view_released};

#[cfg(test)]
#[path = "tests/device.rs"]
mod tests;
