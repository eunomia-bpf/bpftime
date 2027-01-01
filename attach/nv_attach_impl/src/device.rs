#![forbid(unsafe_code)]
//! Process-local CUDA IPC and external kernel-map views.
//! Never carry a context, stream, or mapped fd across processes; the slab
//! stores only export handles, slots, and generations.
use crate::ffi::*;
use crate::maps::{Map, PER_THREAD};
use bpftime_runtime::{return_if, some_or_return, with_config, BoundedLock, BoundedOnce};
use core::mem::DropGuard;
use core::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering::*};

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
    mapping: BoundedOnce<Option<GdrRegion>>,
}

// Tear down GDRCopy mapping, IPC/device allocation (with stream), and retained primary context.
impl Drop for View {
    fn drop(&mut self) {
        return_if!(cfg!(all(test, not(native))));
        // Only a successful push needs a pop; a failed push still allows teardown.
        let guard = self.ctx.and_then(CudaCtx::push);
        self.mapping.take();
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
            let reg = self.mapping.get_or_init(|| GdrRegion::open(buf));
            let ok = reg
                .and_then(Option::as_ref)
                .is_some_and(|r| r.copy(off, dst));
            return_if!(ok, true);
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
    Device(u64, Shared<View>),
    Kernel(u64, Shared<KernelMap>),
}

// Fixed per-slot `.bss` tables indexed by `map.slot`: zero heap allocation and zero cross-map
// lock contention. `STATES` encodes 0 = empty/retired, `token | 1` = importing, `token` = live.
static VIEWS: [BoundedLock<SlotState>; SLOTS] =
    [const { BoundedLock::new(SlotState::Empty) }; SLOTS];
static STATES: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static HIGH_SLOT: AtomicUsize = AtomicUsize::new(0);

// The allocation belongs to `view` so Drop frees it even if IPC export fails.
pub(crate) fn allocate(map: &mut Map) -> bool {
    let size = some_or_return!(map.stride.checked_mul(map.entries), false);
    return_if!(map.token == 0 || map.token & 1 != 0, false);
    // Export IPC handle and publish the creator view into the first free slot.
    let (buf, handle) = some_or_return!(CudaBuf::alloc(size), false);
    let mut view = View::default();
    (view.base, view.buf, view.ctx) = (buf.base(), Some(buf), CudaCtx::current());
    map.handle = handle;
    let mut pending = Some(view);
    for step in 0..SLOTS {
        let slot = (map.slot + step) % SLOTS;
        let (Some(slot_lock), Some(state)) = (VIEWS.get(slot), STATES.get(slot)) else {
            continue;
        };
        let placed = slot_lock.try_lock(|entry| {
            return_if!(
                !matches!(*entry, SlotState::Empty) || state.load(Acquire) != 0,
                false
            );
            let owned = some_or_return!(pending.take(), false);
            let shared = some_or_return!(Shared::try_new(owned), false);
            (map.slot, *entry) = (slot, SlotState::Device(map.token, shared));
            state.store(map.token, Release);
            HIGH_SLOT.fetch_max(slot + 1, Release);
            true
        });
        return_if!(placed == Some(true), true);
    }
    false
}

// Claim `token | 1` before releasing the slot lock so racing importers never open the same IPC
// handle twice, and roll it back lock-free on any error or lock timeout.
pub(crate) fn with_view<T>(map: &Map, import: bool, action: impl FnOnce(&View) -> T) -> Option<T> {
    let (token, slot, state) = (map.token, VIEWS.get(map.slot)?, STATES.get(map.slot)?);
    return_if!(token == 0 || token & 1 != 0, None);
    let imp = token | 1;
    let existing = slot.try_read(|entry| match entry {
        SlotState::Device(tok, view) if *tok == token => {
            (state.load(Acquire) == token).then(|| Some(view.clone()))
        }
        _ if !import => None,
        _ => {
            let cur = state.load(Acquire);
            return_if!(cur & 1 != 0 || cur == token, None);
            state.compare_exchange(cur, imp, AcqRel, Acquire).ok()?;
            HIGH_SLOT.fetch_max(map.slot + 1, Release);
            Some(None)
        }
    })??;
    let view = existing.or_else(|| {
        let _clear = DropGuard::new(state, |cell| {
            let _ = cell.compare_exchange(imp, 0, Release, Relaxed);
        });
        let fresh = View::import(map).and_then(Shared::try_new)?;
        // Never resurrect a view after concurrent release() clears the in-flight claim.
        slot.try_lock(|entry| {
            state.compare_exchange(imp, token, AcqRel, Acquire).ok()?;
            *entry = SlotState::Device(token, fresh.clone());
            Some(())
        })??;
        Some(fresh)
    })?;
    let res = action(&view);
    (state.load(Acquire) == token).then_some(res)
}

// Reuse an open kernel-map view for this generation or open a new fd/mmap handle.
pub(crate) fn with_kernel<T>(map: &Map, action: impl FnOnce(&KernelMap) -> T) -> Result<T, i32> {
    let token = map.token;
    let slot = VIEWS.get(map.slot).ok_or(-9)?;
    let state = STATES.get(map.slot).ok_or(-9)?;
    let view = slot
        .try_lock(|entry| match entry {
            SlotState::Kernel(tok, view) if *tok == token => Ok::<_, i32>(view.clone()),
            _ => {
                let kernel = KernelMap::open(map.id, map.stride, map.entries)?;
                let fresh = Shared::try_new(kernel).ok_or(-12)?;
                state.store(0, Release);
                HIGH_SLOT.fetch_max(map.slot + 1, Release);
                *entry = SlotState::Kernel(token, fresh.clone());
                Ok(fresh)
            }
        })
        .ok_or(-16)??;
    Ok(action(&view))
}
// Remove a slot entry only when its generation token matches; drop the view outside the lock.
pub(crate) fn release(slot: usize, token: u64) {
    let slot_lock = some_or_return!(VIEWS.get(slot).filter(|_| token != 0 && token & 1 == 0));
    let state = some_or_return!(STATES.get(slot));
    let _ = state.compare_exchange(token | 1, 0, AcqRel, Relaxed);
    let _ = state.compare_exchange(token, 0, AcqRel, Relaxed);
    let old = slot_lock.try_lock(|entry| {
        let tok = match *entry {
            SlotState::Device(tok, _) | SlotState::Kernel(tok, _) => tok,
            SlotState::Empty => 0,
        };
        (tok == token).then(|| core::mem::take(entry))
    });
    drop(old);
}

// Drain populated slots on SHM teardown before unmapping host memory without faulting unused pages.
pub(crate) fn release_views() {
    for (state, slot) in STATES
        .iter()
        .zip(VIEWS.iter())
        .take(HIGH_SLOT.load(Acquire))
    {
        state.store(0, Release);
        drop(slot.try_lock(core::mem::take));
    }
}

// Optional device index override when importing IPC handles without an active CUDA context.
fn preferred_device() -> Option<i32> {
    bpftime_runtime::env(c"BPFTIME_CUDA_DEVICE", |value| {
        let raw = value?;
        core::str::from_utf8(raw)
            .ok()?
            .parse::<i32>()
            .ok()
            .filter(|&id| id >= 0)
    })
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
    static CTX: BoundedOnce<CudaCtx> = BoundedOnce::new();
    let open = || dev0().and_then(|dev| CudaCtx::open(dev, false));
    let target = *some_or_return!(CTX.get_or_try_init(open));
    if CudaCtx::current() != Some(target) {
        core::mem::forget(target.push());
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
