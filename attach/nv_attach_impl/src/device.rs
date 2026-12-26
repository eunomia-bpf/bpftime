#![allow(unsafe_code)]
//! Process-local CUDA IPC and external kernel-map views.
//! Never carry a context, stream, or mapped fd across processes; the slab
//! stores only export handles, slots, and generations.
pub(crate) use crate::ffi::Buf;
use crate::ffi::*;
#[cfg(all(test, native))]
pub(crate) use crate::ffi::{
    cuCtxSetCurrent, cuDevicePrimaryCtxRelease_v2, cuDevicePrimaryCtxRetain, cuInit, mmap,
};
use crate::gdr::Mapping;
use crate::maps::{Data, Map, Op, PER_THREAD};
use crate::OnDrop;
use bpftime_runtime::{config_ptr, return_if, some_or_return};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::null_mut;
use std::sync::atomic::{fence, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};

// CUDA out parameters are meaningful only when the driver returns CUDA_SUCCESS (0).
pub(crate) fn output<T: Default>(query: impl FnOnce(&mut T) -> i32) -> Option<T> {
    let mut value = T::default();
    (query(&mut value) == 0).then_some(value)
}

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
pub(crate) unsafe fn copy(
    device: u64,
    other: u64,
    len: usize,
    write: bool,
    kind: i32,
    stream: Option<usize>,
) -> i32 {
    let host = other as *mut u8;
    let (dst, src) = if write {
        (device, other)
    } else {
        (other, device)
    };
    match (kind, write, stream) {
        (1 | 4, true, Some(stream)) => unsafe { cuMemcpyHtoDAsync_v2(device, host, len, stream) },
        (1 | 4, true, None) => unsafe { cuMemcpyHtoD_v2(device, host, len) },
        (2 | 4, false, Some(stream)) => unsafe { cuMemcpyDtoHAsync_v2(host, device, len, stream) },
        (2 | 4, false, None) => unsafe { cuMemcpyDtoH_v2(host, device, len) },
        (3, _, Some(stream)) => unsafe { cuMemcpyDtoDAsync_v2(dst, src, len, stream) },
        (3, _, None) => unsafe { cuMemcpyDtoD_v2(dst, src, len) },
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
            if self.imported {
                unsafe { cuIpcCloseMemHandle(self.base) };
            } else {
                unsafe { cuMemFree_v2(self.base) };
            }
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
        Some(OnDrop(|| {
            cuCtxPopCurrent_v2(&mut 0);
        }))
    }

    // Open the slab's IPC handle on the caller's context or a retained primary context.
    fn import(&mut self, map: &Map) -> bool {
        if cfg!(all(test, not(native))) {
            unreachable!("unexpected device import");
        }
        let per_thread = map.kind == PER_THREAD;
        self.imported = true;
        return_if!(!per_thread && cuInit(0) != 0, false);
        let prev = output(cuCtxGetCurrent).unwrap_or_default();
        let _restore = OnDrop(|| {
            unsafe { cuCtxSetCurrent(prev) };
        });
        let open = || {
            output(|ptr| unsafe { cuIpcOpenMemHandle_v2(ptr, map.handle, 1) }).filter(|&p| p != 0)
        };
        self.ctx = prev;
        if per_thread || prev != 0 {
            self.base = open().unwrap_or(0);
            return_if!(per_thread, self.base != 0);
        }
        if self.base == 0 {
            self.ctx = 0;
            let preferred = preferred_device();
            let count = output(cuDeviceGetCount).unwrap_or(0).max(1);
            let devices = preferred
                .into_iter()
                .chain((0..count).filter(|&i| Some(i) != preferred));
            for (device, ctx) in devices.filter_map(primary) {
                if let Some(ptr) = (unsafe { cuCtxSetCurrent(ctx) } == 0).then(open).flatten() {
                    (self.base, self.ctx, self.retained) = (ptr, ctx, device + 1);
                    break;
                }
                unsafe { cuCtxSetCurrent(prev) };
                unsafe { cuDevicePrimaryCtxRelease_v2(device) };
            }
        }
        // A blocking default-stream copy can deadlock with an active kernel.
        if self.base != 0 {
            self.stream = output(|stream| cuStreamCreate(stream, 1)).unwrap_or_default();
        }
        self.stream != 0
    }

    // Copy one entry between GPU memory and a validated host slice, using GDRCopy when enabled.
    pub(crate) fn transfer(&self, map: &Map, offset: usize, buf: Buf<'_>) -> bool {
        let (host_addr, len, write) = match buf {
            Buf::Read(dst) => {
                if option_env!("NV_GDRCOPY") == Some("1") {
                    let cfg = unsafe { &*config_ptr() };
                    let limit = cfg.gpu_gdrcopy_max_per_key_bytes;
                    let allowed =
                        cfg.enable_gpu_gdrcopy && (limit == 0 || dst.len() as u64 <= limit);
                    if allowed
                        && self.mapping.lock().unwrap().copy(
                            self.base,
                            map.stride * map.entries,
                            offset,
                            dst,
                        )
                    {
                        return true;
                    }
                }
                (dst.as_mut_ptr() as u64, dst.len(), false)
            }
            Buf::Write(src) => (src.as_ptr() as u64, src.len(), true),
        };
        let addr = some_or_return!(self.base.checked_add(offset as u64), false);
        let stream = (self.stream != 0).then_some(self.stream);
        let _ctx = self.push();
        return_if!(self.ctx != 0 && _ctx.is_none(), false);
        let copied = unsafe { copy(addr, host_addr, len, write, 4, stream) };
        let synchronized = stream.is_none_or(|stream| unsafe { cuStreamSynchronize(stream) == 0 });
        let ok = copied == 0 && synchronized;
        fence(if write { Release } else { Acquire });
        ok
    }
}

pub(crate) struct KernelView {
    #[cfg_attr(all(test, not(native)), expect(dead_code))]
    fd: OwnedFd,
    base: usize,
    bytes: usize,
    registered: AtomicU8,
}

// Unregister host mapping from CUDA before munmap so no stale device pointer survives.
impl Drop for KernelView {
    fn drop(&mut self) {
        #[cfg(any(not(test), native))]
        if *self.registered.get_mut() == 2 {
            unsafe { cuMemHostUnregister(self.base) };
        }
        if self.base != 0 {
            unsafe { munmap(self.base as _, self.bytes) };
        }
    }
}

impl KernelView {
    // Own the newly opened fd before any fallible query; read-only fds fall back to syscalls.
    fn open(id: u32, size: usize, count: usize) -> Result<Self, i32> {
        let raw_fd = bpf_map_get_fd_by_id(id);
        return_if!(
            raw_fd == -1,
            Err(-std::io::Error::last_os_error().raw_os_error().unwrap_or(1))
        );
        return_if!(raw_fd < 0, Err(raw_fd));
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let (mut info, mut len) = ([0u32; 6], 24u32);
        let rc = bpf_obj_get_info_by_fd(raw_fd, &mut info, &mut len);
        return_if!(rc < 0, Err(rc));
        return_if!(info[2..5] != [4, size as u32, count as u32], Err(-22));
        let page = getpagesize() as usize;
        let bytes = size
            .next_multiple_of(8)
            .checked_mul(count)
            .and_then(|n| n.checked_next_multiple_of(page))
            .ok_or(-7)?;
        let addr = unsafe { mmap(null_mut(), bytes, 3, 1, fd.as_raw_fd(), 0) } as usize;
        Ok(Self {
            fd,
            base: if addr == usize::MAX { 0 } else { addr },
            bytes,
            registered: AtomicU8::new(0),
        })
    }

    // Register the mapping once; failed registrations stop retrying without spinning.
    pub(crate) fn device_address(&self) -> u64 {
        return_if!(self.base == 0, 0);
        if self
            .registered
            .compare_exchange(0, 1, AcqRel, Acquire)
            .is_ok()
        {
            let ok = unsafe { cuMemHostRegister_v2(self.base, self.bytes, 3) == 0 };
            self.registered.store(if ok { 2 } else { 3 }, Release);
        }
        return_if!(self.registered.load(Acquire) != 2, 0);
        device_pointer(self.base as Data)
    }

    // Read or mutate one external kernel-map entry via mmap when mapped, or via bpf() syscalls.
    pub(crate) fn access(&self, data: &mut [u8], index: u32, op: Op<'_>) -> Result<Data, i32> {
        let size = data.len();
        if self.base != 0 {
            let ptr = (self.base as Data).wrapping_add(index as usize * size);
            let slot = unsafe { std::slice::from_raw_parts_mut(ptr, size) };
            match op {
                Op::Update(src, _) => slot.copy_from_slice(src),
                Op::Delete => slot.fill(0),
                _ => (),
            }
            return Ok(ptr);
        }
        #[cfg(all(test, not(native)))]
        {
            let _ = (index, op);
            Err(-95)
        }
        #[cfg(any(not(test), native))]
        {
            let (fd, dst) = (self.fd.as_raw_fd(), data.as_mut_ptr());
            let rc = match op {
                Op::Lookup => unsafe { bpf_map_lookup_elem(fd, &index, dst) },
                Op::Update(src, flags) => unsafe {
                    bpf_map_update_elem(fd, &index, src.as_ptr(), flags)
                },
                Op::Delete => unsafe { bpf_map_delete_elem(fd, &index) },
                Op::Next(_) => return Err(-22),
            };
            (rc >= 0).then_some(dst).ok_or(rc)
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
impl SlotState {
    fn token(&self) -> u64 {
        match *self {
            Self::Empty => 0,
            Self::Busy(token) | Self::Device(token, _) | Self::Kernel(token, _) => token,
        }
    }
}

// Fixed per-slot `.bss` table indexed by `map.slot`: zero heap allocation and zero cross-map lock
// contention. Slot locks are always released before IPC import and CUDA copies.
static VIEWS: [Mutex<SlotState>; SLOTS] = [const { Mutex::new(SlotState::Empty) }; SLOTS];
static HIGH_SLOT: AtomicUsize = AtomicUsize::new(0);

// The allocation belongs to `view` so Drop frees it even if IPC export fails.
pub(crate) fn allocate(map: &mut Map) -> bool {
    let (token, size) = (map.token, map.stride * map.entries);
    return_if!(token == 0, false);
    let mut view = View::default();
    view.ctx = output(cuCtxGetCurrent).unwrap_or_default();
    view.base = some_or_return!(output(|ptr| cuMemAlloc_v2(ptr, size)), false);
    let failed = unsafe {
        cuMemsetD8_v2(view.base, 0, size) != 0 || cuIpcGetMemHandle(&mut map.handle, view.base) != 0
    };
    return_if!(failed, false);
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
    let token = map.token;
    return_if!(token == 0, None);
    let slot = VIEWS.get(map.slot)?;
    let existing = {
        let mut entry = slot.lock().unwrap();
        match &*entry {
            SlotState::Device(t, view) if *t == token => Some(Arc::clone(view)),
            SlotState::Busy(t) if *t == token => return None,
            _ if !import => return None,
            _ => {
                HIGH_SLOT.fetch_max(map.slot + 1, Release);
                *entry = SlotState::Busy(token);
                None
            }
        }
    };
    let view = match existing {
        Some(view) => view,
        None => {
            let mut view = View::default();
            let ok = view.import(map);
            let mut entry = slot.lock().unwrap();
            let ours = matches!(*entry, SlotState::Busy(t) if t == token);
            if !ok || !ours {
                if ours {
                    *entry = SlotState::Empty;
                }
                return None;
            }
            let arc = Arc::new(view);
            *entry = SlotState::Device(token, Arc::clone(&arc));
            arc
        }
    };
    let result = action(&view);
    matches!(*slot.lock().unwrap(), SlotState::Device(t, _) if t == token).then_some(result)
}

// Reuse an open kernel-map view for this generation or open a new fd/mmap handle.
pub(crate) fn with_kernel<T>(map: &Map, action: impl FnOnce(&KernelView) -> T) -> Result<T, i32> {
    let (token, slot) = (map.token, VIEWS.get(map.slot).ok_or(-9)?);
    let mut entry = slot.lock().unwrap();
    let view = match &*entry {
        SlotState::Kernel(t, view) if *t == token => Arc::clone(view),
        _ => {
            let view = Arc::new(KernelView::open(map.id, map.stride, map.entries)?);
            HIGH_SLOT.fetch_max(map.slot + 1, Release);
            *entry = SlotState::Kernel(token, Arc::clone(&view));
            view
        }
    };
    drop(entry);
    Ok(action(&view))
}

// Remove a slot entry only when its generation token matches; drop the view outside the lock.
pub(crate) fn release(slot: usize, token: u64) {
    let slot = some_or_return!(VIEWS.get(slot));
    let mut entry = slot.lock().unwrap();
    let old = (entry.token() == token && token != 0)
        .then(|| std::mem::replace(&mut *entry, SlotState::Empty));
    drop((entry, old));
}

// Drain populated slots on SHM teardown before unmapping host memory without faulting unused pages.
pub(crate) fn release_views() {
    for slot in &VIEWS[..HIGH_SLOT.load(Acquire).min(SLOTS)] {
        drop(std::mem::replace(
            &mut *slot.lock().unwrap(),
            SlotState::Empty,
        ));
    }
}

fn preferred_device() -> Option<i32> {
    std::env::var("BPFTIME_CUDA_DEVICE")
        .ok()?
        .parse()
        .ok()
        .filter(|&id| id >= 0)
}

fn primary(index: i32) -> Option<(i32, usize)> {
    let device = output(|out| cuDeviceGet(out, index))?;
    output(|ctx| cuDevicePrimaryCtxRetain(ctx, device)).map(|ctx| (device, ctx))
}

fn default_device() -> Option<i32> {
    (cuInit(0) == 0)
        .then(|| output(|out| cuDeviceGet(out, 0)))
        .flatten()
}

// Lazily retain and bind the primary context of the preferred device when none is current.
pub(crate) fn ensure_context() {
    if output(cuCtxGetCurrent).unwrap_or(0) == 0 && cuInit(0) == 0 {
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
        *ctx = default_device()
            .and_then(|dev| output(|out| cuCtxCreate_v2(out, 0, dev)).filter(|&c| c != 0))
            .unwrap_or(0);
    } else if output(cuCtxGetCurrent).is_some_and(|current| current != *ctx) {
        unsafe { cuCtxPushCurrent_v2(*ctx) };
    }
}

// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR (75) and MINOR (76).
pub(crate) fn compute_capability() -> Option<i32> {
    let device = output(cuCtxGetDevice).or_else(default_device)?;
    let major = output(|out| cuDeviceGetAttribute(out, 75, device))?;
    let minor = output(|out| cuDeviceGetAttribute(out, 76, device))?;
    Some(10 * major + minor)
}

// Address translation only; does not read or write host bytes.
pub(crate) fn device_pointer(host: Data) -> u64 {
    output(|out| cuMemHostGetDevicePointer_v2(out, host, 0)).unwrap_or(0)
}

#[cfg(all(test, not(native)))]
pub(crate) use tests::{publish_test_view, view_released};

#[cfg(test)]
#[path = "tests/device.rs"]
mod tests;
