#![forbid(unsafe_code)]
//! Unified GPU map descriptor, CRUD dispatch, and ring buffer draining for all
//! 7 GPU map kinds (including kernel-shared arrays). The runtime reserves and
//! locks the slab; only offsets and CUDA IPC bytes survive a reopen.
use crate::device::{self, Handle};
use crate::ffi::{self, KernelMap};
use crate::mailbox;
use bpftime_runtime::linux::{EEXIST, EINVAL, ENOENT, ENOMEM, EOPNOTSUPP as ENOTSUP};
use bpftime_runtime::*;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, Ordering::*};

const KERNEL: u32 = bpftime_runtime::GPU_KERNEL_SHARED_ARRAY_MAP as u32;
const HASH: u32 = 1501;
pub(super) const PER_THREAD: u32 = 1502;
const DEVICE: u32 = 1503;
const PER_THREAD_HOST: u32 = 1512;
const HOST: u32 = 1513;
const RING: u32 = 1527;
const E2BIG: i32 = -7;
const EBADF: i32 = -9;
const EBAD: i64 = EBADF as i64;
const EINV: i64 = -EINVAL as i64;
// head, tail, dirty flag, and padding.
const HEADER: usize = 24;

// Keep each thread's atomic header aligned, matching the device writer.
fn ring_thread_bytes(stride: usize, entries: usize) -> Option<usize> {
    let bytes = stride.checked_mul(entries)?.checked_add(HEADER)?;
    bytes.checked_next_multiple_of(8)
}

#[repr(C)]
#[derive(Default)]
// Single descriptor layout shared by all 7 GPU map kinds (including kernel-shared arrays).
// Only offsets and CUDA IPC export bytes survive a reopen at a different virtual address.
pub(crate) struct Map {
    pub(super) kind: u32,
    pub(super) token: u64,
    pub(super) slot: usize,
    pub(super) entries: usize,
    threads: usize,
    pub(super) stride: usize,
    key_size: usize,
    pub(super) handle: Handle,
    retired: AtomicU8,
    pub(super) id: u32,
}

impl Map {
    fn device(&self) -> bool {
        matches!(self.kind, PER_THREAD | DEVICE)
    }
    // Check the full allocation even when only a scratch value lives in SHM.
    fn bytes(&self) -> Option<usize> {
        let total = self.stride.checked_mul(self.entries)?;
        match self.kind {
            RING => ring_thread_bytes(self.stride, self.entries)?.checked_mul(self.threads),
            _ if self.device() || (self.kind == KERNEL && self.id != 0) => Some(self.stride),
            _ => Some(total),
        }
    }
    pub(crate) fn view<T>(
        &self,
        imported: bool,
        act: impl FnOnce(&device::View) -> T,
    ) -> Option<T> {
        if self.retired.load(Acquire) == 0 {
            let res = device::with_view(self, imported, act);
            return_if!(self.retired.load(Acquire) == 0, res);
        }
        device::release(self.slot, self.token);
        None
    }
    fn next_idx(&self, cur: Option<usize>) -> Result<u32, i32> {
        return_if!(self.key_size < 4, Err(-EINVAL));
        let next = cur.map_or(0, |idx| if idx < self.entries { idx + 1 } else { 0 });
        return_if!(next != 0 && next >= self.entries, Err(-ENOENT));
        Ok(next as u32)
    }
}

// Matches the CUDA constant memory `map_info[1024]` ABI including both padding regions.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct Info {
    enabled: u32,
    key: u32,
    size: u32,
    count: u32,
    kind: u32,
    pad: u32,
    pub buffer: u64,
    threads: u64,
}
const _: () = assert!(size_of::<Info>() * 1024 == 40960);

// Indexed map kinds read 4-byte integer keys; reject undersized keys and kernel overflow upfront.
fn check_create(id: i32, attr: &MapAttr) -> Result<(u32, usize, usize), i32> {
    return_if!(id as usize >= device::SLOTS, Err(EBADF));
    let (kind, ents, size) = (
        attr.ty as u32,
        attr.max_ents as usize,
        attr.value_size as usize,
    );
    let bad_key = !matches!(kind, HASH | RING) && attr.key_size < 4;
    return_if!(bad_key, Err(-EINVAL));
    let max = isize::MAX as usize - size_of::<Map>();
    let ovf = kind == KERNEL && attr.kernel_bpf_map_id == 0;
    let too_big = ovf && size.checked_mul(ents).is_none_or(|len| len > max);
    return_if!(too_big, Err(E2BIG));
    Ok((kind, ents, size))
}

// Runtime lends the unpublished slot for synchronous reservation retries.
// Ring buffers halve thread count until the slab fits or reaches 1.
pub(crate) struct GpuMaps;
pub(crate) static BACKEND: GpuMaps = GpuMaps;

impl MapBackend for GpuMaps {
    fn create<'a>(&self, id: i32, attr: &MapAttr, alloc: &mut Alloc<'a>) -> i32 {
        let (kind, entries, size) = status!(check_create(id, attr));
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let token = (1 << 63) | ((clock(1) << 18) ^ (SEQ.fetch_add(1, Relaxed) << 2));
        if !matches!(kind, HOST | PER_THREAD_HOST) {
            device::map_context();
        }
        let cfg = with_config(|cfg| (cfg.has_map_gpu_thread_count, cfg.map_gpu_thread_count));
        let threads = match kind {
            HOST | DEVICE | KERNEL => 1,
            PER_THREAD | RING if cfg.0 => cfg.1,
            PER_THREAD_HOST | PER_THREAD | RING => attr.gpu_thread_count,
            _ => return -ENOTSUP,
        }
        .max(1) as usize;
        let stride = if kind == RING {
            size.checked_add(8)
        } else {
            size.checked_mul(threads)
        };
        let mut map = Map::default();
        (map.slot, map.kind, map.token, map.entries) = (id as usize, kind, token, entries);
        (map.key_size, map.threads) = (attr.key_size as usize, threads);
        map.stride = some_or_return!(stride, E2BIG);
        map.id = attr.kernel_bpf_map_id * u32::from(kind == KERNEL);
        loop {
            let need = map
                .bytes()
                .and_then(|len| len.checked_add(size_of::<Map>()));
            let bytes = need.filter(|&len| len <= isize::MAX as usize);
            if let Some(buf) = bytes.and_then(&mut *alloc) {
                return ffi::init_map(buf, || {
                    return_if!(map.device() && !device::allocate(&mut map), Err(-ENOMEM));
                    Ok(map)
                });
            }
            let err = if bytes.is_none() { E2BIG } else { -ENOMEM };
            return_if!(kind != RING || map.threads == 1, err);
            map.threads /= 2;
        }
    }
    // Only the final release reaches here; importers close hash views without retiring the creator.
    fn destroy(&self, map_ref: MapRef<'_>) {
        ffi::shm_prefix::<Map>(map_ref.storage).map_or((), |(map, _)| release(map, true))
    }
    fn sizes(&self, map_ref: MapRef<'_>, key: u32, val: u32) -> (usize, usize) {
        let Some((map, _)) = ffi::shm_prefix::<Map>(map_ref.storage) else {
            return (key as usize, val as usize);
        };
        let value = if map.kind == RING {
            val as usize
        } else {
            map.stride
        };
        (map.key_size, value)
    }
    // Execute one locked CRUD operation using validated Rust slices (zero raw pointer derefs).
    fn access<'a>(&self, map_ref: MapRef<'a>, key: Option<&[u8]>, op: MapOp<'_>) -> MapResult<'a> {
        let (map, tail) = ffi::shm_prefix::<Map>(map_ref.storage).ok_or(EBAD)?;
        let len = map.bytes().filter(|&sz| sz <= tail.len()).ok_or(EBAD)?;
        return_if!(map.kind != map_ref.ty as u32, Err(EBAD));
        let run = with_map_lock(map_ref.fd, 0, |lock| -> MapResult<'a> {
            let _guard = lock.acquire().map_err(i64::from)?;
            let imported = bpftime_mode() == 1;
            return_if!(map.kind == RING, Err(-ENOTSUP as i64));
            let cur =
                key.and_then(|buf| Some(u32::from_ne_bytes(*buf.first_chunk::<4>()?) as usize));
            if let MapOp::NextKey(out) = op {
                let next = map.next_idx(cur).map_err(i64::from)?;
                *out.first_chunk_mut::<4>().ok_or(EINV)? = next.to_ne_bytes();
                return Ok(&[]);
            }
            let (write, src_val, flags) = match op {
                MapOp::Update(Some(src), fl) if src.len() >= map.stride && fl as u32 <= 2 => {
                    let value = src.get(..map.stride).ok_or(EINV)?;
                    (true, Some(value), fl)
                }
                MapOp::Update(..) => return Err(EINV),
                MapOp::Delete if map.kind != KERNEL => return Err(EINV),
                _ => (false, None, 0),
            };
            let (index, ext) = (cur.ok_or(EINV)?, map.kind == KERNEL && map.id != 0);
            let oob = (if write && !ext { E2BIG } else { -ENOENT }) as i64;
            return_if!(index >= map.entries, Err(oob));
            let scratch = tail.get(..map.stride).ok_or(EBAD)?;
            if ext {
                let res = device::with_kernel(map, |kv| kv.access(scratch, index as u32, op));
                return res.map_err(i64::from)?;
            }
            return_if!(write && flags == 1, Err(-EEXIST as i64));
            let off = index * map.stride;
            if !map.device() {
                let end = off.checked_add(map.stride).ok_or(EBAD)?;
                let slot = tail
                    .get(..len)
                    .and_then(|all| all.get(off..end))
                    .ok_or(EBAD)?;
                if matches!(op, MapOp::Update(..) | MapOp::Delete) {
                    sys::store_bytes(slot, src_val);
                }
                return {
                    fence(if write { Release } else { Acquire });
                    Ok(slot)
                };
            }
            let mut buf =
                ffi::Bytes::with_len(usize::from(!write) * map.stride).ok_or(-ENOMEM as i64)?;
            match map.view(imported, |view| view.transfer(off, src_val, &mut buf)) {
                Some(true) => {
                    if !write {
                        sys::store_bytes(scratch, Some(&buf));
                    }
                    Ok(scratch)
                }
                None if !imported || map.kind == PER_THREAD => Err(-ENOMEM as i64),
                _ => Err(EINV),
            }
        });
        run.ok_or(EBAD)?
    }
    // Quiesce the watcher and drop CUDA views before unmapping the shared-memory region.
    fn before_unmap(&self) {
        mailbox::quiesce();
    }
    fn poll_ringbuf(&self, id: i32, emit: &mut dyn FnMut(&[u8])) -> i32 {
        let run = with_map_storage(id, |map_ref| {
            let (map, tail) = ffi::shm_prefix::<Map>(map_ref.storage)?;
            (map.kind == RING).then(|| {
                drain(map, tail, emit);
                0
            })
        });
        run.flatten().unwrap_or(EBADF)
    }
}

// Mark retired before removing the view so concurrent lookups cannot resurrect it.
pub fn release(map: &Map, retire: bool) {
    return_if!(!map.device() && map.kind != KERNEL);
    if retire {
        map.retired.store(1, Release);
    }
    device::release(map.slot, map.token);
}

// Aligned per-thread ring header (head, tail, dirty) shared with device writers.
#[repr(C)]
pub(crate) struct RingHeader(AtomicU64, AtomicU64, AtomicU32);

// Each thread owns an aligned (head, tail, dirty) header followed by entries; stop at the first
// dirty or unaligned slot.
fn drain(map: &Map, data: &[AtomicU8], mut emit: impl FnMut(&[u8])) {
    let max_len = some_or_return!(map.stride.checked_sub(8).filter(|_| map.entries != 0));
    let tbytes = some_or_return!(ring_thread_bytes(map.stride, map.entries));
    let load_at = |chunk: &[AtomicU8], off: usize, dst: &mut [u8]| {
        let src = some_or_return!(
            off.checked_add(dst.len())
                .and_then(|end| chunk.get(off..end)),
            false
        );
        dst.iter_mut()
            .zip(src)
            .for_each(|(out, byte)| *out = byte.load(Relaxed));
        true
    };
    let mut rec = ffi::Bytes::new();
    fence(Acquire);
    for chunk in data.chunks_exact(tbytes).take(map.threads) {
        let (RingHeader(head, tail, dirty), _) = some_or_return!(ffi::shm_prefix(chunk));
        return_if!(dirty.load(Acquire) != 0);
        if head.load(Acquire) != tail.load(Acquire) {
            let Some(idx) = (head.fetch_add(1, SeqCst) as usize).checked_rem(map.entries) else {
                continue;
            };
            let Some(page) = HEADER.checked_add(idx.saturating_mul(map.stride)) else {
                continue;
            };
            let mut hdr = [0u8; 8];
            if load_at(chunk, page, &mut hdr) {
                let len = u64::from_ne_bytes(hdr) as usize;
                if len <= max_len
                    && rec.resize(len, 0).is_some()
                    && load_at(chunk, page + 8, &mut rec)
                {
                    emit(&rec);
                }
            }
        }
    }
}

pub fn poll_ringbuf(id: i32, mut emit: impl FnMut(&[u8])) -> i32 {
    return_if!(!crate::register(), -ENOTSUP);
    BACKEND.poll_ringbuf(id, &mut emit)
}

// Export the 1,024-entry constant descriptor table uploaded into patched cubins.
pub(crate) fn descriptors() -> Option<ffi::Buf<Info>> {
    let imported = bpftime_mode() == 1;
    let describe = |id| {
        let attr = handler_fields(id, 1, |hdr| hdr.attr)?;
        let mut info = Info::default();
        (info.enabled, info.key, info.size) = (1, attr.key_size, attr.value_size);
        (info.count, info.kind) = (attr.max_ents, attr.ty as u32);
        return_if!(!map_is_gpu(attr.ty), Some(info));
        return_if!(imported && !mailbox::register(), None);
        return_if!(info.kind == HASH, Some(info));
        with_map_storage(id, |map_ref| {
            let (map, tail) = ffi::shm_prefix::<Map>(map_ref.storage)?;
            return_if!(map.kind != info.kind, None);
            info.threads = map.threads as u64 * u64::from(map.kind != KERNEL);
            let kaddr = || device::with_kernel(map, KernelMap::device_address).unwrap_or(0);
            info.buffer = match map.kind {
                KERNEL if map.id != 0 => kaddr(),
                _ if map.device() => map.view(imported, |view| view.base).unwrap_or(0),
                _ => ffi::slice_device_ptr(tail, map.kind == KERNEL || imported),
            };
            (info.buffer != 0).then_some(info)
        })?
    };
    let mut infos = ffi::Buf::with_capacity(1024)?;
    for id in 0..1024 {
        infos.push(describe(id).unwrap_or_default())?;
    }
    Some(infos)
}

#[cfg(test)]
#[path = "tests/maps.rs"]
mod tests;
