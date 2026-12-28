#![allow(unsafe_code)]
//! Unified GPU map descriptor, CRUD dispatch, and ring buffer draining for all
//! 7 GPU map kinds (including kernel-shared arrays). The runtime reserves and
//! locks the slab; only offsets and CUDA IPC bytes survive a reopen.
use crate::device::{self, Handle};
use crate::mailbox;
use bpftime_runtime::linux::{EEXIST, EINVAL, ENOENT, ENOMEM, EOPNOTSUPP as ENOTSUP};
use bpftime_runtime::*;
use std::slice::{from_raw_parts, from_raw_parts_mut};
use std::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, Ordering::*};

pub(super) type Data = *mut u8;

const KERNEL: u32 = bpftime_runtime::GPU_KERNEL_SHARED_ARRAY_MAP as u32;
const HASH: u32 = 1501;
pub(super) const PER_THREAD: u32 = 1502;
const DEVICE: u32 = 1503;
const PER_THREAD_HOST: u32 = 1512;
const HOST: u32 = 1513;
const RING: u32 = 1527;
const EBADF: i32 = -9;
const E2BIG: i32 = -7;
const EBAD: i64 = EBADF as i64;
const EINV: i64 = -EINVAL as i64;
// head, tail, dirty flag, and padding.
const HEADER: usize = 24;

// Keep each thread's atomic header aligned, matching the device writer.
fn ring_thread_bytes(stride: usize, entries: usize) -> Option<usize> {
    let n = stride.checked_mul(entries)?.checked_add(HEADER)?;
    n.checked_next_multiple_of(8)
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

// Validate alignment and mapped extent before borrowing `Map`.
fn split_map(storage: &[AtomicU8]) -> Option<(&Map, &[AtomicU8])> {
    let ptr = storage.as_ptr().cast::<Map>();
    (storage.len() >= size_of::<Map>() && ptr.is_aligned())
        .then(|| (unsafe { &*ptr }, &storage[size_of::<Map>()..]))
}

impl Map {
    fn device(&self) -> bool {
        matches!(self.kind, PER_THREAD | DEVICE)
    }
    // Check the full allocation even when only a scratch value lives in SHM.
    fn bytes(&self) -> Option<usize> {
        let total = self.stride.checked_mul(self.entries)?;
        match self.kind {
            KERNEL if self.id != 0 => Some(self.stride),
            RING => ring_thread_bytes(self.stride, self.entries)?.checked_mul(self.threads),
            DEVICE | PER_THREAD => Some(self.stride),
            _ => Some(total),
        }
    }
    pub(crate) fn view<T>(&self, imported: bool, f: impl FnOnce(&device::View) -> T) -> Option<T> {
        if self.retired.load(Acquire) == 0 {
            let res = device::with_view(self, imported, f);
            return_if!(self.retired.load(Acquire) == 0, res);
        }
        device::release(self.slot, self.token);
        None
    }
    fn next_idx(&self, cur: Option<usize>) -> Result<u32, i32> {
        return_if!(self.key_size < 4, Err(-EINVAL));
        let next = cur
            .filter(|&idx| idx < self.entries)
            .map_or(0, |idx| idx + 1);
        return_if!(next != 0 && next == self.entries, Err(-ENOENT));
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
    let (k, n, sz) = (
        attr.ty as u32,
        attr.max_ents as usize,
        attr.value_size as usize,
    );
    let short = !matches!(k, HASH | RING) && attr.key_size < 4;
    return_if!(short, Err(-EINVAL));
    let max = isize::MAX as usize - size_of::<Map>();
    let ovf = k == KERNEL && attr.kernel_bpf_map_id == 0;
    let big = ovf && sz.checked_mul(n).is_none_or(|b| b > max);
    return_if!(big, Err(E2BIG));
    Ok((k, n, sz))
}

// Runtime lends the unpublished slot for synchronous reservation retries.
// Ring buffers halve thread count until the slab fits or reaches 1.
pub(crate) struct GpuMaps;
pub(crate) static BACKEND: GpuMaps = GpuMaps;

pub(crate) fn atomic_write(slot: &[AtomicU8], src: Option<&[u8]>) {
    for (pos, dst) in slot.iter().enumerate() {
        dst.store(src.map_or(0, |buf| buf[pos]), Relaxed);
    }
}

impl MapBackend for GpuMaps {
    fn create<'a>(&self, id: i32, attr: &MapAttr, alloc: &mut Alloc<'a>) -> i32 {
        let (kind, entries, size) = status!(check_create(id, attr));
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let token = (1 << 63) | ((clock(1) << 18) ^ (SEQ.fetch_add(1, Relaxed) << 2));
        if !matches!(kind, HOST | PER_THREAD_HOST) {
            device::map_context();
        }
        let cfg = unsafe { &*config_ptr() };
        let threads = match kind {
            HOST | DEVICE | KERNEL => 1,
            PER_THREAD | RING if cfg.has_map_gpu_thread_count => cfg.map_gpu_thread_count,
            PER_THREAD_HOST | PER_THREAD | RING => attr.gpu_thread_count,
            _ => return -ENOTSUP,
        }
        .max(1) as usize;
        let stride = [size.checked_mul(threads), size.checked_add(8)][usize::from(kind == RING)];
        let stride = some_or_return!(stride, E2BIG);
        let mut map = Map {
            slot: id as usize,
            kind,
            token,
            entries,
            key_size: attr.key_size as usize,
            threads,
            stride,
            id: attr.kernel_bpf_map_id * u32::from(kind == KERNEL),
            ..Map::default()
        };
        loop {
            let need = map
                .bytes()
                .and_then(|len| len.checked_add(size_of::<Map>()));
            let bytes = need.filter(|&len| len <= isize::MAX as usize);
            if let Some(buf) = bytes.and_then(&mut *alloc) {
                let ptr = buf.as_mut_ptr().cast::<Map>();
                return_if!(buf.len() < size_of::<Map>() || !ptr.is_aligned(), -EINVAL);
                return_if!(map.device() && !device::allocate(&mut map), -ENOMEM);
                return (unsafe { ptr.write(map) }, 0).1;
            }
            let err = if bytes.is_none() { E2BIG } else { -ENOMEM };
            return_if!(kind != RING || map.threads == 1, err);
            map.threads /= 2;
        }
    }
    // Only the final release reaches here; importers close hash views without retiring the creator.
    fn destroy(&self, map_ref: MapRef<'_>) {
        split_map(map_ref.storage).map_or((), |(map, _)| release(map, true))
    }
    fn sizes(&self, map_ref: MapRef<'_>, key: u32, value: u32) -> (usize, usize) {
        let Some((map, _)) = split_map(map_ref.storage) else {
            return (key as usize, value as usize);
        };
        let val = [map.stride, value as usize][usize::from(map.kind == RING)];
        (map.key_size, val)
    }
    // Execute one locked CRUD operation using validated Rust slices (zero raw pointer derefs).
    fn access<'a>(&self, map_ref: MapRef<'a>, key: Option<&[u8]>, op: MapOp<'_>) -> MapResult<'a> {
        let (map, tail) = split_map(map_ref.storage).ok_or(EBAD)?;
        let len = map.bytes().filter(|&sz| sz <= tail.len()).ok_or(EBAD)?;
        return_if!(map.kind != map_ref.ty as u32, Err(EBAD));
        with_map_lock(map_ref.fd, 0, |lock| -> MapResult<'a> {
            let _guard = lock.acquire().map_err(i64::from)?;
            return_if!(map.kind == RING, Err(-ENOTSUP as i64));
            let cur =
                key.and_then(|buf| Some(u32::from_ne_bytes(*buf.first_chunk::<4>()?) as usize));
            if let MapOp::NextKey(out) = op {
                let next = map.next_idx(cur).map_err(i64::from)?;
                *out.first_chunk_mut::<4>().ok_or(EINV)? = next.to_ne_bytes();
                return Ok(&[]);
            }
            return_if!(map.key_size < 4, Err(EINV));
            let valid = |src: &[u8], fl: u64| src.len() >= map.stride && fl as u32 <= 2;
            let (write, src_val, flags) = match op {
                MapOp::Update(Some(src), fl) if valid(src, fl) => {
                    (true, Some(&src[..map.stride]), fl)
                }
                MapOp::Update(..) => return Err(EINV),
                MapOp::Delete if map.kind != KERNEL => return Err(EINV),
                _ => (false, None, 0),
            };
            let (index, ext) = (cur.ok_or(EINV)?, map.kind == KERNEL && map.id != 0);
            let oob = if write && !ext { E2BIG } else { -ENOENT } as i64;
            return_if!(index >= map.entries, Err(oob));
            let scratch = &tail[..map.stride];
            if ext {
                return device::with_kernel(map, |kv| kv.access(scratch, index as u32, op))
                    .map_err(i64::from)?;
            }
            return_if!(write && flags == 1, Err(-EEXIST as i64));
            let off = index * map.stride;
            if !map.device() {
                let slot = &tail[..len][off..off + map.stride];
                if matches!(op, MapOp::Update(..) | MapOp::Delete) {
                    atomic_write(slot, src_val);
                }
                return (fence(if write { Release } else { Acquire }), Ok(slot)).1;
            }
            let imported = bpftime_mode() == 1;
            let total = map.stride.checked_mul(map.entries).ok_or(EINV)?;
            let buf = unsafe { from_raw_parts_mut(scratch.as_ptr().cast_mut().cast(), map.stride) };
            match map.view(imported, |view| view.transfer(total, off, src_val, buf)) {
                Some(true) => Ok(scratch),
                None if !imported || map.kind == PER_THREAD => Err(-ENOMEM as i64),
                _ => Err(EINV),
            }
        })
        .ok_or(EBAD)?
    }
    // Quiesce the watcher and drop CUDA views before unmapping the shared-memory region.
    fn before_unmap(&self) {
        mailbox::quiesce();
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

// Each thread owns an aligned (head, tail, dirty) header followed by entries; stop at the first
// dirty or unaligned slot.
fn drain(map: &Map, data: &[AtomicU8], mut emit: impl FnMut(&[u8])) {
    let payload_max = some_or_return!(map.stride.checked_sub(8).filter(|_| map.entries != 0));
    let tbytes = some_or_return!(ring_thread_bytes(map.stride, map.entries));
    let base = data.as_ptr().cast_mut().cast::<u8>();
    fence(Acquire);
    for thread_idx in 0..map.threads {
        let off = some_or_return!(thread_idx.checked_mul(tbytes));
        return_if!(off.checked_add(tbytes).is_none_or(|end| end > data.len()));
        let hdr = base.wrapping_add(off);
        let words = hdr.cast::<AtomicU64>();
        if !words.is_aligned() || unsafe { (&*hdr.add(16).cast::<AtomicU32>()).load(Acquire) } != 0
        {
            break;
        }
        let (head, tail) = unsafe { (&*words, &*words.add(1)) };
        if head.load(Acquire) != tail.load(Acquire) {
            let slot = head.fetch_add(1, SeqCst) as usize % map.entries;
            let page = hdr.wrapping_add(HEADER + slot * map.stride);
            let len = unsafe { page.cast::<u64>().read_unaligned() };
            if len <= payload_max as u64 {
                emit(unsafe { from_raw_parts(page.wrapping_add(8), len as usize) });
            }
        }
    }
}

pub fn poll_ringbuf(id: i32, emit: impl FnMut(&[u8])) -> i32 {
    return_if!(!crate::register(), -ENOTSUP);
    with_map_storage(id, |map_ref| {
        let (map, tail) = split_map(map_ref.storage).filter(|(map, _)| map.kind == RING)?;
        (drain(map, tail, emit), Some(0)).1
    })
    .flatten()
    .unwrap_or(EBADF)
}

// Export the 1,024-entry constant descriptor table uploaded into patched cubins.
pub(crate) fn descriptors() -> Vec<Info> {
    let imported = bpftime_mode() == 1;
    let describe = |id| {
        let a = handler_fields(id, 1, |h| h.attr)?;
        let mut info = Info {
            enabled: 1,
            key: a.key_size,
            size: a.value_size,
            count: a.max_ents,
            kind: a.ty as u32,
            ..Info::default()
        };
        return_if!(info.kind == HASH && imported && !mailbox::register(), None);
        return_if!(!map_is_gpu(a.ty) || info.kind == HASH, Some(info));
        with_map_storage(id, |map_ref| {
            let (map, tail) =
                split_map(map_ref.storage).filter(|(map, _)| map.kind == info.kind)?;
            return_if!(imported && !mailbox::register(), None);
            let host = tail.as_ptr().cast_mut().cast();
            info.threads = map.threads as u64 * u64::from(map.kind != KERNEL);
            info.buffer = match map.kind {
                KERNEL if map.id != 0 => {
                    device::with_kernel(map, |kv| kv.device_address()).unwrap_or(0)
                }
                _ if map.device() => map.view(imported, |view| view.base).unwrap_or(0),
                _ if map.kind == KERNEL || imported => device::device_pointer(host),
                _ => host as u64,
            };
            (info.buffer != 0).then_some(info)
        })?
    };
    (0..1024)
        .map(|id| describe(id).unwrap_or_default())
        .collect()
}

#[cfg(test)]
#[path = "tests/maps.rs"]
mod tests;
