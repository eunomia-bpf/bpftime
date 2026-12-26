#![allow(unsafe_code)]
//! Unified GPU map descriptor, CRUD dispatch, and ring buffer draining for all
//! 7 GPU map kinds (including kernel-shared arrays). The runtime reserves and
//! locks the slab; only offsets and CUDA IPC bytes survive a reopen.
use crate::device::{self, Buf, Handle};
use crate::{mailbox, Addr};
use bpftime_attach_common::sys::{EEXIST, EINVAL, ENOENT, ENOMEM, EOPNOTSUPP as ENOTSUP};
use bpftime_runtime::*;
use std::ptr::null_mut;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering::*};

pub(super) type Data = *mut u8;
pub(super) type Key = *const u8;

// Unified CRUD operation carrying validated Rust slices across slab, device, and kernel paths.
pub(crate) enum Op<'a> {
    Lookup,
    Update(&'a [u8], u64),
    Delete,
    Next(&'a mut [u8]),
}
use Op::*;

const KERNEL: u32 = bpftime_runtime::GPU_KERNEL_SHARED_ARRAY_MAP as u32;
const HASH: u32 = 1501;
pub(super) const PER_THREAD: u32 = 1502;
const DEVICE: u32 = 1503;
const PER_THREAD_HOST: u32 = 1512;
const HOST: u32 = 1513;
const RING: u32 = 1527;
const EBADF: i32 = -9;
const E2BIG: i32 = -7;
// head, tail, dirty flag, and padding.
const HEADER: usize = 24;

// Keep each thread's atomic header aligned, matching the device writer.
fn ring_thread_bytes(stride: usize, entries: usize) -> Option<usize> {
    stride
        .checked_mul(entries)?
        .checked_add(HEADER)?
        .checked_next_multiple_of(8)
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
    retired: AtomicBool,
    pub(super) id: u32,
}
impl Map {
    // Return the device-visible base address for this view generation, or 0 if retired/unavailable.
    pub(crate) fn device_address(&self, imported: bool) -> u64 {
        self.view(imported, |view| view.base).unwrap_or(0)
    }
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
    fn view<T>(&self, imported: bool, action: impl FnOnce(&device::View) -> T) -> Option<T> {
        if !self.retired.load(Acquire) {
            let res = device::with_view(self, imported, action);
            return_if!(!self.retired.load(Acquire), res);
        }
        device::release(self.slot, self.token);
        None
    }
    fn next_idx(&self, cur: Option<usize>) -> Result<u32, i32> {
        return_if!(self.key_size < 4, Err(-EINVAL));
        let next = cur
            .filter(|&index| index < self.entries)
            .map_or(0, |index| index + 1);
        return_if!(next != 0 && next == self.entries, Err(-ENOENT));
        Ok(next as u32)
    }
    // Execute one locked CRUD operation using validated Rust slices (zero raw pointer derefs).
    fn run_locked(&self, slab: &mut [u8], key: Option<&[u8]>, op: Op<'_>) -> Result<Data, i32> {
        let write = matches!(op, Update(..));
        let scratch = &mut slab[..self.stride];
        return_if!(self.key_size < 4, Err(-EINVAL));
        let cur = key.map(|bytes| u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as usize);
        if let Next(out) = op {
            out[..4].copy_from_slice(&self.next_idx(cur)?.to_ne_bytes());
            return Ok(out.as_mut_ptr());
        }
        return_if!(matches!(op, Delete) && self.kind != KERNEL, Err(-EINVAL));
        let index = cur.ok_or(-EINVAL)?;
        if self.kind == KERNEL && self.id != 0 {
            return_if!(index >= self.entries, Err(-ENOENT));
            return device::with_kernel(self, |kv| kv.access(scratch, index as u32, op))?;
        }
        return_if!(
            index >= self.entries,
            Err(if write { E2BIG } else { -ENOENT })
        );
        return_if!(matches!(op, Update(_, 1)), Err(-EEXIST));
        let offset = index * self.stride;
        if !self.device() {
            let slot = &mut slab[offset..offset + self.stride];
            match op {
                Update(src, _) => slot.copy_from_slice(src),
                Delete => slot.fill(0),
                _ => (),
            }
            fence(if write { Release } else { Acquire });
            return Ok(slab.as_mut_ptr().wrapping_add(offset));
        }
        let imported = bpftime_mode() == 1;
        let buf = match op {
            Update(val, _) => Buf::Write(val),
            _ => Buf::Read(scratch),
        };
        match self.view(imported, |view| view.transfer(self, offset, buf)) {
            Some(true) => (),
            None if !imported || self.kind == PER_THREAD => return Err(-ENOMEM),
            _ => return Err(-EINVAL),
        }
        Ok(scratch.as_mut_ptr())
    }

    /// # Safety
    /// Caller must keep the map live and supply readable `key` (when non-null) plus valid buffers.
    unsafe fn access(
        id: i32,
        key: Key,
        build: impl FnOnce(&Map) -> Result<Op<'_>, i32>,
    ) -> Result<Data, i32> {
        let (map, data) = live(id, None).ok_or(EBADF)?;
        let slab_len = map.bytes().ok_or(EBADF)?;
        with_map_lock(id, 0, |lock| {
            let _guard = lock.acquire()?;
            return_if!(map.kind == RING, Err(-ENOTSUP));
            let op = build(map)?;
            return_if!(key.is_null() && !matches!(op, Next(_)), Err(-EINVAL));
            let (slab, key_slice) = unsafe {
                (
                    std::slice::from_raw_parts_mut(data, slab_len),
                    (!key.is_null()).then(|| std::slice::from_raw_parts(key, map.key_size.min(4))),
                )
            };
            map.run_locked(slab, key_slice, op)
        })
        .ok_or(EBADF)?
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
fn check_create(id: i32, attr: &MapAttr) -> Result<(), i32> {
    return_if!(id as usize >= device::SLOTS, Err(EBADF));
    let kind = attr.ty as u32;
    return_if!(
        !matches!(kind, HASH | RING) && attr.key_size < 4,
        Err(-EINVAL)
    );
    let len = (attr.value_size as usize).checked_mul(attr.max_ents as usize);
    let overflow = kind == KERNEL
        && attr.kernel_bpf_map_id == 0
        && len.is_none_or(|n| n > isize::MAX as usize - size_of::<Map>());
    return_if!(overflow, Err(E2BIG));
    Ok(())
}

// Runtime lends the unpublished slot for synchronous reservation retries.
// Ring buffers halve thread count until the slab fits or reaches 1.
pub(crate) fn create(id: i32, attr: &MapAttr, reserve: &mut dyn FnMut(usize) -> Data) -> i32 {
    if let Err(err) = check_create(id, attr) {
        return err;
    }
    let (kind, entries, size) = (
        attr.ty as u32,
        attr.max_ents as usize,
        attr.value_size as usize,
    );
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
    let stride = some_or_return!(
        if kind == RING {
            size.checked_add(8)
        } else {
            size.checked_mul(threads)
        },
        E2BIG
    );
    let mut map = Map {
        slot: id as usize,
        kind,
        token,
        entries,
        key_size: attr.key_size as usize,
        threads,
        stride,
        id: if kind == KERNEL {
            attr.kernel_bpf_map_id
        } else {
            0
        },
        ..Map::default()
    };
    loop {
        let bytes = map.bytes().and_then(|n| n.checked_add(size_of::<Map>()));
        let bytes = bytes.filter(|&n| n <= isize::MAX as usize);
        let ptr = bytes.map_or(null_mut(), &mut *reserve).cast::<Map>();
        if !ptr.is_null() {
            return_if!(map.device() && !device::allocate(&mut map), -ENOMEM);
            unsafe { ptr.write(map) };
            return 0;
        }
        return_if!(
            kind != RING || map.threads == 1,
            if bytes.is_none() { E2BIG } else { -ENOMEM }
        );
        map.threads /= 2;
    }
}
// Mark retired before removing the view so concurrent lookups cannot resurrect it.
pub fn release(map: &Map, retire: bool) {
    return_if!(!map.device() && map.kind != KERNEL);
    if retire {
        map.retired.store(true, Release);
    }
    device::release(map.slot, map.token);
}
type Emit = unsafe extern "C" fn(*const u8, u64, *mut ());
/// # Safety
/// `data` must point to a valid ring buffer slab covering `threads * ring_thread_bytes`.
// Each thread owns an aligned (head, tail, dirty) header followed by entries; stop at the first
// dirty or unaligned slot.
fn drain(
    data: *mut u8,
    stride: usize,
    entries: usize,
    threads: usize,
    mut emit: impl FnMut(*const u8, u64),
) {
    return_if!(entries == 0);
    let thread_bytes = some_or_return!(ring_thread_bytes(stride, entries));
    fence(Acquire);
    for thread in 0..threads {
        let header = data.wrapping_add(thread * thread_bytes);
        let (head, tail) = unsafe {
            let words = header.cast::<AtomicU64>();
            if header.add(16).cast::<u32>().read_unaligned() != 0 || !words.is_aligned() {
                break;
            }
            (&*words, &*words.add(1))
        };
        if head.load(Acquire) != tail.load(Acquire) {
            let slot = head.fetch_add(1, SeqCst) as usize % entries;
            let page = header.wrapping_add(HEADER + slot * stride);
            let len = unsafe { page.cast::<u64>().read_unaligned() };
            if len <= (stride - 8) as u64 {
                emit(page.wrapping_add(8), len);
            }
        }
    }
}
// Validate alignment, mapped extent, and kind tag before borrowing `Map`.
// Keep the writable tail derived from the original slab pointer.
fn live<'a>(id: i32, expected: Option<u32>) -> Option<(&'a Map, Data)> {
    let kind = map_type(id);
    return_if!(
        !map_is_gpu(kind) || expected.is_some_and(|k| k != kind as u32),
        None
    );
    let (ptr, (base, len)) = (bpftime_map_storage(id), state_mapping()?);
    let off = ptr.addr().checked_sub(base.addr())?;
    let valid = !ptr.is_null()
        && ptr.addr().is_multiple_of(align_of::<Map>())
        && size_of::<Map>() <= len.checked_sub(off)?;
    return_if!(!valid, None);
    let map = unsafe { &*ptr.cast::<Map>() };
    (map.kind == kind as u32).then(|| (map, ptr.wrapping_add(size_of::<Map>())))
}
/// # Safety
/// `data` must point to a valid, initialized `Map` descriptor owned by the runtime slot.
// Only the final release reaches here; importers close hash views without retiring the creator.
pub(crate) unsafe fn destroy(data: Data) {
    release(unsafe { &*data.cast::<Map>() }, true);
}
/// # Safety
/// Keep the map live and pass a readable key; copy the result before reuse.
pub unsafe extern "C" fn lookup(id: i32, key: Key, _sys: bool) -> Data {
    unsafe { Map::access(id, key, |_| Ok(Lookup)) }.unwrap_or(null_mut())
}
/// # Safety
/// Keep the map live and pass a readable key and full value buffer.
pub unsafe extern "C" fn update(id: i32, key: Key, val: Key, flags: u64, _sys: bool) -> i64 {
    let res = unsafe {
        Map::access(id, key, |map| {
            return_if!(val.is_null() || flags as u32 > 2, Err(-EINVAL));
            Ok(Update(std::slice::from_raw_parts(val, map.stride), flags))
        })
    };
    res.map_or_else(i64::from, |_| 0)
}
/// # Safety
/// Keep the map live and pass a readable key of the map's key size.
pub unsafe extern "C" fn delete(id: i32, key: Key, _sys: bool) -> i64 {
    unsafe { Map::access(id, key, |_| Ok(Delete)) }.map_or_else(i64::from, |_| 0)
}
/// # Safety
/// Keep the map live; `key` may be null, `out` must be writable for one key.
pub unsafe extern "C" fn next_key(id: i32, key: Key, out: Data, _sys: bool) -> i32 {
    let res = unsafe {
        Map::access(id, key, |map| {
            return_if!(out.is_null(), Err(-EINVAL));
            let len = map.key_size.min(4);
            Ok(Next(std::slice::from_raw_parts_mut(out, len)))
        })
    };
    res.map_or_else(|err| err, |_| 0)
}
// Return effective thread count stored in the slab; kernel arrays always report 0.
pub(crate) fn thread_count(id: i32) -> u64 {
    live(id, None)
        .filter(|(map, _)| map.kind != KERNEL)
        .map_or(0, |(map, _)| map.threads as u64)
}
/// # Safety
/// Keep the ring and `ctx` live while polling; `emit` borrows each record for the call.
pub unsafe fn bpftime_gpu_poll_ringbuf(id: i32, ctx: Addr, emit: Emit) -> i32 {
    return_if!(!crate::register(), -ENOTSUP);
    let (map, data) = some_or_return!(live(id, Some(RING)), EBADF);
    drain(
        data,
        map.stride,
        map.entries,
        map.threads,
        |ptr, len| unsafe { emit(ptr, len, ctx.cast()) },
    );
    0
}
// Export the 1,024-entry constant descriptor table uploaded into patched cubins.
pub(crate) fn descriptors() -> Vec<Info> {
    let imported = bpftime_mode() == 1;
    let describe = |id| {
        let attr = handler_fields(id, 1, |handler| handler.attr)?;
        let mut info = Info {
            enabled: 1,
            key: attr.key_size,
            size: attr.value_size,
            count: attr.max_ents,
            kind: attr.ty as u32,
            ..Info::default()
        };
        return_if!(info.kind == HASH && imported && !mailbox::register(), None);
        return_if!(!map_is_gpu(attr.ty) || info.kind == HASH, Some(info));
        let (map, host) = live(id, Some(info.kind))?;
        return_if!(imported && !mailbox::register(), None);
        info.threads = map.threads as u64 * u64::from(map.kind != KERNEL);
        info.buffer = match map.kind {
            KERNEL if map.id != 0 => {
                device::with_kernel(map, device::KernelView::device_address).unwrap_or(0)
            }
            KERNEL => device::device_pointer(host),
            _ if map.device() => map.device_address(imported),
            _ if imported => device::device_pointer(host),
            _ => host as u64,
        };
        return_if!(info.buffer == 0, None);
        Some(info)
    };
    (0..1024)
        .map(|id| describe(id).unwrap_or_default())
        .collect()
}
#[cfg(test)]
#[path = "tests/maps.rs"]
mod tests;
