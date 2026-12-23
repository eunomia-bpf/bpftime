#![allow(unsafe_code)]
//! The runtime reserves and locks the slab. Only offsets into that slab and
//! CUDA IPC export bytes survive a reopen at a different virtual address.
use crate::{
    device::{self, Handle},
    kernel::{Array, Op},
    mailbox, Addr,
};
use bpftime_runtime::{return_if, some_or_return};
use std::{
    alloc::Layout,
    ptr::{self, null_mut},
    sync::atomic::{fence, AtomicBool, AtomicU64, Ordering::*},
};
use Storage::{Kernel, Regular};

pub(super) type Data = *mut u8;
pub(super) type Key = *const u8;
const KERNEL: u32 = bpftime_runtime::GPU_KERNEL_SHARED_ARRAY_MAP as u32;
const EBADF: i32 = -9;
const HASH: u32 = 1501;
const PER_THREAD: u32 = 1502;
const DEVICE: u32 = 1503;
const PER_THREAD_HOST: u32 = 1512;
const HOST: u32 = 1513;
const RING: u32 = 1527;
const ENOENT: i32 = -2;
const E2BIG: i32 = -7;
const ENOMEM: i32 = -12;
const EEXIST: i32 = -17;
const EINVAL: i32 = -22;
const ENOSPC: i32 = -28;
const ENOTSUP: i32 = -95;
const HEADER: usize = 24; // head, tail, dirty and padding

use bpftime_runtime::{
    bpftime_map_storage, bpftime_mode, clock, config_ptr, hash_bytes, hash_next_prime, map_info,
    map_is_gpu, map_type, state_mapping, with_map_lock, MapAttr,
};

// Keep each thread's atomic header aligned, matching the device writer.
fn ring_thread_bytes(stride: usize, entries: usize) -> Option<usize> {
    stride
        .checked_mul(entries)?
        .checked_add(HEADER)?
        .checked_next_multiple_of(8)
}

#[repr(C)]
pub struct Map {
    kind: u32,
    creator: i32,
    token: u64,
    slot: usize,
    entries: usize,
    threads: usize,
    stride: usize,
    key_size: usize,
    buckets: usize,
    handle: Handle,
    retired: AtomicBool,
}
impl Map {
    pub fn device_address(&self, imported: bool) -> u64 {
        self.view(imported, |v| v.base).unwrap_or(0)
    }
    fn device(&self) -> bool {
        matches!(self.kind, HASH | PER_THREAD | DEVICE)
    }
    fn bytes(&self) -> Option<usize> {
        if self.kind == RING {
            return ring_thread_bytes(self.stride, self.entries)?.checked_mul(self.threads);
        }
        let total = self.stride.checked_mul(self.entries)?;
        match self.kind {
            HASH => self
                .buckets
                .checked_mul(4 + self.key_size)?
                .checked_add(self.stride),
            DEVICE | PER_THREAD => Some(self.stride),
            _ => Some(total),
        }
    }
    fn view<T>(&self, imported: bool, f: impl FnOnce(&device::View) -> T) -> Option<T> {
        if !self.retired.load(Acquire) {
            let result = device::with_view(
                self.slot,
                self.token,
                imported,
                self.handle,
                self.kind == PER_THREAD,
                f,
            );
            return_if!(!self.retired.load(Acquire), result);
        }
        device::release(self.slot, self.token);
        None
    }
    // The caller holds the slab lock. The key can refer to the scratch value,
    // so borrow only the disjoint bucket region, never the whole slab.
    // Both borrows must end before unlocking or releasing the caller's key.
    unsafe fn buckets<'a>(&self, data: Data, key: Key) -> (&'a mut [u8], Option<&'a [u8]>) {
        let bytes = (4 + self.key_size) * self.buckets;
        unsafe {
            let table = std::slice::from_raw_parts_mut(data.add(self.stride), bytes);
            let key = (!key.is_null()).then(|| std::slice::from_raw_parts(key, self.key_size));
            (table, key)
        }
    }
    // Only the hash table follows the scratch value. Buckets can be unaligned.
    fn index(&self, table: &[u8], key: &[u8], insert: bool) -> Result<usize, i32> {
        return_if!(self.buckets == 0, Err(ENOENT));
        let first = hash_bytes(key) as usize % self.buckets;
        let width = 4 + self.key_size;
        for i in (first..self.buckets).chain(0..first) {
            let b = &table[i * width..][..width];
            return_if!(b[0] == 0, if insert { Ok(i) } else { Err(ENOENT) });
            return_if!(&b[4..] == key, Ok(i));
        }
        Err(if insert { ENOSPC } else { ENOENT })
    }
    unsafe fn access(id: i32, key: Key, op: Op) -> Result<Data, i32> {
        let storage = unsafe { live(id, None) }.ok_or(EBADF)?;
        locked(id, || {
            if key.is_null() || matches!(op, Op::Update(v, _) if v.is_null()) {
                return Err(EINVAL);
            }
            let index = || unsafe { key.cast::<u32>().read_unaligned() };
            let (m, data) = match storage {
                Kernel(a, data) => return unsafe { a.access(data, index(), op) },
                Regular(m, data) => (m, data),
            };
            let write = matches!(op, Op::Update(..));
            match op {
                _ if m.kind == RING => return Err(ENOTSUP),
                Op::Update(_, flags) if flags as u32 > 2 => return Err(EINVAL),
                Op::Delete if m.kind != HASH => return Err(EINVAL),
                _ => (),
            }
            let (i, bucket) = if m.kind == HASH {
                let (table, key) = unsafe { m.buckets(data, key) };
                let key = key.ok_or(EINVAL)?;
                let i = m.index(table, key, write)?;
                let width = 4 + key.len();
                let b = &mut table[i * width..][..width];
                if matches!(op, Op::Delete) {
                    b[0] = 0;
                    return Ok(data);
                }
                (i, write.then_some((b, key)))
            } else {
                (index() as usize, None)
            };
            return_if!(i >= m.entries, Err(if write { E2BIG } else { ENOENT }));
            return_if!(matches!(op, Op::Update(_, 1)), Err(EEXIST));
            let off = i * m.stride;
            if !m.device() {
                let p = data.wrapping_add(off);
                if let Op::Update(value, _) = op {
                    unsafe { ptr::copy(value, p, m.stride) };
                }
                fence(if write { Release } else { Acquire });
                return Ok(p);
            }
            let imported = bpftime_mode() == 1;
            let (host, limit) = match op {
                Op::Update(value, _) => (value.cast_mut(), 0),
                _ if option_env!("NV_GDRCOPY") == Some("1") => {
                    let cfg = unsafe { &*config_ptr() };
                    let limit = match (cfg.enable_gpu_gdrcopy, cfg.gpu_gdrcopy_max_per_key_bytes) {
                        (false, _) => 0,
                        (true, 0) => u64::MAX,
                        (_, n) => n,
                    };
                    (data, limit)
                }
                _ => (data, 0),
            };
            let total = m.stride * m.entries;
            let transfer =
                |v: &device::View| unsafe { v.transfer(off, m.stride, host, write, total, limit) };
            match m.view(imported, transfer) {
                Some(true) => (),
                None if !imported || m.kind == PER_THREAD => return Err(ENOMEM),
                _ => return Err(EINVAL),
            }
            if let Some((b, key)) = bucket {
                b[4..].copy_from_slice(key);
                b[0] = 1;
            }
            Ok(data)
        })
    }
}
// Matches the device constant array, including both padding regions.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Info {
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
// The runtime lends the unpublished slot for synchronous reservation retries.
pub unsafe fn create(id: i32, a: &MapAttr, reserve: &mut dyn FnMut(usize) -> Data) -> i32 {
    return_if!(id as usize >= device::SLOTS, EBADF);
    let slot = id as usize;
    let kind = a.ty as u32;
    let creator = std::process::id() as i32;
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let token = (1 << 63) | ((clock(1) << 18) ^ (SEQ.fetch_add(1, Relaxed) << 2));
    let entries = a.max_ents as usize;
    let size = a.value_size as usize;
    if !matches!(kind, HOST | PER_THREAD_HOST) {
        device::map_context()
    }
    if kind == KERNEL {
        let external = a.kernel_bpf_map_id != 0;
        let len = if external { size } else { size * entries };
        return_if!(len > isize::MAX as usize - size_of::<Array>(), E2BIG);
        let p = reserve(size_of::<Array>() + len).cast::<Array>();
        return_if!(p.is_null(), ENOMEM);
        unsafe {
            p.write(Array {
                kind,
                creator,
                offset: size_of::<Array>() - 8,
                size: a.value_size,
                count: a.max_ents,
                slot: id as u32,
                id: a.kernel_bpf_map_id,
                external,
                token,
            })
        };
        return 0;
    }
    let threads = match kind {
        HOST | DEVICE | HASH => 1,
        PER_THREAD_HOST => a.gpu_thread_count,
        PER_THREAD | RING => {
            let cfg = unsafe { &*config_ptr() };
            if cfg.has_map_gpu_thread_count {
                cfg.map_gpu_thread_count
            } else {
                a.gpu_thread_count
            }
        }
        _ => return ENOTSUP,
    }
    .max(1) as usize;
    let stride = match kind {
        RING => size.checked_add(8),
        _ => size.checked_mul(threads),
    };
    let stride = some_or_return!(stride, E2BIG);
    let buckets = match kind {
        HASH => hash_next_prime(entries),
        _ => 0,
    };
    let mut map = Map {
        slot,
        kind,
        creator,
        token,
        entries,
        key_size: a.key_size as usize,
        threads,
        stride,
        buckets,
        handle: Handle([0; 64]),
        retired: AtomicBool::new(false),
    };
    loop {
        let bytes = map
            .bytes()
            .and_then(|n| n.checked_add(size_of::<Map>()))
            .filter(|&n| n <= isize::MAX as usize);
        let p = bytes.map_or(null_mut(), &mut *reserve).cast::<Map>();
        if !p.is_null() {
            if map.device()
                && !device::allocate(&mut map.slot, token, stride * entries, &mut map.handle)
            {
                return ENOMEM;
            }
            unsafe { p.write(map) };
            return 0;
        }
        if kind != RING || map.threads == 1 {
            return if bytes.is_none() { E2BIG } else { ENOMEM };
        }
        map.threads /= 2;
    }
}
pub fn release(map: &Map, retire: bool) {
    return_if!(!map.device());
    if retire {
        map.retired.store(true, Release);
    }
    device::release(map.slot, map.token);
}
fn next_index(index: Option<usize>, count: usize) -> Result<u32, i32> {
    match index.filter(|&i| i < count) {
        None => Ok(0),
        Some(i) if i + 1 == count => Err(ENOENT),
        Some(i) => Ok((i + 1) as u32),
    }
}
type Emit = unsafe extern "C" fn(*const u8, u64, *mut ());
unsafe fn drain(
    data: *mut u8,
    stride: usize,
    entries: usize,
    threads: usize,
    mut emit: impl FnMut(*const u8, u64),
) {
    return_if!(entries == 0);
    let Some(thread_bytes) = ring_thread_bytes(stride, entries) else {
        return;
    };
    fence(Acquire);
    for i in 0..threads {
        let h = data.wrapping_add(i * thread_bytes);
        // The ring layout covers each aligned pair of atomics and the dirty word.
        let (head, tail) = unsafe {
            let dirty = h.add(16).cast::<u32>().read_unaligned();
            let words = h.cast::<AtomicU64>();
            if dirty != 0 || !words.is_aligned() {
                break;
            }
            (&*words, &*words.add(1))
        };
        if head.load(Acquire) != tail.load(Acquire) {
            let index = head.fetch_add(1, SeqCst) as usize % entries;
            let page = h.wrapping_add(HEADER + index * stride);
            let n = unsafe { page.cast::<u64>().read_unaligned() };
            if n <= (stride - 8) as u64 {
                emit(page.wrapping_add(8), n)
            }
        }
    }
}
// The first two fields are common to kernel arrays and ordinary maps. Do not
// form a Map reference to the shorter kernel allocation.
#[repr(C)]
pub struct Header {
    kind: u32,
    creator: i32,
}
// Keep the writable tail derived from the original slab pointer, outside
// the shared reference to the checked header.
enum Storage<'a> {
    Kernel(&'a Array, Data),
    Regular(&'a Map, Data),
}
// The runtime keeps the slab live for the call and shares a lock across
// descriptor aliases. The returned borrow must not escape that call.
unsafe fn live<'a>(id: i32, expected: Option<u32>) -> Option<Storage<'a>> {
    let kind = map_type(id);
    return_if!(!map_is_gpu(kind), None);
    return_if!(expected.is_some_and(|k| k != kind as u32), None);
    let p = bpftime_map_storage(id).cast::<u8>();
    return_if!(p.is_null(), None);
    let kind = kind as u32;
    let layout = match kind {
        KERNEL => Layout::new::<Array>(),
        _ => Layout::new::<Map>(),
    };
    let (base, len) = state_mapping()?;
    let offset = p.addr().checked_sub(base.addr())?;
    (p.addr().is_multiple_of(layout.align()) && layout.size() <= len.checked_sub(offset)?)
        .then_some(())?;
    // Check the common prefix before borrowing either complete layout.
    unsafe {
        return_if!((*p.cast::<Header>()).kind != kind, None);
        Some(if kind == KERNEL {
            let a = &*p.cast::<Array>();
            Kernel(a, p.wrapping_add(8 + a.offset))
        } else {
            Regular(&*p.cast(), p.wrapping_add(size_of::<Map>()))
        })
    }
}
fn locked<T>(id: i32, f: impl FnOnce() -> Result<T, i32>) -> Result<T, i32> {
    with_map_lock(id, 0, |lock| {
        let _guard = lock.acquire()?;
        f()
    })
    .ok_or(EBADF)?
}
// Only the final release reaches here. Importers close hash views without
// retiring the creator's allocation.
pub unsafe fn destroy(data: Data) {
    // The common prefix selects which allocation the runtime is releasing.
    unsafe {
        let h = &*data.cast::<Header>();
        match h.kind {
            KERNEL => (*data.cast::<Array>()).close(),
            HASH => release(&*data.cast(), h.creator == std::process::id() as i32),
            DEVICE | PER_THREAD => release(&*data.cast(), true),
            _ => (),
        }
    }
}

/// # Safety
/// Keep the map live and provide a readable key of the map's key size.
/// Copy the borrowed result before its storage is reused or freed.
pub unsafe extern "C" fn lookup(id: i32, key: Key, _sys: bool) -> Data {
    unsafe { Map::access(id, key, Op::Lookup) }.unwrap_or(null_mut())
}
/// # Safety
/// Keep the map live and provide a readable key and full value buffer,
/// including all thread slots for per-thread maps.
pub unsafe extern "C" fn update(id: i32, key: Key, value: Key, flags: u64, _sys: bool) -> i64 {
    unsafe { Map::access(id, key, Op::Update(value, flags)) }.map_or_else(i64::from, |_| 0)
}
/// # Safety
/// Keep the map live and provide a readable key of the map's key size.
pub unsafe extern "C" fn delete(id: i32, key: Key, _sys: bool) -> i64 {
    unsafe { Map::access(id, key, Op::Delete) }.map_or_else(i64::from, |_| 0)
}
/// # Safety
/// Keep the map live. `key` must be null or readable for one key and `out`
/// must be writable for one key.
pub unsafe extern "C" fn next_key(id: i32, key: Key, out: Data, _sys: bool) -> i32 {
    let storage = some_or_return!(unsafe { live(id, None) }, EBADF);
    locked(id, || {
        return_if!(
            matches!(storage, Regular(m, _) if m.kind == RING),
            Err(ENOTSUP)
        );
        return_if!(out.is_null(), Err(EINVAL));
        let count = match storage {
            Kernel(a, _) => a.count as usize,
            Regular(m, _) if m.kind != HASH => m.entries,
            Regular(m, data) => {
                let (table, key) = unsafe { m.buckets(data, key) };
                let first = key
                    .and_then(|k| m.index(table, k, false).ok())
                    .map_or(0, |i| i + 1);
                let next = table
                    .chunks_exact(4 + m.key_size)
                    .skip(first)
                    .find(|b| b[0] != 0)
                    .ok_or(ENOENT)?;
                unsafe { ptr::copy(next[4..].as_ptr(), out, m.key_size) };
                return Ok(());
            }
        };
        let index =
            (!key.is_null()).then(|| (unsafe { key.cast::<u32>().read_unaligned() }) as usize);
        unsafe { out.cast::<u32>().write_unaligned(next_index(index, count)?) };
        Ok(())
    })
    .err()
    .unwrap_or(0)
}
/// # Safety
/// Keep the map storage for `id` mapped and live throughout the call.
pub unsafe fn thread_count(id: i32) -> u64 {
    match unsafe { live(id, None) } {
        Some(Regular(m, _)) => m.threads as u64,
        _ => 0,
    }
}
/// # Safety
/// Keep the ring and `ctx` live while polling. `emit` may read each record
/// only for the duration of the callback.
pub unsafe fn bpftime_gpu_poll_ringbuf(id: i32, ctx: Addr, emit: Emit) -> i32 {
    return_if!(!crate::register(), ENOTSUP);
    let Some(Regular(m, data)) = (unsafe { live(id, Some(RING)) }) else {
        return EBADF;
    };
    let send = |p, n| unsafe { emit(p, n, ctx.cast()) };
    unsafe { drain(data, m.stride, m.entries, m.threads, send) };
    0
}

pub unsafe fn descriptors() -> Vec<Info> {
    let mut info = vec![Info::default(); 1024];
    let imported = bpftime_mode() == 1;
    for (i, out) in info.iter_mut().enumerate() {
        let id = i as i32;
        let Ok((a, _)) = map_info(id) else { continue };
        let mut desc = Info {
            enabled: 1,
            key: a.key_size,
            size: a.value_size,
            count: a.max_ents,
            kind: a.ty as u32,
            ..Info::default()
        };
        if map_is_gpu(a.ty) {
            let Some(storage) = (unsafe { live(id, Some(desc.kind)) }) else {
                continue;
            };
            if imported && !unsafe { mailbox::register() } {
                continue;
            }
            desc.buffer = match storage {
                Kernel(a, data) => a.address(data),
                Regular(m, host) => {
                    desc.threads = m.threads as u64;
                    match (m.device(), imported) {
                        (true, _) => m.device_address(imported),
                        (_, true) => device::device_pointer(host),
                        _ => host as u64,
                    }
                }
            };
            if desc.buffer == 0 {
                continue;
            }
        }
        *out = desc;
    }
    info
}
#[cfg(test)]
fn drain_values(ring: &mut [u64], stride: usize, entries: usize) -> Vec<u64> {
    let bytes = ring_thread_bytes(stride, entries).unwrap();
    let threads = std::mem::size_of_val(ring) / bytes;
    let mut values = vec![];
    // Every complete thread is backed by aligned words in this slice.
    let data = ring.as_mut_ptr().cast();
    unsafe {
        drain(data, stride, entries, threads, |p, n| {
            assert_eq!(n as usize, stride - 8);
            values.push(match n {
                4 => u64::from(p.cast::<u32>().read_unaligned()),
                8 => p.cast::<u64>().read_unaligned(),
                _ => unreachable!(),
            });
        });
    }
    values
}
#[test]
fn ring_wrap_and_dirty_thread() {
    let mut ring = [2, 3, 0, 8, 42, 8, 0, 0, 1, 1, 8, 27, 8, 0];
    assert_eq!(drain_values(&mut ring, 16, 2), [42]);
    assert_eq!((ring[0], ring[7]), (3, 0));
}

#[test]
fn ring_drains_every_thread_with_one_four_byte_value() {
    // Each 24-byte header and 12-byte record occupies 40 bytes with padding.
    let mut ring = [[0, 1, 0, 4, 11], [0, 1, 0, 4, 22], [0, 1, 0, 4, 33]];
    assert_eq!(drain_values(ring.as_flattened_mut(), 12, 1), [11, 22, 33]);
    assert_eq!(ring.map(|thread| thread[0]), [1, 1, 1]);
}

#[cfg(not(native))]
#[test]
fn address_during_transfer_and_retirement() {
    let map = Map {
        kind: DEVICE,
        creator: 0,
        token: 4,
        slot: 7,
        entries: 1,
        threads: 1,
        stride: 8,
        key_size: 4,
        buckets: 0,
        handle: Handle([0; 64]),
        retired: AtomicBool::new(false),
    };
    device::publish_test_view(map.slot, map.token, 0x1000);
    let address = || map.device_address(true);
    let result = map.view(false, |v| {
        std::thread::scope(|s| assert_eq!(s.spawn(address).join().unwrap(), 0x1000));
        release(&map, true);
        assert_eq!(address(), 0);
        assert!(!device::view_released(map.slot));
        assert_eq!(v.base, 0x1000);
    });
    assert_eq!(result, None);
    assert!(device::view_released(map.slot));
}
