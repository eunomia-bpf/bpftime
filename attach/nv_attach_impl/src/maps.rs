//! The runtime reserves and locks the slab. Only offsets into that slab and
//! CUDA IPC export bytes survive a reopen at a different virtual address.
use crate::device::{self, Handle};
use std::{
    ptr::{self, null_mut},
    sync::atomic::{fence, AtomicBool, AtomicU64, Ordering::*},
};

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
    map_is_gpu, map_type, with_map_lock, MapAttr,
};

// Keep each thread's atomic header aligned, matching the device writer.
#[forbid(unsafe_code)]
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
#[forbid(unsafe_code)]
impl Map {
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
            if !self.retired.load(Acquire) {
                return result;
            }
        }
        device::release(self.slot, self.token);
        None
    }
    // Only the hash table follows the scratch value. Buckets can be unaligned.
    fn index(&self, table: &[u8], key: &[u8], insert: bool) -> Result<usize, i32> {
        if self.buckets == 0 {
            return Err(ENOENT);
        }
        let first = hash_bytes(key) as usize % self.buckets;
        let width = 4 + self.key_size;
        for i in (first..self.buckets).chain(0..first) {
            let b = &table[i * width..][..width];
            if b[0] == 0 {
                return if insert { Ok(i) } else { Err(ENOENT) };
            }
            if &b[4..] == key {
                return Ok(i);
            }
        }
        Err(if insert { ENOSPC } else { ENOENT })
    }
}
impl Map {
    // The slab lock gives exclusive access to the buckets, never to the
    // scratch value, which may itself be an input to this operation.
    unsafe fn access(&self, data: *mut u8, key: *const u8, op: Op) -> Result<*mut u8, i32> {
        if key.is_null() {
            return Err(EINVAL);
        }
        let write = matches!(op, Op::Update(..));
        match op {
            _ if self.kind == RING => return Err(ENOTSUP),
            Op::Update(_, flags) if flags as u32 > 2 => return Err(EINVAL),
            Op::Delete if self.kind != HASH => return Err(EINVAL),
            _ => (),
        }
        let (i, bucket) = if self.kind == HASH {
            let width = 4 + self.key_size;
            let table = std::slice::from_raw_parts_mut(data.add(self.stride), width * self.buckets);
            let key = std::slice::from_raw_parts(key, self.key_size);
            let i = self.index(table, key, write)?;
            let b = &mut table[i * width..][..width];
            if matches!(op, Op::Delete) {
                b[0] = 0;
                return Ok(data);
            }
            (i, write.then_some((b, key)))
        } else {
            (key.cast::<u32>().read_unaligned() as usize, None)
        };
        if i < self.entries && matches!(op, Op::Update(_, 1)) {
            return Err(EEXIST);
        }
        if i >= self.entries {
            return Err(if write { E2BIG } else { ENOENT });
        }
        let off = i * self.stride;
        if !self.device() {
            let p = data.add(off);
            if let Op::Update(value, _) = op {
                ptr::copy(value, p, self.stride);
            }
            fence(if write { Release } else { Acquire });
            return Ok(p);
        }
        let imported = bpftime_mode() == 1;
        let (host, limit) = match op {
            Op::Update(value, _) => (value.cast_mut(), 0),
            _ if option_env!("NV_GDRCOPY") == Some("1") => (data, copy_limit()),
            _ => (data, 0),
        };
        let total = self.stride * self.entries;
        let transfer = |v: &device::View| v.transfer(off, self.stride, host, write, total, limit);
        match self.view(imported, transfer) {
            Some(true) => (),
            None if !imported || self.kind == PER_THREAD => return Err(ENOMEM),
            _ => return Err(EINVAL),
        }
        if let Some((b, key)) = bucket {
            b[4..].copy_from_slice(key);
            b[0] = 1;
        }
        Ok(data)
    }
}
// All pointers below are borrowed for the call. The runtime owns the slab
// allocation and provides the same shared lock across descriptor aliases.
use crate::{
    kernel::{Array, Op},
    mailbox, Addr,
};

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
#[forbid(unsafe_code)]
impl Info {
    fn new(a: &MapAttr) -> Self {
        Self {
            enabled: 1,
            key: a.key_size,
            size: a.value_size,
            count: a.max_ents,
            kind: a.ty as u32,
            ..Self::default()
        }
    }
}

const KERNEL: u32 = 1504;
const EBADF: i32 = -9;
unsafe fn copy_limit() -> u64 {
    let c = &*config_ptr();
    match (c.enable_gpu_gdrcopy, c.gpu_gdrcopy_max_per_key_bytes) {
        (false, _) => 0,
        (true, 0) => u64::MAX,
        (_, n) => n,
    }
}
type Reserve = unsafe extern "C" fn(Addr, usize) -> *mut Map;

/// # Safety
/// Use a free slot and valid attributes. `reserve(ctx, n)` must return null
/// or exclusive, aligned storage of at least `n` bytes for the map's lifetime.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_create(
    id: i32,
    a: &MapAttr,
    ctx: Addr,
    reserve: Reserve,
) -> i32 {
    if id as usize >= device::SLOTS {
        return EBADF;
    }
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
        if len > isize::MAX as usize - size_of::<Array>() {
            return E2BIG;
        }
        let p = reserve(ctx, size_of::<Array>() + len).cast::<Array>();
        if p.is_null() {
            return ENOMEM;
        }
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
        });
        return 0;
    }
    let threads = match kind {
        HOST | DEVICE | HASH => 1,
        PER_THREAD_HOST => a.gpu_thread_count.max(1) as usize,
        PER_THREAD | RING => {
            let cfg = &*config_ptr();
            let n = if cfg.has_map_gpu_thread_count {
                cfg.map_gpu_thread_count
            } else {
                a.gpu_thread_count
            };
            n.max(1) as usize
        }
        _ => return ENOTSUP,
    };
    let Some(stride) = (if kind == RING {
        size.checked_add(8)
    } else {
        size.checked_mul(threads)
    }) else {
        return E2BIG;
    };
    let buckets = if kind == HASH {
        hash_next_prime(entries)
    } else {
        0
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
        let p = bytes.map_or(null_mut(), |n| reserve(ctx, n));
        if !p.is_null() {
            if map.device()
                && !device::allocate(&mut map.slot, token, stride * entries, &mut map.handle)
            {
                return ENOMEM;
            }
            p.write(map);
            return 0;
        }
        if kind != RING || map.threads == 1 {
            return if bytes.is_none() { E2BIG } else { ENOMEM };
        }
        map.threads /= 2;
    }
}
pub fn release(map: &Map, retire: bool) {
    if map.device() {
        if retire {
            map.retired.store(true, Release);
        }
        device::release(map.slot, map.token);
    }
}
pub unsafe fn address(p: *mut Map, imported: bool) -> u64 {
    let m = &*p;
    if m.device() {
        return m.view(imported, |v| v.base).unwrap_or(0);
    }
    let host = p.add(1).cast();
    if !imported {
        return host as u64;
    }
    if cfg!(all(test, not(native))) {
        unreachable!("unexpected host registration");
    }
    device::device_pointer(host)
}

#[forbid(unsafe_code)]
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
    if entries == 0 {
        return;
    }
    let Some(thread_bytes) = ring_thread_bytes(stride, entries) else {
        return;
    };
    fence(Acquire);
    for i in 0..threads {
        let h = data.add(i * thread_bytes);
        if h.add(16).cast::<u32>().read_unaligned() != 0 {
            break;
        }
        if !h.cast::<AtomicU64>().is_aligned() {
            break;
        }
        let head = AtomicU64::from_ptr(h.cast());
        let tail = AtomicU64::from_ptr(h.add(8).cast());
        if head.load(Acquire) != tail.load(Acquire) {
            let index = head.fetch_add(1, SeqCst) as usize % entries;
            let page = h.add(HEADER + index * stride);
            let n = page.cast::<u64>().read_unaligned();
            if n <= (stride - 8) as u64 {
                emit(page.add(8), n)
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
unsafe fn live(id: i32) -> Option<*mut Header> {
    let kind = map_type(id);
    if !map_is_gpu(kind) {
        return None;
    }
    let p = bpftime_map_storage(id).cast::<Header>();
    (p.as_ref()?.kind == kind as u32).then_some(p)
}
unsafe fn locked<T>(id: i32, f: impl FnOnce(*mut Header) -> Result<T, i32>) -> Result<T, i32> {
    let map = live(id).ok_or(EBADF)?;
    with_map_lock(id, 0, |lock| {
        let _guard = lock.acquire()?;
        f(map)
    })
    .ok_or(EBADF)?
}
unsafe fn access(id: i32, key: *const u8, op: Op) -> Result<*mut u8, i32> {
    locked(id, |p| {
        if key.is_null() || matches!(op, Op::Update(v, _) if v.is_null()) {
            return Err(EINVAL);
        }
        if (*p).kind == KERNEL {
            return Array::access(p.cast(), key.cast::<u32>().read_unaligned(), op);
        }
        let map = p.cast::<Map>();
        (*map).access(map.add(1).cast(), key, op)
    })
}
/// # Safety
/// Pass a live map allocation after local users have released their views.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_close(p: *mut Header) {
    if (*p).creator == std::process::id() as i32 {
        return;
    }
    match (*p).kind {
        KERNEL => (*p.cast::<Array>()).close(),
        HASH => release(&*p.cast(), false),
        _ => (),
    }
}
/// # Safety
/// Pass a live map allocation once all users have stopped accessing it.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_destroy(p: *mut Header) {
    let local = (*p).creator == std::process::id() as i32;
    if (*p).kind == KERNEL {
        if local {
            (*p.cast::<Array>()).close()
        }
    } else if local || matches!((*p).kind, DEVICE | PER_THREAD) {
        release(&*p.cast(), true)
    }
}

/// # Safety
/// Keep the map live and provide a readable key of the map's key size.
/// Copy the borrowed result before its storage is reused or freed.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_lookup(id: i32, key: *const u8, _sys: bool) -> *mut u8 {
    access(id, key, Op::Lookup).unwrap_or(null_mut())
}
/// # Safety
/// Keep the map live and provide a readable key and full value buffer,
/// including all thread slots for per-thread maps.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_update(
    id: i32,
    key: *const u8,
    value: *const u8,
    flags: u64,
    _sys: bool,
) -> i64 {
    access(id, key, Op::Update(value, flags))
        .err()
        .unwrap_or(0)
        .into()
}
/// # Safety
/// Keep the map live and provide a readable key of the map's key size.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_delete(id: i32, key: *const u8, _sys: bool) -> i64 {
    access(id, key, Op::Delete).err().unwrap_or(0).into()
}
/// # Safety
/// Keep the map live. `key` must be null or readable for one key and `out`
/// must be writable for one key.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_next_key(
    id: i32,
    key: *const u8,
    out: *mut u8,
    _sys: bool,
) -> i32 {
    locked(id, |p| {
        let kind = (*p).kind;
        if kind == RING {
            return Err(ENOTSUP);
        }
        if out.is_null() {
            return Err(EINVAL);
        }
        let map = p.cast::<Map>();
        if kind == HASH {
            let m = &*map;
            let width = 4 + m.key_size;
            let data = map.add(1).cast::<u8>();
            let table = std::slice::from_raw_parts(data.add(m.stride), width * m.buckets);
            let first = (!key.is_null())
                .then(|| std::slice::from_raw_parts(key, m.key_size))
                .and_then(|k| m.index(table, k, false).ok())
                .map_or(0, |i| i + 1);
            let next = table
                .chunks_exact(width)
                .skip(first)
                .find(|b| b[0] != 0)
                .ok_or(ENOENT)?;
            ptr::copy(next[4..].as_ptr(), out, m.key_size);
            return Ok(());
        }
        let count = if kind == KERNEL {
            (*p.cast::<Array>()).count as usize
        } else {
            (*map).entries
        };
        let index = (!key.is_null()).then(|| key.cast::<u32>().read_unaligned() as usize);
        out.cast::<u32>().write_unaligned(next_index(index, count)?);
        Ok(())
    })
    .err()
    .unwrap_or(0)
}
/// # Safety
/// Keep the map storage for `id` mapped and live throughout the call.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_thread_count(id: i32) -> u64 {
    live(id)
        .filter(|p| (**p).kind != KERNEL)
        .map_or(0, |p| (*p.cast::<Map>()).threads as u64)
}
/// # Safety
/// Keep the ring and `ctx` live while polling. `emit` may read each record
/// only for the duration of the callback.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_poll_ringbuf(id: i32, ctx: Addr, emit: Emit) -> i32 {
    let Some(p) = live(id).filter(|p| (**p).kind == RING) else {
        return EBADF;
    };
    let p = p.cast::<Map>();
    let m = &*p;
    let data = p.add(1).cast();
    drain(data, m.stride, m.entries, m.threads, |p, n| {
        emit(p, n, ctx.cast())
    });
    0
}

pub unsafe fn descriptors() -> Vec<Info> {
    let mut info = vec![Info::default(); 1024];
    let imported = bpftime_mode() == 1;
    for (i, out) in info.iter_mut().enumerate() {
        let id = i as i32;
        let Ok((a, _)) = map_info(id) else { continue };
        let kind = a.ty;
        let mut desc = Info::new(&a);
        if map_is_gpu(a.ty) {
            let Some(p) = live(id) else { continue };
            if kind as u32 != (*p).kind || (imported && !mailbox::register()) {
                continue;
            }
            if kind as u32 == KERNEL {
                desc.buffer = Array::address(p.cast());
            } else {
                desc.buffer = address(p.cast(), imported);
                desc.threads = (*p.cast::<Map>()).threads as u64;
            }
            if desc.buffer == 0 {
                continue;
            }
        }
        *out = desc;
    }
    info
}
#[test]
fn ring_wrap_and_dirty_thread() {
    let mut ring = [2u64, 3, 0, 8, 42, 8, 0, 0, 1, 1, 8, 27, 8, 0];
    let mut sum = 0u64;
    unsafe {
        drain(ring.as_mut_ptr().cast(), 16, 2, 2, |p, n| {
            assert_eq!(n, 8);
            sum += p.cast::<u64>().read_unaligned();
        })
    }
    assert_eq!((sum, ring[0], ring[7]), (42, 3, 0));
}

#[test]
fn ring_drains_every_thread_with_one_four_byte_value() {
    // Each 24-byte header and 12-byte record occupies 40 bytes with padding.
    let mut ring = [[0u64, 1, 0, 4, 11], [0, 1, 0, 4, 22], [0, 1, 0, 4, 33]];
    let mut values = Vec::new();
    unsafe {
        drain(ring.as_mut_ptr().cast(), 12, 1, ring.len(), |p, n| {
            assert_eq!(n, 4);
            values.push(p.cast::<u32>().read_unaligned());
        })
    }
    assert_eq!(values, [11, 22, 33]);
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
    let address = || unsafe { address((&raw const map).cast_mut(), true) };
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
