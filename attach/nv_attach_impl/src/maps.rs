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

extern "C" {
    fn bpftime_rs_hash_next_prime(n: usize) -> usize;
    fn bpftime_rs_hash_hash(key: *const u8, len: usize) -> u64;
}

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
            let result = unsafe {
                device::with_view(
                    self.slot,
                    self.token,
                    imported,
                    self.handle,
                    self.kind == PER_THREAD,
                    f,
                )
            };
            if !self.retired.load(Acquire) {
                return result;
            }
        }
        device::release(self.slot, self.token);
        None
    }
    // The caller holds the runtime slab lock. The value scratch space is
    // followed by unaligned [occupancy:4, key:key_size] buckets.
    unsafe fn index(&self, data: *mut u8, key: *const u8, insert: bool) -> Result<usize, i32> {
        if key.is_null() {
            return Err(EINVAL);
        }
        if self.kind != HASH {
            return Ok(key.cast::<u32>().read_unaligned() as usize);
        }
        if self.buckets == 0 {
            return Err(ENOENT);
        }
        let first = bpftime_rs_hash_hash(key, self.key_size) as usize % self.buckets;
        for i in (first..self.buckets).chain(0..first) {
            let b = self.bucket(data, i);
            if *b == 0 {
                return if insert { Ok(i) } else { Err(ENOENT) };
            }
            if std::slice::from_raw_parts(b.add(4), self.key_size)
                == std::slice::from_raw_parts(key, self.key_size)
            {
                return Ok(i);
            }
        }
        Err(if insert { ENOSPC } else { ENOENT })
    }
    unsafe fn bucket(&self, data: *mut u8, i: usize) -> *mut u8 {
        data.add(self.stride + i * (4 + self.key_size))
    }
    unsafe fn access(
        &self,
        data: *mut u8,
        i: usize,
        imported: bool,
        value: *const u8,
        limit: u64,
    ) -> Result<*mut u8, i32> {
        let write = !value.is_null();
        if i >= self.entries {
            return Err(if write { E2BIG } else { ENOENT });
        }
        let off = i * self.stride;
        if !self.device() {
            let p = data.add(off);
            if write {
                ptr::copy(value, p, self.stride);
            }
            fence(if write { Release } else { Acquire });
            return Ok(p);
        }
        let host = if write { value.cast_mut() } else { data };
        let ok = self
            .view(imported, |v| {
                v.transfer(
                    off,
                    self.stride,
                    host,
                    write,
                    self.stride * self.entries,
                    limit,
                )
            })
            .ok_or(if imported && self.kind != PER_THREAD {
                EINVAL
            } else {
                ENOMEM
            })?;
        if !ok {
            return Err(EINVAL);
        }
        Ok(data)
    }
}
// All pointers below are borrowed for the call. The runtime owns the slab
// allocation and provides the same shared lock across descriptor aliases.
use crate::{
    bpftime_rs_clock,
    kernel::{Array, Op},
    mailbox, Addr, Str,
};

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Attr {
    pub kind: u32,
    pub key: u32,
    pub size: u32,
    pub count: u32,
    flags: u64,
    ifindex: u32,
    btf: [u32; 4],
    extra: u64,
    kernel_id: u32,
    pub threads: u64,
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

extern "C" {
    pub fn bpftime_map_storage(id: i32) -> *mut Map;
    fn bpftime_map_get_info(id: i32, attr: *mut Attr, name: *mut Str, kind: *mut u32) -> i32;
    fn bpftime_rs_map_is_gpu(kind: u32) -> bool;
    fn bpftime_map_lock(id: i32, index: usize) -> Addr;
    fn bpftime_shm_lock_acquire(lock: Addr, sys: bool) -> i32;
    fn bpftime_shm_lock_release(lock: Addr);
    fn bpftime_mode() -> i32;
    fn bpftime_gpu_config(threads: *mut u64) -> u64;
}
const KERNEL: u32 = 1504;
const EBADF: i32 = -9;
type Reserve = unsafe extern "C" fn(Addr, usize) -> *mut Map;

/// # Safety
/// Use a free slot and valid attributes. `reserve(ctx, n)` must return null
/// or exclusive, aligned storage of at least `n` bytes for the map's lifetime.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_create(
    id: i32,
    a: &Attr,
    ctx: Addr,
    reserve: Reserve,
) -> i32 {
    if id as usize >= device::SLOTS {
        return EBADF;
    }
    let slot = id as usize;
    let kind = a.kind;
    let creator = std::process::id() as i32;
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let token = (1 << 63) | ((bpftime_rs_clock(1) << 18) ^ (SEQ.fetch_add(1, Relaxed) << 2));
    let entries = a.count as usize;
    let size = a.size as usize;
    let key_size = a.key as usize;
    if !matches!(kind, HOST | PER_THREAD_HOST) {
        device::map_context()
    }
    if kind == KERNEL {
        let external = a.kernel_id != 0;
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
            size: a.size,
            count: a.count,
            slot: id as u32,
            id: a.kernel_id,
            external,
            token,
        });
        return 0;
    }
    let mut threads = a.threads;
    if kind != PER_THREAD_HOST {
        bpftime_gpu_config(&mut threads);
    }
    let threads = threads as usize;
    let threads = match kind {
        HOST | DEVICE | HASH => 1,
        PER_THREAD | PER_THREAD_HOST | RING => threads.max(1),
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
        bpftime_rs_hash_next_prime(entries)
    } else {
        0
    };
    let mut map = Map {
        slot,
        kind,
        creator,
        token,
        entries,
        key_size,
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
    let mut ptr = 0;
    if device::cuMemHostGetDevicePointer_v2(&mut ptr, host, 0) == 0 {
        ptr
    } else {
        0
    }
}
unsafe fn lookup(p: *mut Map, key: *const u8, imported: bool, limit: u64) -> *mut u8 {
    let m = &*p;
    if m.kind == RING {
        return null_mut();
    }
    let data = p.add(1).cast();
    m.index(data, key, false)
        .and_then(|i| m.access(data, i, imported, ptr::null(), limit))
        .unwrap_or(null_mut())
}
unsafe fn update(p: *mut Map, key: *const u8, value: *const u8, flags: u64, imported: bool) -> i32 {
    let m = &*p;
    if m.kind == RING {
        return ENOTSUP;
    }
    if flags as u32 > 2 || value.is_null() {
        return EINVAL;
    }
    let data = p.add(1).cast();
    let i = match m.index(data, key, true) {
        Ok(i) => i,
        Err(e) => return e,
    };
    if i < m.entries && flags == 1 {
        return EEXIST;
    }
    if let Err(e) = m.access(data, i, imported, value, 0) {
        return e;
    }
    if m.kind == HASH {
        let b = m.bucket(data, i);
        ptr::copy(key, b.add(4), m.key_size);
        *b = 1;
    }
    0
}
unsafe fn delete(p: *mut Map, key: *const u8) -> i32 {
    let m = &*p;
    if m.kind != HASH {
        return if m.kind == RING { ENOTSUP } else { EINVAL };
    }
    let data = p.add(1).cast();
    match m.index(data, key, false) {
        Ok(i) => {
            *m.bucket(data, i) = 0;
            0
        }
        Err(e) => e,
    }
}
unsafe fn next(p: *mut Map, key: *const u8, next: *mut u8) -> i32 {
    let m = &*p;
    if m.kind == RING {
        return ENOTSUP;
    }
    if next.is_null() {
        return EINVAL;
    }
    let data = p.add(1).cast();
    let index = m.index(data, key, false).ok();
    if m.kind == HASH {
        for i in index.map_or(0, |i| i + 1)..m.buckets {
            let b = m.bucket(data, i);
            if *b != 0 {
                ptr::copy(b.add(4), next, m.key_size);
                return 0;
            }
        }
        return ENOENT;
    }
    let n = index.filter(|&i| i < m.entries).map_or(0, |i| i + 1);
    if n != 0 && n == m.entries {
        return ENOENT;
    }
    next.cast::<u32>().write_unaligned(n as u32);
    0
}
type Emit = unsafe extern "C" fn(*const u8, u64, *mut ());
unsafe fn drain(
    data: *mut u8,
    stride: usize,
    entries: usize,
    threads: usize,
    ctx: *mut (),
    emit: Emit,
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
                emit(page.add(8), n, ctx)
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
    let mut kind = 0;
    if bpftime_map_get_info(id, null_mut(), null_mut(), &mut kind) < 0
        || !bpftime_rs_map_is_gpu(kind)
    {
        return None;
    }
    let p = bpftime_map_storage(id).cast::<Header>();
    (p.as_ref()?.kind == kind).then_some(p)
}
unsafe fn locked<T>(id: i32, sys: bool, f: impl FnOnce(*mut Header) -> T) -> Result<T, i32> {
    let map = live(id).ok_or(EBADF)?;
    let lock = bpftime_map_lock(id, 0);
    if lock.is_null() {
        return Err(EBADF);
    }
    let rc = bpftime_shm_lock_acquire(lock, sys);
    if rc != 0 {
        return Err(rc);
    }
    let result = f(map);
    bpftime_shm_lock_release(lock);
    Ok(result)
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
pub unsafe extern "C" fn bpftime_gpu_map_lookup(id: i32, key: *const u8, sys: bool) -> *mut u8 {
    locked(id, sys, |p| {
        if key.is_null() {
            return null_mut();
        }
        if (*p).kind == KERNEL {
            return Array::access(p.cast(), key, Op::Lookup).unwrap_or(null_mut());
        }
        let limit = if option_env!("NV_GDRCOPY") == Some("1") {
            bpftime_gpu_config(null_mut())
        } else {
            0
        };
        lookup(p.cast(), key, bpftime_mode() == 1, limit)
    })
    .unwrap_or(null_mut())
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
    sys: bool,
) -> i64 {
    locked(id, sys, |p| {
        if key.is_null() || value.is_null() {
            return EINVAL;
        }
        if (*p).kind == KERNEL {
            return Array::access(p.cast(), key, Op::Update(value, flags))
                .err()
                .unwrap_or(0);
        }
        update(p.cast(), key, value, flags, bpftime_mode() == 1)
    })
    .unwrap_or_else(|e| e)
    .into()
}
/// # Safety
/// Keep the map live and provide a readable key of the map's key size.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_delete(id: i32, key: *const u8, sys: bool) -> i64 {
    locked(id, sys, |p| {
        if key.is_null() {
            return EINVAL;
        }
        if (*p).kind == KERNEL {
            return Array::access(p.cast(), key, Op::Delete).err().unwrap_or(0);
        }
        delete(p.cast(), key)
    })
    .unwrap_or_else(|e| e)
    .into()
}
/// # Safety
/// Keep the map live. `key` must be null or readable for one key and `out`
/// must be writable for one key.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_map_next_key(
    id: i32,
    key: *const u8,
    out: *mut u8,
    sys: bool,
) -> i32 {
    locked(id, sys, |p| {
        if (*p).kind != KERNEL {
            return next(p.cast(), key, out);
        }
        if out.is_null() {
            return EINVAL;
        }
        let count = (*p.cast::<Array>()).count;
        let i = if key.is_null() {
            count
        } else {
            key.cast::<u32>().read_unaligned()
        };
        if i < count && i + 1 == count {
            return ENOENT;
        }
        out.cast::<u32>()
            .write_unaligned(if i < count { i + 1 } else { 0 });
        0
    })
    .unwrap_or_else(|e| e)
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
    let m = &*p.cast::<Map>();
    drain(
        p.cast::<Map>().add(1).cast(),
        m.stride,
        m.entries,
        m.threads,
        ctx.cast(),
        emit,
    );
    0
}

pub unsafe fn descriptors() -> Vec<Info> {
    let mut info = vec![Info::default(); 1024];
    let imported = bpftime_mode() == 1;
    for (i, out) in info.iter_mut().enumerate() {
        let id = i as i32;
        let mut a = Attr::default();
        let mut kind = 0;
        if bpftime_map_get_info(id, &mut a, null_mut(), &mut kind) < 0 {
            continue;
        }
        let (mut buffer, mut threads) = (0, 0);
        if bpftime_rs_map_is_gpu(a.kind) {
            let Some(p) = live(id) else { continue };
            if kind != (*p).kind || (imported && !mailbox::register()) {
                continue;
            }
            if kind == KERNEL {
                buffer = Array::address(p.cast());
            } else {
                buffer = address(p.cast(), imported);
                threads = (*p.cast::<Map>()).threads as u64;
            }
            if buffer == 0 {
                continue;
            }
        }
        *out = Info {
            enabled: 1,
            key: a.key,
            size: a.size,
            count: a.count,
            kind: a.kind,
            pad: 0,
            buffer,
            threads,
        };
    }
    info
}
#[test]
fn ring_wrap_and_dirty_thread() {
    unsafe extern "C" fn emit(p: *const u8, n: u64, ctx: *mut ()) {
        if n == 8 {
            *ctx.cast::<u64>() += p.cast::<u64>().read_unaligned();
        }
    }
    let mut ring = [2u64, 3, 0, 8, 42, 8, 0, 0, 1, 1, 8, 27, 8, 0];
    let mut sum = 0u64;
    unsafe {
        drain(
            ring.as_mut_ptr().cast(),
            16,
            2,
            2,
            (&raw mut sum).cast(),
            emit,
        )
    }
    assert_eq!((sum, ring[0], ring[7]), (42, 3, 0));
}

#[test]
fn ring_drains_every_thread_with_one_four_byte_value() {
    unsafe extern "C" fn emit(p: *const u8, n: u64, ctx: *mut ()) {
        if n == 4 {
            (*ctx.cast::<Vec<u32>>()).push(p.cast::<u32>().read_unaligned());
        }
    }
    // Each 24-byte header and 12-byte record occupies 40 bytes with padding.
    let mut ring = [[0u64, 1, 0, 4, 11], [0, 1, 0, 4, 22], [0, 1, 0, 4, 33]];
    let mut values = Vec::<u32>::new();
    unsafe {
        drain(
            ring.as_mut_ptr().cast(),
            12,
            1,
            ring.len(),
            (&raw mut values).cast(),
            emit,
        )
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
