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
struct Map {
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
    fn view<T>(&self, agent: bool, f: impl FnOnce(&device::View) -> T) -> Option<T> {
        if !self.retired.load(Acquire) {
            let result = unsafe {
                device::with_view(
                    self.slot,
                    self.token,
                    agent,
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
        agent: bool,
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
            .view(agent, |v| {
                v.transfer(
                    off,
                    self.stride,
                    host,
                    write,
                    self.stride * self.entries,
                    limit,
                )
            })
            .ok_or(if agent && self.kind != PER_THREAD {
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
type Reserve = unsafe extern "C" fn(*mut (), usize) -> *mut Map;
#[no_mangle]
unsafe extern "C" fn nv_map_create(
    slot: usize,
    kind: u32,
    creator: i32,
    token: u64,
    entries: usize,
    key_size: usize,
    size: usize,
    threads: usize,
    ctx: *mut (),
    reserve: Reserve,
) -> i32 {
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
#[no_mangle]
extern "C" fn nv_threads(map: &Map) -> usize {
    map.threads
}
#[no_mangle]
extern "C" fn nv_release(map: &Map, retire: bool) {
    if map.device() {
        if retire {
            map.retired.store(true, Release);
        }
        device::release(map.slot, map.token);
    }
}
#[no_mangle]
unsafe extern "C" fn nv_address(p: *mut Map, agent: bool) -> u64 {
    let m = &*p;
    if m.device() {
        return m.view(agent, |v| v.base).unwrap_or(0);
    }
    let host = p.add(1).cast();
    if !agent {
        return host as u64;
    }
    if cfg!(test) {
        unreachable!("unexpected host registration");
    }
    let mut ptr = 0;
    if device::cuMemHostGetDevicePointer_v2(&mut ptr, host, 0) == 0 {
        ptr
    } else {
        0
    }
}
#[no_mangle]
unsafe extern "C" fn nv_lookup(p: *mut Map, key: *const u8, agent: bool, limit: u64) -> *mut u8 {
    let m = &*p;
    if m.kind == RING {
        return null_mut();
    }
    let data = p.add(1).cast();
    m.index(data, key, false)
        .and_then(|i| m.access(data, i, agent, ptr::null(), limit))
        .unwrap_or(null_mut())
}
#[no_mangle]
unsafe extern "C" fn nv_update(
    p: *mut Map,
    key: *const u8,
    value: *const u8,
    flags: u64,
    agent: bool,
) -> i32 {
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
    if let Err(e) = m.access(data, i, agent, value, 0) {
        return e;
    }
    if m.kind == HASH {
        let b = m.bucket(data, i);
        ptr::copy(key, b.add(4), m.key_size);
        *b = 1;
    }
    0
}
#[no_mangle]
unsafe extern "C" fn nv_delete(p: *mut Map, key: *const u8) -> i32 {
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
#[no_mangle]
unsafe extern "C" fn nv_next(p: *mut Map, key: *const u8, next: *mut u8) -> i32 {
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
#[no_mangle]
unsafe extern "C" fn nv_drain(p: *mut Map, ctx: *mut (), emit: Emit) {
    let m = &*p;
    drain(p.add(1).cast(), m.stride, m.entries, m.threads, ctx, emit)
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
    let address = || unsafe { nv_address((&raw const map).cast_mut(), true) };
    let result = map.view(false, |v| {
        std::thread::scope(|s| assert_eq!(s.spawn(address).join().unwrap(), 0x1000));
        nv_release(&map, true);
        assert_eq!(address(), 0);
        assert!(!device::view_released(map.slot));
        assert_eq!(v.base, 0x1000);
    });
    assert_eq!(result, None);
    assert!(device::view_released(map.slot));
}
