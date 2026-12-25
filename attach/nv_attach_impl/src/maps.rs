#![allow(unsafe_code)]
//! The runtime reserves and locks the slab. Only offsets into that slab and
//! CUDA IPC export bytes survive a reopen at a different virtual address.
use crate::{device, mailbox, Addr};
use bpftime_attach_common::sys::{EEXIST, EINVAL, ENOENT, ENOMEM, ENOSPC, EOPNOTSUPP as ENOTSUP};
use bpftime_runtime::{
    bpftime_mode, clock, config_ptr, device_storage, gpu::*, handler_fields, hash_bytes,
    hash_next_prime, map_is_gpu, next_array_key, return_if, some_or_return, with_map_lock,
    DeviceOp as Op, MapAttr,
};
use std::{
    ptr::{self, null_mut},
    sync::atomic::{fence, AtomicBool, AtomicU64, Ordering::*},
};
use Op::*;

pub(super) type Data = *mut u8;
pub(super) type Key = *const u8;
const EBADF: i32 = -9;
const E2BIG: i32 = -7;
const HEADER: usize = 24; // head, tail, dirty and padding

// Keep each thread's atomic header aligned, matching the device writer.
fn ring_thread_bytes(stride: usize, entries: usize) -> Option<usize> {
    stride
        .checked_mul(entries)?
        .checked_add(HEADER)?
        .checked_next_multiple_of(8)
}

#[repr(C)]
pub(crate) struct Map {
    pub(super) kind: i32,
    creator: i32,
    pub(super) token: u64,
    pub(super) slot: usize,
    pub(super) entries: usize,
    pub(super) stride: usize,
    width: usize,
    pub(super) handle: device::Handle,
    pub(super) retired: AtomicBool,
    pub(super) kernel_id: u32,
}

impl Map {
    pub(crate) fn device_address(&self, imported: bool) -> u64 {
        self.view(imported, |v| v.base).unwrap_or(0)
    }

    pub(super) fn device(&self) -> bool {
        matches!(self.kind, HASH | PER_THREAD | DEVICE)
    }

    pub(super) fn new(slot: usize, token: u64, a: &MapAttr) -> Option<Self> {
        let size = a.value_size as usize;
        let entries = a.max_ents as usize;
        let stride = match a.ty {
            RING => size.checked_add(8)?,
            PER_THREAD | PER_THREAD_HOST => size.checked_mul(a.gpu_thread_count as usize)?,
            _ => size,
        };
        // Check the full allocation even when only a scratch value is in SHM.
        stride.checked_mul(entries)?;
        Some(Self {
            slot,
            token,
            entries,
            stride,
            kind: a.ty,
            creator: std::process::id() as i32,
            width: 4 + a.key_size as usize,
            kernel_id: a.kernel_bpf_map_id,
            handle: device::Handle([0; 64]),
            retired: AtomicBool::new(false),
        })
    }

    fn bytes(&self, threads: usize) -> Option<usize> {
        let len = match self.kind {
            RING => ring_thread_bytes(self.stride, self.entries)?.checked_mul(threads)?,
            HASH => self
                .stride
                .checked_add(hash_next_prime(self.entries).checked_mul(self.width)?)?,
            KERNEL if self.kernel_id != 0 => self.stride,
            DEVICE | PER_THREAD => self.stride,
            _ => self.stride * self.entries,
        };
        let bytes = len.checked_add(size_of::<Map>())?;
        (bytes <= isize::MAX as usize).then_some(bytes)
    }

    // Only the hash table follows the scratch value. Buckets can be unaligned.
    fn index(&self, table: &[u8], key: &[u8], insert: bool) -> Result<usize, i32> {
        let buckets = table.chunks_exact(self.width).enumerate();
        let first = (hash_bytes(key) as usize)
            .checked_rem(buckets.len())
            .ok_or(-ENOENT)?;
        for (i, b) in buckets.clone().skip(first).chain(buckets.take(first)) {
            return_if!(b[0] == 0 && !insert, Err(-ENOENT));
            return_if!(b[0] == 0 || &b[4..] == key, Ok(i));
        }
        Err(if insert { -ENOSPC } else { -ENOENT })
    }

    pub(super) unsafe fn access(id: i32, key: Key, op: Op) -> Result<Data, i32> {
        let (m, data, len) = unsafe { live(id) }.ok_or(EBADF)?;
        with_map_lock(id, 0, |lock| {
            let _guard = lock.acquire()?;
            return_if!(key.is_null() && !matches!(op, Next(_)), Err(-EINVAL));
            return_if!(matches!(op, Update(v, _) if v.is_null()), Err(-EINVAL));
            return_if!(m.kind == RING, Err(-ENOTSUP));
            let index = || unsafe { key.cast::<u32>().read_unaligned() };
            match op {
                Next(out) if out.is_null() => return Err(-EINVAL),
                Next(out) if m.kind != HASH => {
                    return unsafe { next_array_key(key, out, m.entries as u32) }
                }
                _ if m.kind == KERNEL => return unsafe { m.kernel_access(data, index(), op) },
                Update(_, f) if f as u32 > 2 => return Err(-EINVAL),
                _ => {}
            }
            let write = matches!(op, Update(..));
            let (i, bucket) = if m.kind == HASH {
                // The caller holds the slab lock. A key can point into the scratch
                // value, so borrow only the disjoint bucket region until unlock.
                let bytes = len.checked_sub(m.stride).ok_or(EBADF)?;
                let table = unsafe { std::slice::from_raw_parts_mut(data.add(m.stride), bytes) };
                let key = (!key.is_null())
                    .then(|| unsafe { std::slice::from_raw_parts(key, m.width - 4) });
                let found = key.ok_or(-ENOENT).and_then(|k| m.index(table, k, write));
                if let Next(out) = op {
                    let first = found.map_or(0, |i| i + 1);
                    let mut iter = table.chunks_exact(m.width).skip(first);
                    let b = iter.find(|b| b[0] != 0).ok_or(-ENOENT)?;
                    unsafe { ptr::copy(b[4..].as_ptr(), out, m.width - 4) };
                    return Ok(out);
                }
                let i = found?;
                let b = &mut table[i * m.width..][..m.width];
                if matches!(op, Delete) {
                    b[0] = 0;
                    return Ok(data);
                }
                (i, write.then_some((b, key.ok_or(-EINVAL)?)))
            } else {
                return_if!(matches!(op, Delete), Err(-EINVAL));
                (index() as usize, None)
            };
            return_if!(i >= m.entries, Err(if write { E2BIG } else { -ENOENT }));
            return_if!(matches!(op, Update(_, 1)), Err(-EEXIST));
            let off = i * m.stride;
            if !m.device() {
                let p = unsafe { m.direct(&op, data, off) };
                fence(if write { Release } else { Acquire });
                return Ok(p);
            }
            let imported = bpftime_mode() == 1;
            let host = match op {
                Update(value, _) => value.cast_mut(),
                _ => data,
            };
            match m.view(imported, |v| unsafe { v.transfer(m, off, host, write) }) {
                Some(true) => (),
                None if !imported || m.kind == PER_THREAD => return Err(-ENOMEM),
                _ => return Err(-EINVAL),
            }
            // Publish a hash key only after the device copy succeeds.
            if let Some((b, key)) = bucket {
                b[4..].copy_from_slice(key);
                b[0] = 1;
            }
            Ok(data)
        })
        .ok_or(EBADF)?
    }
}

// Matches the device constant array, including both padding regions.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct Info {
    enabled: u32,
    key: u32,
    size: u32,
    count: u32,
    kind: i32,
    pad: u32,
    pub buffer: u64,
    threads: u64,
}
const _: () = assert!(size_of::<Info>() * 1024 == 40960);
// The runtime lends the unpublished slot for synchronous reservation retries.
pub unsafe fn create(id: i32, a: &mut MapAttr, reserve: &mut dyn FnMut(usize) -> Data) -> i32 {
    return_if!(id as usize >= device::SLOTS, EBADF);
    let kind = a.ty;
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let token = (1 << 63) | ((clock(1) << 18) ^ (SEQ.fetch_add(1, Relaxed) << 2));
    if !matches!(kind, HOST | PER_THREAD_HOST) {
        device::map_context()
    }
    let cfg = unsafe { &*config_ptr() };
    a.gpu_thread_count = match kind {
        KERNEL => 0,
        HOST | DEVICE | HASH => 1,
        PER_THREAD | RING if cfg.has_map_gpu_thread_count => cfg.map_gpu_thread_count.max(1),
        PER_THREAD_HOST | PER_THREAD | RING => a.gpu_thread_count.max(1),
        _ => return -ENOTSUP,
    };
    let mut map = some_or_return!(Map::new(id as usize, token, a), E2BIG);
    loop {
        let bytes = map.bytes(a.gpu_thread_count as usize);
        let p = bytes.map_or(null_mut(), &mut *reserve).cast::<Map>();
        if !p.is_null() {
            return_if!(map.device() && !device::allocate(&mut map), -ENOMEM);
            unsafe { p.write(map) };
            return 0;
        }
        if kind != RING || a.gpu_thread_count == 1 {
            return if bytes.is_none() { E2BIG } else { -ENOMEM };
        }
        // Publish the effective count with the descriptor, including ring retries.
        a.gpu_thread_count /= 2;
    }
}

type Emit = unsafe extern "C" fn(*const u8, u64, *mut ());
unsafe fn drain(data: Data, len: usize, map: &Map, mut emit: impl FnMut(*const u8, u64)) {
    let (stride, entries) = (map.stride, map.entries);
    return_if!(entries == 0);
    let thread_bytes = some_or_return!(ring_thread_bytes(stride, entries));
    fence(Acquire);
    for i in 0..len / thread_bytes {
        let h = data.wrapping_add(i * thread_bytes);
        // The ring layout covers each aligned pair of atomics and the dirty word.
        let words = h.cast::<AtomicU64>();
        if !words.is_aligned() || unsafe { h.add(16).cast::<u32>().read_unaligned() } != 0 {
            break;
        }
        let (head, tail) = unsafe { (&*words, &*words.add(1)) };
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
// Keep the writable tail derived from the original slab pointer, outside
// the shared reference to the checked header. The caller keeps the slab live.
unsafe fn live<'a>(id: i32) -> Option<(&'a Map, Data, usize)> {
    let (kind, p, bytes) = device_storage(id)?;
    let header = p.cast::<Map>();
    let len = bytes.checked_sub(size_of::<Map>())?;
    return_if!(!header.is_aligned(), None);
    let m = unsafe { header.as_ref() }?;
    (m.kind == kind).then_some((m, header.wrapping_add(1).cast(), len))
}

// Only the final release reaches here. Importers close hash views without
// retiring the creator's allocation.
pub(crate) unsafe fn destroy(data: Data) {
    let m = unsafe { &*data.cast::<Map>() };
    return_if!(m.kind == KERNEL, m.close());
    m.release_view(m.kind != HASH || m.creator == std::process::id() as i32);
}

/// # Safety
/// Keep the ring and `ctx` live while polling. `emit` may read each record
/// only for the duration of the callback.
pub unsafe fn bpftime_gpu_poll_ringbuf(id: i32, ctx: Addr, emit: Emit) -> i32 {
    return_if!(!crate::register(), -ENOTSUP);
    let (m, data, len) = some_or_return!(unsafe { live(id) }, EBADF);
    return_if!(m.kind != RING, EBADF);
    let send = |p, n| unsafe { emit(p, n, ctx.cast()) };
    unsafe { drain(data, len, m, send) };
    0
}

pub(crate) unsafe fn descriptors() -> Vec<Info> {
    let imported = bpftime_mode() == 1;
    let describe = |id| {
        let a = handler_fields(id, 1, |h| h.attr)?;
        let mut desc = Info {
            enabled: 1,
            key: a.key_size,
            size: a.value_size,
            count: a.max_ents,
            kind: a.ty,
            ..Info::default()
        };
        if map_is_gpu(a.ty) {
            let (m, host, _) = unsafe { live(id) }?;
            return_if!(m.kind != a.ty, None);
            return_if!(imported && !unsafe { mailbox::register() }, None);
            desc.threads = a.gpu_thread_count;
            desc.buffer = match m.kind {
                KERNEL => m.address(host),
                _ if m.device() => m.device_address(imported),
                _ if imported => device::device_pointer(host),
                _ => host as u64,
            };
            return_if!(desc.buffer == 0, None);
        }
        Some(desc)
    };
    (0..1024)
        .map(|id| describe(id).unwrap_or_default())
        .collect()
}

pub(super) const STRICT: u32 = 1;

// Prove device helper bounds from constants and frame-relative stack stores.
// Unknown arguments cannot establish a bound, even if their source is readable.
pub(super) fn admit(words: &[u64], maps: &[Info], mode: u32) -> bool {
    return_if!(mode != STRICT, true);
    #[derive(Clone, Copy)]
    enum Value {
        Unknown,
        Constant(u64),
        Stack(i64),
    }
    use Value::*;
    let slot = |base, off: i16| {
        let Stack(base) = base else { return None };
        let addr = base + i64::from(off);
        ((0..512).contains(&addr) && addr % 4 == 0).then_some(addr as usize / 4)
    };
    let constant = |v| if let Constant(n) = v { Some(n) } else { None };
    // Aligned u32 slots in the 512-byte BPF frame.
    let empty = ([Unknown; 16], [None; 128]);
    let (mut regs, mut keys) = empty;
    // Keep a conservative interval for overlapping forward branches.
    let mut joins = 0..0;
    let mut code = words.iter().copied().enumerate();
    while let Some((pc, word)) = code.next() {
        let [op, pair, ..] = word.to_le_bytes();
        let (dst, src) = ((pair & 15) as usize, (pair >> 4) as usize);
        let off = (word >> 16) as i16;
        let imm = (word >> 32) as i32;
        if joins.contains(&pc) {
            (regs, keys) = empty;
        }
        regs[10] = Stack(512);
        let class = op & 7;
        return_if!(dst == 10 && matches!(class, 0 | 1 | 4 | 7), false);
        match (op, regs[dst]) {
            (0x18, _) => {
                let (_, high) = some_or_return!(code.next(), false);
                return_if!(high as u32 != 0, false);
                // A pseudo map fd has no high half.
                regs[dst] = match (src, high) {
                    (0, _) | (1, 0) => Constant(high | word >> 32),
                    _ => Unknown,
                };
            }
            (0xb7, _) => regs[dst] = Constant(imm as u64),
            (0xb4, _) => regs[dst] = Constant(word >> 32),
            (0xbf, _) if off == 0 => regs[dst] = regs[src],
            (0x07, Stack(base)) => regs[dst] = Stack(base + i64::from(imm)),
            (0x62 | 0x63 | 0x7a | 0x7b, base) => {
                let Some(i) = slot(base, off) else {
                    keys.fill(None);
                    continue;
                };
                let n = match op & 1 {
                    0 => Some(imm as u64),
                    _ => constant(regs[src]),
                };
                keys[i] = n.map(|v| v as u32);
                if matches!(op, 0x7a | 0x7b) {
                    *some_or_return!(keys.get_mut(i + 1), false) = n.map(|v| (v >> 32) as u32);
                }
            }
            (0x85, _) if src == 0 => {
                // perf_event_output takes the map in r2, lookup/update in r1.
                let descriptor = |v| maps.get(constant(v)? as usize).filter(|m| m.enabled != 0);
                if imm == 25 {
                    let m = some_or_return!(descriptor(regs[2]), false);
                    let fits = constant(regs[5]).is_some_and(|n| n <= m.size.into());
                    return_if!(m.kind == RING && (m.count == 0 || !fits), false);
                } else if matches!(imm, 1 | 2) {
                    let m = some_or_return!(descriptor(regs[1]), false);
                    let key = slot(regs[2], 0).and_then(|i| keys[i]);
                    let fits = key.is_some_and(|k| k < m.count);
                    return_if!(ARRAYS.contains(&m.kind) && !fits, false);
                }
                regs[..6].fill(Unknown);
                keys.fill(None);
            }
            (0x8d, _) => return false, // indirect call
            _ if op != 0x95 && matches!(class, 5 | 6) => {
                // JA32 and subprogram calls use imm. A loop can rewrite a key or length.
                let delta = match op {
                    6 | 0x85 => imm,
                    _ => off.into(),
                };
                return_if!(delta < 0, false);
                let target = pc + 1 + delta as usize;
                // The second word of LD_IMM64 is data, not a branch target.
                return_if!(target >= words.len(), false);
                return_if!(words[target - 1] as u8 == 0x18, false);
                joins = if pc >= joins.end {
                    target..target + 1
                } else {
                    joins.start.min(target)..joins.end.max(target + 1)
                };
                if op == 0x85 {
                    (regs, keys) = empty;
                }
            }
            _ if matches!(class, 1 | 4 | 7) => regs[dst] = Unknown,
            _ => (regs, keys) = empty,
        }
    }
    true
}

#[cfg(test)]
pub(super) fn test_map(ty: i32, value_size: u32, max_ents: u32, gpu_thread_count: u64) -> MapAttr {
    MapAttr {
        ty,
        key_size: 4,
        value_size,
        max_ents,
        gpu_thread_count,
        ..Default::default()
    }
}

#[test]
fn strict_device_helper_capacity() {
    let mut maps = [Info::default(); 2];
    maps[1].enabled = 1;
    maps[1].count = 16;
    maps[1].size = 8;
    // Initialize the 16-byte source at fp - 16, then load map fd 1 into r1 or r2.
    let call = |helper: u64, arg: u64| {
        let mut code = vec![0xfff0_0a7a];
        if helper == 25 {
            code.extend([0xfff8_0a7a, 0x1_0000_1218, 0, 0x3b7]);
            code.extend([0xa4bf, 0xffff_fff0_0000_0407, arg << 32 | 0x5b7]);
        } else {
            // Store key at fp - 4 and point r2 at it. r3 = &value, r4 = 0.
            code.extend([arg << 32 | 0xfffc_0a62, 0xa2bf, 0xffff_fffc_0000_0207]);
            code.extend([0xa3bf, 0xffff_fff0_0000_0307, 0x4b7, 0x1_0000_1118, 0]);
        }
        code.extend([helper << 32 | 0x85, 0xb7, 0x95]);
        code
    };
    // Only eight of the initialized 16 bytes fit the ring slot.
    let arrays = [DEVICE, PER_THREAD, HOST, PER_THREAD_HOST, KERNEL];
    let cases = [(&[RING][..], &[25][..], 8, 2), (&arrays, &[1, 2], 15, 0)];
    for (kinds, helpers, last, mode) in cases {
        for &kind in kinds {
            maps[1].kind = kind;
            for &helper in helpers {
                assert!(admit(&call(helper, last), &maps, STRICT));
                assert!(!admit(&call(helper, last + 1), &maps, STRICT));
                assert!(admit(&call(helper, last + 1), &maps, mode));
            }
        }
    }
    // A branch can skip the safe store and leave the oversized key.
    let mut branch = vec![0x10_fffc_0a62, 0x1_0002_0115];
    branch.extend(call(1, 0));
    assert!(!admit(&branch, &maps, STRICT));
    // Jump over the key reset into the high word of LD_IMM64 r0, 0.
    branch.splice(4..4, [0x18, 0]);
    branch[1] = 0x1_0003_0115;
    assert!(!admit(&branch, &maps, STRICT));

    // Each loop sets r6, copies it to the key or length, then increments and repeats.
    let repeat = |mut code: Vec<u64>, i, init: u64, copy, add: u64, limit: u64| {
        let start = init << 32 | 0x6b7;
        let step = add << 32 | 0x607;
        code.splice(i..=i, [start, copy, step, limit << 32 | 0xfffd_06a5]);
        code
    };
    for (kind, code) in [
        (KERNEL, repeat(call(1, 0), 1, 0, 0xfffc_6a63, 100, 200)),
        (RING, repeat(call(25, 8), 7, 8, 0x65bf, 1, 10)),
    ] {
        maps[1].kind = kind;
        assert!(!admit(&code, &maps, STRICT));
    }
    maps[1].count = 0;
    assert!(!admit(&call(25, 8), &maps, STRICT));
}

#[cfg(test)]
fn drain_values(ring: &mut [u64], stride: usize, entries: usize) -> Vec<u64> {
    let attr = test_map(RING, (stride - 8) as u32, entries as u32, 1);
    let map = Map::new(7, 4, &attr).unwrap();
    let bytes = std::mem::size_of_val(ring);
    let mut values = vec![];
    // Every complete thread is backed by aligned words in this slice.
    let data = ring.as_mut_ptr().cast();
    unsafe {
        drain(data, bytes, &map, |p, n| {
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
