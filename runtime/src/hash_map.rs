//! Lock-free reader / stripe-locked writer flat hash map (`no_std`).
//!
//! Direct port of the preallocated `basic_bpftime_hash_map<Lru>` policy:
//! power-of-two bucket chains, O(1) slot free-list reuse with zero
//! tombstones, a generation/seqlock reader protocol that never takes a lock,
//! and 1-bit CLOCK LRU eviction over the same fixed slot pool. All state
//! lives in one caller-owned shared-memory byte region; write stripes are
//! owned by the C++ side (`robust_shm_recovering_mutex`), so every writer
//! entry point here assumes its bucket stripe is already held.

use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::shm_atomic::{
    align_up, atomic_cmp_bytes, atomic_load_bytes, atomic_store_bytes,
    atomic_zero_bytes, checked_mul_add,
};

// Build an atomic reference directly over a raw SHM address; no slice
// reference and no process-local copy is ever created.
macro_rules! a8 {
	($p:expr) => {
		crate::shm_atomic::atom8($p)
	};
}
macro_rules! a32 {
	($p:expr) => {
		crate::shm_atomic::atom32(($p) as *const u32)
	};
}
macro_rules! a64 {
	($p:expr) => {
		crate::shm_atomic::atom64(($p) as *const u64)
	};
}
macro_rules! ausize {
	($p:expr) => {
		crate::shm_atomic::atom_usize(($p) as *const usize)
	};
}
macro_rules! fld {
	($this:expr, $field:ident) => {
		core::ptr::addr_of!((*$this).$field)
	};
}

// Linux uapi errno values; the crate links no libc so they are stated here.
const EINVAL: i64 = 22;
const ENOENT: i64 = 2;
const EEXIST: i64 = 17;
const E2BIG: i64 = 7;
const ENOMEM: i64 = 12;
const EAGAIN: i64 = 11;

const SLOT_FREE: u32 = 0;
const SLOT_FILLED: u32 = 1;
const SLOT_WRITING: u32 = 2;
const END_IDX: u32 = u32::MAX;

const FLAG_NOEXIST: u64 = 1;
const FLAG_EXIST: u64 = 2;
const TAG_INC: u64 = 1u64 << 32;
const TAG_MASK: u64 = !0xFFFF_FFFFu64;
const NUM_LOCK_STRIPES: u32 = 64;

#[repr(C)]
struct BucketHdr {
    head_idx: AtomicU32,
    del_gen: AtomicU32,
}

#[repr(C)]
struct SlotHdr {
    state: AtomicU32,
    next_idx: AtomicU32,
}

/// Persistent control block. Everything the map needs (including its
/// atomics) sits in the caller-owned SHM byte region; no process-local state
/// exists, so any process mapping the region can serve the map.
#[repr(C)]
pub struct FlatHashMap {
    key_size: u32,
    value_size: u32,
    num_buckets: u32,
    max_elements: u32,
    lru: u32,
    _pad: u32,
    bucket_area_offset: usize,
    slots_offset: usize,
    val_offset: usize,
    elem_stride: usize,
    total_size: usize,
    count: AtomicUsize,
    alloc_cursor: AtomicUsize,
    free_head: AtomicU64,
}

/// Victim selected by [`FlatHashMap::evict_prepare`]; the C++ facade locks
/// `stripe` before calling `evict_commit`.
#[repr(C)]
pub struct EvictVictim {
    pub stripe: u32,
    pub victim: u32,
    pub generation: u32,
    pub bucket: u32,
}

#[inline]
fn rd32(p: *const u32) -> u32 {
    // Control fields are published once and only read afterwards; relaxed
    // atomic loads avoid the debug alignment UB check that volatile reads
    // carry while staying atomic on the SHM word.
    unsafe { crate::shm_atomic::atom32(p).load(Ordering::Relaxed) }
}

#[inline]
fn rdsize(p: *const usize) -> usize {
    unsafe { crate::shm_atomic::atom_usize(p).load(Ordering::Relaxed) }
}

/// Panic-free checked add: plain comparisons only, no overflow builtins.
#[inline]
fn cadd(a: usize, b: usize) -> Option<usize> {
    if a > usize::MAX - b {
        None
    } else {
        Some(a + b)
    }
}

/// Panic-free checked multiply: the nonzero guard before the divide keeps
/// division-by-zero panic paths out of the generated code.
#[inline]
fn cmul(a: usize, b: usize) -> Option<usize> {
    if a == 0 {
        Some(0)
    } else if b > usize::MAX / a {
        None
    } else {
        Some(a * b)
    }
}

/// Round up to a power of two so bucket lookup is a mask, not a divide.
pub fn next_pow2(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let max_pow2 = 1usize << (core::mem::size_of::<usize>() * 8 - 1);
    if n >= max_pow2 {
        return max_pow2;
    }
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}

fn is_prime(n: u32) -> bool {
    if n <= 1 {
        return false;
    }
    if n <= 3 {
        return true;
    }
    if n % 2 == 0 || n % 3 == 0 {
        return false;
    }
    let mut i: u32 = 5;
    loop {
        // Manual bounds instead of checked_mul so no compiler-builtins
        // overflow handler is linked into the staticlib.
        if i > u32::MAX / i {
            break;
        }
        let sq = i * i;
        if sq > n {
            break;
        }
        // The explicit `i != 0` guard dominates the remainder divisor, so
        // the const division-by-zero panic path is not codegened.
        if i != 0 && (n % i == 0 || n % (i + 2) == 0) {
            return false;
        }
        if i > u32::MAX - 6 {
            break;
        }
        i += 6;
    }
    true
}

pub fn next_prime(n: usize) -> usize {
    if n > u32::MAX as usize {
        return n;
    }
    let mut v = n as u32;
    while v < u32::MAX && !is_prime(v) {
        v = v.wrapping_add(1);
    }
    v as usize
}

/// SplitMix64 finalizer: full avalanche keeps the low bits well mixed under
/// a power-of-two bucket mask.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Word-at-a-time key hash (host-endian, in-memory only). Unaligned
/// `read_unaligned` loads are alias-safe; a zero-padded tail keeps short
/// keys distinct.
pub unsafe fn hash_bytes(src: *const u8, len: usize) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ (len as u64);
    let mut off = 0usize;
    while off + 8 <= len {
        let word = (src.wrapping_add(off) as *const u64).read_unaligned();
        h = mix64(h ^ word);
        off += 8;
    }
    if off < len {
        let mut word = 0u64;
        let tail = len - off;
        let mut j = 0usize;
        while j < tail {
            word |= (src.wrapping_add(off + j).read() as u64) << (j * 8);
            j += 1;
        }
        h = mix64(h ^ word);
    }
    h
}

/// Same hash through relaxed atomic byte loads, so a slot reused
/// concurrently during LRU eviction cannot be read non-atomically.
unsafe fn hash_bytes_atomic(src: *const u8, len: usize) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ (len as u64);
    let mut off = 0usize;
    while off < len {
        let mut word = a8!(src.wrapping_add(off)).load(Ordering::Relaxed) as u64;
        let mut j = 1usize;
        while j < 8 && off + j < len {
            word |= (a8!(src.wrapping_add(off + j)).load(Ordering::Relaxed) as u64)
                << (j * 8);
            j += 1;
        }
        h = mix64(h ^ word);
        off += j;
    }
    h
}

impl FlatHashMap {
    #[inline]
    unsafe fn bucket(this: *mut Self, b: usize) -> *mut BucketHdr {
        let off = rdsize(fld!(this, bucket_area_offset));
        (this as *mut u8)
            .wrapping_add(off + b * core::mem::size_of::<BucketHdr>())
            as *mut BucketHdr
    }

    #[inline]
    unsafe fn slot_raw(this: *mut Self, i: u32) -> *mut u8 {
        let off = rdsize(fld!(this, slots_offset));
        let stride = rdsize(fld!(this, elem_stride));
        (this as *mut u8).wrapping_add(off + (i as usize) * stride)
    }

    #[inline]
    unsafe fn slot(this: *mut Self, i: u32) -> *mut SlotHdr {
        Self::slot_raw(this, i) as *mut SlotHdr
    }

    #[inline]
    unsafe fn key_of(this: *mut Self, i: u32) -> *mut u8 {
        Self::slot_raw(this, i).wrapping_add(core::mem::size_of::<SlotHdr>())
    }

    #[inline]
    unsafe fn value_of(this: *mut Self, i: u32) -> *mut u8 {
        let val_off = rdsize(fld!(this, val_offset));
        Self::slot_raw(this, i).wrapping_add(val_off)
    }

    #[inline]
    unsafe fn lru_meta(this: *mut Self) -> *mut u64 {
        let off = rdsize(fld!(this, slots_offset));
        let stride = rdsize(fld!(this, elem_stride));
        let max = rd32(fld!(this, max_elements)) as usize;
        (this as *mut u8).wrapping_add(off + max * stride) as *mut u64
    }

    #[inline]
    unsafe fn load_state(this: *mut Self, i: u32) -> u32 {
        a32!(core::ptr::addr_of!((*Self::slot(this, i)).state))
            .load(Ordering::Acquire)
    }

    #[inline]
    unsafe fn store_state(this: *mut Self, i: u32, s: u32) {
        a32!(core::ptr::addr_of!((*Self::slot(this, i)).state))
            .store(s, Ordering::Release);
    }

    #[inline]
    unsafe fn touch(this: *mut Self, i: u32) {
        if rd32(fld!(this, lru)) == 0 {
            return;
        }
        let r = Self::lru_meta(this).wrapping_add(1 + i as usize);
        if a64!(r).load(Ordering::Relaxed) == 0 {
            a64!(r).store(1, Ordering::Relaxed);
        }
    }

    unsafe fn bucket_index(this: *mut Self, key: *const u8) -> usize {
        let key_size = rd32(fld!(this, key_size)) as usize;
        let nb = rd32(fld!(this, num_buckets)) as usize;
        hash_bytes(key, key_size) as usize & (nb - 1)
    }

    /// Claim a slot: first the bump cursor, then the ABA-tagged free list.
    unsafe fn alloc_slot(this: *mut Self) -> Option<(u32, u32)> {
        let max = rd32(fld!(this, max_elements)) as usize;
        let cursor = fld!(this, alloc_cursor);
        let mut cur = ausize!(cursor).load(Ordering::Acquire);
        while cur < max {
            match ausize!(cursor).compare_exchange_weak(
                cur,
                cur.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let idx = cur as u32;
                    let gen = 1u32;
                    Self::store_state(this, idx, (gen << 2) | SLOT_WRITING);
                    return Some((idx, gen));
                }
                Err(actual) => cur = actual,
            }
        }
        let free = fld!(this, free_head);
        let mut head = a64!(free).load(Ordering::Acquire);
        while (head as u32) != END_IDX {
            let idx = head as u32;
            let nxt = a32!(core::ptr::addr_of!(
                (*Self::slot(this, idx)).next_idx
            ))
            .load(Ordering::Relaxed);
            let next_head = (head & TAG_MASK).wrapping_add(TAG_INC) | nxt as u64;
            match a64!(free).compare_exchange_weak(
                head,
                next_head,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let gen =
                        (Self::load_state(this, idx) >> 2).wrapping_add(1);
                    Self::store_state(this, idx, (gen << 2) | SLOT_WRITING);
                    return Some((idx, gen));
                }
                Err(actual) => head = actual,
            }
        }
        None
    }

    unsafe fn free_slot(this: *mut Self, idx: u32) {
        let free = fld!(this, free_head);
        let next_ptr =
            core::ptr::addr_of!((*Self::slot(this, idx)).next_idx);
        let mut head = a64!(free).load(Ordering::Relaxed);
        loop {
            a32!(next_ptr).store(head as u32, Ordering::Release);
            let next_head = (head & TAG_MASK).wrapping_add(TAG_INC) | idx as u64;
            match a64!(free).compare_exchange_weak(
                head,
                next_head,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => head = actual,
            }
        }
    }

    /// Unlink `idx` from bucket `b`; called with the bucket stripe held.
    unsafe fn unlink_slot(
        this: *mut Self,
        b: usize,
        prev: u32,
        idx: u32,
        value_out: *mut u8,
        mut copy_bytes: usize,
    ) -> i64 {
        let bh = Self::bucket(this, b);
        let next = a32!(core::ptr::addr_of!((*Self::slot(this, idx)).next_idx))
            .load(Ordering::Relaxed);
        if !value_out.is_null() {
            let value_size = rd32(fld!(this, value_size)) as usize;
            if copy_bytes == 0 || copy_bytes > value_size {
                copy_bytes = value_size;
            }
            atomic_load_bytes(Self::value_of(this, idx), value_out, copy_bytes);
        }
        let link = if prev == END_IDX {
            core::ptr::addr_of!((*bh).head_idx)
        } else {
            core::ptr::addr_of!((*Self::slot(this, prev)).next_idx)
        };
        a32!(link).store(next, Ordering::Release);
        let gen_ptr = core::ptr::addr_of!((*bh).del_gen);
        let gen =
            a32!(gen_ptr).load(Ordering::Relaxed).wrapping_add(1);
        a32!(gen_ptr).store(gen, Ordering::Release);
        let new_gen = (Self::load_state(this, idx) >> 2).wrapping_add(1);
        Self::store_state(this, idx, (new_gen << 2) | SLOT_FREE);
        Self::free_slot(this, idx);
        ausize!(fld!(this, count)).fetch_sub(1, Ordering::AcqRel);
        0
    }

    /// 1-bit CLOCK scan; no stripe lock is taken here. A cold filled slot is
    /// the immediate victim; a hot slot earns one second chance. Bounded at
    /// two revolutions so lookups re-setting flags cannot starve eviction.
    unsafe fn evict_prepare(this: *mut Self, out: *mut EvictVictim) -> i64 {
        let n = rd32(fld!(this, max_elements)) as usize;
        if n == 0 {
            return -ENOMEM;
        }
        let meta = Self::lru_meta(this);
        let start = a64!(meta).fetch_add(1, Ordering::Relaxed);
        let mut victim = END_IDX;
        let mut generation = 0u32;
        let mut saw_filled = false;
        let limit = 2 * n;
        let mut scanned = 0usize;
        // `n == 0` returned above; the guard still dominates the divisor so
        // no division-by-zero panic path is codegened.
        let mut i = if n != 0 { start as usize % n } else { 0 };
        while scanned < limit {
            let cold = scanned >= n
                || a64!(meta.wrapping_add(1).wrapping_add(i)).load(Ordering::Relaxed) == 0;
            if cold {
                let state = Self::load_state(this, i as u32);
                if state & 3 == SLOT_FILLED {
                    victim = i as u32;
                    generation = state;
                    if scanned > 0 {
                        a64!(meta)
                            .store(start + scanned as u64 + 1, Ordering::Relaxed);
                    }
                    break;
                }
            } else {
                a64!(meta.wrapping_add(1).wrapping_add(i)).store(0, Ordering::Relaxed);
                if !saw_filled
                    && (Self::load_state(this, i as u32) & 3) == SLOT_FILLED
                {
                    saw_filled = true;
                }
            }
            if scanned + 1 == n && !saw_filled {
                break;
            }
            scanned += 1;
            i += 1;
            if i == n {
                i = 0;
            }
        }
        if victim == END_IDX {
            return -ENOMEM;
        }
        // Keys may be concurrently reused; the generation recheck under the
        // victim stripe keeps unlinking on the right bucket.
        let key_size = rd32(fld!(this, key_size)) as usize;
        let nb = rd32(fld!(this, num_buckets)) as usize;
        let b = hash_bytes_atomic(Self::key_of(this, victim), key_size)
            as usize
            & (nb - 1);
        out.write(EvictVictim {
            stripe: (b as u32) % NUM_LOCK_STRIPES,
            victim,
            generation,
            bucket: b as u32,
        });
        0
    }

    /// Commit a prepared eviction under the victim stripe.
    unsafe fn evict_commit(
        this: *mut Self,
        victim: u32,
        generation: u32,
        bucket: u32,
    ) -> i64 {
        if Self::load_state(this, victim) != generation {
            return -EAGAIN;
        }
        let max = rd32(fld!(this, max_elements));
        let bh = Self::bucket(this, bucket as usize);
        let mut prev = END_IDX;
        let mut idx =
            a32!(core::ptr::addr_of!((*bh).head_idx)).load(Ordering::Relaxed);
        while idx != END_IDX && idx < max {
            if idx == victim {
                return Self::unlink_slot(
                    this,
                    bucket as usize,
                    prev,
                    idx,
                    core::ptr::null_mut(),
                    0,
                );
            }
            prev = idx;
            idx = a32!(core::ptr::addr_of!(
                (*Self::slot(this, idx)).next_idx
            ))
            .load(Ordering::Relaxed);
        }
        -EAGAIN
    }

    /// Lock-free chain walk. `del_gen` plus the slot generation recheck
    /// restart the walk when a writer unlinks or recycles a slot mid-read.
    /// A non-null `value_out` receives the value while the generation is
    /// still valid, so concurrent delete/reuse cannot return torn data.
    unsafe fn find_slot(
        this: *mut Self,
        key: *const u8,
        value_out: *mut u8,
    ) -> u32 {
        let max = rd32(fld!(this, max_elements));
        if max == 0 {
            return END_IDX;
        }
        let key_size = rd32(fld!(this, key_size)) as usize;
        let value_size = rd32(fld!(this, value_size)) as usize;
        let bh = Self::bucket(this, Self::bucket_index(this, key));
        loop {
            let d1 = a32!(core::ptr::addr_of!((*bh).del_gen))
                .load(Ordering::Acquire);
            let mut idx = a32!(core::ptr::addr_of!((*bh).head_idx))
                .load(Ordering::Acquire);
            let mut steps = 0usize;
            let mut restart = false;
            while idx != END_IDX && idx < max && steps < max as usize {
                steps += 1;
                let s1 = Self::load_state(this, idx);
                if s1 & 3 != SLOT_FILLED {
                    restart = true;
                    break;
                }
                let eq =
                    atomic_cmp_bytes(Self::key_of(this, idx), key, key_size);
                if eq && !value_out.is_null() {
                    atomic_load_bytes(
                        Self::value_of(this, idx),
                        value_out,
                        value_size,
                    );
                }
                let nxt = a32!(core::ptr::addr_of!(
                    (*Self::slot(this, idx)).next_idx
                ))
                .load(Ordering::Acquire);
                fence(Ordering::Acquire);
                if s1 != Self::load_state(this, idx) {
                    restart = true;
                    break;
                }
                if eq {
                    return idx;
                }
                idx = nxt;
            }
            fence(Ordering::Acquire);
            if !restart
                && d1
                    == a32!(core::ptr::addr_of!((*bh).del_gen))
                        .load(Ordering::Relaxed)
            {
                return END_IDX;
            }
        }
    }

    /// Insert/update with the bucket stripe held. `flags` follow the BPF
    /// update convention: 0 = ANY, 1 = NOEXIST, 2 = EXIST.
    unsafe fn upsert_locked(
        this: *mut Self,
        key: *const u8,
        value: *const u8,
        flags: u64,
        slice_offset: usize,
        slice_size: usize,
    ) -> i64 {
        if key.is_null() || value.is_null() {
            return -EINVAL;
        }
        let key_size = rd32(fld!(this, key_size)) as usize;
        let value_size = rd32(fld!(this, value_size)) as usize;
        let Some(end) = cadd(slice_offset, slice_size) else {
            return -EINVAL;
        };
        if end > value_size {
            return -EINVAL;
        }
        let max = rd32(fld!(this, max_elements));
        let bh = Self::bucket(this, Self::bucket_index(this, key));
        let head = a32!(core::ptr::addr_of!((*bh).head_idx))
            .load(Ordering::Relaxed);
        let mut idx = head;
        while idx != END_IDX && idx < max {
            if atomic_cmp_bytes(Self::key_of(this, idx), key, key_size) {
                if flags == FLAG_NOEXIST {
                    return -EEXIST;
                }
                atomic_store_bytes(
                    Self::value_of(this, idx).wrapping_add(slice_offset),
                    value,
                    slice_size,
                );
                Self::touch(this, idx);
                return 0;
            }
            idx = a32!(core::ptr::addr_of!(
                (*Self::slot(this, idx)).next_idx
            ))
            .load(Ordering::Relaxed);
        }
        if flags == FLAG_EXIST {
            return -ENOENT;
        }
        let count = fld!(this, count);
        let mut cur = ausize!(count).load(Ordering::Acquire);
        loop {
            if cur >= max as usize {
                return -E2BIG;
            }
            match ausize!(count).compare_exchange_weak(
                cur,
                cur.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        let Some((claim, gen)) = Self::alloc_slot(this) else {
            ausize!(count).fetch_sub(1, Ordering::AcqRel);
            return -E2BIG;
        };
        let vp = Self::value_of(this, claim);
        if slice_size < value_size {
            atomic_zero_bytes(vp, value_size);
        }
        atomic_store_bytes(Self::key_of(this, claim), key, key_size);
        atomic_store_bytes(vp.wrapping_add(slice_offset), value, slice_size);
        a32!(core::ptr::addr_of!(
            (*Self::slot(this, claim)).next_idx
        ))
        .store(head, Ordering::Relaxed);
        if rd32(fld!(this, lru)) != 0 {
            a64!(Self::lru_meta(this).wrapping_add(1 + claim as usize))
                .store(0, Ordering::Relaxed);
        }
        Self::store_state(
            this,
            claim,
            (gen.wrapping_add(1) << 2) | SLOT_FILLED,
        );
        a32!(core::ptr::addr_of!((*bh).head_idx))
            .store(claim, Ordering::Release);
        0
    }

    /// Remove with the bucket stripe held; optionally copy the old value out
    /// before unlinking.
    unsafe fn erase_locked(
        this: *mut Self,
        key: *const u8,
        value_out: *mut u8,
        copy_bytes: usize,
    ) -> i64 {
        if key.is_null() {
            return -ENOENT;
        }
        let key_size = rd32(fld!(this, key_size)) as usize;
        let max = rd32(fld!(this, max_elements));
        let b = Self::bucket_index(this, key);
        let bh = Self::bucket(this, b);
        let mut prev = END_IDX;
        let mut idx = a32!(core::ptr::addr_of!((*bh).head_idx))
            .load(Ordering::Relaxed);
        while idx != END_IDX && idx < max {
            if atomic_cmp_bytes(Self::key_of(this, idx), key, key_size) {
                return Self::unlink_slot(
                    this, b, prev, idx, value_out, copy_bytes,
                );
            }
            prev = idx;
            idx = a32!(core::ptr::addr_of!(
                (*Self::slot(this, idx)).next_idx
            ))
            .load(Ordering::Relaxed);
        }
        -ENOENT
    }

    /// Iterate to the next filled key. A caller-owned `tmp` scratch buffer of
    /// `tmp_cap` bytes avoids any in-crate allocation for small keys.
    unsafe fn get_next_key(
        this: *mut Self,
        key: *const u8,
        next_key: *mut u8,
        tmp: *mut u8,
        tmp_cap: usize,
    ) -> i32 {
        if next_key.is_null() {
            return -EINVAL as i32;
        }
        let key_size = rd32(fld!(this, key_size)) as usize;
        let max = rd32(fld!(this, max_elements));
        let out = if key_size <= tmp_cap {
            tmp
        } else {
            next_key
        };
        let found = if key.is_null() {
            END_IDX
        } else {
            Self::find_slot(this, key, core::ptr::null_mut())
        };
        let first = if found < max {
            found as usize + 1
        } else {
            0
        };
        let mut i = first;
        while i < max as usize {
            let idx = i as u32;
            let mut s1 = Self::load_state(this, idx);
            while s1 & 3 == SLOT_FILLED {
                atomic_load_bytes(Self::key_of(this, idx), out, key_size);
                fence(Ordering::Acquire);
                let s2 = Self::load_state(this, idx);
                if s1 != s2 {
                    s1 = s2;
                    continue;
                }
                let same_as_input = !key.is_null()
                    && !core::ptr::eq(out, key)
                    && atomic_cmp_bytes(out, key, key_size);
                if same_as_input {
                    break;
                }
                if out != next_key {
                    atomic_load_bytes(out, next_key, key_size);
                }
                return 0;
            }
            i += 1;
        }
        -ENOENT as i32
    }
}

/// Required SHM region size for a map with the given parameters; 0 on
/// overflow or invalid alignment.
#[no_mangle]
pub extern "C" fn bpftime_rs_hash_required_size(
    num_buckets: usize,
    key_size: usize,
    value_size: usize,
    lru: u32,
) -> usize {
    let Some(key_a) = align_up(key_size, 8) else {
        return 0;
    };
    let Some(val_a) = align_up(value_size, 8) else {
        return 0;
    };
    let Some(val_offset) =
        checked_mul_add(1, core::mem::size_of::<SlotHdr>(), key_a)
    else {
        return 0;
    };
    let Some(elem_stride) = cadd(val_offset, val_a) else {
        return 0;
    };
    let Some(header) = align_up(core::mem::size_of::<FlatHashMap>(), 8)
    else {
        return 0;
    };
    let nb = next_pow2(num_buckets);
    let Some(buckets) = cmul(nb, core::mem::size_of::<BucketHdr>()) else {
        return 0;
    };
    let Some(slots_offset) = cadd(header, buckets) else {
        return 0;
    };
    let Some(slots) = cmul(num_buckets, elem_stride) else {
        return 0;
    };
    let lru_bytes = if lru != 0 {
        match checked_mul_add(num_buckets, 8, 8) {
            Some(v) => v,
            None => return 0,
        }
    } else {
        0
    };
    let Some(after_slots) = cadd(slots_offset, slots) else {
        return 0;
    };
    cadd(after_slots, lru_bytes).unwrap_or(0)
}

/// Initialize a map inside a zeroed region of at least
/// `bpftime_rs_hash_required_size(...)` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_init(
    base: *mut u8,
    size: usize,
    num_buckets: usize,
    key_size: usize,
    value_size: usize,
    lru: u32,
) -> i32 {
    let total = bpftime_rs_hash_required_size(
        num_buckets, key_size, value_size, lru,
    );
    if base.is_null() || total == 0 || size < total {
        return -EINVAL as i32;
    }
    atomic_zero_bytes(base, total);
    let map = base as *mut FlatHashMap;
    let nb = next_pow2(num_buckets);
    let key_a = align_up(key_size, 8).unwrap_or(0);
    let val_a = align_up(value_size, 8).unwrap_or(0);
    let val_offset =
        checked_mul_add(1, core::mem::size_of::<SlotHdr>(), key_a)
            .unwrap_or(0);
    let header =
        align_up(core::mem::size_of::<FlatHashMap>(), 8).unwrap_or(0);
    let elem_stride = val_offset.wrapping_add(val_a);
    let slots_offset =
        cadd(header, nb * core::mem::size_of::<BucketHdr>()).unwrap_or(0);
    a32!(core::ptr::addr_of!((*map).key_size))
        .store(key_size as u32, Ordering::Relaxed);
    a32!(core::ptr::addr_of!((*map).value_size))
        .store(value_size as u32, Ordering::Relaxed);
    a32!(core::ptr::addr_of!((*map).num_buckets))
        .store(nb as u32, Ordering::Relaxed);
    a32!(core::ptr::addr_of!((*map).max_elements))
        .store(num_buckets as u32, Ordering::Relaxed);
    a32!(core::ptr::addr_of!((*map).lru)).store(lru, Ordering::Relaxed);
    a32!(core::ptr::addr_of!((*map)._pad)).store(0, Ordering::Relaxed);
    ausize!(core::ptr::addr_of!((*map).bucket_area_offset))
        .store(header, Ordering::Relaxed);
    ausize!(core::ptr::addr_of!((*map).slots_offset))
        .store(slots_offset, Ordering::Relaxed);
    ausize!(core::ptr::addr_of!((*map).val_offset))
        .store(val_offset, Ordering::Relaxed);
    ausize!(core::ptr::addr_of!((*map).elem_stride))
        .store(elem_stride, Ordering::Relaxed);
    ausize!(core::ptr::addr_of!((*map).total_size))
        .store(total, Ordering::Relaxed);
    ausize!(fld!(map, count)).store(0, Ordering::Relaxed);
    ausize!(fld!(map, alloc_cursor)).store(0, Ordering::Relaxed);
    a64!(fld!(map, free_head))
        .store(END_IDX as u64, Ordering::Relaxed);
    let mut b = 0usize;
    while b < nb {
        let bh = FlatHashMap::bucket(map, b);
        a32!(core::ptr::addr_of!((*bh).head_idx))
            .store(END_IDX, Ordering::Relaxed);
        a32!(core::ptr::addr_of!((*bh).del_gen))
            .store(0, Ordering::Relaxed);
        b += 1;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_count(base: *mut u8) -> u64 {
    if base.is_null() {
        return 0;
    }
    let map = base as *mut FlatHashMap;
    ausize!(fld!(map, count)).load(Ordering::Acquire) as u64
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_lookup_ptr(
    base: *mut u8,
    key: *const u8,
    mark_used: u32,
) -> *mut u8 {
    if base.is_null() || key.is_null() {
        return core::ptr::null_mut();
    }
    let map = base as *mut FlatHashMap;
    let idx = FlatHashMap::find_slot(map, key, core::ptr::null_mut());
    if idx >= rd32(fld!(map, max_elements)) {
        return core::ptr::null_mut();
    }
    if mark_used != 0 {
        FlatHashMap::touch(map, idx);
    }
    FlatHashMap::value_of(map, idx)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_lookup_copy(
    base: *mut u8,
    key: *const u8,
    value_out: *mut u8,
) -> i32 {
    if base.is_null() || key.is_null() || value_out.is_null() {
        return 0;
    }
    let map = base as *mut FlatHashMap;
    let idx = FlatHashMap::find_slot(map, key, value_out);
    if idx < rd32(fld!(map, max_elements)) {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_upsert(
    base: *mut u8,
    key: *const u8,
    value: *const u8,
    flags: u64,
    slice_offset: usize,
    slice_size: usize,
) -> i64 {
    if base.is_null() {
        return -EINVAL;
    }
    FlatHashMap::upsert_locked(
        base as *mut FlatHashMap,
        key, value, flags, slice_offset, slice_size,
    )
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_erase(
    base: *mut u8,
    key: *const u8,
    value_out: *mut u8,
    copy_bytes: usize,
) -> i64 {
    if base.is_null() {
        return -ENOENT;
    }
    FlatHashMap::erase_locked(base as *mut FlatHashMap, key, value_out,
                              copy_bytes)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_evict_prepare(
    base: *mut u8,
    out: *mut EvictVictim,
) -> i64 {
    if base.is_null() || out.is_null() {
        return -EINVAL;
    }
    FlatHashMap::evict_prepare(base as *mut FlatHashMap, out)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_evict_commit(
    base: *mut u8,
    victim: u32,
    generation: u32,
    bucket: u32,
) -> i64 {
    if base.is_null() {
        return -EINVAL;
    }
    FlatHashMap::evict_commit(base as *mut FlatHashMap, victim, generation,
                              bucket)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_get_next_key(
    base: *mut u8,
    key: *const u8,
    next_key: *mut u8,
    tmp: *mut u8,
    tmp_cap: usize,
) -> i32 {
    if base.is_null() {
        return -EINVAL as i32;
    }
    FlatHashMap::get_next_key(base as *mut FlatHashMap, key, next_key, tmp,
                              tmp_cap)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_slot_key(
    base: *mut u8,
    idx: u32,
) -> *mut u8 {
    if base.is_null() {
        return core::ptr::null_mut();
    }
    let map = base as *mut FlatHashMap;
    if idx >= rd32(fld!(map, max_elements)) {
        return core::ptr::null_mut();
    }
    FlatHashMap::key_of(map, idx)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_slot_value(
    base: *mut u8,
    idx: u32,
) -> *mut u8 {
    if base.is_null() {
        return core::ptr::null_mut();
    }
    let map = base as *mut FlatHashMap;
    if idx >= rd32(fld!(map, max_elements)) {
        return core::ptr::null_mut();
    }
    FlatHashMap::value_of(map, idx)
}

#[no_mangle]
pub extern "C" fn bpftime_rs_hash_next_pow2(n: usize) -> usize {
    next_pow2(n)
}

#[no_mangle]
pub extern "C" fn bpftime_rs_hash_next_prime(n: usize) -> usize {
    next_prime(n)
}

#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_hash_hash(
    key: *const u8,
    key_size: usize,
) -> u64 {
    if key.is_null() {
        return 0;
    }
    hash_bytes(key, key_size)
}
