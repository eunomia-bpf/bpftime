//! Bloom filter operations over caller-owned atomic bits.
use crate::{
    ffi::BloomFilter,
    sys::{atom8, EINVAL, ENOENT},
};
use core::{ptr, sync::atomic::Ordering::*};
// Jenkins lookup3: assemble the tail once instead of duplicating all 12 cases.
unsafe fn jhash(mut key: *const u8, len: u32, seed: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add(len).wrapping_add(seed);
    let (mut b, mut c, mut left) = (a, a, len);
    while left > 12 {
        a = a.wrapping_add(u32::from_le(ptr::read_unaligned(key.cast())));
        b = b.wrapping_add(u32::from_le(ptr::read_unaligned(key.add(4).cast())));
        c = c.wrapping_add(u32::from_le(ptr::read_unaligned(key.add(8).cast())));
        a = a.wrapping_sub(c) ^ c.rotate_left(4);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(6);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(8);
        b = b.wrapping_add(a);
        a = a.wrapping_sub(c) ^ c.rotate_left(16);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(19);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(4);
        b = b.wrapping_add(a);
        left -= 12;
        key = key.add(12);
    }
    if left == 0 {
        return c;
    }
    for i in 0..left {
        let byte = (*key.add(i as usize) as u32) << ((i % 4) * 8);
        match i / 4 {
            0 => a = a.wrapping_add(byte),
            1 => b = b.wrapping_add(byte),
            _ => c = c.wrapping_add(byte),
        }
    }
    c = (c ^ b).wrapping_sub(b.rotate_left(14));
    a = (a ^ c).wrapping_sub(c.rotate_left(11));
    b = (b ^ a).wrapping_sub(a.rotate_left(25));
    c = (c ^ b).wrapping_sub(b.rotate_left(16));
    a = (a ^ c).wrapping_sub(c.rotate_left(4));
    b = (b ^ a).wrapping_sub(a.rotate_left(14));
    (c ^ b).wrapping_sub(b.rotate_left(24))
}
#[forbid(unsafe_code)]
pub(crate) fn bpftime_rs_bloom_bits_needed(entries: u32, hashes: u32) -> u64 {
    ((entries as u64 * hashes as u64).saturating_mul(7) / 5)
        .clamp(64, 1 << 31)
        .next_power_of_two()
}
impl BloomFilter {
    unsafe fn apply(&self, value: *const u8, push: bool) -> i64 {
        if self.bits.is_null() || value.is_null() || self.value_size == 0 || self.nr_hashes == 0 {
            return -EINVAL;
        }
        for i in 0..self.nr_hashes {
            let hash = if self.algo != 0 {
                jhash(value, self.value_size, self.seed.wrapping_add(i))
            } else {
                let mut h = self.seed.wrapping_add(i.wrapping_mul(0x9e3779b9));
                for j in 0..self.value_size {
                    h = h
                        .wrapping_mul(33)
                        .wrapping_add(*value.add(j as usize) as u32);
                }
                h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
                h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
                h ^ (h >> 16)
            } & self.bit_mask;
            let byte = atom8(self.bits.add((hash >> 3) as usize));
            let bit = 1 << (hash & 7);
            if push {
                byte.fetch_or(bit, Release);
            } else if byte.load(Acquire) & bit == 0 {
                return -ENOENT;
            }
        }
        0
    }
}
pub(crate) unsafe fn bpftime_rs_bloom_push(
    h: *mut BloomFilter,
    value: *const u8,
    flags: u64,
) -> i64 {
    if h.is_null() || flags != 0 {
        return -EINVAL;
    }
    (*h).apply(value, true)
}
pub(crate) unsafe fn bpftime_rs_bloom_peek(h: *mut BloomFilter, value: *const u8) -> i64 {
    h.as_ref().map_or(-EINVAL, |m| m.apply(value, false))
}
