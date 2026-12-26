//! Bloom filter operations over caller-owned atomic bits.
use crate::sys::{Input, ShmSlice, EINVAL, ENOENT};
use core::sync::atomic::Ordering::*;
pub(crate) struct BloomFilter<'a> {
    pub bits: ShmSlice<'a>,
    pub seed: u32,
    pub nr_hashes: u32,
    pub algo: u8,
}
// Two hash blocks keep successive reads on the same eight-byte alignment.
pub(crate) const CHUNK: usize = 24;

// Jenkins lookup3: the last block is zero-padded and skips the mixing round.
fn jhash(chunks: impl Iterator<Item = [u8; CHUNK]>, mut len: u32, seed: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add(len).wrapping_add(seed);
    let (mut b, mut c) = (a, a);
    'input: for chunk in chunks {
        for block in chunk.as_chunks::<12>().0 {
            let words = block.as_chunks::<4>().0;
            a = a.wrapping_add(u32::from_le_bytes(words[0]));
            b = b.wrapping_add(u32::from_le_bytes(words[1]));
            c = c.wrapping_add(u32::from_le_bytes(words[2]));
            if len <= 12 {
                break 'input;
            }
            len -= 12;
            // Each step rotates the three accumulators. Six steps restore their order.
            for shift in [4, 6, 8, 16, 19, 4] {
                let mixed = a.wrapping_sub(c) ^ c.rotate_left(shift);
                (a, b, c) = (b, c.wrapping_add(b), mixed);
            }
        }
    }
    for shift in [14, 11, 25, 16, 4, 14, 24] {
        let mixed = (c ^ b).wrapping_sub(b.rotate_left(shift));
        (a, b, c) = (b, mixed, a);
    }
    b
}
pub(crate) fn bits_needed(entries: u32, hashes: u32) -> u64 {
    ((entries as u64 * hashes as u64).saturating_mul(7) / 5)
        .clamp(64, 1 << 31)
        .next_power_of_two()
}
impl BloomFilter<'_> {
    pub(crate) fn test_bit(&self, hash: u32, set: bool) -> bool {
        let byte = some_or_return!(self.bits.0.get((hash >> 3) as usize), false);
        let bit = 1 << (hash & 7);
        if set {
            byte.fetch_or(bit, Release);
        }
        set || byte.load(Acquire) & bit != 0
    }
    pub(crate) fn apply(&self, value: Input, flags: Option<u64>) -> i64 {
        return_if!(flags.unwrap_or(0) != 0 || self.bits.0.is_empty(), -EINVAL);
        let len = value.len() as u32;
        let input = value.snapshot::<CHUNK>();
        for i in 0..self.nr_hashes {
            let chunks = input.clone();
            let hash = if self.algo != 0 {
                jhash(chunks, len, self.seed.wrapping_add(i))
            } else {
                let mut h = self.seed.wrapping_add(i.wrapping_mul(0x9e3779b9));
                for byte in chunks.flatten().take(len as usize) {
                    h = h.wrapping_mul(33).wrapping_add(byte as u32);
                }
                h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
                h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
                h ^ (h >> 16)
            } & (self.bits.0.len() as u32 * 8 - 1);
            return_if!(!self.test_bit(hash, flags.is_some()), -ENOENT);
        }
        0
    }
}
