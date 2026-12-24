// SPDX-License-Identifier: MIT
pub(crate) mod audit;
pub(crate) mod tail;
pub(crate) mod vm;
use core::sync::atomic::Ordering::{Acquire, Relaxed, Release};
impl vm::ProgState {
    pub fn reset(&mut self, aot: bool) {
        self.signal_ready.store(false, Release);
        self.loaded = false;
        self.aot = aot;
        self.async_bits = 0;
        self.async_cache.store(0, Relaxed);
    }
    pub fn flags(&self, gen: u64, compute: impl FnOnce() -> u8) -> u8 {
        let old = self.async_cache.load(Acquire);
        return_if!(old >> 4 == gen, old as u8 & 15);
        let flags = compute() & 15;
        self.async_cache.store(gen << 4 | flags as u64, Release);
        flags
    }
}

/// Bound the byte span before copying or walking caller-supplied instructions.
pub fn instruction_bytes(src: *const u8, count: usize) -> Option<usize> {
    let bytes = count.checked_mul(size_of::<audit::Insn>())?;
    (src as usize).checked_add(bytes)?;
    (!src.is_null() && bytes <= isize::MAX as usize).then_some(bytes)
}
