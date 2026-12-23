// SPDX-License-Identifier: MIT
pub(crate) mod adapters;
pub(crate) mod tail;
pub(crate) mod vm;
use crate::sys::platform::tls;
use core::sync::atomic::Ordering::{Acquire, Relaxed, Release};
#[forbid(unsafe_code)]
impl vm::ProgState {
    pub fn reset(&mut self, aot: bool) {
        self.signal_ready = false;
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

// Only the outermost invocation may offload or release the shared vCPU.
#[forbid(unsafe_code)]
pub fn execute(
    context: (u64, usize, *const core::ffi::c_void),
    flags: u8,
    offload: impl FnOnce() -> bool,
    run: impl FnOnce(&mut u64) -> i32,
    write: impl FnOnce(u64),
) -> i32 {
    let t = some_or_return!(tls(), -crate::sys::ENOSPC as i32);
    const TAIL_CALL: u8 = 1;
    const ENTRY: u8 = 2;
    let entry = flags & ENTRY != 0;
    let outer = t.enter(!entry && flags & TAIL_CALL != 0);
    let saved = t.entry.replace(context);
    let mut val = 0;
    let mut rc = 0;
    if !(outer && entry && offload()) {
        rc = run(&mut val);
        if let (true, ret) = t.tail.take() {
            val = ret;
        }
    }
    write(val);
    if outer {
        t.leave();
    }
    t.entry.set(saved);
    rc
}
pub(crate) mod audit;
pub(crate) mod helpers;
#[cfg(target_os = "linux")]
pub(crate) mod iter;
pub(crate) mod ufunc;

/// Bound the byte span before copying or walking caller-supplied instructions.
#[forbid(unsafe_code)]
pub fn instruction_bytes(src: *const u8, count: usize) -> Option<usize> {
    let bytes = count.checked_mul(size_of::<audit::Insn>())?;
    (src as usize).checked_add(bytes)?;
    (!src.is_null() && bytes <= isize::MAX as usize).then_some(bytes)
}
