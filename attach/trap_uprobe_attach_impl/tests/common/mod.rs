// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// Keep a relocatable entry even when the body becomes a tail branch.
// AArch64 rejects system instructions, including the architectural NOP.
#[inline(always)]
pub fn probe_point() {
    unsafe {
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("mov x0, x0", options(nostack));
        #[cfg(not(target_arch = "aarch64"))]
        core::arch::asm!("nop", options(nostack));
    }
}

pub struct Stop<'a>(pub &'a core::sync::atomic::AtomicBool);
impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.store(true, core::sync::atomic::Ordering::Relaxed);
    }
}
