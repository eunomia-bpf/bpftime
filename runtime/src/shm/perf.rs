// SPDX-License-Identifier: MIT
//! Shared perf event state and sample admission.
#![forbid(unsafe_code)]

use super::ring::Ring;
use core::sync::atomic::{AtomicBool, Ordering::Release};

pub fn set_enabled(enabled: &AtomicBool, value: bool) {
    // Publish the sampling configuration to the sampler's acquire load.
    enabled.store(value, Release);
}

/// Include the raw prefix and alignment slack in the 16-bit perf header size.
pub fn record_size<T>(payload: usize) -> Option<u16> {
    u16::try_from(Ring::record_size(size_of::<T>(), payload)?).ok()
}
