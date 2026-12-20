//! Shared reservation operations for the fixed TLS return stack.
use core::sync::atomic::{AtomicUsize, Ordering};
pub const CAPACITY: usize = 64;
/// Signals may interrupt between reservation and frame initialization. A nested
/// invocation reserves a higher index and returns before the interrupted store.
pub fn reserve(depth: &AtomicUsize) -> Option<usize> {
    let index = depth.fetch_add(1, Ordering::Relaxed);
    if index < CAPACITY {
        Some(index)
    } else {
        depth.fetch_sub(1, Ordering::Relaxed);
        None
    }
}
pub fn release(depth: &AtomicUsize) {
    depth.fetch_sub(1, Ordering::Relaxed);
}
