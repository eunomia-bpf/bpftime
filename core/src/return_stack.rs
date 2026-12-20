//! Shared reservation operations for the fixed TLS return stack.
use core::sync::atomic::{AtomicUsize, Ordering};
pub const CAPACITY: usize = 64;
pub fn reserve_next(index: usize) -> Option<usize> {
    if index < CAPACITY {
        Some(index + 1)
    } else {
        None
    }
}
/// Signals may interrupt between reservation and frame initialization. A nested
/// invocation reserves a higher index and returns before the interrupted store.
pub fn reserve(depth: &AtomicUsize) -> Option<usize> {
    let index = depth.fetch_add(1, Ordering::Relaxed);
    if reserve_next(index).is_some() {
        Some(index)
    } else {
        depth.fetch_sub(1, Ordering::Relaxed);
        None
    }
}
pub fn release(depth: &AtomicUsize) {
    depth.fetch_sub(1, Ordering::Relaxed);
}
