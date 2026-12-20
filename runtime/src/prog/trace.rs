// SPDX-License-Identifier: MIT
//! Bounded trace records. Producers never call stdio, allocate, or wait.
#![forbid(unsafe_code)]
use core::sync::atomic::{AtomicU32, AtomicU8, Ordering};

const CAPACITY: usize = 64;
pub(crate) const RECORD_SIZE: usize = 256;
struct Record {
    state: AtomicU32,
    bytes: [AtomicU8; RECORD_SIZE],
}
static RECORDS: [Record; CAPACITY] = [const { Record {
    state: AtomicU32::new(0), bytes: [const { AtomicU8::new(0) }; RECORD_SIZE],
}}; CAPACITY];
static NEXT: AtomicU32 = AtomicU32::new(0);
static DROPPED: AtomicU32 = AtomicU32::new(0);

// state 0 = empty, 1 = being accessed, length + 2 = published. One CAS,
// never a spinlock: a preempted/reentrant producer only loses its own record.
pub(crate) fn store(bytes: &[u8]) {
    let index = NEXT.fetch_add(1, Ordering::Relaxed) as usize % CAPACITY;
    let Some(record) = RECORDS.get(index) else { return; };
    let state = record.state.load(Ordering::Relaxed);
    if state == 1 || record.state.compare_exchange(state, 1, Ordering::Acquire, Ordering::Relaxed).is_err() {
        DROPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if state > 1 { DROPPED.fetch_add(1, Ordering::Relaxed); }
    let mut len = 0;
    for (dst, src) in record.bytes.iter().zip(bytes.iter()).take(RECORD_SIZE - 1) {
        dst.store(*src, Ordering::Relaxed);
        len += 1;
    }
    record.state.store(len + 2, Ordering::Release);
}

/// Explicit consumer boundary: copy and consume one slot, without any I/O.
pub(crate) fn read(index: usize, dst: &mut [u8]) -> usize {
    let Some(record) = RECORDS.get(index) else { return 0; };
    let state = record.state.load(Ordering::Acquire);
    if state < 2 || dst.len() < state as usize - 2 { return 0; }
    if record.state.compare_exchange(state, 1, Ordering::Acquire, Ordering::Relaxed).is_err() { return 0; }
    let len = state as usize - 2;
    for (dst, src) in dst.iter_mut().zip(record.bytes.iter()).take(len) {
        *dst = src.load(Ordering::Relaxed);
    }
    record.state.store(0, Ordering::Release);
    len
}
pub(crate) fn reset_in_child() {
    for record in &RECORDS { record.state.store(0, Ordering::Relaxed); }
    NEXT.store(0, Ordering::Relaxed);
    DROPPED.store(0, Ordering::Relaxed);
}
pub(crate) fn dropped() -> u32 { DROPPED.load(Ordering::Relaxed) }
