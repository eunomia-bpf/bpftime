// SPDX-License-Identifier: MIT

use super::*;
use core::sync::atomic::{AtomicU64, Ordering::*};

// Direct indexing up to MAX_MAX_FD_COUNT. Only touched pages of this
// zero-initialized table need physical backing. Odd generations are live.
// Instance = session:incarnation. Owner = incarnation:fd. Source = generation:fd.
static INSTANCES: [AtomicU64; 1 << 20] = [const { AtomicU64::new(0) }; 1 << 20];

struct Entry {
    source: AtomicU64,
    owner: AtomicU64,
    data: AtomicU64,
}
// Zero marks the first untouched slot. ADD always claims the first free
// entry, and neither close nor cancellation restores the zero sentinel.
const EMPTY: i32 = -1;
const PUBLISHING: u32 = 1 << 31;
const fn pair(low: i32, high: u32) -> u64 {
    (high as u64) << 32 | low as u32 as u64
}
fn high(id: u64) -> u32 {
    (id >> 32) as u32
}
static ENTRIES: [Entry; 1024] = [const {
    Entry {
        source: AtomicU64::new(0),
        owner: AtomicU64::new(0),
        data: AtomicU64::new(0),
    }
}; 1024];

fn replace(slot: &AtomicU64, old: u64, new: u64) -> bool {
    slot.compare_exchange(old, new, AcqRel, Acquire).is_ok()
}

fn instance(fd: i32) -> Option<(&'static AtomicU64, u64)> {
    let slot = INSTANCES.get(fd as usize)?;
    let id = slot.load(Acquire);
    return_if!(id & 1 == 0 || high(id) != bpftime_generation() as u32, None);
    // A runtime handler takes precedence on fd reuse.
    (!has_handler(fd, 0)).then_some((slot, id))
}
pub fn owner(fd: i32) -> Option<u64> {
    instance(fd).map(|(_, id)| pair(fd, id as u32))
}
pub extern "C" fn is_epoll(fd: i32) -> i32 {
    owner(fd).is_some().into()
}
pub fn live(owner: u64) -> bool {
    self::owner(owner as i32) == Some(owner)
}

pub fn create(fd: i32) -> i32 {
    let session = bpftime_generation();
    let slot = some_or_return!(INSTANCES.get(fd as usize), -EINVAL);
    return_if!(session == 0 || fd as usize >= bpftime_capacity(), -EINVAL);
    let old = slot.load(Acquire);
    let new = pair((old as i32).wrapping_add(2) | 1, session as u32);
    return_if!(old & 1 != 0 && high(old) == session as u32, -17);
    return_if!(has_handler(fd, 0) || !replace(slot, old, new), -17);
    fd
}

#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub fn close(fd: i32) -> bool {
    instance(fd).is_some_and(|(slot, id)| replace(slot, id, id & !1))
}

// Advance on every transition back to a stable slot, even after cancellation.
// Generation zero is reserved for the untouched end of the table.
fn next(old: u64, fd: i32) -> u64 {
    pair(fd, (high(old).wrapping_add(1) & !PUBLISHING).max(1))
}

fn source(fd: i32, ring_only: bool) -> Ptr {
    // A program can retain a runtime handle after the user closes its fd.
    #[cfg(all(target_os = "linux", any(native_tests, feature = "context")))]
    return_if!(context::fd::deferred(fd), null_mut());
    return_if!(map_type(fd) == RINGBUF, bpftime_map_storage(fd).cast());
    return_if!(ring_only, null_mut());
    bpftime_perf_data(fd).cast()
}

pub fn add(fd: i32, ep: i32, data: impl FnOnce() -> u64, ring_only: bool) -> i32 {
    let owner = some_or_return!(owner(ep), -EINVAL);
    let original = source(fd, ring_only);
    return_if!(original.is_null(), -EINVAL);
    let pid = PUBLISHING | getpid() as u32;
    let claim = pair(fd, pid);
    for e in &ENTRIES {
        let old = e.source.load(Acquire);
        // Only a fork child can reclaim an interrupted publisher's slot.
        let busy = match high(old) {
            0 => false,
            tag if tag & PUBLISHING != 0 => tag == pid,
            _ => old as i32 != EMPTY && live(e.owner.load(Acquire)),
        };
        if busy || !replace(&e.source, old, claim) {
            continue;
        }
        e.owner.store(owner, Release);
        e.data.store(data(), Release);
        let valid = live(owner) && source(fd, ring_only) == original;
        return_if!(valid && replace(&e.source, claim, next(old, fd)), 0);

        // Close can cancel the claim but cannot free it while we write data.
        let retired = next(old, EMPTY);
        if !replace(&e.source, claim, retired) {
            replace(&e.source, pair(EMPTY, pid), retired);
        }
        return -EBADF;
    }
    -ENOSPC
}

#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub fn on_close(fd: i32) {
    on_replace(fd, null_mut())
}

// A busy replacement slot is hidden from lookup. Keep its old ring identity
// so registrations can follow a surviving alias.
#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub fn on_replace(fd: i32, mut ring: Ptr) {
    return_if!(fd < 0 || close(fd));
    let mut alias = None;
    for e in &ENTRIES {
        let mut old = e.source.load(Acquire);
        return_if!(old == 0);
        if old as i32 != fd {
            continue;
        }
        // Only a failed cancellation may follow a publisher into its live state.
        if high(old) & PUBLISHING != 0 {
            let cancelled = pair(EMPTY, high(old));
            match e.source.compare_exchange(old, cancelled, AcqRel, Acquire) {
                Err(live) if live as i32 == fd && high(live) & PUBLISHING == 0 => old = live,
                _ => continue,
            }
        }
        let other = alias.get_or_insert_with(|| {
            if ring.is_null() {
                ring = bpftime_map_storage(fd).cast();
            }
            return_if!(ring.is_null(), EMPTY);
            live_fds()
                .find(|&i| i != fd && source(i, true) == ring)
                .unwrap_or(EMPTY)
        });
        replace(&e.source, old, next(old, *other));
    }
}

#[cfg(target_os = "linux")]
pub fn poll(owner: u64, max: i32, mut emit: impl FnMut(usize, u64)) -> i32 {
    return_if!(!live(owner), -EBADF);
    let mut n = 0;
    for e in &ENTRIES {
        let src = e.source.load(Acquire);
        return_if!(src == 0, n);
        let fd = src as i32;
        if fd < 0 || high(src) & PUBLISHING != 0 || e.owner.load(Acquire) != owner {
            continue;
        }
        let data = e.data.load(Acquire);
        if bpftime_ready(fd) && e.source.load(Acquire) == src && live(owner) {
            emit(n as usize, data);
            n += 1;
            return_if!(n == max, n);
        }
    }
    n
}
