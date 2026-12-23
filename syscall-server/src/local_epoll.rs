// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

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
const PUBLISHING: u32 = 1 << 31;
const EMPTY: i32 = -1;
const fn pair(low: i32, high: u32) -> u64 {
    (high as u64) << 32 | low as u32 as u64
}
fn high(id: u64) -> u32 {
    (id >> 32) as u32
}
static ENTRIES: [Entry; 1024] = [const {
    Entry {
        source: AtomicU64::new(pair(EMPTY, 0)),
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
    (id & 1 != 0 && high(id) == bpftime_generation() as u32).then_some((slot, id))
}

// A runtime handler takes precedence over an epoll instance on fd reuse.
fn epoll_instance(fd: i32) -> Option<(&'static AtomicU64, u64)> {
    instance(fd).filter(|_| bpftime_handler(fd, 0).is_null())
}
pub fn owner(fd: i32) -> Option<u64> {
    let (_, id) = epoll_instance(fd)?;
    Some(pair(fd, id as u32))
}
pub extern "C" fn is_epoll(fd: i32) -> i32 {
    owner(fd).is_some().into()
}
fn live(owner: u64) -> bool {
    instance(owner as i32).is_some_and(|(_, id)| id as u32 == high(owner))
}

pub fn create(fd: i32) -> i32 {
    let session = bpftime_generation();
    let Some(slot) = INSTANCES.get(fd as usize) else {
        return -EINVAL;
    };
    if session == 0 || fd as usize >= bpftime_capacity() {
        return -EINVAL;
    }
    let old = slot.load(Acquire);
    let new = pair((old as i32).wrapping_add(2) | 1, session as u32);
    if (old & 1 != 0 && high(old) == session as u32)
        || !bpftime_handler(fd, 0).is_null()
        || !replace(slot, old, new)
    {
        return -17; // EEXIST
    }
    fd
}

#[cfg(all(target_os = "linux", any(test, feature = "context")))]
pub fn close(fd: i32) -> bool {
    epoll_instance(fd).is_some_and(|(slot, id)| replace(slot, id, id & !1))
}

fn next(old: u64) -> u32 {
    high(old).wrapping_add(1) & !PUBLISHING
}

pub fn add(fd: i32, ep: i32, data: u64, ring: bool) -> i32 {
    let valid = || match ring {
        true => map_type(fd) == RINGBUF,
        false => !bpftime_perf_data(fd).is_null(),
    };
    let Some(owner) = owner(ep).filter(|_| valid()) else {
        return -EINVAL;
    };
    // Close can cancel an ADD while data is being published. Never wait
    // for an interrupted writer. A fork child can reclaim its parent's claim.
    let pid = PUBLISHING | getpid() as u32;
    let claim = pair(fd, pid);
    for e in &ENTRIES {
        let old = e.source.load(Acquire);
        let busy = if high(old) & PUBLISHING != 0 {
            high(old) == pid
        } else {
            old as i32 >= 0 && live(e.owner.load(Acquire))
        };
        if busy || !replace(&e.source, old, claim) {
            continue;
        }
        e.owner.store(owner, Release);
        e.data.store(data, Release);
        if valid() && live(owner) && replace(&e.source, claim, pair(fd, next(old))) {
            return 0;
        }
        e.source.store(pair(EMPTY, next(old)), Release);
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
pub fn on_replace(fd: i32, ring: Ptr) {
    if fd < 0 || close(fd) {
        return;
    }
    let mut alias = None;
    for e in &ENTRIES {
        let mut old = e.source.load(Acquire);
        if old as i32 != fd {
            continue;
        }
        if high(old) & PUBLISHING != 0 {
            let cancelled = pair(EMPTY, high(old));
            match e.source.compare_exchange(old, cancelled, AcqRel, Acquire) {
                Err(new) if new as i32 == fd => old = new,
                _ => continue,
            }
        }
        let other = alias.get_or_insert_with(|| {
            let ring = if ring.is_null() && map_type(fd) == RINGBUF {
                bpftime_map_storage(fd).cast()
            } else {
                ring
            };
            if ring.is_null() {
                return EMPTY;
            }
            (0..bpftime_capacity() as i32)
                .find(|&i| i != fd && bpftime_map_storage(i).cast() == ring)
                .unwrap_or(EMPTY)
        });
        replace(&e.source, old, pair(*other, next(old)));
    }
}

#[cfg(target_os = "linux")]
pub fn poll(owner: u64, max: i32, mut emit: impl FnMut(usize, u64)) -> i32 {
    if !live(owner) {
        return -EBADF;
    }
    let mut n = 0;
    for e in &ENTRIES {
        let src = e.source.load(Acquire);
        if (src as i32) < 0 || high(src) & PUBLISHING != 0 || e.owner.load(Acquire) != owner {
            continue;
        }
        let data = e.data.load(Acquire);
        if bpftime_ready(src as i32) && e.source.load(Acquire) == src && live(owner) {
            emit(n as usize, data);
            n += 1;
            if n == max {
                break;
            }
        }
    }
    n
}
