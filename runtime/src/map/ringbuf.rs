/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! BPF ring protocol over caller-owned preallocated shared memory.
use crate::shm::{
    atomic::{load64, store64},
    ring::{Ring, Wrap, E2BIG, EINVAL, ENOSPC},
};
use core::{
    ffi::c_void,
    ptr,
    sync::atomic::{AtomicU32, Ordering},
};
const BUSY_BIT: u32 = 1 << 31; // BPF ringbuf header bits (linux/bpf.h)
const DISCARD_BIT: u32 = 1 << 30;
const HEADER_BITS: u32 = BUSY_BIT | DISCARD_BIT;
const HDR_SZ: usize = 8;

#[repr(C)]
struct RingHeader {
    len: u32,
    fd: i32,
}

/// Consumer callback for [`bpftime_rs_ringbuf_fetch`]; negative stops draining.
pub(crate) type RingbufFetchCb =
    extern "C" fn(ctx: *mut c_void, data: *mut c_void, len: usize) -> i32;

unsafe fn load32(p: *const u32) -> u32 {
    (*p.cast::<AtomicU32>()).load(Ordering::Acquire)
}
unsafe fn store32(p: *mut u32, v: u32) {
    (*p.cast::<AtomicU32>()).store(v, Ordering::Release)
}
unsafe fn xchg32(p: *mut u32, v: u32) -> u32 {
    (*p.cast::<AtomicU32>()).swap(v, Ordering::AcqRel)
}

/// `bpf_ringbuf_query()` lock-free reads; flags: 0 avail, 1 size, 2 consumer,
/// 3 producer, unknown -> 0.
pub(crate) unsafe fn bpftime_rs_ringbuf_query(
    consumer_pos: *const u64,
    producer_pos: *const u64,
    max_ent: u32,
    flags: u64,
) -> u64 {
    if consumer_pos.is_null() || producer_pos.is_null() || max_ent == 0 {
        return 0;
    }
    match flags {
        0 => {
            let cons = load64(consumer_pos);
            load64(producer_pos).wrapping_sub(cons)
        }
        1 => max_ent as u64,
        2 => load64(consumer_pos),
        3 => load64(producer_pos),
        _ => 0,
    }
}

/// Whether the oldest published record is ready for a consumer.
pub(crate) unsafe fn bpftime_rs_ringbuf_has_data(
    data: *const u8,
    consumer_pos: *const u64,
    producer_pos: *const u64,
    max_ent: u32,
) -> u8 {
    let Some(ring) = Ring::new(data, consumer_pos, producer_pos, max_ent as usize) else {
        return 0;
    };
    let cons = load64(consumer_pos);
    if cons >= load64(producer_pos) {
        return 0;
    }
    let off = ring.offset(cons);
    u8::from(load32(data.add(off) as *const u32) & BUSY_BIT == 0)
}

/// Reserve `size` payload bytes; the caller holds the cross-process reserve
/// lock. Null on failure with a negative errno in `err_out` when non-null.
pub(crate) unsafe fn bpftime_rs_ringbuf_reserve(
    data: *mut u8,
    consumer_pos: *const u64,
    producer_pos: *mut u64,
    max_ent: u32,
    size: usize,
    fd: i32,
    err_out: *mut i32,
) -> *mut u8 {
    let fail = |code: i32| -> *mut u8 {
        if !err_out.is_null() {
            err_out.write(code);
        }
        ptr::null_mut()
    };
    let cap = max_ent as usize;
    let Some(ring) = Ring::new(data, consumer_pos, producer_pos, cap) else {
        return fail(-EINVAL);
    };
    let Some(total) = Ring::record_size(HDR_SZ, size) else {
        return fail(-E2BIG);
    };
    if size & HEADER_BITS as usize != 0 {
        return fail(-E2BIG);
    }
    let cons = load64(consumer_pos);
    let slot = match ring.reserve(load64(producer_pos), cons, total, Wrap::Pad) {
        Ok(slot) => slot,
        Err(e) => return fail(e),
    };
    let mut header = data.add(slot.offset).cast::<RingHeader>();
    if slot.padding != 0 {
        let Some(len) = slot.padding.checked_sub(HDR_SZ) else {
            return fail(-ENOSPC);
        };
        ptr::addr_of_mut!((*header).fd).write(fd);
        store32(ptr::addr_of_mut!((*header).len), len as u32 | DISCARD_BIT);
        header = data.cast();
    }
    ptr::addr_of_mut!((*header).fd).write(fd);
    // Publish the BUSY header before advancing producer_pos, so a producer
    // killed mid-reserve leaves a recoverable ring for the next lock owner.
    store32(ptr::addr_of_mut!((*header).len), size as u32 | BUSY_BIT);
    store64(producer_pos, slot.end);
    header.add(1).cast()
}

/// Commit or discard a reserved record by clearing its BUSY header bit.
/// # Safety: `sample` came from [`bpftime_rs_ringbuf_reserve`] of this ring.
pub(crate) unsafe fn bpftime_rs_ringbuf_submit(
    data: *mut u8,
    max_ent: u32,
    sample: *const u8,
    discard: u8,
) -> i32 {
    let cap = max_ent as usize;
    if data.is_null() || sample.is_null() || !cap.is_power_of_two() {
        return -EINVAL;
    }
    let diff = match (sample as usize).checked_sub(data as usize) {
        Some(d) if (HDR_SZ..=cap).contains(&d) => d,
        _ => return -EINVAL,
    };
    let len_ptr = data.add(diff - HDR_SZ).cast::<u32>();
    let mut new_len = load32(len_ptr) & !BUSY_BIT;
    if discard != 0 {
        new_len |= DISCARD_BIT;
    }
    xchg32(len_ptr, new_len);
    0
}

/// Drain committed records, invoking `cb` per payload; stops at a BUSY header
/// or negative callback. Returns the count or that negative error.
pub(crate) unsafe fn bpftime_rs_ringbuf_fetch(
    data: *const u8,
    producer_pos: *const u64,
    consumer_pos: *mut u64,
    max_ent: u32,
    cb: Option<RingbufFetchCb>,
    ctx: *mut c_void,
) -> i32 {
    let cap = max_ent as usize;
    let Some(ring) = Ring::new(data, consumer_pos, producer_pos, cap) else {
        return -EINVAL;
    };
    let Some(callback) = cb else {
        return -EINVAL;
    };
    let (mut cons, mut cnt) = (load64(consumer_pos), 0i64);
    loop {
        let prod = load64(producer_pos);
        if cons >= prod {
            return cnt as i32;
        }
        while cons < prod {
            let off = ring.offset(cons);
            let len = load32(data.add(off) as *const u32);
            if len & BUSY_BIT != 0 {
                return cnt as i32;
            }
            let size = (len & !HEADER_BITS) as usize;
            let Some(next) =
                Ring::record_size(HDR_SZ, size).and_then(|n| cons.checked_add(n as u64))
            else {
                return cnt as i32;
            };
            cons = next;
            if len & DISCARD_BIT == 0 {
                if off + HDR_SZ > cap {
                    return cnt as i32;
                }
                let rc = callback(ctx, data.add(off + HDR_SZ) as *mut c_void, size);
                if rc < 0 {
                    store64(consumer_pos, cons);
                    return rc;
                }
                cnt = cnt.saturating_add(1);
            }
            store64(consumer_pos, cons);
        }
    }
}
