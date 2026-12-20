/* SPDX-License-Identifier: MIT */
//! Fixed-slot arrays over caller-owned, preallocated shared memory.
use crate::shm_atomic::ShmView;

#[forbid(unsafe_code)]
mod core_safe {
    use super::ShmView;
    pub(super) fn offset(index: u32, stride: usize, slots: u32, cpu: u32) -> Option<usize> {
        (index as usize).checked_mul(slots as usize)?.checked_add(cpu as usize)?.checked_mul(stride)
    }
    // High flag bits carry private operations; validate only the Linux UAPI word.
    pub(super) fn flags_valid(flags: u64) -> bool { flags as u32 <= 2 }
    pub(super) fn index(key: Option<u32>, max: u32, flags: u64) -> Result<u32, i64> {
        if !flags_valid(flags) { return Err(-22); }
        let i = key.ok_or(-22)?;
        if i < max && flags as u32 == 1 { return Err(-17); }
        if i >= max { return Err(-7); }
        Ok(i)
    }
    pub(super) fn lookup(data: &ShmView, key: Option<u32>, max: u32, stride: usize, slots: u32, cpu: u32) -> *mut u8 {
        key.filter(|i| *i < max).and_then(|i| offset(i, stride, slots, cpu))
            .and_then(|off| data.ptr(off, 0)).unwrap_or(core::ptr::null_mut())
    }
    #[inline(always)]
    pub(super) fn update(data: &ShmView, i: u32, stride: usize, slots: u32, cpu: u32, value: &[u8]) -> i64 {
        match offset(i, stride, slots, cpu) {
            Some(off) if data.write_bytes(off, value) => 0,
            _ => -7,
        }
    }
}
use core_safe::*;

// Only these ABI functions establish mapped extents or borrow process-local
// inputs. Shared storage is never borrowed as a byte slice. Callers guarantee
// allocations cover their geometry and local inputs do not overlap SHM writes.
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_lookup(data: *mut u8, value_size: usize, max_entries: u32, key: *const u8) -> *mut u8 {
    if data.is_null() { return core::ptr::null_mut(); }
    let key = if key.is_null() { None } else { Some(unsafe { key.cast::<u32>().read_unaligned() }) };
    let Some(view) = (max_entries as usize).checked_mul(value_size).and_then(|n| unsafe { ShmView::new(data, n) }) else { return core::ptr::null_mut(); };
    lookup(&view, key, max_entries, value_size, 1, 0)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_array_update(data: *mut u8, value_size: usize, max_entries: u32, key: *const u8, value: *const u8, flags: u64) -> i64 {
    if data.is_null() || value.is_null() || key.is_null() { return -22; }
    if !flags_valid(flags) { return -22; }
    let i = match index(Some(unsafe { key.cast::<u32>().read_unaligned() }), max_entries, flags) { Ok(i) => i, Err(rc) => return rc };
    let Some(view) = (max_entries as usize).checked_mul(value_size).and_then(|n| unsafe { ShmView::new(data, n) }) else { return -7; };
    update(&view, i, value_size, 1, 0, unsafe { core::slice::from_raw_parts(value, value_size) })
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_lookup(data: *mut u8, stride: usize, max_entries: u32, slot_count: u32, key: *const u8, cpu: i32, err_out: *mut i32) -> *mut u8 {
    let fail = |rc| { if !err_out.is_null() { unsafe { err_out.write(rc); } } core::ptr::null_mut() };
    if key.is_null() { return fail(-2); }
    if cpu < 0 || cpu as u32 >= slot_count { return fail(-22); }
    if data.is_null() { return fail(-2); }
    let i = unsafe { key.cast::<u32>().read_unaligned() };
    if i >= max_entries { return fail(-2); }
    let Some(view) = (max_entries as usize).checked_mul(slot_count as usize).and_then(|n| n.checked_mul(stride)).and_then(|n| unsafe { ShmView::new(data, n) }) else { return fail(-22); };
    lookup(&view, Some(i), max_entries, stride, slot_count, cpu as u32)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_lookup_bounded(data: *mut u8, stride: usize, max_entries: u32, slot_count: u32, cpu_limit: u32, key: *const u8, cpu: u32) -> *mut u8 {
    if data.is_null() || key.is_null() || cpu >= cpu_limit { return core::ptr::null_mut(); }
    let key = unsafe { key.cast::<u32>().read_unaligned() };
    let Some(view) = (max_entries as usize).checked_mul(slot_count as usize).and_then(|n| n.checked_mul(stride)).and_then(|n| unsafe { ShmView::new(data, n) }) else { return core::ptr::null_mut(); };
    lookup(&view, Some(key), max_entries, stride, slot_count, cpu)
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_update(data: *mut u8, stride: usize, max_entries: u32, slot_count: u32, key: *const u8, value: *const u8, value_size: usize, flags: u64, cpu: i32) -> i64 {
    if !flags_valid(flags) { return -22; }
    if key.is_null() { return -2; }
    if cpu < 0 || cpu as u32 >= slot_count { return -22; }
    if data.is_null() || value.is_null() { return -22; }
    let i = match index(Some(unsafe { key.cast::<u32>().read_unaligned() }), max_entries, flags) { Ok(i) => i, Err(rc) => return rc };
    let Some(view) = (max_entries as usize).checked_mul(slot_count as usize).and_then(|n| n.checked_mul(stride)).and_then(|n| unsafe { ShmView::new(data, n) }) else { return -7; };
    update(&view, i, stride, slot_count, cpu as u32, unsafe { core::slice::from_raw_parts(value, value_size) })
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_percpu_update_userspace(data: *mut u8, stride: usize, max_entries: u32, slot_count: u32, ncpu: u32, key: *const u8, value: *const u8, flags: u64) -> i64 {
    if data.is_null() || value.is_null() || key.is_null() { return -22; }
    if !flags_valid(flags) { return -22; }
    let i = match index(Some(unsafe { key.cast::<u32>().read_unaligned() }), max_entries, flags) { Ok(i) => i, Err(rc) => return rc };
    let Some(view) = (max_entries as usize).checked_mul(slot_count as usize).and_then(|n| n.checked_mul(stride)).and_then(|n| unsafe { ShmView::new(data, n) }) else { return -7; };
    let Some(n) = (ncpu as usize).checked_mul(stride) else { return -7; };
    update(&view, i, stride, slot_count, 0, unsafe { core::slice::from_raw_parts(value, n) })
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_slot(data: *mut u8, max_entries: u32, index: i64) -> *mut i32 {
    if data.is_null() || index < 0 || index as u32 >= max_entries { return core::ptr::null_mut(); }
    let Some(view) = (max_entries as usize).checked_mul(4).and_then(|n| unsafe { ShmView::new(data, n) }) else { return core::ptr::null_mut(); };
    // Preserve the signed-slot ABI's full-width offset calculation.
    (index as usize).checked_mul(4).and_then(|off| view.ptr(off, 4)).unwrap_or(core::ptr::null_mut()).cast()
}
#[no_mangle]
pub extern "C" fn bpftime_runtime_rs_i32_store_release(slot: *mut i32, value: i32) {
    if let Some(view) = unsafe { ShmView::new(slot.cast(), 4) } {
        if let Some(word) = view.atomic_i32(0) { word.store(value, core::sync::atomic::Ordering::Release); }
    }
}
