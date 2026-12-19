/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
//! Flat `<prefix>_ctrl` / `<prefix>_state` segment layouts and their C ABI.
//!
//! `_ctrl` holds fixed handler-metadata slots with fixed `[u8; N]` name
//! buffers and is mapped `PROT_READ` in agent/client processes, so a corrupted
//! agent faults locally instead of corrupting shared metadata. `_state` is a
//! small fixed RW segment holding the monotonic region generation, the
//! lock-free alive-PID tables and a reserved area for the existing robust
//! vCPU mutexes (initialized from C++; the mutex header is untouched).

use crate::shm_atomic::{atomic_cmp_bytes, atomic_load_bytes, atomic_store_bytes, atomic_zero_bytes};
use crate::shm_region::{RegionTable, SHM_NAME_CAP};
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};

/// Layout fingerprint; bump when any on-the-wire structure changes.
const CTRL_MAGIC: u32 = 0x4250_4654; // "BPFT"
const STATE_MAGIC: u32 = 0x5354_4154; // "STAT"
const LAYOUT_VERSION: u32 = 1;

/// Fixed handler name buffer, matching and exceeding Linux BPF_OBJ_NAME_LEN.
pub const CTRL_NAME_LEN: usize = 64;
/// Maximum number of handler slots (mirrors the C++ DEFAULT_MAX_FD_COUNT).
pub const MAX_HANDLER_SLOTS: usize = 6144;
/// Lock-free PID table capacities (mirrors the C++ aliases).
pub const AGENT_PID_CAP: usize = 4096;
pub const SERVER_PID_CAP: usize = 64;
/// Reserved raw area for the C++-owned process-shared robust vCPU mutexes.
/// Sized for the largest supported platform layout: 1024 mutexes. Darwin's
/// `pthread_mutex_t` is 64 bytes (vs 40 on glibc), so `bpftime_vcpu_locks`
/// is 65544 bytes there; 128 KiB holds it with headroom and stays a fixed
/// compile-time `#[repr(C)]` buffer with no allocator.
pub const VCPU_LOCKS_RESERVED: usize = 131072;

// Handler slot kinds.
pub const KIND_UNUSED: u32 = 0;
pub const KIND_MAP: u32 = 1;
pub const KIND_PROG: u32 = 2;
pub const KIND_LINK: u32 = 3;
pub const KIND_PERF: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CtrlHeader {
    pub magic: u32,
    pub version: u32,
    pub slot_count: u32,
    pub slot_stride: u32,
    pub created_gen: u64,
    pub reserved: u64,
}

#[repr(C)]
pub struct CtrlSlot {
    /// Publication flag: KIND_UNUSED while a slot is free or being written,
    /// stored with release ordering once the rest of the slot is visible.
    kind: AtomicU32,
    pub type_id: i32,
    pub flags: u32,
    pub key_size: u32,
    pub value_size: u32,
    pub max_entries: u64,
    /// Generation of the exact-size `<prefix>_m_<gen>` object segment.
    pub object_gen: u64,
    pub object_bytes: u64,
    name: [u8; CTRL_NAME_LEN],
}

// All CtrlSlot fields are zero-initialized by `bpftime_rs_ctrl_init`; an
// empty slot is one whose publication `kind` reads KIND_UNUSED.

#[repr(C)]
pub struct CtrlSegment {
    pub header: CtrlHeader,
    slots: [CtrlSlot; MAX_HANDLER_SLOTS],
}

#[repr(C)]
pub struct StateSegment {
    pub magic: u32,
    pub version: u32,
    /// Set once the C++ owner has placement-constructed the robust vCPU
    /// mutexes inside `vcpu_locks_reserved`; agents map the memory without
    /// reinitializing it and only use the locks when this reads 1.
    vcpu_ready: AtomicU32,
    /// Monotonic per-object segment generation.
    region_gen: AtomicU64,
    /// Global tracing session counter.
    epoch_seq: AtomicU64,
    alive_agent_pids: [AtomicI32; AGENT_PID_CAP],
    alive_server_pids: [AtomicI32; SERVER_PID_CAP],
    /// Raw storage for the C++ `bpftime_vcpu_locks` placement construction.
    vcpu_locks_reserved: [u8; VCPU_LOCKS_RESERVED],
}

/// Plain-value copy of one slot returned across the C ABI.
#[repr(C)]
pub struct CtrlSlotView {
    pub kind: u32,
    pub type_id: i32,
    pub flags: u32,
    pub key_size: u32,
    pub value_size: u32,
    pub max_entries: u64,
    pub object_gen: u64,
    pub object_bytes: u64,
    pub name: [u8; CTRL_NAME_LEN],
}

/// Turn a NUL-terminated C string into a byte slice bounded by `cap`, never
/// reading past the cap. A null pointer yields an empty slice.
unsafe fn cstr_bytes(p: *const u8, cap: usize) -> &'static [u8] {
    if p.is_null() {
        return &[];
    }
    let mut n = 0usize;
    while n < cap && ptr::read(p.add(n)) != 0 {
        n += 1;
    }
    ptr::slice_from_raw_parts(p, n).as_ref().unwrap_unchecked()
}

// ---------------------------------------------------------------------------
// Segment sizes and initialization
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn bpftime_rs_ctrl_size() -> usize {
    core::mem::size_of::<CtrlSegment>()
}

#[no_mangle]
pub extern "C" fn bpftime_rs_state_size() -> usize {
    core::mem::size_of::<StateSegment>()
}

#[no_mangle]
pub extern "C" fn bpftime_rs_vcpu_locks_reserved() -> usize {
    VCPU_LOCKS_RESERVED
}

/// Zero-initialize a freshly created ctrl segment and arm its header.
///
/// # Safety
/// `base` must point to at least `bpftime_rs_ctrl_size()` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ctrl_init(base: *mut CtrlSegment, created_gen: u64) -> i32 {
    if base.is_null() {
        return -22; // EINVAL
    }
    let seg = base.as_mut().unwrap_unchecked();
    ptr::write_bytes(seg.slots.as_mut_ptr(), 0, MAX_HANDLER_SLOTS);
    for slot in seg.slots.iter_mut() {
        slot.kind = AtomicU32::new(KIND_UNUSED);
    }
    seg.header = CtrlHeader {
        magic: CTRL_MAGIC,
        version: LAYOUT_VERSION,
        slot_count: MAX_HANDLER_SLOTS as u32,
        slot_stride: core::mem::size_of::<CtrlSlot>() as u32,
        created_gen,
        reserved: 0,
    };
    0
}

/// Validate the fingerprint of an existing mapping before it is used.
///
/// # Safety
/// `base` must point to a mapped ctrl segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ctrl_check(base: *const CtrlSegment) -> i32 {
    if base.is_null() {
        return -22;
    }
    let seg = base.as_ref().unwrap_unchecked();
    if seg.header.magic != CTRL_MAGIC || seg.header.version != LAYOUT_VERSION {
        return -93; // EPROTONOSUPPORT: incompatible layout
    }
    0
}

/// # Safety
/// `base` must point to at least `bpftime_rs_state_size()` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_init(base: *mut StateSegment) -> i32 {
    if base.is_null() {
        return -22;
    }
    let seg = base.as_mut().unwrap_unchecked();
    ptr::write_bytes(seg as *mut StateSegment as *mut u8, 0, core::mem::size_of::<StateSegment>());
    seg.magic = STATE_MAGIC;
    seg.version = LAYOUT_VERSION;
    seg.region_gen = AtomicU64::new(0);
    seg.epoch_seq = AtomicU64::new(0);
    0
}

/// # Safety
/// `base` must point to a mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_check(base: *const StateSegment) -> i32 {
    if base.is_null() {
        return -22;
    }
    let seg = base.as_ref().unwrap_unchecked();
    if seg.magic != STATE_MAGIC || seg.version != LAYOUT_VERSION {
        return -93;
    }
    0
}

/// Raw pointer to the reserved robust-mutex area. The C++ owner
/// placement-constructs its process-shared mutexes there exactly once.
///
/// # Safety
/// `state` must point to a mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_vcpu_ptr(
    state: *mut StateSegment,
) -> *mut u8 {
    match state.as_mut() {
        Some(seg) => seg.vcpu_locks_reserved.as_mut_ptr(),
        None => ptr::null_mut(),
    }
}

/// Owner-side: publish that the robust vCPU mutexes have been constructed.
///
/// # Safety
/// `state` must point to a writable mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_mark_vcpu_ready(
    state: *mut StateSegment,
) -> i32 {
    match state.as_ref() {
        Some(seg) => {
            seg.vcpu_ready.store(1, Ordering::Release);
            0
        }
        None => -22,
    }
}

/// Agent-side: returns 1 only when the owner has published the mutexes.
///
/// # Safety
/// `state` must point to a mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_vcpu_ready(
    state: *const StateSegment,
) -> i32 {
    match state.as_ref() {
        Some(seg) => seg.vcpu_ready.load(Ordering::Acquire) as i32,
        None => 0,
    }
}

// ---------------------------------------------------------------------------
// Monotonic generation and epoch sequence
// ---------------------------------------------------------------------------

/// # Safety
/// `state` must be a valid mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_bump_gen(state: *mut StateSegment) -> u64 {
    state
        .as_ref()
        .unwrap_unchecked()
        .region_gen
        .fetch_add(1, Ordering::AcqRel)
        + 1
}

/// # Safety
/// `state` must be a valid mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_read_gen(state: *const StateSegment) -> u64 {
    state.as_ref().unwrap_unchecked().region_gen.load(Ordering::Acquire)
}

/// # Safety
/// `state` must be a valid mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_bump_epoch(state: *mut StateSegment) -> u64 {
    state
        .as_ref()
        .unwrap_unchecked()
        .epoch_seq
        .fetch_add(1, Ordering::AcqRel)
        + 1
}

/// # Safety
/// `state` must be a valid mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_read_epoch(state: *const StateSegment) -> u64 {
    state.as_ref().unwrap_unchecked().epoch_seq.load(Ordering::Acquire)
}

// ---------------------------------------------------------------------------
// Handler slots
// ---------------------------------------------------------------------------

unsafe fn ctrl_slot(base: *const CtrlSegment, idx: usize) -> Option<&'static CtrlSlot> {
    // SAFETY: shared-memory mappings outlive every call site; the returned
    // reference is never stored across calls.
    let seg = unsafe { base.as_ref()? };
    seg.slots.get(idx)
}
/// Publish one handler slot. The kind flag is stored last with release
/// ordering, so PROT_READ readers observe the complete record.
///
/// # Safety
/// `ctrl` must be a writable mapped ctrl segment and `name` a NUL-terminated
/// string of at most `CTRL_NAME_LEN - 1` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ctrl_slot_set(
    ctrl: *mut CtrlSegment,
    idx: u32,
    kind: u32,
    type_id: i32,
    flags: u32,
    key_size: u32,
    value_size: u32,
    max_entries: u64,
    object_gen: u64,
    object_bytes: u64,
    name: *const u8,
) -> i32 {
    let Some(seg) = ctrl.as_mut() else {
        return -22;
    };
    let Some(slot) = seg.slots.get_mut(idx as usize) else {
        return -28; // ENOSPC
    };
    if kind == KIND_UNUSED || kind > KIND_PERF {
        return -22;
    }
    // Hide the record while it is being rewritten.
    slot.kind.store(KIND_UNUSED, Ordering::Relaxed);
    slot.type_id = type_id;
    slot.flags = flags;
    slot.key_size = key_size;
    slot.value_size = value_size;
    slot.max_entries = max_entries;
    slot.object_gen = object_gen;
    slot.object_bytes = object_bytes;
    let bytes = cstr_bytes(name, CTRL_NAME_LEN);
    let n = if bytes.len() < CTRL_NAME_LEN {
        bytes.len()
    } else {
        CTRL_NAME_LEN - 1
    };
    atomic_zero_bytes(slot.name.as_mut_ptr(), CTRL_NAME_LEN);
    if n != 0 {
        atomic_store_bytes(slot.name.as_mut_ptr(), bytes.as_ptr(), n);
    }
    unsafe { slot.name.as_mut_ptr().add(CTRL_NAME_LEN - 1).write(0) };
    slot.kind.store(kind, Ordering::Release);
    0
}

/// Mark a slot free, atomically clearing its publication flag.
///
/// # Safety
/// `ctrl` must be a writable mapped ctrl segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ctrl_slot_clear(ctrl: *mut CtrlSegment, idx: u32) -> i32 {
    let Some(seg) = ctrl.as_mut() else {
        return -22;
    };
    let Some(slot) = seg.slots.get_mut(idx as usize) else {
        return -28;
    };
    slot.kind.store(KIND_UNUSED, Ordering::Release);
    atomic_zero_bytes(slot.name.as_mut_ptr(), CTRL_NAME_LEN);
    slot.type_id = 0;
    slot.flags = 0;
    slot.key_size = 0;
    slot.value_size = 0;
    slot.max_entries = 0;
    slot.object_gen = 0;
    slot.object_bytes = 0;
    0
}

/// Copy one slot into the caller-provided view. Returns the kind (0 when free
/// or out of range).
///
/// # Safety
/// `ctrl` must be a mapped ctrl segment and `out` writable.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ctrl_slot_get(
    ctrl: *const CtrlSegment,
    idx: u32,
    out: *mut CtrlSlotView,
) -> u32 {
    let Some(out) = out.as_mut() else {
        return KIND_UNUSED;
    };
    let Some(slot) = ctrl_slot(ctrl, idx as usize) else {
        return KIND_UNUSED;
    };
    let kind = slot.kind.load(Ordering::Acquire);
    out.kind = kind;
    out.type_id = slot.type_id;
    out.flags = slot.flags;
    out.key_size = slot.key_size;
    out.value_size = slot.value_size;
    out.max_entries = slot.max_entries;
    out.object_gen = slot.object_gen;
    out.object_bytes = slot.object_bytes;
    atomic_load_bytes(slot.name.as_ptr(), out.name.as_mut_ptr(), CTRL_NAME_LEN);
    kind
}

/// Return the lowest free slot index, or `-ENOSPC` when the table is full.
///
/// # Safety
/// `ctrl` must be a mapped ctrl segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ctrl_find_empty(ctrl: *const CtrlSegment) -> i32 {
    let Some(seg) = ctrl.as_ref() else {
        return -22;
    };
    for (i, slot) in seg.slots.iter().enumerate() {
        if slot.kind.load(Ordering::Acquire) == KIND_UNUSED {
            return i as i32;
        }
    }
    -28
}

/// Return 1 when a slot is published, 0 otherwise (including out of range).
///
/// # Safety
/// `ctrl` must be a mapped ctrl segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ctrl_is_allocated(ctrl: *const CtrlSegment, idx: u32) -> i32 {
    match ctrl_slot(ctrl, idx as usize) {
        Some(slot) if slot.kind.load(Ordering::Acquire) != KIND_UNUSED => 1,
        _ => 0,
    }
}

/// Compare a slot's fixed name buffer with `name` atomically.
///
/// # Safety
/// `ctrl` must be a mapped ctrl segment and `name` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ctrl_name_eq(
    ctrl: *const CtrlSegment,
    idx: u32,
    name: *const u8,
) -> i32 {
    let Some(slot) = ctrl_slot(ctrl, idx as usize) else {
        return 0;
    };
    let bytes = cstr_bytes(name, CTRL_NAME_LEN);
    let n = core::cmp::min(bytes.len(), CTRL_NAME_LEN - 1);
    let mut buf = [0u8; CTRL_NAME_LEN];
    atomic_load_bytes(slot.name.as_ptr(), buf.as_mut_ptr(), n);
    if atomic_cmp_bytes(buf.as_ptr(), bytes.as_ptr(), n) {
        // Reject a prefix match against a longer stored name.
        if n == CTRL_NAME_LEN - 1
            || ptr::read(slot.name.as_ptr().add(n)) == 0
        {
            return 1;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Lock-free PID tables
// ---------------------------------------------------------------------------

extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Base pointer of the alive-agent PID table inside the state segment.
///
/// # Safety
/// `state` must point to a mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_agent_pid_ptr(
    state: *mut StateSegment,
) -> *mut i32 {
    match state.as_mut() {
        Some(seg) => seg.alive_agent_pids.as_mut_ptr() as *mut i32,
        None => ptr::null_mut(),
    }
}

/// Base pointer of the alive-syscall-server PID table inside the state
/// segment.
///
/// # Safety
/// `state` must point to a mapped state segment.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_state_server_pid_ptr(
    state: *mut StateSegment,
) -> *mut i32 {
    match state.as_mut() {
        Some(seg) => seg.alive_server_pids.as_mut_ptr() as *mut i32,
        None => ptr::null_mut(),
    }
}

/// Idempotent insert: returns 1 when `pid` is present afterwards.
///
/// # Safety
/// `base` must point to `cap` lock-free `AtomicI32` slots in shared memory.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_pid_insert(base: *mut AtomicI32, cap: usize, pid: i32) -> i32 {
    if pid <= 0 || base.is_null() {
        return 0;
    }
    let table = core::slice::from_raw_parts_mut(base, cap);
    loop {
        let mut empty: Option<usize> = None;
        for (i, slot) in table.iter().enumerate() {
            match slot.load(Ordering::Acquire) {
                v if v == pid => return 1,
                0 if empty.is_none() => empty = Some(i),
                _ => {}
            }
        }
        let Some(idx) = empty else {
            if bpftime_rs_pid_reclaim(base, cap) == 0 {
                return 0;
            }
            continue;
        };
        // `idx` came from the enumeration above, so it is in bounds; use the
        // pointer form to avoid an indexing bounds-check panic branch.
        let target = base.add(idx);
        if (*target)
            .compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return 1;
        }
    }
}

/// Remove every slot holding `pid`; returns 1 when at least one was cleared.
///
/// # Safety
/// See [`bpftime_rs_pid_insert`].
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_pid_remove(base: *mut AtomicI32, cap: usize, pid: i32) -> i32 {
    if pid <= 0 || base.is_null() {
        return 0;
    }
    let table = core::slice::from_raw_parts_mut(base, cap);
    let mut removed = 0;
    for slot in table.iter() {
        let mut current = slot.load(Ordering::Acquire);
        while current == pid {
            match slot.compare_exchange_weak(
                current,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    removed = 1;
                    break;
                }
                Err(actual) => current = actual,
            }
        }
    }
    removed
}

/// Reap slots whose processes no longer exist (`kill(pid, 0)` fails ESRCH).
/// Returns the number of reclaimed slots.
///
/// # Safety
/// See [`bpftime_rs_pid_insert`].
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_pid_reclaim(base: *mut AtomicI32, cap: usize) -> i32 {
    if base.is_null() {
        return 0;
    }
    let table = core::slice::from_raw_parts_mut(base, cap);
    let mut reclaimed = 0;
    for slot in table.iter() {
        let current = slot.load(Ordering::Acquire);
        if current == 0 {
            continue;
        }
        // EPERM (1) means the process exists but is not ours; ESRCH (3)
        // means it is gone. errno is only read, never assigned.
        if kill(current, 0) == 0 {
            continue;
        }
        if crate::shm_region::host_errno_read() != 3 {
            continue;
        }
        if slot
            .compare_exchange(current, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            reclaimed += 1;
        }
    }
    reclaimed
}

/// Snapshot iteration; the callback receives every non-zero slot once.
pub type PidCallback = extern "C" fn(pid: i32, ctx: *mut c_void);

/// # Safety
/// See [`bpftime_rs_pid_insert`]; `cb` must be a valid function pointer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_pid_iterate(
    base: *const AtomicI32,
    cap: usize,
    cb: PidCallback,
    ctx: *mut c_void,
) -> i32 {
    if base.is_null() {
        return 0;
    }
    let table = core::slice::from_raw_parts(base, cap);
    for slot in table.iter() {
        let pid = slot.load(Ordering::Acquire);
        if pid != 0 {
            cb(pid, ctx);
        }
    }
    1
}

// ---------------------------------------------------------------------------
// Region pre-map table and POSIX region C ABI
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn bpftime_rs_region_table_size() -> usize {
    core::mem::size_of::<RegionTable>()
}

/// # Safety
/// `table` must point to `bpftime_rs_region_table_size()` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_region_table_reset(table: *mut RegionTable) -> i32 {
    table.as_mut().map(|t| t.reset()).map(|()| 0).unwrap_or(-22)
}

/// # Safety
/// See [`bpftime_rs_region_table_reset`].
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_region_table_insert(
    table: *mut RegionTable,
    idx: usize,
    gen: u64,
    map_ptr: *mut u8,
    len: usize,
) -> i32 {
    match table.as_mut() {
        Some(t) => t.insert(idx, gen, map_ptr, len),
        None => -22,
    }
}

/// # Safety
/// `table` must point to an initialized table.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_region_table_get(
    table: *const RegionTable,
    idx: usize,
    gen: u64,
) -> *mut u8 {
    match table.as_ref() {
        Some(t) => t.get(idx, gen),
        None => ptr::null_mut(),
    }
}

/// # Safety
/// `table` must point to an initialized table.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_region_table_erase(table: *mut RegionTable, idx: usize) -> usize {
    match table.as_mut() {
        Some(t) => t.erase(idx).len,
        None => 0,
    }
}

/// Fill `out` with `/<prefix><suffix>` for a control/state segment.
///
/// # Safety
/// `prefix` must be NUL-terminated and `out` must hold `SHM_NAME_CAP` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_build_segment_name(
    out: *mut u8,
    prefix: *const u8,
    suffix: *const u8,
) -> i32 {
    if out.is_null() {
        return -22;
    }
    let mut buf = [0u8; SHM_NAME_CAP];
    let pre = cstr_bytes(prefix, SHM_NAME_CAP);
    let suf = cstr_bytes(suffix, SHM_NAME_CAP);
    let rc = crate::shm_region::build_segment_name(&mut buf, pre, suf);
    if rc < 0 {
        return rc;
    }
    ptr::copy_nonoverlapping(buf.as_ptr(), out, (rc as usize) + 1);
    rc
}

/// Fill `out` with `/<prefix>_m_<gen>` for a per-object segment.
///
/// # Safety
/// See [`bpftime_rs_build_segment_name`].
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_build_object_name(
    out: *mut u8,
    prefix: *const u8,
    gen: u64,
) -> i32 {
    if out.is_null() {
        return -22;
    }
    let mut buf = [0u8; SHM_NAME_CAP];
    let pre = cstr_bytes(prefix, SHM_NAME_CAP);
    let rc = crate::shm_region::build_object_name(&mut buf, pre, gen);
    if rc < 0 {
        return rc;
    }
    ptr::copy_nonoverlapping(buf.as_ptr(), out, (rc as usize) + 1);
    rc
}

/// # Safety
/// `name` must be NUL-terminated and `out_ptr` a valid out-parameter.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_region_create(
    name: *const u8,
    size: usize,
    out_ptr: *mut *mut u8,
) -> i32 {
    if out_ptr.is_null() {
        return -22;
    }
    match crate::shm_region::create_region(name, size) {
        Ok(p) => {
            *out_ptr = p;
            0
        }
        Err(rc) => {
            *out_ptr = ptr::null_mut();
            rc
        }
    }
}

/// # Safety
/// See [`bpftime_rs_region_create`].
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_region_map(
    name: *const u8,
    size: usize,
    writable: i32,
    out_ptr: *mut *mut u8,
) -> i32 {
    if out_ptr.is_null() {
        return -22;
    }
    match crate::shm_region::map_region(name, size, writable != 0) {
        Ok(p) => {
            *out_ptr = p;
            0
        }
        Err(rc) => {
            *out_ptr = ptr::null_mut();
            rc
        }
    }
}

/// # Safety
/// `map_ptr` must be a mapping of exactly `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_region_unmap(map_ptr: *mut u8, len: usize) -> i32 {
    crate::shm_region::unmap_region(map_ptr, len)
}

/// # Safety
/// `name` must be NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_region_unlink(name: *const u8) -> i32 {
    crate::shm_region::unlink_region(name)
}
