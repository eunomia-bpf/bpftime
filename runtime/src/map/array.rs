/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! All five fixed-slot userspace array map kinds over one flat preallocated
//! shared-memory byte slice: dense byte arrays (`ARRAY`, `ARRAY_OF_MAPS`), an
//! 8-byte-strided `PERCPU_ARRAY`, and four-byte slot arrays (`PROG_ARRAY`,
//! `PERF_EVENT_ARRAY`; invalid `-1`, empty `0`). Bounds are checked explicitly,
//! nothing panics; host services arrive as callbacks from the caller.

use core::sync::atomic::{AtomicI32, Ordering};

const EINVAL: i64 = 22;
const ENOENT: i64 = 2;
const EEXIST: i64 = 17;
const E2BIG: i64 = 7;
#[cfg(not(target_os = "linux"))]
const EBADF: i64 = 9;
const BPF_ANY: u64 = 0; // kernel update flags; only the low 32 bits are valid
const BPF_NOEXIST: u64 = 1;
const BPF_EXIST: u64 = 2;
const INVALID_ENTRY: i32 = -1;
#[cfg(target_os = "linux")]
const EAGAIN: i64 = 11;
#[cfg(target_os = "linux")]
const BPF_PROG_GET_FD_BY_ID: u32 = 13; // bpf() commands (linux/bpf.h UAPI)
#[cfg(target_os = "linux")]
const BPF_OBJ_GET_INFO_BY_FD: u32 = 15;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const NR_BPF: usize = 321;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const NR_BPF: usize = 280;
// Host services are per-call callbacks, never stored in shared memory.
pub(crate) type ProgFdValidate = unsafe extern "C" fn(i32) -> i32;
pub(crate) type ProgArrayNotify = unsafe extern "C" fn();
pub(crate) type BpfSyscall =
    unsafe extern "C" fn(core::ffi::c_long, *mut u8, usize) -> core::ffi::c_long;
/// Internal geometry of one array map, assembled from the scalar FFI args of
/// each call. The raw `data` pointer is process-local and never persisted.
struct ArrayMap {
    data: *mut u8,
    kind: u32, // 0 PLAIN, 1 PER_CPU, 2 PERF_EVENT, 3 PROG_ARRAY, 4 MAP_OF_MAPS
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
}
/// `a * b + c`, or `None` on `usize` overflow (shared-memory offset math).
fn checked_mul_add(a: usize, b: usize, c: usize) -> Option<usize> {
    a.checked_mul(b)?.checked_add(c)
}
/// Read a four-byte key; a null key yields `u32::MAX` to restart iteration.
unsafe fn read_key(key: *const u8) -> u32 {
    if key.is_null() {
        u32::MAX
    } else {
        key.cast::<u32>().read_unaligned()
    }
}
/// Kernel `check_update_flags`: high bits carry private bpftime operations.
fn update_flags_valid(flags: u64) -> bool {
    matches!(flags & 0xFFFF_FFFF, BPF_ANY | BPF_NOEXIST | BPF_EXIST)
}
/// Record the negative code when the caller requested one, then return null.
unsafe fn fail(err_out: *mut i32, code: i32) -> *mut u8 {
    if !err_out.is_null() {
        err_out.write(code);
    }
    core::ptr::null_mut()
}
// Userspace prog fds are encoded as negative values below INVALID_ENTRY (-1).
const fn is_userspace_prog_fd_entry(v: i32) -> bool {
    v < INVALID_ENTRY
}
const fn decode_userspace_prog_fd(v: i32) -> i32 {
    -v - 2
}
const fn encode_userspace_prog_fd(fd: i32) -> i32 {
    -fd - 2
}
/// Per-CPU values are 8-byte aligned, matching the bpf syscall layout.
fn stride(m: &ArrayMap) -> usize {
    (m.value_size as usize + 7) & !7
}
unsafe fn dense_index(
    data: *const u8,
    key: *const u8,
    max_entries: u32,
    flags: u64,
) -> Result<u32, i64> {
    if data.is_null() || key.is_null() || !update_flags_valid(flags) {
        return Err(-EINVAL);
    }
    let index = read_key(key);
    if index < max_entries && (flags & 0xFFFF_FFFF) == BPF_NOEXIST {
        return Err(-EEXIST);
    }
    if index >= max_entries {
        Err(-E2BIG)
    } else {
        Ok(index)
    }
}
unsafe fn percpu_slot(
    data: *mut u8,
    stride: usize,
    slot_count: u32,
    index: u32,
    cpu: u32,
) -> Option<*mut u8> {
    let linear = checked_mul_add(index as usize, slot_count as usize, cpu as usize)?;
    Some(data.add(checked_mul_add(linear, stride, 0)?))
}

pub(crate) fn bpftime_runtime_rs_array_lookup(
    data: *mut u8,
    value_size: usize,
    max_entries: u32,
    key: *const u8,
) -> *mut u8 {
    if data.is_null() {
        return core::ptr::null_mut();
    }
    let index = unsafe { read_key(key) };
    if index >= max_entries {
        return core::ptr::null_mut();
    }
    checked_mul_add(index as usize, value_size, 0)
        .map_or(core::ptr::null_mut(), |off| unsafe { data.add(off) })
}
pub(crate) fn bpftime_runtime_rs_array_update(
    data: *mut u8,
    value_size: usize,
    max_entries: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    if value.is_null() {
        return -EINVAL;
    }
    let index = match unsafe { dense_index(data, key, max_entries, flags) } {
        Ok(i) => i,
        Err(rc) => return rc,
    };
    let offset = match checked_mul_add(index as usize, value_size, 0) {
        Some(v) => v,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, data.add(offset), value_size) };
    0
}
pub(crate) fn bpftime_runtime_rs_percpu_lookup(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    cpu: i32,
    err_out: *mut i32,
) -> *mut u8 {
    if key.is_null() {
        return unsafe { fail(err_out, -ENOENT as i32) };
    }
    if cpu < 0 || cpu as u32 >= slot_count {
        return unsafe { fail(err_out, -EINVAL as i32) };
    }
    let index = unsafe { read_key(key) };
    if data.is_null() || index >= max_entries {
        return unsafe { fail(err_out, -ENOENT as i32) };
    }
    unsafe {
        percpu_slot(data, stride, slot_count, index, cpu as u32)
            .unwrap_or_else(|| fail(err_out, -EINVAL as i32))
    }
}
pub(crate) fn bpftime_runtime_rs_percpu_lookup_bounded(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    cpu_limit: u32,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    if data.is_null() || key.is_null() || cpu >= cpu_limit {
        return core::ptr::null_mut();
    }
    let index = unsafe { read_key(key) };
    if index >= max_entries {
        return core::ptr::null_mut();
    }
    unsafe { percpu_slot(data, stride, slot_count, index, cpu) }.unwrap_or(core::ptr::null_mut())
}
pub(crate) fn bpftime_runtime_rs_percpu_update(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    key: *const u8,
    value: *const u8,
    value_size: usize,
    flags: u64,
    cpu: i32,
) -> i64 {
    if !update_flags_valid(flags) {
        return -EINVAL;
    }
    if key.is_null() {
        return -ENOENT;
    }
    // Reject an out-of-range CPU before computing any offset, so a zero-CPU
    // map cannot be written out of bounds.
    if cpu < 0 || (cpu as u32) >= slot_count {
        return -EINVAL;
    }
    if data.is_null() || value.is_null() {
        return -EINVAL;
    }
    let index = unsafe { read_key(key) };
    if index < max_entries && (flags & 0xFFFF_FFFF) == BPF_NOEXIST {
        return -EEXIST;
    }
    if index >= max_entries {
        return -E2BIG;
    }
    let slot = match unsafe { percpu_slot(data, stride, slot_count, index, cpu as u32) } {
        Some(p) => p,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, slot, value_size) };
    0
}
pub(crate) fn bpftime_runtime_rs_percpu_update_userspace(
    data: *mut u8,
    stride: usize,
    max_entries: u32,
    slot_count: u32,
    ncpu: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    if value.is_null() {
        return -EINVAL;
    }
    let index = match unsafe { dense_index(data, key, max_entries, flags) } {
        Ok(i) => i,
        Err(rc) => return rc,
    };
    let slot = match unsafe { percpu_slot(data, stride, slot_count, index, 0) } {
        Some(p) => p,
        None => return -E2BIG,
    };
    // A userspace write replaces every possible-CPU slice of the element.
    let copy_len = match checked_mul_add(ncpu as usize, stride, 0) {
        Some(v) => v,
        None => return -E2BIG,
    };
    unsafe { core::ptr::copy_nonoverlapping(value, slot, copy_len) };
    0
}
pub(crate) fn bpftime_runtime_rs_i32_slot(data: *mut u8, max_entries: u32, index: i64) -> *mut i32 {
    if data.is_null() || index < 0 || (index as u32) >= max_entries {
        return core::ptr::null_mut();
    }
    let offset = match checked_mul_add(index as usize, 4, 0) {
        Some(v) => v,
        None => return core::ptr::null_mut(),
    };
    unsafe { data.add(offset).cast::<i32>() }
}
pub(crate) fn bpftime_runtime_rs_i32_store_release(slot: *mut i32, value: i32) {
    if slot.is_null() {
        return;
    }
    unsafe { (*slot.cast::<AtomicI32>()).store(value, Ordering::Release) };
}
pub(crate) fn bpftime_runtime_rs_array_next_key(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    next_key: *mut u8,
) -> i64 {
    let m = &ArrayMap {
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
    };
    // Out-of-range restarts at 0; only the last index reports -ENOENT; empty
    // slots are still visited.
    let index = unsafe { read_key(key) };
    let out = next_key.cast::<u32>();
    if index >= m.max_entries {
        unsafe { out.write_unaligned(0) };
        return 0;
    }
    if index == m.max_entries - 1 {
        return -ENOENT;
    }
    unsafe { out.write_unaligned(index + 1) };
    0
}
pub(crate) fn bpftime_runtime_rs_array_elem_lookup(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    cpu: i32,
    fd_scratch: *mut i32,
    err_out: *mut i32,
    is_prog_fd: ProgFdValidate,
    syscall: Option<BpfSyscall>,
) -> *mut u8 {
    let m = &ArrayMap {
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
    };
    if m.kind == 0 {
        return unsafe {
            bpftime_runtime_rs_array_lookup(m.data, m.value_size as usize, m.max_entries, key)
        };
    } // PLAIN: common fast path
    if m.kind == 1 {
        return bpftime_runtime_rs_percpu_lookup(
            m.data,
            stride(m),
            m.max_entries,
            m.slot_count,
            key,
            cpu,
            err_out,
        );
    }
    // Map-of-maps uses unsigned keys and leaves err_out untouched on failure.
    if m.kind == 4 {
        let index = unsafe { read_key(key) };
        if index >= m.max_entries {
            return core::ptr::null_mut();
        }
        let slot = unsafe { bpftime_runtime_rs_i32_slot(m.data, m.max_entries, index as i64) };
        return if slot.is_null() {
            core::ptr::null_mut()
        } else {
            unsafe { (slot.read_unaligned() as isize as usize) as *mut u8 }
        };
    }
    // Four-byte fd/id slots: PERF_EVENT (2), PROG_ARRAY (3), MAP_OF_MAPS (4).
    let k = unsafe { key.cast::<i32>().read_unaligned() };
    if k < 0 || (k as u32) >= m.max_entries {
        return unsafe { fail(err_out, -EINVAL as i32) };
    }
    let slot = unsafe { bpftime_runtime_rs_i32_slot(m.data, m.max_entries, k as i64) };
    if slot.is_null() {
        return unsafe { fail(err_out, -EINVAL as i32) };
    }
    if m.kind == 2 {
        return slot as *mut u8;
    }
    if m.kind == 3 {
        let value = unsafe { slot.read_unaligned() };
        if value == INVALID_ENTRY {
            return unsafe { fail(err_out, -ENOENT as i32) };
        }
        if is_userspace_prog_fd_entry(value) {
            let fd = decode_userspace_prog_fd(value);
            if unsafe { is_prog_fd(fd) } == 0 {
                return unsafe { fail(err_out, -ENOENT as i32) };
            }
            // Return the caller's stable per-thread slot, not shared memory.
            unsafe { fd_scratch.write_unaligned(fd) };
            return fd_scratch as *mut u8;
        }
        #[cfg(target_os = "linux")]
        {
            let fd = unsafe { bpf_prog_get_fd_by_id(value as u32, syscall) };
            if fd < 0 {
                return unsafe { fail(err_out, -ENOENT as i32) };
            }
            unsafe { fd_scratch.write_unaligned(fd as i32) };
            return fd_scratch as *mut u8;
        }
        #[cfg(not(target_os = "linux"))]
        return unsafe { fail(err_out, -ENOENT as i32) };
    }
    core::ptr::null_mut()
}
pub(crate) fn bpftime_runtime_rs_array_elem_lookup_on_cpu(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    cpu: u32,
) -> *mut u8 {
    let m = &ArrayMap {
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
    };
    bpftime_runtime_rs_percpu_lookup_bounded(
        m.data,
        stride(m),
        m.max_entries,
        m.slot_count,
        m.ncpu,
        key,
        cpu,
    )
}
pub(crate) fn bpftime_runtime_rs_array_elem_lookup_userspace(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
) -> *mut u8 {
    let m = &ArrayMap {
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
    };
    if key.is_null() || unsafe { read_key(key) } >= m.max_entries {
        return core::ptr::null_mut();
    }
    if m.kind == 4 {
        // Inner map fds never resolve to 0/1/2, so 0 means empty.
        let slot =
            unsafe { bpftime_runtime_rs_i32_slot(m.data, m.max_entries, read_key(key) as i64) };
        return if slot.is_null() || unsafe { slot.read_unaligned() } == 0 {
            core::ptr::null_mut()
        } else {
            slot as *mut u8
        };
    }
    if m.kind != 1 {
        return unsafe {
            bpftime_runtime_rs_array_lookup(m.data, m.value_size as usize, m.max_entries, key)
        };
    }
    bpftime_runtime_rs_percpu_lookup_bounded(
        m.data,
        stride(m),
        m.max_entries,
        m.slot_count,
        m.slot_count,
        key,
        0,
    )
}
pub(crate) fn bpftime_runtime_rs_array_elem_update(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
    cpu: i32,
    is_prog_fd: ProgFdValidate,
    notify: ProgArrayNotify,
    syscall: Option<BpfSyscall>,
) -> i64 {
    let m = &ArrayMap {
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
    };
    let mut k: i32 = -1;
    if m.kind == 2 || m.kind == 3 {
        k = unsafe { key.cast::<i32>().read_unaligned() };
        if k < 0 || (k as u32) >= m.max_entries {
            return -EINVAL;
        }
    }
    if m.kind == 2 {
        unsafe {
            bpftime_runtime_rs_i32_store_release(
                bpftime_runtime_rs_i32_slot(m.data, m.max_entries, k as i64),
                value.cast::<i32>().read_unaligned(),
            )
        };
        return 0;
    }
    if m.kind == 3 {
        let v = unsafe { value.cast::<i32>().read_unaligned() };
        let slot = unsafe { bpftime_runtime_rs_i32_slot(m.data, m.max_entries, k as i64) };
        if unsafe { is_prog_fd(v) } != 0 {
            unsafe { bpftime_runtime_rs_i32_store_release(slot, encode_userspace_prog_fd(v)) };
            unsafe { notify() };
            return 0;
        }
        #[cfg(target_os = "linux")]
        {
            // Only the leading type/id words of bpf_prog_info are needed.
            let mut info = [0u8; 16];
            let err =
                unsafe { bpf_obj_get_info_by_fd(v, info.as_mut_ptr(), info.len() as u32, syscall) };
            if err < 0 {
                return err;
            }
            unsafe {
                bpftime_runtime_rs_i32_store_release(
                    slot,
                    info.as_ptr().add(4).cast::<u32>().read_unaligned() as i32,
                )
            };
            unsafe { notify() };
            return 0;
        }
        #[cfg(not(target_os = "linux"))]
        return -EBADF;
    }
    if m.kind == 1 {
        return bpftime_runtime_rs_percpu_update(
            m.data,
            stride(m),
            m.max_entries,
            m.slot_count,
            key,
            value,
            m.value_size as usize,
            flags,
            cpu,
        );
    }
    // PLAIN / MAP_OF_MAPS dense byte array. Kernel map-in-map accepts BPF_ANY
    // only, so a non-zero flag is rejected before the copy for kind 4.
    if m.kind == 4 && flags != 0 {
        return -EINVAL;
    }
    bpftime_runtime_rs_array_update(
        m.data,
        m.value_size as usize,
        m.max_entries,
        key,
        value,
        flags,
    )
}
pub(crate) fn bpftime_runtime_rs_array_elem_update_userspace(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    value: *const u8,
    flags: u64,
) -> i64 {
    let m = &ArrayMap {
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
    };
    bpftime_runtime_rs_percpu_update_userspace(
        m.data,
        stride(m),
        m.max_entries,
        m.slot_count,
        m.ncpu,
        key,
        value,
        flags,
    )
}
pub(crate) fn bpftime_runtime_rs_array_elem_delete(
    data: *mut u8,
    kind: u32,
    value_size: u32,
    max_entries: u32,
    ncpu: u32,
    slot_count: u32,
    key: *const u8,
    notify: ProgArrayNotify,
) -> i64 {
    let m = &ArrayMap {
        data,
        kind,
        value_size,
        max_entries,
        ncpu,
        slot_count,
    };
    let k = unsafe { key.cast::<i32>().read_unaligned() };
    if k < 0 || (k as u32) >= m.max_entries {
        return -EINVAL;
    }
    if m.kind == 2 || m.kind == 3 {
        unsafe {
            bpftime_runtime_rs_i32_store_release(
                bpftime_runtime_rs_i32_slot(m.data, m.max_entries, k as i64),
                INVALID_ENTRY,
            )
        };
        if m.kind == 3 {
            unsafe { notify() };
        }
        return 0;
    }
    // Kernel tests say an element in an array map can't be deleted.
    -EINVAL
}

// Raw bpf() syscall bypassing libc's interposed syscall() so it reaches the
// kernel. Encoded userspace prog entries never take this path.
#[cfg(target_os = "linux")]
unsafe fn raw_bpf_syscall(cmd: i32, attr: *mut u8, size: u32, _syscall: Option<BpfSyscall>) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        let ret: i64;
        core::arch::asm!("syscall", inlateout("rax") NR_BPF as i64 => ret, in("rdi") cmd as i64,
            in("rsi") attr, in("rdx") size as i64, lateout("rcx") _, lateout("r11") _);
        ret
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ret: isize;
        core::arch::asm!("svc #0", inlateout("x0") cmd as isize => ret, in("x1") attr,
            in("x2") size as usize, in("x8") NR_BPF);
        ret as i64
    }
    // Preserve the platform fallback on every other Linux architecture. The
    // C side must supply this callback with __NR_bpf and the native syscall ABI.
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    unsafe {
        _syscall.unwrap_unchecked()(cmd as core::ffi::c_long, attr, size as usize) as i64
    }
}

/// bpf_attr.info sits at offset zero: bpf_fd @0, info_len @4, info ptr @8.
#[cfg(target_os = "linux")]
unsafe fn bpf_obj_get_info_by_fd(
    fd: i32,
    info: *mut u8,
    info_len: u32,
    syscall: Option<BpfSyscall>,
) -> i64 {
    let mut attr = [0u8; 16];
    let p = attr.as_mut_ptr();
    p.cast::<u32>().write_unaligned(fd as u32);
    p.add(4).cast::<u32>().write_unaligned(info_len);
    p.add(8).cast::<u64>().write_unaligned(info as usize as u64);
    raw_bpf_syscall(
        BPF_OBJ_GET_INFO_BY_FD as i32,
        attr.as_mut_ptr(),
        16,
        syscall,
    )
}

/// bpf_attr for GET_FD_BY_ID: prog_id @0, next_id @4, open_flags @8 (12 bytes).
#[cfg(target_os = "linux")]
unsafe fn bpf_prog_get_fd_by_id(id: u32, syscall: Option<BpfSyscall>) -> i64 {
    let mut attr = [0u8; 12];
    attr.as_mut_ptr().cast::<u32>().write_unaligned(id);
    for _ in 0..5 {
        // Retry transient EAGAIN at the kernel fd table.
        let fd = raw_bpf_syscall(BPF_PROG_GET_FD_BY_ID as i32, attr.as_mut_ptr(), 12, syscall);
        if fd != -EAGAIN {
            return fd;
        }
    }
    -EAGAIN
}
