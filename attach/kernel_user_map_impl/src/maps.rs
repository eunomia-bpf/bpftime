// SPDX-License-Identifier: MIT
use crate::perf::{self, Perf};
use bpftime_runtime::{bpftime_possible_cpus, return_if, KernelHooks, MapAttr as Attr};
use bpftime_runtime::{
    linux::{OwnedFd as Fd, *},
    Addr as Ptr,
};
use core::sync::atomic::{Ordering::*, *};
use core::{cell::UnsafeCell, ptr::null_mut};
type Key = *const u8;
const ARRAY: i32 = 1002;
const PERF: i32 = 1004;
const PERCPU: i32 = 1006;
pub(super) const SLOTS: usize = 65536;
pub(super) const EPERM: i32 = 1;
#[cfg(test)]
pub(super) use tests::{bpf_map_lookup_elem, libbpf_num_possible_cpus, open};
unsafe extern "C" {
    fn bpf_obj_get_info_by_fd(fd: i32, info: &mut Info, size: &mut u32) -> i32;
    fn bpf_prog_test_run_opts(fd: i32, opts: &mut RunOpts) -> i32;
    #[cfg(not(test))]
    safe fn bpf_map_get_fd_by_id(id: u32) -> i32;
    #[cfg(not(test))]
    safe fn libbpf_num_possible_cpus() -> i32;
    #[cfg(not(test))]
    fn bpf_map_lookup_elem(fd: i32, key: Key, value: *mut u8) -> i32;
    fn bpf_map_update_elem(fd: i32, key: Key, value: Key, flags: u64) -> i32;
    fn bpf_map_delete_elem(fd: i32, key: Key) -> i32;
    fn bpf_map_get_next_key(fd: i32, key: Key, out: *mut u8) -> i32;
}
#[cfg(not(test))]
pub(super) fn open(id: i32) -> Result<Fd, i32> {
    let fd = bpf_map_get_fd_by_id(id as u32);
    unsafe { Fd::from_raw(fd) }.ok_or(fd)
}
// bpf_map_info prefix and bpf_test_run_opts through retval.
pub(super) type Info = [u32; 6];
#[repr(C)]
struct RunOpts(usize, [usize; 3], Ptr, Ptr, u32, u32, u32, [u32; 5]);
pub(super) fn query(fd: i32) -> Option<Info> {
    #[cfg(test)]
    if let Some(info) = tests::stand_in(fd) {
        return Some(info);
    }
    let mut info = [0; 6];
    let mut len = size_of::<Info>() as u32;
    (unsafe { bpf_obj_get_info_by_fd(fd, &mut info, &mut len) } == 0).then_some(info)
}
// Shared header followed by dense array elements or rotating lookup copies.
#[repr(C)]
struct Map {
    ty: i32,
    width: usize,
    value_size: u32,
    max_entries: u32,
    id: i32,
    cpus: i32,
    slot: u32,
    copies: u32,
    cursor: AtomicUsize,
}
fn stride(size: u32) -> usize {
    (size as usize + 7) & !7
}
fn layout(a: Attr) -> (usize, usize, i32) {
    if a.ty == ARRAY && a.kernel_bpf_map_id as i32 <= 0 {
        return (a.value_size as usize * a.max_ents as usize, 0, 1);
    }
    let mut cpus = 1;
    if a.ty == PERCPU {
        cpus = libbpf_num_possible_cpus();
        if cpus <= 0 {
            cpus = bpftime_possible_cpus().max(1);
        }
    }
    let width = stride(a.value_size).saturating_mul(cpus as usize);
    (width, (262144 / width.max(1)).clamp(16, 256), cpus)
}
fn size(a: Attr) -> usize {
    return_if!(a.ty == PERF, size_of::<Perf>());
    let (width, copies, _) = layout(a);
    size_of::<Map>().saturating_add(width.saturating_mul(copies.max(1)))
}
fn map(slot: u32, a: Attr) -> Map {
    let id = a.kernel_bpf_map_id as i32;
    let (width, copies, cpus) = layout(a);
    let complete = a.ty == ARRAY && a.value_size != 0 && a.max_ents != 0;
    let fetch = || query(open(id).ok()?.as_raw());
    let info = (id > 0 && !complete).then(fetch).flatten();
    Map {
        ty: a.ty,
        width,
        value_size: info.map_or(a.value_size, |i| i[3]),
        max_entries: info.filter(|_| a.ty == ARRAY).map_or(a.max_ents, |i| i[4]),
        id,
        cpus,
        slot,
        copies: copies as u32,
        cursor: AtomicUsize::new(0),
    }
}

const BUSY: u64 = u64::MAX;
const RETIRED: u32 = 1 << 31;
// (region, value_size, max_entries, readonly)
struct Array(Option<MappedRegion>, u32, u32, bool);
const EMPTY: Array = Array(None, 0, 0, false);
struct Local {
    handle: AtomicU64, // Publish id and fd+1 together.
    users: AtomicU32,
    array: UnsafeCell<Array>,
}
// Only BUSY or the last retiring pin writes the mapping. Readers pin before
// loading the handle and keep it through use.
unsafe impl Sync for Local {}
static LOCAL: [Local; SLOTS] = [const {
    Local {
        handle: AtomicU64::new(0),
        users: AtomicU32::new(0),
        array: UnsafeCell::new(EMPTY),
    }
}; SLOTS];
static LOCAL_END: AtomicUsize = AtomicUsize::new(0);
fn local_slot(slot: u32) -> Option<&'static Local> {
    let i = slot as usize;
    let l = LOCAL.get(i)?;
    if i >= LOCAL_END.load(Relaxed) {
        LOCAL_END.fetch_max(i + 1, Relaxed);
    }
    Some(l)
}
struct Pin(&'static Local);
impl Drop for Pin {
    fn drop(&mut self) {
        self.0
            .reset_if(self.0.users.fetch_sub(1, AcqRel) == RETIRED + 1);
    }
}
impl Local {
    fn retire(&self) {
        self.reset_if(self.users.fetch_or(RETIRED, AcqRel) == 0);
    }
    fn reset_if(&self, last: bool) {
        return_if!(!last);
        self.clear(self.handle.swap(0, Relaxed));
        self.users.store(0, Release);
    }
    fn clear(&self, h: u64) {
        return_if!(h == 0);
        unsafe { *self.array.get() = EMPTY };
        let fd = (h as u32 - 1) as i32;
        // A host may have reused the descriptor number.
        if query(fd).is_some_and(|i| i[1] == (h >> 32) as u32) {
            drop(unsafe { Fd::from_raw(fd) });
        }
    }
    fn get_or_open(&self, id: i32, make: impl FnOnce() -> Result<Fd, i32>) -> Result<i32, i32> {
        let h = self.handle.load(SeqCst);
        return_if!(h == BUSY, Err(-EBUSY));
        return_if!(h != 0 && (h >> 32) as i32 == id, Ok((h as u32 - 1) as i32));
        let cas = self.handle.compare_exchange(h, BUSY, SeqCst, Acquire);
        return_if!(cas.is_err(), Err(-EBUSY));
        if h != 0 && self.users.load(SeqCst) > 1 {
            self.handle.store(h, Release);
            return Err(-EBUSY);
        }
        self.clear(h);
        let fd = make().map(Fd::into_raw);
        let h = fd.map_or(0, |f| ((id as u64) << 32) | (f as u64 + 1));
        self.handle.store(h, Release);
        fd
    }
}
enum Op<'a> {
    Lookup(&'a dyn Fn(i32, *mut u8) -> i32),
    Write(&'a dyn Fn(*mut u8, usize), &'a dyn Fn(i32) -> i32),
}
impl Map {
    fn local(&self) -> Result<(Pin, i32), i32> {
        let local = local_slot(self.slot).ok_or(-ENOSPC)?;
        local
            .users
            .try_update(SeqCst, Acquire, |n| (n < RETIRED - 1).then_some(n + 1))
            .map_err(|_| -EBUSY)?;
        let pin = Pin(local);
        let fd = local.get_or_open(self.id, || {
            let fd = open(self.id)?;
            return_if!(self.ty != ARRAY, Ok(fd));
            let raw = fd.as_raw();
            if let Some([_, _, _, size, count, flags]) = query(raw) {
                let (ro, len) = (flags & 128 != 0, stride(size) * count as usize);
                let map = unsafe { MappedRegion::map(0, len, if ro { 1 } else { 3 }, 1, raw) };
                let array = Array(map.filter(|m| !m.as_ptr().is_null()), size, count, ro);
                unsafe { *local.array.get() = array };
            }
            Ok(fd)
        })?;
        Ok((pin, fd))
    }
    fn access(
        &self,
        ty: i32,
        vals: *mut u8,
        idx: impl FnOnce() -> Option<u32>,
        op: Op<'_>,
    ) -> Result<*mut u8, i32> {
        let dense = |base: *mut u8, size: u32, count, step, readonly: bool| {
            let i = idx().ok_or(-EINVAL)?;
            return_if!(i >= count, Err(-ENOENT));
            let dst = base.wrapping_add(i as usize * step);
            match op {
                Op::Lookup(_) => Ok(dst),
                Op::Write(_, _) if readonly => Err(-EPERM),
                Op::Write(write, _) => {
                    write(dst, size as usize);
                    Ok(null_mut())
                }
            }
        };
        if ty == ARRAY && self.id <= 0 {
            let sz = self.value_size;
            return dense(vals, sz, self.max_entries, sz as usize, false);
        }
        let (pin, fd) = self.local()?;
        let Array(region, sz, count, ro) = unsafe { &*pin.0.array.get() };
        let size = if *sz != 0 { *sz } else { self.value_size };
        if let Some(region) = region {
            return dense(region.as_ptr(), size, *count, stride(size), *ro);
        }
        let (dst, rc) = match op {
            Op::Write(_, kernel) => (null_mut(), kernel(fd)),
            Op::Lookup(fill) => {
                let copies = self.copies as usize;
                let need = stride(size).saturating_mul(self.cpus as usize);
                let total = self.width.saturating_mul(copies);
                return_if!(!(1..=self.width).contains(&need), Err(-EINVAL));
                return_if!(!(1..=isize::MAX as usize).contains(&total), Err(-EINVAL));
                let cur = self.cursor.fetch_add(1, Relaxed);
                let dst = vals.wrapping_add(cur % copies * self.width);
                let rc = fill(fd, dst);
                if rc != 0 {
                    // Roll back only if no other reader moved on.
                    let next = cur.wrapping_add(1);
                    let _ = self.cursor.compare_exchange(next, cur, Relaxed, Relaxed);
                }
                (dst, rc)
            }
        };
        (rc == 0).then_some(dst).ok_or(rc)
    }
}
unsafe fn dispatch(ty: i32, p: Ptr, k: Key, op: Op<'_>) -> Result<*mut u8, i32> {
    return_if!(matches!(ty, PERF | ARRAY) && k.is_null(), Err(-EINVAL));
    let idx = || (!k.is_null()).then(|| unsafe { k.cast::<u32>().read_unaligned() });
    if ty == PERF {
        let limit = unsafe { (*p.cast::<Perf>()).cpu_count }.min(1 << 31);
        return_if!(idx().is_none_or(|i| i >= limit), Err(-EINVAL));
        return Ok(p.cast());
    }
    unsafe { &*p.cast::<Map>() }.access(ty, p.cast::<Map>().wrapping_add(1).cast(), idx, op)
}

fn next_index(ty: i32, count: u32, key: Option<u32>) -> Result<u32, i32> {
    match key {
        Some(i) if i >= count && ty == PERF => Err(-EINVAL),
        Some(i) if i < count => (i + 1 < count).then_some(i + 1).ok_or(-ENOENT),
        _ => Ok(0),
    }
}
fn err<T>(r: Result<T, i32>) -> i64 {
    r.err().map_or(0, i64::from)
}
// Runtime supplies live storage and buffers for each callback.
pub(super) static HOOKS: KernelHooks = KernelHooks {
    size,
    init: |slot, a, p| match a.ty {
        PERF => unsafe { p.cast::<Perf>().write(perf::new(slot as u32, a)) },
        _ => unsafe { p.cast::<Map>().write(map(slot as u32, a)) },
    },
    drop: |ty, p| {
        return_if!(ty == PERF, perf::destroy(unsafe { &*p.cast() }));
        if let Some(l) = local_slot(unsafe { (*p.cast::<Map>()).slot }) {
            l.retire();
        }
    },
    lookup: |t, p, k| {
        let fill = |fd, dst| unsafe { bpf_map_lookup_elem(fd, k, dst) };
        unsafe { dispatch(t, p, k, Op::Lookup(&fill)) }.unwrap_or(null_mut())
    },
    update: |t, p, k, v, f| {
        return_if!(t != PERF && v.is_null(), -EINVAL as i64);
        let copy = |dst: *mut u8, n| unsafe { dst.copy_from(v, n) };
        let sys = |fd| unsafe { bpf_map_update_elem(fd, k, v, f) };
        err(unsafe { dispatch(t, p, k, Op::Write(&copy, &sys)) })
    },
    delete: |t, p, k| {
        let zero = |dst: *mut u8, n| unsafe { dst.write_bytes(0, n) };
        let sys = |fd| unsafe { bpf_map_delete_elem(fd, k) };
        err(unsafe { dispatch(t, p, k, Op::Write(&zero, &sys)) })
    },
    next: |ty, p, k, out| {
        let count = match ty {
            PERF => unsafe { (*p.cast::<Perf>()).cpu_count },
            ARRAY => unsafe { (*p.cast::<Map>()).max_entries },
            _ => {
                let f = unsafe { &*p.cast::<Map>() }.local();
                return f.map_or_else(|e| e, |(_, fd)| unsafe { bpf_map_get_next_key(fd, k, out) });
            }
        };
        return_if!(out.is_null(), -EINVAL);
        let key = (!k.is_null()).then(|| unsafe { k.cast::<u32>().read_unaligned() });
        let write = |i| unsafe { out.cast::<u32>().write_unaligned(i) };
        next_index(ty, count, key).map(write).err().unwrap_or(0)
    },
    output: |p, b, n| {
        return_if!(n > perf::PAYLOAD as usize, -7);
        return_if!(n != 0 && b.is_null(), -EINVAL as i64);
        let copy = |dst: *mut u8| unsafe { dst.copy_from_nonoverlapping(b, n) };
        err(perf::publish(unsafe { &*p.cast() }, n, copy))
    },
    run: |fd, ctx, len, out| {
        let sz = size_of::<RunOpts>();
        let mut opts = RunOpts(sz, [0; 3], ctx, null_mut(), len as u32, 0, 0, [0; 5]);
        let rc = unsafe { bpf_prog_test_run_opts(fd, &mut opts) };
        return_if!(rc < 0, rc.into());
        unsafe { *out = opts.6.into() };
        0
    },
    after_fork: || {
        // No other thread survives. Forget interrupted writes without dropping them.
        let used = LOCAL.iter().take(LOCAL_END.load(Relaxed));
        for local in used.filter(|l| l.users.load(Relaxed) != 0) {
            if matches!(local.handle.load(Relaxed), 0 | BUSY) {
                unsafe { local.array.get().write(EMPTY) };
                local.handle.store(0, Relaxed);
            }
            local.users.store(0, Relaxed);
        }
    },
};

#[cfg(test)]
#[path = "tests.rs"]
pub(super) mod tests;
