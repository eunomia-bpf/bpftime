// SPDX-License-Identifier: MIT
use crate::perf::{self, Perf};
use bpftime_runtime::{
    bpftime_possible_cpus,
    linux::{OwnedFd as Fd, *},
    return_if, some_or_return, Addr as Ptr, Alloc, MapAttr as Attr, MapBackend, MapOp, MapRef,
    MapResult,
};
use core::slice::from_raw_parts;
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
    key_size: u32,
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
        key_size: info.map_or(a.key_size, |meta| meta[2]),
        value_size: info.map_or(a.value_size, |meta| meta[3]),
        max_entries: info
            .filter(|_| a.ty == ARRAY)
            .map_or(a.max_ents, |meta| meta[4]),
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
fn header<T>(storage: &[AtomicU8]) -> Option<&T> {
    let ptr = storage.as_ptr().cast::<T>();
    (storage.len() >= size_of::<T>() && ptr.is_aligned()).then(|| unsafe { &*ptr })
}
fn read_u32(key: Option<&[u8]>) -> Option<u32> {
    Some(u32::from_ne_bytes(*key?.first_chunk::<4>()?))
}
impl Map {
    fn local(&self) -> Result<(Pin, i32), i32> {
        let local = local_slot(self.slot).ok_or(-ENOSPC)?;
        local
            .users
            .try_update(SeqCst, Acquire, |cnt| {
                (cnt < RETIRED - 1).then_some(cnt + 1)
            })
            .map_err(|_| -EBUSY)?;
        let pin = Pin(local);
        let fd = local.get_or_open(self.id, || {
            let fd = open(self.id)?;
            return_if!(self.ty != ARRAY, Ok(fd));
            let raw = fd.as_raw();
            if let Some([_, _, _, size, count, flags]) = query(raw) {
                let (ro, len) = (flags & 128 != 0, stride(size) * count as usize);
                let map = unsafe { MappedRegion::map(0, len, if ro { 1 } else { 3 }, 1, raw) };
                let array = Array(map.filter(|reg| !reg.as_ptr().is_null()), size, count, ro);
                unsafe { *local.array.get() = array };
            }
            Ok(fd)
        })?;
        Ok((pin, fd))
    }
}

// Runtime supplies live storage and validated buffers for each backend method.
pub(super) struct KernelMaps;
pub(super) static BACKEND: KernelMaps = KernelMaps;
fn put<T>(buf: &mut [u8], value: T) -> i32 {
    let ptr = buf.as_mut_ptr().cast::<T>();
    return_if!(buf.len() < size_of::<T>() || !ptr.is_aligned(), -EINVAL);
    (unsafe { ptr.write(value) }, 0).1
}

const EINV: i64 = -EINVAL as i64;
fn next_idx(key: Option<&[u8]>, count: u32, strict: bool, out: &mut [u8]) -> MapResult<'static> {
    let next = match read_u32(key) {
        Some(idx) if idx >= count && strict => return Err(EINV),
        Some(idx) if idx < count => (idx + 1 < count).then_some(idx + 1).ok_or(-ENOENT as i64)?,
        _ => 0,
    };
    (
        *out.first_chunk_mut::<4>().ok_or(EINV)? = next.to_ne_bytes(),
        Ok(&[][..]),
    )
        .1
}

impl MapBackend for KernelMaps {
    fn create<'a>(&self, fd: i32, attr: &Attr, alloc: &mut Alloc<'a>) -> i32 {
        let buf = some_or_return!(alloc(size(*attr)), -ENOMEM);
        match attr.ty {
            PERF => put(buf, perf::new(fd as u32, *attr)),
            _ => put(buf, map(fd as u32, *attr)),
        }
    }
    fn destroy(&self, map_ref: MapRef<'_>) {
        if map_ref.ty == PERF {
            header::<Perf>(map_ref.storage).map_or((), perf::destroy)
        } else if let Some(ent) = header::<Map>(map_ref.storage) {
            local_slot(ent.slot).map_or((), Local::retire)
        }
    }
    fn sizes(&self, map_ref: MapRef<'_>, key: u32, value: u32) -> (usize, usize) {
        return_if!(map_ref.ty == PERF, (4, 0));
        let percpu = usize::from(map_ref.ty == PERCPU);
        let pick = |ent: &Map| {
            (
                ent.key_size as usize,
                [ent.value_size as usize, ent.width][percpu],
            )
        };
        header::<Map>(map_ref.storage).map_or((key as usize, value as usize), pick)
    }
    fn access<'a>(&self, map: MapRef<'a>, key: Option<&[u8]>, op: MapOp<'_>) -> MapResult<'a> {
        let (ty, storage) = (map.ty, map.storage);
        if ty == PERF {
            let count = header::<Perf>(storage).ok_or(EINV)?.cpu_count;
            if let MapOp::NextKey(out) = op {
                return next_idx(key, count, true, out);
            }
            let ok = read_u32(key).is_some_and(|idx| idx < count.min(1 << 31));
            return ok.then_some(storage).ok_or(EINV);
        }
        let ent = header::<Map>(storage).ok_or(EINV)?;
        let ksz = ent.key_size as usize;
        if let MapOp::NextKey(out) = op {
            return_if!(ty == ARRAY, next_idx(key, ent.max_entries, false, out));
            let bad = out.is_empty() || out.len() < ksz || key.is_some_and(|buf| buf.len() < ksz);
            return_if!(bad, Err(EINV));
            let (_, fd) = ent.local().map_err(i64::from)?;
            let cur = key.map_or(core::ptr::null(), <[u8]>::as_ptr);
            let rc = unsafe { bpf_map_get_next_key(fd, cur, out.as_mut_ptr()) };
            return (rc >= 0).then_some(&[][..]).ok_or(i64::from(rc));
        }
        let dense = |slice: &'a [AtomicU8], size: u32, count, step: usize, ro| {
            let idx = read_u32(key).ok_or(EINV)?;
            return_if!(idx >= count, Err(-ENOENT as i64));
            let off = (idx as usize).checked_mul(step).ok_or(EINV)?;
            let end = off.checked_add(size as usize).ok_or(EINV)?;
            let slot = slice.get(off..end).ok_or(EINV)?;
            let src = match &op {
                MapOp::Lookup => return Ok(slot),
                _ if ro => return Err(-EPERM as i64),
                MapOp::Update(Some(val), _) if val.len() >= slot.len() => Some(*val),
                MapOp::Update(..) => return Err(EINV),
                _ => None,
            };
            for (pos, dst) in slot.iter().enumerate() {
                dst.store(src.map_or(0, |val| val[pos]), Relaxed);
            }
            Ok(&[][..])
        };
        let vals = &storage[size_of::<Map>()..];
        let (sz, cnt) = (ent.value_size, ent.max_entries);
        return_if!(
            ty == ARRAY && ent.id <= 0,
            dense(vals, sz, cnt, sz as usize, false)
        );
        let (pin, fd) = ent.local().map_err(i64::from)?;
        let Array(region, msz, count, ro) = unsafe { &*pin.0.array.get() };
        let size = if *msz != 0 { *msz } else { sz };
        if let Some(region) = region {
            let step = stride(size);
            let mapped = unsafe { from_raw_parts(region.as_ptr().cast(), step * *count as usize) };
            return dense(mapped, size, *count, step, *ro);
        }
        let kptr = || {
            key.filter(|buf| buf.len() >= ksz)
                .ok_or(EINV)
                .map(<[u8]>::as_ptr)
        };
        let rc = match op {
            MapOp::Update(val, fl) => {
                let need = [size as usize, ent.width][usize::from(ty == PERCPU)];
                let src = val.filter(|buf| buf.len() >= need).ok_or(EINV)?.as_ptr();
                unsafe { bpf_map_update_elem(fd, kptr()?, src, fl) }
            }
            MapOp::Lookup => {
                let copies = ent.copies as usize;
                let need = stride(size).saturating_mul(ent.cpus as usize);
                let total = ent.width.saturating_mul(copies);
                let valid = (1..=ent.width).contains(&need) && (1..=vals.len()).contains(&total);
                return_if!(!valid, Err(EINV));
                let cur = ent.cursor.fetch_add(1, Relaxed);
                let dst = &vals[cur % copies * ent.width..][..ent.width];
                let out = dst.as_ptr().cast_mut().cast();
                let rc = unsafe { bpf_map_lookup_elem(fd, kptr()?, out) };
                return_if!(rc == 0, Ok(dst));
                // Roll back only if no other reader moved on.
                let next = cur.wrapping_add(1);
                let _ = ent.cursor.compare_exchange(next, cur, Relaxed, Relaxed);
                return Err(i64::from(rc));
            }
            _ => unsafe { bpf_map_delete_elem(fd, kptr()?) },
        };
        (rc >= 0).then_some(&[][..]).ok_or(i64::from(rc))
    }
    fn output(&self, storage: &[AtomicU8], data: &[u8]) -> i32 {
        let perf_map = some_or_return!(header::<Perf>(storage), -EINVAL);
        perf::publish(perf_map, data).err().unwrap_or(0)
    }
    fn run_prog(&self, fd: i32, ctx: &[u8]) -> Result<u64, i32> {
        let (sz, ptr) = (size_of::<RunOpts>(), ctx.as_ptr().cast_mut().cast());
        let mut opts = RunOpts(sz, [0; 3], ptr, null_mut(), ctx.len() as u32, 0, 0, [0; 5]);
        let rc = unsafe { bpf_prog_test_run_opts(fd, &mut opts) };
        (rc >= 0).then_some(opts.6.into()).ok_or(rc)
    }
    fn after_fork(&self) {
        // No other thread survives. Forget interrupted writes without dropping them.
        let used = LOCAL.iter().take(LOCAL_END.load(Relaxed));
        for local in used.filter(|slot| slot.users.load(Relaxed) != 0) {
            if matches!(local.handle.load(Relaxed), 0 | BUSY) {
                unsafe { local.array.get().write(EMPTY) };
                local.handle.store(0, Relaxed);
            }
            local.users.store(0, Relaxed);
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
pub(super) mod tests;
