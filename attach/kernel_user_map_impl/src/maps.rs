// SPDX-License-Identifier: MIT
use crate::perf::{self, Btf};
#[cfg(not(test))]
use bpftime_runtime::bpftime_possible_cpus as possible_cpus;
use bpftime_runtime::sys::os::local_pid;
use bpftime_runtime::{
    linux::{OwnedFd as Fd, *},
    return_if, some_or_return, sys,
    sys::abi::{
        EPERM, PERF_EVENT_IOC_DISABLE, PERF_EVENT_IOC_ENABLE, PERF_EVENT_IOC_SET_BPF,
        SC_NPROCESSORS_CONF,
    },
    Alloc, MapAttr as Attr, MapBackend, MapOp, MapRef, MapResult,
};
use core::mem::DropGuard;
use core::ptr::from_ref;
use core::slice::{from_raw_parts, from_raw_parts_mut};
use core::sync::atomic::{Ordering::*, *};
const ARRAY: i32 = 1002;
const PERF: i32 = 1004;
const PERCPU: i32 = 1006;
#[cfg(test)]
use tests::{bpf_map_lookup_elem, open, possible_cpus};
fn pack(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}
fn retry_eagain(cmd: usize, mut step: impl FnMut() -> i32) -> i32 {
    let tries = if matches!(cmd, 0 | 5 | 13 | 14 | 18) {
        5
    } else {
        1
    };
    let mut iter = (0..tries).map(|_| step());
    iter.find(|&ret| ret != -11).unwrap_or(-11)
}
unsafe fn bpf_call(cmd: usize, attr: &mut [u64]) -> i32 {
    let (ptr, len) = (attr.as_mut_ptr(), size_of_val(attr));
    retry_eagain(cmd, || unsafe { sys!(SYS_BPF, cmd, ptr, len) as i32 })
}
unsafe fn bpf_fd(cmd: usize, attr: &mut [u64]) -> Result<Fd, i32> {
    let fd = unsafe { bpf_call(cmd, attr) };
    unsafe { Fd::from_raw(fd) }.ok_or(fd)
}
fn obj_info<const N: usize>(fd: i32) -> Result<[u32; N], i32> {
    let mut info = [0u32; N];
    let mut attr = [pack(fd as u32, (N * 4) as u32), info.as_mut_ptr() as u64];
    let rc = unsafe { bpf_call(15, &mut attr) };
    (rc == 0).then_some(info).ok_or(rc)
}
fn load_btf() -> Result<Fd, i32> {
    let mut attr = [from_ref(&perf::BTF) as u64, 0, size_of::<Btf>() as u64, 0];
    unsafe { bpf_fd(18, &mut attr) }
}
#[cfg(not(test))]
fn open(id: i32) -> Result<Fd, i32> {
    unsafe { bpf_fd(14, &mut [u64::from(id as u32), 0]) }
}
fn perf_ioctl(fd: i32, req: usize, arg: usize) -> i32 {
    let ok = matches!(
        req,
        PERF_EVENT_IOC_ENABLE | PERF_EVENT_IOC_DISABLE | PERF_EVENT_IOC_SET_BPF
    );
    return_if!(!ok, -EINVAL);
    unsafe { ioctl_arg(fd, req, arg) }
}
static DAEMONS: [AtomicU64; 65536] = [const { AtomicU64::new(0) }; 65536];
fn perf_setup(slot: u32, map_id: i32) -> Option<i32> {
    let daemon = DAEMONS.get(slot as usize)?;
    let perf_fd = open(map_id).ok()?;
    let ring_fd = unsafe { bpf_fd(0, &mut perf::ring_attr(map_id)) }.ok()?;
    let ring_id = query(ring_fd.as_raw())?[1] as i32;
    // PERF_COUNT_SW_CPU_CLOCK, period 10,000, raw samples, CLOEXEC.
    let ev_attr = [1u64 | (64 << 32), 0, 10000, 1 << 10, 0, 0, 0, 0];
    let ev_fd = unsafe { sys!(SYS_PERF_EVENT_OPEN, ev_attr.as_ptr(), 0, -1i32, -1i32, 8) };
    let ev = unsafe { Fd::from_raw(ev_fd as i32) }?;
    let btf = load_btf().ok()?;
    let code = perf::program(ring_fd.as_raw(), perf_fd.as_raw());
    let info = [[0u32, 9], [perf::CALLBACK, 7]];
    // bpf_prog_load_opts through func_info_rec_size.
    let (insns, lic) = (code.as_ptr() as u64, c"GPL".as_ptr() as u64);
    let mut attr = [0u64; 12];
    attr[..3].copy_from_slice(&[pack(7, code.len() as u32), insns, lic]);
    attr[6] = u64::from_ne_bytes(*b"transpor");
    attr[7] = u64::from_ne_bytes(*b"ter\0\0\0\0\0");
    attr[9..].copy_from_slice(&[pack(btf.as_raw() as u32, 8), info.as_ptr() as u64, 2]);
    let prog = unsafe { bpf_fd(5, &mut attr) }.ok()?;
    let set = perf_ioctl(ev.as_raw(), PERF_EVENT_IOC_SET_BPF, prog.as_raw() as usize) >= 0
        && perf_ioctl(ev.as_raw(), PERF_EVENT_IOC_ENABLE, 0) >= 0;
    return_if!(!set, None);
    // PERF_EVENT_IOC_SET_BPF holds its own program reference until the event closes.
    daemon.store(pack(ev.into_raw() as u32, local_pid() as u32), Release);
    Some(ring_id)
}
// Flat .bss cache of Linux BPF_MAP_TYPE_USER_RINGBUF producer mappings (zero libbpf, zero heap).
// Each slot claims a write-once ring ID and opens/publishes under the same per-ring lock.
// `meta` stores [cons_addr, prod_addr, page_size, ring_mask] once mapped.
struct RingSlot {
    id: AtomicI32,
    lock: AtomicU32,
    meta: [AtomicUsize; 4],
}
impl RingSlot {
    const fn empty() -> Self {
        Self {
            id: AtomicI32::new(0),
            lock: AtomicU32::new(0),
            meta: [const { AtomicUsize::new(0) }; 4],
        }
    }
    fn claim(table: &[Self], ring_id: i32) -> Result<&Self, i32> {
        return_if!(ring_id <= 0, Err(-EPERM as i32));
        for slot in table {
            let old = slot.id.load(Acquire);
            let win = || slot.id.compare_exchange(0, ring_id, AcqRel, Acquire);
            if old == ring_id || (old == 0 && win().map_or_else(|seen| seen == ring_id, |_| true)) {
                return Ok(slot);
            }
        }
        Err(-ENOMEM)
    }
    fn ensure_mapped(&self, ring_id: i32) -> Result<(), i32> {
        return_if!(self.meta[0].load(Relaxed) != 0, Ok(()));
        let fd = open(ring_id)?;
        let info = query(fd.as_raw()).ok_or(-EINVAL)?;
        let cap = info[4] as usize;
        return_if!(info[0] != 31 || !cap.is_power_of_two(), Err(-EINVAL));
        let page = getpagesize().max(1) as usize;
        let double_cap = cap.checked_mul(2).ok_or(-7)?;
        let span = double_cap.checked_add(page).ok_or(-7)?;
        let cons = MappedRegion::shared(&fd, page, 1, 0)?;
        let prod = MappedRegion::shared(&fd, span, 3, page)?;
        for (dst, val) in self.meta[1..].iter().zip([prod.leak(), page, cap - 1]) {
            dst.store(val, Relaxed);
        }
        self.meta[0].store(cons.leak(), Release);
        Ok(())
    }
    fn write_record(&self, data: &[u8]) -> Result<(), i32> {
        let [cons_addr, prod_addr, page, mask] = self.meta.each_ref().map(|s| s.load(Relaxed));
        let (rec_len, max_size) = ((data.len() + 8) as u32, mask + 1);
        let total = ((rec_len as usize) + 15) & !7;
        return_if!(rec_len & 0xc000_0000 != 0 || total > max_size, Err(-7));
        let cons = unsafe { &*(cons_addr as *const AtomicU64) }.load(Acquire);
        let prod_atom = unsafe { &*(prod_addr as *const AtomicU64) };
        let prod = prod_atom.load(Acquire);
        let avail = max_size.saturating_sub(prod.wrapping_sub(cons) as usize);
        return_if!(avail < total, Err(-ENOSPC));
        let hdr_addr = prod_addr + page + ((prod as usize) & mask);
        let hdr_len = unsafe { &*(hdr_addr as *const AtomicU32) };
        hdr_len.store(rec_len | (1 << 31), Relaxed);
        // SAFETY: slot lock is held and BUSY bit hides [hdr+4..hdr+16+len) from the consumer.
        let body = unsafe { from_raw_parts_mut((hdr_addr + 4) as *mut u8, 12 + data.len()) };
        body[..4].fill(0);
        prod_atom.store(prod.wrapping_add(total as u64), Release);
        body[4..12].copy_from_slice(&(data.len() as u64).to_ne_bytes());
        body[12..].copy_from_slice(data);
        hdr_len.swap(rec_len, AcqRel);
        Ok(())
    }
}
static RINGS: [RingSlot; 64] = [const { RingSlot::empty() }; 64];
// Non-blocking PID-tagged try-lock: re-entrancy/contention fails fast; fork child reclaims.
fn publish(ring_id: i32, data: &[u8]) -> Result<(), i32> {
    return_if!(data.len() > perf::PAYLOAD as usize, Err(-7));
    let slot = RingSlot::claim(&RINGS, ring_id)?;
    let (pid, cur) = (local_pid().max(1) as u32, slot.lock.load(Acquire));
    let cas = || {
        slot.lock
            .compare_exchange(cur, pid, AcqRel, Acquire)
            .is_ok()
    };
    return_if!(cur == pid || !cas(), Err(-EBUSY));
    let _unlock = DropGuard::new(&slot.lock, |lock| lock.store(0, Release));
    slot.ensure_mapped(ring_id)
        .and_then(|()| slot.write_record(data))
}
// bpf_map_info prefix (type, id, key_size, value_size, max_entries, map_flags).
type Info = [u32; 6];
fn query(fd: i32) -> Option<Info> {
    #[cfg(test)]
    if let Some(info) = tests::stand_in(fd) {
        return Some(info);
    }
    obj_info::<6>(fd).ok()
}
// Shared header followed by dense array elements or rotating lookup copies.
#[repr(C)]
#[derive(Default)]
struct Map {
    width: usize,
    cursor: AtomicUsize,
    ty: i32,
    key_size: u32,
    value_size: u32,
    max_entries: u32,
    id: i32,
    cpus: i32, // Possible CPU count for per-CPU maps, or transporter ring ID for PERF.
    slot: u32,
    copies: u32,
}
fn stride(sz: u32) -> usize {
    (sz as usize + 7) & !7
}
fn layout(attr: Attr) -> (usize, usize, i32) {
    return_if!(attr.ty == PERF, (0, 0, 0));
    if attr.ty == ARRAY && attr.kernel_bpf_map_id as i32 <= 0 {
        return (attr.value_size as usize * attr.max_ents as usize, 0, 1);
    }
    let cpus = if attr.ty == PERCPU {
        possible_cpus().max(1)
    } else {
        1
    };
    let width = stride(attr.value_size).saturating_mul(cpus as usize);
    (width, (262144 / width.max(1)).clamp(16, 256), cpus)
}
fn size(attr: Attr) -> usize {
    let (width, copies, _) = layout(attr);
    size_of::<Map>().saturating_add(width.saturating_mul(copies.max(1)))
}
fn map(slot: u32, attr: Attr) -> Map {
    let (id, mut state) = (attr.kernel_bpf_map_id as i32, Map::default());
    (state.ty, state.id, state.slot) = (attr.ty, id, slot);
    if attr.ty == PERF {
        let cpus = sysconf(SC_NPROCESSORS_CONF) as u32;
        (state.max_entries, state.cpus) = (cpus, perf_setup(slot, id).unwrap_or(-1));
        return state;
    }
    let (width, copies, cpus) = layout(attr);
    let need = id > 0 && !(attr.ty == ARRAY && attr.value_size != 0 && attr.max_ents != 0);
    let info = need.then(|| query(open(id).ok()?.as_raw())).flatten();
    (state.width, state.copies, state.cpus) = (width, copies as u32, cpus);
    state.key_size = info.map_or(attr.key_size, |meta| meta[2]);
    state.value_size = info.map_or(attr.value_size, |meta| meta[3]);
    let arr = info.filter(|_| attr.ty == ARRAY);
    state.max_entries = arr.map_or(attr.max_ents, |meta| meta[4]);
    state
}

const RETIRED: u32 = 1 << 31;
// base packs (region | readonly), meta packs (value_size, max_entries).
// Only BUSY or the last retiring pin writes the mapping. Readers pin before
// loading the handle and keep it through use.
// Mapped arrays stay mapped so pointers returned by lookup never dangle after retirement or reuse.
struct Local {
    handle: AtomicU64, // Publish id and fd+1 together.
    users: AtomicU32,
    base: AtomicUsize,
    meta: AtomicU64,
}
static LOCAL: [Local; 65536] = [const {
    Local {
        handle: AtomicU64::new(0),
        users: AtomicU32::new(0),
        base: AtomicUsize::new(0),
        meta: AtomicU64::new(0),
    }
}; 65536];
static LOCAL_END: AtomicUsize = AtomicUsize::new(0);
struct Pin(&'static Local);
impl Drop for Pin {
    fn drop(&mut self) {
        let entry = self.0;
        entry.reset_if(entry.users.fetch_sub(1, AcqRel) == RETIRED + 1);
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
    fn clear(&self, packed: u64) {
        return_if!(packed == 0 || packed as u32 == u32::MAX);
        self.base.store(0, Relaxed);
        self.meta.store(0, Relaxed);
        let fd = (packed as u32 - 1) as i32;
        // A host may have reused the descriptor number.
        if query(fd).is_some_and(|i| i[1] == (packed >> 32) as u32) {
            let _ = close(fd);
        }
    }
    fn get_or_open(&self, id: i32, make: impl FnOnce() -> Result<Fd, i32>) -> Result<i32, i32> {
        let cur = self.handle.load(SeqCst);
        let prev = if cur as u32 == u32::MAX { 0 } else { cur };
        let hit = prev != 0 && (prev >> 32) as i32 == id;
        return_if!(hit, Ok((prev as u32 - 1) as i32));
        let busy = pack(u32::MAX, local_pid().max(1) as u32);
        return_if!(cur == busy, Err(-EBUSY));
        let cas = self.handle.compare_exchange(cur, busy, SeqCst, Acquire);
        return_if!(cas.is_err(), Err(-EBUSY));
        let mut guard = DropGuard::new(prev, |val| self.handle.store(val, Release));
        return_if!(prev != 0 && self.users.load(SeqCst) > 1, Err(-EBUSY));
        *guard = 0;
        self.clear(prev);
        let fd = make().map(Fd::into_raw);
        if let Ok(raw) = fd {
            *guard = pack(raw as u32 + 1, id as u32);
        }
        fd
    }
}
fn header(storage: &[AtomicU8]) -> Option<&Map> {
    let ptr = storage.as_ptr().cast::<Map>();
    (storage.len() >= size_of::<Map>() && ptr.is_aligned()).then(|| unsafe { &*ptr })
}
fn read_u32(key: Option<&[u8]>) -> Option<u32> {
    Some(u32::from_ne_bytes(*key?.first_chunk::<4>()?))
}
impl Map {
    fn local(&self) -> Result<(Pin, i32), i32> {
        let idx = self.slot as usize;
        let local = LOCAL.get(idx).ok_or(-ENOSPC)?;
        if idx >= LOCAL_END.load(Relaxed) {
            LOCAL_END.fetch_max(idx + 1, Relaxed);
        }
        let inc = |cnt| (cnt < RETIRED - 1).then_some(cnt + 1);
        let pinned = local.users.try_update(SeqCst, Acquire, inc).is_ok();
        return_if!(!pinned, Err(-EBUSY));
        let pin = Pin(local);
        let fd = local.get_or_open(self.id, || {
            let fd = open(self.id)?;
            return_if!(self.ty != ARRAY, Ok(fd));
            let raw = fd.as_raw();
            if let Some([_, _, _, sz, cnt, flags]) = query(raw) {
                let (ro, prot) = (flags & 128 != 0, if flags & 128 != 0 { 1 } else { 3 });
                let ok = |&nb: &usize| (1..=isize::MAX as usize).contains(&nb);
                let len = stride(sz).checked_mul(cnt as usize).filter(ok);
                let reg = len.and_then(|nb| MappedRegion::shared(&fd, nb, prot, 0).ok());
                let base = reg.map_or(0, MappedRegion::leak);
                let tagged = base | usize::from(base != 0 && ro);
                local.base.store(tagged, Relaxed);
                local.meta.store(pack(sz, cnt), Relaxed);
            }
            Ok(fd)
        })?;
        Ok((pin, fd))
    }
}

// Runtime supplies live storage and validated buffers for each backend method.
pub(super) struct KernelMaps;
pub(super) static BACKEND: KernelMaps = KernelMaps;
const EINV: i64 = -EINVAL as i64;
fn next_index(ty: i32, count: u32, key: Option<u32>) -> Result<u32, i32> {
    match key {
        Some(idx) if idx >= count && ty == PERF => Err(-EINVAL),
        Some(idx) if idx < count => (idx + 1 < count).then_some(idx + 1).ok_or(-ENOENT),
        _ => Ok(0),
    }
}

impl MapBackend for KernelMaps {
    fn create<'a>(&self, fd: i32, attr: &Attr, alloc: &mut Alloc<'a>) -> i32 {
        let buf = some_or_return!(alloc(size(*attr)), -ENOMEM);
        let ptr = buf.as_mut_ptr().cast::<Map>();
        return_if!(buf.len() < size_of::<Map>() || !ptr.is_aligned(), -EINVAL);
        unsafe { ptr.write(map(fd as u32, *attr)) };
        0
    }
    fn destroy(&self, map_ref: MapRef<'_>) {
        let slot = some_or_return!(header(map_ref.storage)).slot as usize;
        let retire = || LOCAL.get(slot).map_or((), Local::retire);
        return_if!(map_ref.ty != PERF, retire());
        let packed = some_or_return!(DAEMONS.get(slot)).swap(0, AcqRel);
        return_if!(packed == 0);
        if (packed >> 32) as i32 == local_pid() {
            perf_ioctl(packed as i32, PERF_EVENT_IOC_DISABLE, 0);
        }
        close(packed as i32);
    }
    fn sizes(&self, map_ref: MapRef<'_>, key: u32, value: u32) -> (usize, usize) {
        return_if!(map_ref.ty == PERF, (4, 0));
        let Some(ent) = header(map_ref.storage) else {
            return (key as usize, value as usize);
        };
        let val = if map_ref.ty == PERCPU {
            ent.width
        } else {
            ent.value_size as usize
        };
        (ent.key_size as usize, val)
    }
    fn access<'a>(&self, map: MapRef<'a>, key: Option<&[u8]>, mut op: MapOp<'_>) -> MapResult<'a> {
        let (ty, storage) = (map.ty, map.storage);
        let ent = header(storage).ok_or(EINV)?;
        match (&mut op, ty) {
            (MapOp::NextKey(out), PERF | ARRAY) => {
                let next = next_index(ty, ent.max_entries, read_u32(key)).map_err(i64::from)?;
                *out.first_chunk_mut::<4>().ok_or(EINV)? = next.to_ne_bytes();
                return Ok(&[]);
            }
            (_, PERF) => {
                let ok = read_u32(key).is_some_and(|idx| idx < ent.max_entries.min(1 << 31));
                return ok.then_some(storage).ok_or(EINV);
            }
            _ => {}
        }
        let dense = |slice: &'a [AtomicU8], size: u32, count, step: usize, ro| {
            let idx = read_u32(key).ok_or(EINV)?;
            return_if!(idx >= count, Err(-ENOENT as i64));
            let off = (idx as usize).checked_mul(step).ok_or(EINV)?;
            let end = off.checked_add(size as usize).ok_or(EINV)?;
            let slot = slice.get(off..end).ok_or(EINV)?;
            let src = match &op {
                MapOp::Lookup => return Ok(slot),
                _ if ro => return Err(-EPERM),
                MapOp::Update(Some(val), _) if val.len() >= slot.len() => {
                    Some(val.get(..slot.len()).unwrap_or(&[]))
                }
                MapOp::Update(..) => return Err(EINV),
                _ => None,
            };
            bpftime_runtime::sys::store_bytes(slot, src);
            Ok(&[][..])
        };
        let vals = storage.get(size_of::<Map>()..).ok_or(EINV)?;
        let (sz, cnt) = (ent.value_size, ent.max_entries);
        if ty == ARRAY && ent.id <= 0 {
            return dense(vals, sz, cnt, sz as usize, false);
        }
        let (pin, fd) = ent.local().map_err(i64::from)?;
        let (raw, meta) = (pin.0.base.load(Relaxed), pin.0.meta.load(Relaxed));
        let (msz, count) = (meta as u32, (meta >> 32) as u32);
        let elem = if msz != 0 { msz } else { sz };
        if raw != 0 {
            let (step, base) = (stride(elem), (raw & !1) as *const AtomicU8);
            let len = step.checked_mul(count as usize).ok_or(EINV)?;
            let mapped = unsafe { from_raw_parts(base, len) };
            return dense(mapped, elem, count, step, raw & 1 != 0);
        }
        let (ksz, raw_fd) = (ent.key_size as usize, u64::from(fd as u32));
        let key_addr = key.filter(|b| b.len() >= ksz).map(|b| b.as_ptr() as u64);
        let (cmd, key_arg, val_arg, flags) = match op {
            MapOp::NextKey(out) => {
                return_if!(out.is_empty() || out.len() < ksz, Err(EINV));
                return_if!(key.is_some() && key_addr.is_none(), Err(EINV));
                (4, key_addr.unwrap_or(0), out.as_mut_ptr() as u64, 0)
            }
            MapOp::Update(val, flags) => {
                let need = if ty == PERCPU {
                    ent.width
                } else {
                    elem as usize
                };
                let src = val.filter(|buf| buf.len() >= need).ok_or(EINV)?.as_ptr();
                (2, key_addr.ok_or(EINV)?, src as u64, flags)
            }
            MapOp::Delete => (3, key_addr.ok_or(EINV)?, 0, 0),
            MapOp::Lookup => {
                let copies = ent.copies as usize;
                return_if!(copies == 0, Err(EINV));
                let need = stride(elem).saturating_mul(ent.cpus as usize);
                let total = ent.width.saturating_mul(copies);
                let valid = (1..=ent.width).contains(&need) && (1..=vals.len()).contains(&total);
                return_if!(!valid, Err(EINV));
                let key_ptr = key_addr.ok_or(EINV)?;
                let cur = ent.cursor.fetch_add(1, Relaxed);
                let start = (cur % copies).checked_mul(ent.width).ok_or(EINV)?;
                let end = start.checked_add(ent.width).ok_or(EINV)?;
                let dst = vals.get(start..end).ok_or(EINV)?;
                #[cfg(test)]
                let rc = unsafe { bpf_map_lookup_elem(fd, key_ptr, dst) };
                #[cfg(not(test))]
                let rc = unsafe { bpf_call(1, &mut [raw_fd, key_ptr, dst.as_ptr() as u64, 0]) };
                return_if!(rc == 0, Ok(dst));
                // Roll back only if no other reader moved on.
                let next = cur.wrapping_add(1);
                let _ = ent.cursor.compare_exchange(next, cur, Relaxed, Relaxed);
                return Err(i64::from(rc));
            }
        };
        let rc = unsafe { bpf_call(cmd, &mut [raw_fd, key_arg, val_arg, flags]) };
        (rc >= 0).then_some(&[][..]).ok_or(i64::from(rc))
    }
    fn output(&self, storage: &[AtomicU8], data: &[u8]) -> i32 {
        header(storage).map_or(-EINVAL, |ent| publish(ent.cpus, data).err().unwrap_or(0))
    }
    fn run_prog(&self, fd: i32, ctx: &[u8]) -> Result<u64, i32> {
        let (prog, len) = (u64::from(fd as u32), u64::from(ctx.len() as u32));
        let mut attr = [prog, 0, 0, 0, 0, len, ctx.as_ptr() as u64];
        let ret = unsafe { bpf_call(10, &mut attr) };
        (ret >= 0).then_some(attr[0] >> 32).ok_or(ret)
    }
    fn prog_id(&self, fd: i32) -> Result<i32, i64> {
        Ok(obj_info::<4>(fd).map_err(i64::from)?[1] as i32)
    }
    fn prog_fd(&self, id: u32) -> i64 {
        i64::from(unsafe { bpf_call(13, &mut [u64::from(id), 0]) })
    }
    fn after_fork(&self) {
        // No other thread survives. Forget interrupted writes without dropping them.
        let used = LOCAL.iter().take(LOCAL_END.load(Relaxed));
        for local in used.filter(|entry| entry.users.load(Relaxed) != 0) {
            if matches!(local.handle.load(Relaxed) as u32, 0 | u32::MAX) {
                local.base.store(0, Relaxed);
                local.meta.store(0, Relaxed);
                local.handle.store(0, Relaxed);
            }
            local.users.store(0, Relaxed);
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
pub(super) mod tests;
