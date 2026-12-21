// SPDX-License-Identifier: MIT
use super::*;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize};

const EBUSY: i32 = 16;
const ENOSPC: i32 = 28;
const BPF_F_RDONLY_PROG: u32 = 1 << 7;

extern "C" {
    fn libbpf_num_possible_cpus() -> i32;
    fn bpftime_possible_cpus() -> i32;
    fn bpf_map_lookup_elem(fd: i32, key: Key, value: *mut u8) -> i32;
    fn bpf_map_update_elem(fd: i32, key: Key, value: Key, flags: u64) -> i32;
    fn bpf_map_delete_elem(fd: i32, key: Key) -> i32;
    fn bpf_map_get_next_key(fd: i32, key: Key, out: *mut u8) -> i32;
    fn mmap(addr: Ptr, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> Ptr;
    fn munmap(addr: Ptr, len: usize) -> i32;
}

#[repr(C)]
struct Map {
    ty: i32,
    bytes: usize,
    size: u32,
    count: u32,
    id: i32,
    cpus: i32,
    slot: u32,
}
fn stride(size: u32) -> usize {
    (size as usize + 7) & !7
}
unsafe fn cpus() -> i32 {
    let n = libbpf_num_possible_cpus();
    if n > 0 {
        n
    } else {
        bpftime_possible_cpus().max(1)
    }
}
pub(super) unsafe extern "C" fn size(a: Attr) -> usize {
    let n = match a.ty {
        PERF => return size_of::<perf::Perf>(),
        PERCPU => cpus() as usize,
        ARRAY if a.id <= 0 => a.count as usize,
        _ => 1,
    };
    size_of::<Map>().saturating_add(stride(a.size).saturating_mul(n))
}
pub(super) unsafe extern "C" fn init(slot: i32, a: Attr, p: Ptr) {
    let slot = slot as u32;
    if a.ty == PERF {
        return perf::init(slot, a.id, p);
    }
    let mut m = Map {
        ty: a.ty,
        bytes: 0,
        size: a.size,
        count: a.count,
        id: a.id,
        cpus: 1,
        slot,
    };
    if a.id > 0 && (a.ty != ARRAY || a.size == 0 || a.count == 0) {
        if let Some(info) = Fd::open(a.id).ok().and_then(|fd| fd.info()) {
            m.size = info.size;
            if a.ty == ARRAY {
                m.count = info.count;
            }
        }
    }
    // Never let a probed value grow past the inline storage reservation.
    m.bytes = match a.ty {
        ARRAY if a.id <= 0 => a.size as usize * a.count as usize,
        PERCPU => {
            m.cpus = cpus();
            stride(m.size).min(stride(a.size)) * m.cpus as usize
        }
        _ => (m.size as usize).min(stride(a.size)),
    };
    p.cast::<Map>().write(m);
}

// The runtime owns slot lifetimes. A negative id marks initialization;
// contenders fail immediately. Zero encodes an empty descriptor slot.
struct Local {
    id: AtomicI32,
    fd: AtomicI32,
    base: AtomicPtr<u8>,
    len: AtomicUsize,
    readonly: AtomicBool,
    size: AtomicU32,
    count: AtomicU32,
}
static LOCAL: [Local; SLOTS] = [const {
    Local {
        id: AtomicI32::new(0),
        fd: AtomicI32::new(0),
        base: AtomicPtr::new(null_mut()),
        len: AtomicUsize::new(0),
        readonly: AtomicBool::new(false),
        size: AtomicU32::new(0),
        count: AtomicU32::new(0),
    }
}; SLOTS];

impl Local {
    fn clear(&self) {
        let base = self.base.swap(null_mut(), Relaxed);
        if !base.is_null() {
            unsafe {
                munmap(base.cast(), self.len.load(Relaxed));
            }
        }
        let fd = self.fd.swap(0, Relaxed);
        if fd != 0 {
            drop(Fd(fd - 1));
        }
    }
    fn map_array(&self, m: &Map, fd: &Fd) {
        self.size.store(m.size, Relaxed);
        let Some(info) = fd.info() else {
            return;
        };
        self.size.store(info.size, Relaxed);
        self.count.store(info.count, Relaxed);
        // Linux rounds the mapping to pages. Values in a mapped array
        // have an eight-byte stride even for four-byte elements.
        let Some(len) = stride(info.size).checked_mul(info.count as usize) else {
            return;
        };
        let readonly = info.flags & BPF_F_RDONLY_PROG != 0;
        self.readonly.store(readonly, Relaxed);
        let prot = if readonly { 1 } else { 3 };
        let base = unsafe { mmap(null_mut(), len, prot, 1, fd.0, 0) };
        if base as isize != -1 {
            self.len.store(len, Relaxed);
            self.base.store(base.cast(), Relaxed);
        }
    }
}

// Hash and per-CPU accesses race to publish an fd, without waiting
// for a mapping. Losing descriptors close on drop.
static FDS: [AtomicI32; SLOTS] = [const { AtomicI32::new(0) }; SLOTS];
impl Map {
    fn fd(&self) -> Result<i32, i32> {
        let slot = FDS.get(self.slot as usize).ok_or(-ENOSPC)?;
        let cached = slot.load(Acquire);
        if cached != 0 {
            return Ok(cached - 1);
        }
        let fd = Fd::open(self.id)?;
        match slot.compare_exchange(0, fd.0 + 1, AcqRel, Acquire) {
            Ok(_) => Ok(fd.take()),
            Err(other) => Ok(other - 1),
        }
    }
    fn local(&self) -> Result<&'static Local, i32> {
        let l = LOCAL.get(self.slot as usize).ok_or(-ENOSPC)?;
        let id = l.id.load(Acquire);
        if id != 0 && id == self.id {
            return Ok(l);
        }
        if id < 0 || l.id.compare_exchange(id, -1, AcqRel, Acquire).is_err() {
            return Err(-EBUSY);
        }
        if id != 0 {
            l.clear();
        }
        let fd = Fd::open(self.id).inspect_err(|_| l.id.store(0, Release))?;
        l.map_array(self, &fd);
        l.fd.store(fd.take() + 1, Relaxed);
        l.id.store(self.id, Release);
        Ok(l)
    }
}

pub(super) unsafe extern "C" fn destroy(ty: i32, p: Ptr) {
    if ty == PERF {
        return perf::destroy(&*p.cast());
    }
    let slot = (*p.cast::<Map>()).slot as usize;
    if ty == ARRAY {
        if let Some(l) = LOCAL.get(slot) {
            l.clear();
            l.id.store(0, Release);
        }
    } else if let Some(entry) = FDS.get(slot) {
        let fd = entry.swap(0, AcqRel);
        if fd != 0 {
            drop(Fd(fd - 1));
        }
    }
}

enum Target {
    Memory(*mut u8, usize),
    Kernel(i32, usize),
}
#[inline(always)]
unsafe fn target(m: &Map, p: Ptr, k: Key, writing: bool) -> Result<Target, i32> {
    if m.ty != ARRAY {
        let bytes = if m.ty == PERCPU {
            stride(m.size) * m.cpus as usize
        } else {
            m.size as usize
        };
        return Ok(Target::Kernel(m.fd()?, bytes));
    }
    if k.is_null() {
        return Err(-EINVAL);
    }
    let i = k.cast::<u32>().read_unaligned();
    let (base, size, step) = if m.id <= 0 {
        if i >= m.count {
            return Err(-ENOENT);
        }
        (p.cast::<Map>().add(1).cast(), m.size, m.size as usize)
    } else {
        let l = m.local()?;
        let base = l.base.load(Relaxed);
        let size = l.size.load(Relaxed);
        if base.is_null() {
            return Ok(Target::Kernel(l.fd.load(Relaxed) - 1, size as usize));
        }
        if i >= l.count.load(Relaxed) {
            return Err(-ENOENT);
        }
        if writing && l.readonly.load(Relaxed) {
            return Err(-EPERM);
        }
        (base, size, stride(size))
    };
    Ok(Target::Memory(base.add(i as usize * step), size as usize))
}

pub(super) unsafe extern "C" fn lookup(ty: i32, p: Ptr, k: Key) -> *mut u8 {
    if ty == PERF {
        return if (*p.cast::<perf::Perf>()).valid(k) {
            p.cast()
        } else {
            null_mut()
        };
    }
    let m = &*p.cast::<Map>();
    match target(m, p, k, false) {
        Ok(Target::Memory(dst, _)) => dst,
        Ok(Target::Kernel(fd, n)) if n != 0 && n <= m.bytes => {
            let dst = p.cast::<Map>().add(1).cast();
            if bpf_map_lookup_elem(fd, k, dst) == 0 {
                return dst;
            }
            null_mut()
        }
        _ => null_mut(),
    }
}
unsafe fn write(ty: i32, p: Ptr, k: Key, value: Option<Key>, flags: u64) -> i32 {
    if ty == PERF {
        return if (*p.cast::<perf::Perf>()).valid(k) {
            0
        } else {
            -EINVAL
        };
    }
    match target(&*p.cast(), p, k, true) {
        Err(e) => e,
        Ok(Target::Kernel(fd, _)) => match value {
            Some(v) => bpf_map_update_elem(fd, k, v, flags),
            None => bpf_map_delete_elem(fd, k),
        },
        Ok(Target::Memory(dst, n)) => {
            match value {
                Some(v) => dst.copy_from(v, n),
                None => dst.write_bytes(0, n),
            }
            0
        }
    }
}
pub(super) unsafe extern "C" fn update(ty: i32, p: Ptr, k: Key, v: Key, f: u64) -> i64 {
    if v.is_null() && ty != PERF {
        return -i64::from(EINVAL);
    }
    write(ty, p, k, Some(v), f).into()
}
pub(super) unsafe extern "C" fn delete(ty: i32, p: Ptr, k: Key) -> i64 {
    write(ty, p, k, None, 0).into()
}
pub(super) unsafe extern "C" fn next(ty: i32, p: Ptr, k: Key, out: *mut u8) -> i32 {
    let count = match ty {
        PERF => (*p.cast::<perf::Perf>()).count,
        ARRAY => (*p.cast::<Map>()).count,
        _ => {
            return match (*p.cast::<Map>()).fd() {
                Ok(fd) => bpf_map_get_next_key(fd, k, out),
                Err(e) => e,
            }
        }
    };
    if out.is_null() {
        return -EINVAL;
    }
    let key = (!k.is_null()).then(|| k.cast::<u32>().read_unaligned());
    match next_index(ty, count, key) {
        Ok(i) => {
            out.cast::<u32>().write_unaligned(i);
            0
        }
        Err(e) => e,
    }
}

fn next_index(ty: i32, count: u32, key: Option<u32>) -> Result<u32, i32> {
    match key {
        None => Ok(0),
        Some(i) if i >= count => {
            if ty == PERF {
                Err(-EINVAL)
            } else {
                Ok(0)
            }
        }
        Some(i) if i + 1 == count => Err(-ENOENT),
        Some(i) => Ok(i + 1),
    }
}

#[test]
fn dense_walk_restarts_only_for_array_keys_out_of_range() {
    for ty in [ARRAY, PERF] {
        assert_eq!(next_index(ty, 3, None), Ok(0));
        assert_eq!(next_index(ty, 3, Some(1)), Ok(2));
        assert_eq!(next_index(ty, 3, Some(2)), Err(-ENOENT));
    }
    assert_eq!(next_index(ARRAY, 3, Some(u32::MAX)), Ok(0));
    assert_eq!(next_index(PERF, 3, Some(u32::MAX)), Err(-EINVAL));
}
