// SPDX-License-Identifier: MIT
use crate::perf::{self, Perf};
use bpftime_attach_common::linux::OwnedFd as Fd;
use bpftime_attach_common::{linux::*, Addr as Ptr};
use bpftime_runtime::{bpftime_possible_cpus, return_if, KernelHooks, MapAttr as Attr};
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
    pub(super) safe fn getpid() -> i32;
    fn __errno_location() -> *const i32;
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
pub(super) fn errno() -> i32 {
    unsafe { *__errno_location() }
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
    let cpus = match (a.ty == PERCPU).then(|| libbpf_num_possible_cpus()) {
        None => 1,
        Some(n) if n > 0 => n,
        _ => bpftime_possible_cpus().max(1),
    };
    let width = stride(a.value_size).saturating_mul(cpus as usize);
    (width, (262144 / width.max(1)).clamp(16, 256), cpus)
}
fn map(slot: u32, a: Attr) -> Map {
    let id = a.kernel_bpf_map_id as i32;
    let (width, copies, cpus) = layout(a);
    let mut m = Map {
        ty: a.ty,
        width,
        value_size: a.value_size,
        max_entries: a.max_ents,
        id,
        cpus,
        slot,
        copies: copies as u32,
        cursor: AtomicUsize::new(0),
    };
    if id > 0 && (m.ty != ARRAY || m.value_size == 0 || m.max_entries == 0) {
        if let Some([_, _, _, size, count, _]) = open(id).ok().and_then(|fd| query(fd.as_raw())) {
            m.value_size = size;
            if m.ty == ARRAY {
                m.max_entries = count;
            }
        }
    }
    m
}
const BUSY: u64 = u64::MAX;
const RETIRED: u32 = 1 << 31;
struct Array {
    region: Option<MappedRegion>,
    value_size: u32,
    max_entries: u32,
    readonly: bool,
}
const EMPTY: Array = Array {
    region: None,
    value_size: 0,
    max_entries: 0,
    readonly: false,
};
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
        let Pin(slot) = *self;
        slot.reset_if(slot.users.fetch_sub(1, AcqRel) == RETIRED + 1);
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
        let claim = self.handle.compare_exchange(h, BUSY, SeqCst, Acquire);
        claim.map_err(|_| -EBUSY)?;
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
            if self.ty == ARRAY {
                let raw = fd.as_raw();
                let array = query(raw).map(|[_, _, _, value_size, max_entries, flags]| {
                    let readonly = flags & 128 != 0; // BPF_F_RDONLY_PROG
                    let len = stride(value_size) * max_entries as usize; // u32 operands fit LP64
                    let prot = if readonly { 1 } else { 3 };
                    let region = unsafe { MappedRegion::map(0, len, prot, 1, raw) };
                    Array {
                        region: region.filter(|m| !m.as_ptr().is_null()),
                        value_size,
                        max_entries,
                        readonly,
                    }
                });
                let array = array.unwrap_or(Array {
                    value_size: self.value_size,
                    ..EMPTY
                });
                unsafe { *local.array.get() = array };
            }
            Ok(fd)
        })?;
        Ok((pin, fd))
    }
}
use Operation::*;
enum Operation {
    Lookup,
    Update(Key, u64),
    Delete,
}
unsafe fn access(ty: i32, p: Ptr, k: Key, op: Operation) -> Result<*mut u8, i32> {
    return_if!(matches!(ty, PERF | ARRAY) && k.is_null(), Err(-EINVAL));
    let index = || unsafe { k.cast::<u32>().read_unaligned() };
    if ty == PERF {
        let (i, count) = (index(), unsafe { (*p.cast::<Perf>()).cpu_count });
        return_if!(i > i32::MAX as u32 || i >= count, Err(-EINVAL));
        return Ok(p.cast());
    }
    return_if!(matches!(op, Update(v, _) if v.is_null()), Err(-EINVAL));
    let m = unsafe { &*p.cast::<Map>() };
    let values = p.cast::<Map>().wrapping_add(1).cast::<u8>();
    let (pin, fd);
    let (base, size, count, step, ro) = if m.ty == ARRAY && m.id <= 0 {
        (
            values,
            m.value_size,
            m.max_entries,
            m.value_size as usize,
            false,
        )
    } else {
        (pin, fd) = m.local()?;
        let Pin(local) = pin;
        let array = unsafe { &*local.array.get() };
        let Some(region) = &array.region else {
            let mut dst = null_mut();
            let rc = match op {
                Update(v, f) => unsafe { bpf_map_update_elem(fd, k, v, f) },
                Delete => unsafe { bpf_map_delete_elem(fd, k) },
                Lookup => {
                    let size = if m.ty == ARRAY {
                        array.value_size
                    } else {
                        m.value_size
                    };
                    let copies = m.copies as usize;
                    let need = stride(size).saturating_mul(m.cpus as usize);
                    let total = m.width.saturating_mul(copies);
                    let fits =
                        (1..=m.width).contains(&need) && (1..=isize::MAX as usize).contains(&total);
                    return_if!(!fits, Err(-EINVAL));
                    let cur = m.cursor.fetch_add(1, Relaxed);
                    dst = values.wrapping_add(cur % copies * m.width);
                    let rc = unsafe { bpf_map_lookup_elem(fd, k, dst) };
                    if rc != 0 {
                        let next = cur.wrapping_add(1);
                        let _ = m.cursor.compare_exchange(next, cur, Relaxed, Relaxed);
                    }
                    rc
                }
            };
            return (rc == 0).then_some(dst).ok_or(rc);
        };
        (
            region.as_ptr(),
            array.value_size,
            array.max_entries,
            stride(array.value_size),
            array.readonly,
        )
    };
    let i = index();
    return_if!(i >= count, Err(-ENOENT));
    let dst = base.wrapping_add((i as usize) * step);
    match op {
        Lookup => return Ok(dst),
        _ if ro => return Err(-EPERM),
        Update(v, _) => unsafe { dst.copy_from(v, size as usize) },
        Delete => unsafe { dst.write_bytes(0, size as usize) },
    }
    Ok(null_mut())
}
fn next_index(ty: i32, count: u32, key: Option<u32>) -> Result<u32, i32> {
    match key {
        Some(i) if i >= count && ty == PERF => Err(-EINVAL),
        Some(i) if i < count => (i + 1 < count).then_some(i + 1).ok_or(-ENOENT),
        _ => Ok(0),
    }
}
// Runtime supplies live storage and buffers for each callback.
pub(super) static HOOKS: KernelHooks = unsafe {
    KernelHooks {
        size: |a| {
            return_if!(a.ty == PERF, size_of::<Perf>());
            let (width, copies, _) = layout(a);
            size_of::<Map>().saturating_add(width.saturating_mul(copies.max(1)))
        },
        init: |slot, a, p| {
            let (slot, id) = (slot as u32, a.kernel_bpf_map_id as i32);
            match a.ty {
                PERF => p.cast::<Perf>().write(perf::new(slot, id)),
                _ => p.cast::<Map>().write(map(slot, a)),
            }
        },
        drop: |ty, p| {
            if ty == PERF {
                perf::destroy(&*p.cast());
            } else if let Some(l) = local_slot((*p.cast::<Map>()).slot) {
                l.retire();
            }
        },
        lookup: |t, p, k| access(t, p, k, Lookup).unwrap_or(null_mut()),
        update: |t, p, k, v, f| access(t, p, k, Update(v, f)).err().map_or(0, i64::from),
        delete: |t, p, k| access(t, p, k, Delete).err().map_or(0, i64::from),
        next: |ty, p, k, out| {
            let count = match ty {
                PERF => (*p.cast::<Perf>()).cpu_count,
                ARRAY => (*p.cast::<Map>()).max_entries,
                _ => {
                    let local = (*p.cast::<Map>()).local();
                    return local.map_or_else(|e| e, |(_pin, fd)| bpf_map_get_next_key(fd, k, out));
                }
            };
            return_if!(out.is_null(), -EINVAL);
            let key = (!k.is_null()).then(|| k.cast::<u32>().read_unaligned());
            let write = |i| out.cast::<u32>().write_unaligned(i);
            next_index(ty, count, key).map(write).err().unwrap_or(0)
        },
        output: |p, b, n| perf::output(p, b, n).err().map_or(0, i64::from),
        run: |fd, ctx, len, out| {
            let sz = size_of::<RunOpts>();
            let mut opts = RunOpts(sz, [0; 3], ctx, null_mut(), len as u32, 0, 0, [0; 5]);
            let rc = bpf_prog_test_run_opts(fd, &mut opts);
            return_if!(rc < 0, -i64::from(errno()));
            *out = opts.6.into();
            0
        },
        after_fork: || {
            // No other thread survives. Forget interrupted writes without dropping them.
            let used = LOCAL.iter().take(LOCAL_END.load(Relaxed));
            for local in used.filter(|l| l.users.load(Relaxed) != 0) {
                if matches!(local.handle.load(Relaxed), 0 | BUSY) {
                    local.array.get().write(EMPTY);
                    local.handle.store(0, Relaxed);
                }
                local.users.store(0, Relaxed);
            }
        },
    }
};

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

#[cfg(test)]
pub(super) mod tests {
    extern crate std;
    use super::*;
    use core::ffi::c_void;
    use std::{
        fs::File,
        io::{Read, Write},
        os::fd::{AsRawFd, FromRawFd, IntoRawFd},
        sync::Barrier,
        thread,
    };

    const HASH: i32 = 1001;

    std::thread_local! {
        static VALUE_SIZE: core::cell::Cell<(u32, usize)> = const { core::cell::Cell::new((8, 8)) };
        static INFO_FD: core::cell::Cell<Option<i32>> = const { core::cell::Cell::new(None) };
    }

    const DEVICES: [(i32, &str); 3] = [(41, "/dev/null"), (42, "/dev/zero"), (43, "/dev/full")];

    // Only stand-ins need synthetic metadata. Kernel maps use the real query.
    pub(crate) fn stand_in(fd: i32) -> Option<Info> {
        INFO_FD.set(Some(fd));
        let path = std::fs::read_link(std::format!("/proc/self/fd/{fd}")).ok()?;
        let (id, _) = DEVICES.into_iter().find(|d| path.as_os_str() == d.1)?;
        Some([0, id as u32, 0, VALUE_SIZE.get().0, 0, 0])
    }

    pub(crate) fn open(id: i32) -> Result<Fd, i32> {
        let (_, path) = DEVICES.into_iter().find(|d| d.0 == id).ok_or(-ENOENT)?;
        let file = File::open(path).unwrap();
        Ok(unsafe { Fd::from_raw(file.into_raw_fd()) }.unwrap())
    }

    fn attr(ty: i32, value_size: u32, max_ents: u32) -> Attr {
        Attr {
            ty,
            value_size,
            max_ents,
            kernel_bpf_map_id: 41,
            ..Attr::default()
        }
    }

    pub(crate) extern "C" fn libbpf_num_possible_cpus() -> i32 {
        4
    }

    // Echo the key via a kernel copy so a bad address produces a real EFAULT.
    pub(crate) unsafe fn bpf_map_lookup_elem(_: i32, key: Key, value: *mut u8) -> i32 {
        extern "C" {
            fn process_vm_readv(
                pid: i32,
                dst: &[usize; 2],
                n: usize,
                src: &[usize; 2],
                m: usize,
                flags: usize,
            ) -> isize;
        }
        let len = VALUE_SIZE.get().1;
        let dst = [value as usize, len];
        let src = [key as usize, len];
        let rc = unsafe { process_vm_readv(getpid(), &dst, 1, &src, 1, 0) };
        -i32::from(rc != len as isize)
    }

    extern "C" {
        fn fork() -> i32;
        fn waitpid(pid: i32, status: &mut i32, options: i32) -> i32;
        fn _exit(status: i32) -> !;
    }

    fn child_succeeds(check: impl FnOnce() -> bool) {
        unsafe {
            let pid = fork();
            if pid == 0 {
                (HOOKS.after_fork)();
                _exit(i32::from(!check()));
            }
            assert!(pid > 0);
            let mut status = 0;
            assert_eq!(waitpid(pid, &mut status, 0), pid);
            assert_eq!(status, 0);
        }
    }

    // Borrow live results only within the mapping. Shared words allow a slot
    // to be reused without creating immutable references to its contents.
    type Lookup<'a> = dyn Fn(Key) -> Option<&'a [AtomicU64]> + Sync + 'a;
    fn with_map(
        slot: i32,
        ty: i32,
        value_size: u32,
        width: usize,
        run: impl for<'a> FnOnce(&'a Map, &'a Lookup<'a>),
    ) {
        let a = attr(ty, value_size, 1);
        VALUE_SIZE.set((value_size, width));
        unsafe {
            let len = (HOOKS.size)(a);
            let mapping = MappedRegion::map(0, len, 3, 0x21, -1).unwrap(); // MAP_SHARED | MAP_ANONYMOUS
            let p = mapping.as_ptr().cast();
            assert_ne!(p as isize, -1);
            (HOOKS.init)(slot, a, p);
            let m = &*p.cast::<Map>();
            assert_eq!(m.width, width);
            assert_eq!(len, size_of::<Map>() + width * m.copies as usize);
            drop(m.local().unwrap()); // Publish the descriptor before racing lookups.
            assert!(width.is_multiple_of(8));
            let map = AtomicPtr::new(p);
            run(m, &|key| {
                let dst = (HOOKS.lookup)(ty, map.load(Relaxed), key);
                let words = dst.cast::<AtomicU64>();
                (!words.is_null() && words.is_aligned())
                    .then(|| core::slice::from_raw_parts(words, width / 8))
            });
            (HOOKS.drop)(ty, p);
        }
    }

    #[test]
    fn concurrent_nested_lookups_preserve_live_results() {
        with_map(14, HASH, 8, 8, |m, get| {
            assert_eq!(m.copies, 256);
            let barrier = Barrier::new(16);
            thread::scope(|scope| {
                for id in 0..16u64 {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        let mut intact = true;
                        for round in 0..128 {
                            let key = (round * 16 + id) * 3;
                            let keys = [key, key + 1, key + 2];
                            let results = keys.map(|key| get((&raw const key).cast()));
                            barrier.wait();
                            for (key, slot) in keys.iter().zip(results) {
                                // Distinct keys cannot all match if any two slots alias.
                                intact &= slot.is_some_and(|s| s[0].load(Relaxed) == *key);
                            }
                            barrier.wait();
                        }
                        // Finish every barrier even if a lookup failed.
                        assert!(intact);
                    });
                }
            });
        });
    }

    #[test]
    fn invalid_non_null_key_returns_efault_without_churning_slots() {
        const EFAULT: i32 = 14;
        with_map(15, HASH, 8, 8, |m, get| {
            let key = 42u64;
            let live = get((&raw const key).cast()).unwrap();
            let bad = core::ptr::without_provenance::<c_void>(1);
            for _ in 0..300 {
                assert!(get(bad.cast()).is_none());
                assert_eq!(errno(), EFAULT);
            }
            assert_eq!(m.cursor.load(Relaxed), 1);
            assert_eq!(live[0].load(Relaxed), key);
        });
    }

    #[test]
    fn wide_and_per_cpu_values_exceeding_64kib() {
        const WIDTH: usize = 96 * 1024;
        for (ty, size) in [(HASH, 96 * 1024), (PERCPU, 24 * 1024 - 1)] {
            with_map(16, ty, size, WIDTH, |m, get| {
                assert_eq!(m.copies, 16);
                let [a, b] =
                    [0x35u8, 0x87].map(|byte| get(std::vec![byte; WIDTH].as_ptr()).unwrap());
                assert_eq!(b.as_ptr().addr() - a.as_ptr().addr(), WIDTH);
                for (slot, byte) in [(a, 0x35), (b, 0x87)] {
                    let expected = u64::from_ne_bytes([byte; 8]);
                    assert!(slot.iter().all(|word| word.load(Relaxed) == expected));
                }
            });
        }
    }

    #[test]
    fn sustained_lookups_across_generations_and_fork() {
        for generation in 0..2u64 {
            with_map(17, HASH, 8, 8, |m, get| {
                let read = |key: u64| get((&raw const key).cast());
                let mut parent = &[][..];
                for key in 0..1024 {
                    parent = read(key).unwrap();
                    assert_eq!(parent[0].load(Relaxed), key);
                }
                child_succeeds(|| {
                    read(generation).is_some_and(|child| {
                        !core::ptr::eq(child, parent) && child[0].load(Relaxed) == generation
                    })
                });
                assert_eq!(parent[0].load(Relaxed), 1023);
                assert_eq!(m.cursor.load(Relaxed), 1025);
            });
        }
    }

    #[test]
    fn fork_does_not_inherit_pins_from_other_threads() {
        let m = map(13, attr(HASH, 4, 2));
        let (pin, fd) = m.local().unwrap();
        thread::spawn(move || {
            child_succeeds(|| {
                LOCAL[m.slot as usize].retire();
                m.local().is_ok()
            })
        })
        .join()
        .unwrap();
        assert_eq!(query(fd).unwrap()[1], 41);
        let Pin(local) = pin;
        assert_eq!(local.users.load(Acquire), 1);
        local.retire();
        drop(pin);
    }

    #[test]
    fn recycle_and_destroy_cannot_close_an_in_flight_fd() {
        let m = map(12, attr(HASH, 4, 2));
        let (pin, fd) = m.local().unwrap();
        thread::spawn(move || {
            let next = Map { id: 42, ..m };
            assert_eq!(next.local().err(), Some(-EBUSY));
            LOCAL[next.slot as usize].retire();
            assert_eq!(next.local().err(), Some(-EBUSY));
        })
        .join()
        .unwrap();
        assert_eq!(query(fd).unwrap()[1], 41);
        assert_eq!(INFO_FD.take(), Some(fd));
        drop(pin);
        assert_eq!(LOCAL[12].handle.load(Acquire), 0);
        assert_eq!(INFO_FD.take(), Some(fd));
    }

    #[test]
    fn warm_hit_skips_info_and_recycling_closes_the_old_fd() {
        // BPF_MAP_CREATE: one array element, four-byte key and eight-byte value.
        let fd = unsafe { perf::bpf_map_create(2, core::ptr::null(), 4, 8, 1, null_mut()) };
        let map = match unsafe { Fd::from_raw(fd) }.ok_or(fd) {
            Ok(fd) => fd,
            Err(-1 | -13 | -38) => open(42).unwrap(), // EPERM, EACCES, ENOSYS
            Err(e) => panic!("map creation failed: {e}"),
        };
        let id = query(map.as_raw()).unwrap()[1] as i32;
        let slot = &LOCAL[7];
        let old = slot.get_or_open(id, || Ok(map)).unwrap();
        let path = std::format!("/proc/self/fd/{old}");
        let before = std::fs::read_link(&path).unwrap();
        assert_eq!(INFO_FD.take(), Some(old));
        assert_eq!(slot.get_or_open(id, || Err(-EBUSY)), Ok(old));
        assert_eq!(INFO_FD.take(), None);
        let next = id.wrapping_add(1);
        assert_eq!(slot.get_or_open(next, || Err(-ENOENT)), Err(-ENOENT));
        assert_eq!(INFO_FD.take(), Some(old));
        assert_ne!(std::fs::read_link(path).ok(), Some(before));
        assert_eq!(slot.handle.load(Acquire), 0);
    }

    #[test]
    fn recycled_slot_leaves_reused_host_pipe_open() {
        extern "C" {
            fn dup2(old: i32, new: i32) -> i32;
        }
        let slot = &LOCAL[8];
        let fd = slot.get_or_open(41, || open(41)).unwrap();
        let (mut reader, writer) = std::io::pipe().unwrap();
        // Atomically close the cached fd and reuse its exact number.
        let mut host = unsafe {
            assert_eq!(dup2(writer.as_raw_fd(), fd), fd);
            File::from_raw_fd(fd)
        };
        drop(writer);
        let new = slot.get_or_open(43, || open(43)).unwrap();
        assert_eq!(INFO_FD.take(), Some(fd));
        assert_ne!(new, fd);
        host.write_all(b"x").unwrap();
        let mut byte = [0];
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"x");
        slot.retire();
    }

    #[test]
    fn concurrent_first_use_fails_open_until_publication() {
        let slot = &LOCAL[9];
        let published = slot
            .get_or_open(41, || {
                assert_eq!(slot.handle.load(Acquire), BUSY);
                let reader = thread::spawn(|| LOCAL[9].get_or_open(41, || Err(-ENOENT)));
                assert_eq!(reader.join().unwrap(), Err(-EBUSY));
                open(41)
            })
            .unwrap();
        assert_eq!(slot.get_or_open(41, || Err(-ENOENT)), Ok(published));
        slot.retire();
    }
}
