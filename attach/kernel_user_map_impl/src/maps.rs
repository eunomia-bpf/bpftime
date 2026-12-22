// SPDX-License-Identifier: MIT
use super::*;
use bpftime_runtime::*;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize};

const EBUSY: i32 = 16;
const ENOSPC: i32 = 28;
const BPF_F_RDONLY_PROG: u32 = 1 << 7;

unsafe extern "C" {
    #[cfg_attr(test, link_name = "test_libbpf_num_possible_cpus")]
    safe fn libbpf_num_possible_cpus() -> i32;
    #[cfg_attr(test, link_name = "test_bpf_map_lookup_elem")]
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
    slots: u32,
    next: AtomicUsize,
}
#[forbid(unsafe_code)]
fn stride(size: u32) -> usize {
    (size as usize + 7) & !7
}
// Local arrays store dense elements. Kernel lookups rotate through aligned
// copies, targeting 256 KiB while retaining at least 16 full-width values.
#[forbid(unsafe_code)]
fn layout(a: Attr) -> (usize, usize, i32) {
    if a.ty == ARRAY && (a.kernel_bpf_map_id as i32) <= 0 {
        return (a.value_size as usize * a.max_ents as usize, 0, 1);
    }
    let cpus = match a.ty {
        PERCPU => match libbpf_num_possible_cpus() {
            n if n > 0 => n,
            _ => bpftime_possible_cpus().max(1),
        },
        _ => 1,
    };
    let width = stride(a.value_size).saturating_mul(cpus as usize);
    let slots = (256 * 1024 / width.max(1)).clamp(16, 256);
    (width, slots, cpus)
}

#[forbid(unsafe_code)]
pub(super) fn size(a: Attr) -> usize {
    if a.ty == PERF {
        return size_of::<perf::Perf>();
    }
    let (width, slots, _) = layout(a);
    size_of::<Map>().saturating_add(width.saturating_mul(slots.max(1)))
}
pub(super) unsafe fn init(slot: i32, a: Attr, p: Ptr) {
    let slot = slot as u32;
    let id = a.kernel_bpf_map_id as i32;
    if a.ty == PERF {
        return p.cast::<perf::Perf>().write(perf::Perf::new(slot, id));
    }
    let (bytes, slots, cpus) = layout(a);
    let mut m = Map {
        ty: a.ty,
        bytes,
        size: a.value_size,
        count: a.max_ents,
        id,
        cpus,
        slot,
        slots: slots as u32,
        next: AtomicUsize::new(0),
    };
    if id > 0 && (a.ty != ARRAY || a.value_size == 0 || a.max_ents == 0) {
        if let Some(info) = Fd::open(id).ok().and_then(|fd| fd.info()) {
            m.size = info.size;
            if a.ty == ARRAY {
                m.count = info.count;
            }
        }
    }
    p.cast::<Map>().write(m);
}

// The runtime owns slot lifetimes. Publish the kernel id and fd+1 together.
// Zero means empty. BUSY guards mapping setup and retirement across map types.
const BUSY: u64 = u64::MAX;
struct Local {
    handle: AtomicU64,
    users: AtomicU32,
    base: AtomicPtr<u8>,
    len: AtomicUsize,
    readonly: AtomicBool,
    size: AtomicU32,
    count: AtomicU32,
}
static LOCAL: [Local; SLOTS] = [const {
    Local {
        handle: AtomicU64::new(0),
        users: AtomicU32::new(0),
        base: AtomicPtr::new(null_mut()),
        len: AtomicUsize::new(0),
        readonly: AtomicBool::new(false),
        size: AtomicU32::new(0),
        count: AtomicU32::new(0),
    }
}; SLOTS];

// Bound the child scan before a pin or retirement can become visible.
static LOCAL_END: AtomicUsize = AtomicUsize::new(0);

#[forbid(unsafe_code)]
fn local_slot(slot: u32) -> Option<&'static Local> {
    let i = slot as usize;
    let slot = LOCAL.get(i)?;
    if i >= LOCAL_END.load(Relaxed) {
        LOCAL_END.fetch_max(i + 1, Relaxed);
    }
    Some(slot)
}

// Only the calling thread survives fork. Keep published descriptors and
// mappings, but discard inherited pins, retirement and unfinished publication.
pub(super) unsafe fn after_fork() {
    for slot in LOCAL.iter().take(LOCAL_END.load(Relaxed)) {
        if slot.users.load(Relaxed) != 0 {
            if matches!(slot.handle.load(Relaxed), 0 | BUSY) {
                slot.base.store(null_mut(), Relaxed);
                slot.handle.store(0, Relaxed);
            }
            slot.users.store(0, Relaxed);
        }
    }
}

// Inspect a borrowed descriptor. The host may already own this number.
fn fd_matches_map_id(fd: i32, id: i32) -> bool {
    core::mem::ManuallyDrop::new(Fd(fd))
        .info()
        .is_some_and(|info| info.id == id)
}

// Pin from before reading the handle through the last use of the fd.
// A destroy excludes new pins and leaves cleanup to the last caller.
const RETIRED: u32 = 1 << 31;
struct Pin(&'static Local);

impl Drop for Pin {
    fn drop(&mut self) {
        if self.0.users.fetch_sub(1, AcqRel) == RETIRED + 1 {
            self.0.reset();
        }
    }
}

impl Local {
    fn reset(&self) {
        let handle = self.handle.swap(0, Relaxed);
        if handle != 0 {
            self.clear(handle);
        }
        self.users.store(0, Release);
    }

    fn retire(&self) {
        if self.users.fetch_or(RETIRED, AcqRel) == 0 {
            self.reset();
        }
    }

    fn clear(&self, handle: u64) {
        let base = self.base.swap(null_mut(), Relaxed);
        if !base.is_null() {
            unsafe {
                munmap(base.cast(), self.len.load(Relaxed));
            }
        }

        let fd = (handle as u32 - 1) as i32;
        if fd_matches_map_id(fd, (handle >> 32) as i32) {
            drop(Fd(fd));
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
    // A different process may have recycled the shared slot without
    // running destroy here. Retire both the mapping and the descriptor.
    #[inline(always)]
    #[forbid(unsafe_code)]
    fn get_or_open(&self, id: i32, open: impl FnOnce() -> Result<Fd, i32>) -> Result<i32, i32> {
        let key = (id as u32 as u64) << 32;
        let cached = self.handle.load(SeqCst);
        if cached == BUSY {
            return Err(-EBUSY);
        }
        // A warm hit needs only the published id and fd. Validate before close.
        if cached != 0 && cached >> 32 == id as u32 as u64 {
            return Ok((cached as u32 - 1) as i32);
        }
        if self
            .handle
            .compare_exchange(cached, BUSY, SeqCst, Acquire)
            .is_err()
        {
            return Err(-EBUSY);
        }
        if cached != 0 {
            // Either a reader sees BUSY or its pin is visible here. Even
            // reuse of the same numeric fd cannot race a borrowed handle.
            if self.users.load(SeqCst) > 1 {
                self.handle.store(cached, Release);
                return Err(-EBUSY);
            }
            self.clear(cached);
        }
        let fd = open()
            .inspect_err(|_| self.handle.store(0, Release))?
            .take();
        self.handle.store(key | (fd as u64 + 1), Release);
        Ok(fd)
    }
}

#[forbid(unsafe_code)]
impl Map {
    fn lookup_slot(
        &self,
        size: u32,
        values: *mut u8,
        lookup: impl FnOnce(*mut u8) -> i32,
    ) -> Result<*mut u8, i32> {
        let n = match self.ty {
            PERCPU => stride(size) * self.cpus as usize,
            _ => size as usize,
        };
        let slots = self.slots as usize;
        let total = slots.saturating_mul(self.bytes);
        if n == 0 || n > self.bytes || total == 0 || total > isize::MAX as usize {
            return Err(-EINVAL);
        }
        // Keep the slab's provenance. Never borrow adjacent live slots mutably.
        let cur = self.next.fetch_add(1, Relaxed);
        let dst = values.wrapping_add(cur % slots * self.bytes);
        let rc = lookup(dst);
        if rc == 0 {
            return Ok(dst);
        }
        // Only reclaim if nobody advanced past the failed reservation.
        let _ = self
            .next
            .compare_exchange(cur.wrapping_add(1), cur, Relaxed, Relaxed);
        Err(rc)
    }

    fn retire(&self) {
        if let Some(l) = local_slot(self.slot) {
            l.retire();
        }
    }

    #[inline(always)]
    fn local(&self) -> Result<(Pin, i32), i32> {
        let l = local_slot(self.slot).ok_or(-ENOSPC)?;
        l.users
            .try_update(SeqCst, Acquire, |n| (n < RETIRED - 1).then_some(n + 1))
            .map_err(|_| -EBUSY)?;
        let pin = Pin(l);
        let fd = l.get_or_open(self.id, || {
            let fd = Fd::open(self.id)?;
            if self.ty == ARRAY {
                l.map_array(self, &fd);
            }
            Ok(fd)
        })?;
        Ok((pin, fd))
    }
}

pub(super) unsafe fn destroy(ty: i32, p: Ptr) {
    if ty == PERF {
        return perf::destroy(&*p.cast());
    }
    (*p.cast::<Map>()).retire();
}

enum Operation {
    Lookup,
    Update(Key, u64),
    Delete,
}

// A lookup returns the value address. Writes return only the status, including
// the original libbpf error. Keep the descriptor pinned through the last use.
#[inline(always)]
unsafe fn access(ty: i32, p: Ptr, k: Key, op: Operation) -> Result<*mut u8, i32> {
    use Operation::*;
    let index = || k.cast::<u32>().read_unaligned();
    if ty == PERF {
        if k.is_null() {
            return Err(-EINVAL);
        }
        let i = index();
        if i > i32::MAX as u32 || i >= (*p.cast::<perf::Perf>()).count {
            return Err(-EINVAL);
        }
        return Ok(p.cast());
    }
    let m = &*p.cast::<Map>();
    let values = p.cast::<Map>().wrapping_add(1).cast::<u8>();
    if m.ty == ARRAY && k.is_null() {
        return Err(-EINVAL);
    }
    let (pin, fd);
    let (base, size, count, step, mapped) = if m.ty == ARRAY && m.id <= 0 {
        (values, m.size, m.count, m.size as usize, None)
    } else {
        (pin, fd) = m.local()?;
        let l = pin.0;
        let (base, size) = match m.ty {
            ARRAY => (l.base.load(Relaxed), l.size.load(Relaxed)),
            _ => (null_mut(), m.size),
        };
        if base.is_null() {
            // The kernel validates keys first, including invalid non-null addresses.
            let rc = match op {
                Lookup => {
                    return m.lookup_slot(size, values, |dst| bpf_map_lookup_elem(fd, k, dst))
                }
                Update(v, flags) => bpf_map_update_elem(fd, k, v, flags),
                Delete => bpf_map_delete_elem(fd, k),
            };
            return if rc == 0 { Ok(null_mut()) } else { Err(rc) };
        }
        (base, size, l.count.load(Relaxed), stride(size), Some(l))
    };
    let i = index();
    if i >= count {
        return Err(-ENOENT);
    }
    let dst = base.add(i as usize * step);
    match op {
        Lookup => return Ok(dst),
        _ if mapped.is_some_and(|l| l.readonly.load(Relaxed)) => return Err(-EPERM),
        Update(v, _) => dst.copy_from(v, size as usize),
        Delete => dst.write_bytes(0, size as usize),
    }
    Ok(null_mut())
}

pub(super) unsafe fn lookup(ty: i32, p: Ptr, k: Key) -> *mut u8 {
    access(ty, p, k, Operation::Lookup).unwrap_or(null_mut())
}
pub(super) unsafe fn update(ty: i32, p: Ptr, k: Key, v: Key, f: u64) -> i64 {
    if v.is_null() && ty != PERF {
        return -i64::from(EINVAL);
    }
    access(ty, p, k, Operation::Update(v, f))
        .err()
        .map_or(0, i64::from)
}
pub(super) unsafe fn delete(ty: i32, p: Ptr, k: Key) -> i64 {
    access(ty, p, k, Operation::Delete)
        .err()
        .map_or(0, i64::from)
}
pub(super) unsafe fn next(ty: i32, p: Ptr, k: Key, out: *mut u8) -> i32 {
    let count = match ty {
        PERF => (*p.cast::<perf::Perf>()).count,
        ARRAY => (*p.cast::<Map>()).count,
        _ => {
            return match (*p.cast::<Map>()).local() {
                Ok((_pin, fd)) => bpf_map_get_next_key(fd, k, out),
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

#[forbid(unsafe_code)]
fn next_index(ty: i32, count: u32, key: Option<u32>) -> Result<u32, i32> {
    match key {
        Some(i) if i >= count && ty == PERF => Err(-EINVAL),
        Some(i) if i < count => (i + 1 < count).then_some(i + 1).ok_or(-ENOENT),
        _ => Ok(0),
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

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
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

    // Only BPF_MAP_CREATE and BPF_OBJ_GET_INFO_BY_FD use this fixed test prefix.
    fn bpf(cmd: i32, attr: [u64; 2]) -> i32 {
        extern "C" {
            fn syscall(number: i64, ...) -> i64;
        }
        let nr = match (std::env::consts::OS, std::env::consts::ARCH) {
            ("linux", "x86_64") => 321,
            ("linux", "aarch64" | "riscv64") => 280,
            _ => return -38, // ENOSYS
        };
        let rc = unsafe { syscall(nr, cmd, attr.as_ptr(), size_of::<[u64; 2]>()) };
        if rc < 0 {
            return -errno();
        }
        rc as i32
    }

    // Only the stand-in descriptors need synthetic metadata.
    #[export_name = "test_bpf_obj_get_info_by_fd"]
    extern "C" fn map_info(fd: i32, info: &mut Info, _: &mut u32) -> i32 {
        INFO_FD.set(Some(fd));
        let Ok(path) = std::fs::read_link(std::format!("/proc/self/fd/{fd}")) else {
            return -1;
        };
        info.size = VALUE_SIZE.get().0;
        info.id = match path.to_str() {
            Some("/dev/null") => 41,
            Some("/dev/zero") => 42,
            Some("/dev/full") => 43,
            _ => {
                // BPF_OBJ_GET_INFO_BY_FD
                let len = size_of::<Info>() as u64;
                return bpf(15, [fd as u64 | (len << 32), info as *mut Info as u64]);
            }
        };
        0
    }

    fn open(path: &str) -> Result<Fd, i32> {
        Ok(Fd(File::open(path).unwrap().into_raw_fd()))
    }

    // Exercise the hook without requiring permission to create kernel maps.
    #[export_name = "test_bpf_map_get_fd_by_id"]
    extern "C" fn open_by_id(id: i32) -> i32 {
        match id {
            41 => open("/dev/null").unwrap().take(),
            42 => open("/dev/zero").unwrap().take(),
            _ => -ENOENT,
        }
    }

    fn test_map(slot: u32) -> Map {
        Map {
            ty: HASH,
            bytes: 8,
            size: 4,
            count: 2,
            id: 41,
            cpus: 1,
            slot,
            slots: 256,
            next: AtomicUsize::new(0),
        }
    }

    #[export_name = "test_libbpf_num_possible_cpus"]
    extern "C" fn possible_cpus() -> i32 {
        4
    }

    // Echo the key via a kernel copy so a bad address produces a real EFAULT.
    #[export_name = "test_bpf_map_lookup_elem"]
    unsafe extern "C" fn lookup_elem(_: i32, key: Key, value: *mut u8) -> i32 {
        #[repr(C)]
        struct Iovec {
            base: Key,
            len: usize,
        }
        extern "C" {
            fn process_vm_readv(
                pid: i32,
                dst: &Iovec,
                n: usize,
                src: &Iovec,
                m: usize,
                flags: usize,
            ) -> isize;
        }
        let len = VALUE_SIZE.get().1;
        let dst = Iovec { base: value, len };
        let src = Iovec { base: key, len };
        if process_vm_readv(getpid(), &dst, 1, &src, 1, 0) == len as isize {
            0
        } else {
            -1
        }
    }

    extern "C" {
        fn fork() -> i32;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        fn _exit(status: i32) -> !;
    }

    fn child_succeeds(check: impl FnOnce() -> bool) {
        unsafe {
            let pid = fork();
            if pid == 0 {
                after_fork();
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
        let a = Attr {
            ty,
            value_size,
            max_ents: 1,
            kernel_bpf_map_id: 41,
            ..Attr::default()
        };
        VALUE_SIZE.set((value_size, width));
        unsafe {
            let len = size(a);
            let p = mmap(null_mut(), len, 3, 0x21, -1, 0); // MAP_SHARED | MAP_ANONYMOUS
            assert_ne!(p as isize, -1);
            init(slot, a, p);
            let m = &*p.cast::<Map>();
            assert_eq!(m.bytes, width);
            assert_eq!(len, size_of::<Map>() + width * m.slots as usize);
            drop(m.local().unwrap()); // Publish the descriptor before racing lookups.
            assert!(width.is_multiple_of(8));
            let map = AtomicPtr::new(p);
            run(m, &|key| {
                let dst = lookup(ty, map.load(Relaxed), key);
                let words = dst.cast::<AtomicU64>();
                (!words.is_null() && words.is_aligned())
                    .then(|| core::slice::from_raw_parts(words, width / 8))
            });
            destroy(ty, p);
            assert_eq!(munmap(p, len), 0);
        }
    }

    #[test]
    fn concurrent_nested_lookups_preserve_live_results() {
        with_map(14, HASH, 8, 8, |m, get| {
            assert_eq!(m.slots, 256);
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
            assert_eq!(m.next.load(Relaxed), 1);
            assert_eq!(live[0].load(Relaxed), key);
        });
    }

    #[test]
    fn wide_and_per_cpu_values_exceeding_64kib() {
        const WIDTH: usize = 96 * 1024;
        for (ty, size) in [(HASH, 96 * 1024), (PERCPU, 24 * 1024 - 1)] {
            with_map(16, ty, size, WIDTH, |m, get| {
                assert_eq!(m.slots, 16);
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
                assert_eq!(m.next.load(Relaxed), 1025);
            });
        }
    }

    #[test]
    fn fork_does_not_inherit_pins_from_other_threads() {
        let m = test_map(13);
        let (pin, fd) = m.local().unwrap();
        thread::spawn(move || {
            child_succeeds(|| {
                m.retire();
                m.local().is_ok()
            })
        })
        .join()
        .unwrap();
        assert!(fd_matches_map_id(fd, 41));
        assert_eq!(pin.0.users.load(Acquire), 1);
        pin.0.retire();
        drop(pin);
    }

    #[test]
    fn recycle_and_destroy_cannot_close_an_in_flight_fd() {
        let m = test_map(12);
        let (pin, fd) = m.local().unwrap();
        thread::spawn(move || {
            let next = Map { id: 42, ..m };
            assert_eq!(next.local().err(), Some(-EBUSY));
            next.retire();
            assert_eq!(next.local().err(), Some(-EBUSY));
        })
        .join()
        .unwrap();
        assert!(fd_matches_map_id(fd, 41));
        assert_eq!(INFO_FD.take(), Some(fd));
        drop(pin);
        assert_eq!(LOCAL[12].handle.load(Acquire), 0);
        assert_eq!(INFO_FD.take(), Some(fd));
    }

    #[test]
    fn warm_hit_skips_info_and_recycling_closes_the_old_fd() {
        // BPF_MAP_CREATE: one array element, four-byte key and eight-byte value.
        let map = match Fd::new(bpf(0, [2 | (4 << 32), 8 | (1 << 32)])) {
            Ok(fd) => fd,
            Err(-1 | -13 | -38) => open("/dev/zero").unwrap(), // EPERM, EACCES, ENOSYS
            Err(e) => panic!("map creation failed: {e}"),
        };
        let id = map.info().unwrap().id;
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
        let fd = slot.get_or_open(41, || open("/dev/null")).unwrap();
        let (mut reader, writer) = std::io::pipe().unwrap();
        // Atomically close the cached fd and reuse its exact number.
        let mut host = unsafe {
            assert_eq!(dup2(writer.as_raw_fd(), fd), fd);
            File::from_raw_fd(fd)
        };
        drop(writer);
        let new = slot.get_or_open(43, || open("/dev/full")).unwrap();
        assert_eq!(INFO_FD.take(), Some(fd));
        assert_ne!(new, fd);
        host.write_all(b"x").unwrap();
        let mut byte = [0];
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"x");
        slot.clear(slot.handle.swap(0, AcqRel));
    }

    #[test]
    fn concurrent_first_use_fails_open_until_publication() {
        let slot = &LOCAL[9];
        let published = slot
            .get_or_open(41, || {
                assert_eq!(slot.handle.load(Acquire), BUSY);
                let reader = thread::spawn(|| LOCAL[9].get_or_open(41, || Err(-ENOENT)));
                assert_eq!(reader.join().unwrap(), Err(-EBUSY));
                open("/dev/null")
            })
            .unwrap();
        assert_eq!(slot.get_or_open(41, || Err(-ENOENT)), Ok(published));
        slot.clear(slot.handle.swap(0, AcqRel));
    }
}
