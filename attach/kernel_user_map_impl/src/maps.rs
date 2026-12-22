// SPDX-License-Identifier: MIT
use super::*;
use bpftime_runtime::*;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize};

const EBUSY: i32 = 16;
const ENOSPC: i32 = 28;
const BPF_F_RDONLY_PROG: u32 = 1 << 7;

extern "C" {
    #[cfg_attr(test, link_name = "test_libbpf_num_possible_cpus")]
    fn libbpf_num_possible_cpus() -> i32;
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
fn stride(size: u32) -> usize {
    (size as usize + 7) & !7
}
unsafe fn cpus(ty: i32) -> i32 {
    if ty != PERCPU {
        return 1;
    }
    let n = libbpf_num_possible_cpus();
    if n > 0 {
        n
    } else {
        bpftime_possible_cpus().max(1)
    }
}
// Local arrays store dense elements. Kernel lookups rotate through aligned
// copies, targeting 256 KiB while retaining at least 16 full-width values.
#[forbid(unsafe_code)]
fn layout(a: Attr, cpus: usize) -> (usize, usize) {
    if a.ty == ARRAY && (a.kernel_bpf_map_id as i32) <= 0 {
        return (a.value_size as usize * a.max_ents as usize, 0);
    }
    let width = stride(a.value_size).saturating_mul(cpus);
    let slots = (256 * 1024 / width.max(1)).clamp(16, 256);
    (width, slots)
}

pub(super) unsafe fn size(a: Attr) -> usize {
    if a.ty == PERF {
        return size_of::<perf::Perf>();
    }
    let (width, slots) = layout(a, cpus(a.ty) as usize);
    size_of::<Map>().saturating_add(width.saturating_mul(slots.max(1)))
}
pub(super) unsafe fn init(slot: i32, a: Attr, p: Ptr) {
    let slot = slot as u32;
    if a.ty == PERF {
        return perf::init(slot, a.kernel_bpf_map_id as i32, p);
    }
    let cpus = cpus(a.ty);
    let (bytes, slots) = layout(a, cpus as usize);
    let mut m = Map {
        ty: a.ty,
        bytes,
        size: a.value_size,
        count: a.max_ents,
        id: a.kernel_bpf_map_id as i32,
        cpus,
        slot,
        slots: slots as u32,
        next: AtomicUsize::new(0),
    };
    if (a.kernel_bpf_map_id as i32) > 0 && (a.ty != ARRAY || a.value_size == 0 || a.max_ents == 0) {
        if let Some(info) = Fd::open(a.kernel_bpf_map_id as i32)
            .ok()
            .and_then(|fd| fd.info())
        {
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

impl Map {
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
    if let Some(l) = local_slot((*p.cast::<Map>()).slot) {
        l.retire();
    }
}

enum Target {
    Memory(*mut u8, usize, Option<Pin>),
    Kernel(Pin, i32, usize),
}
#[inline(always)]
unsafe fn target(m: &Map, p: Ptr, k: Key, writing: bool) -> Result<Target, i32> {
    if m.ty != ARRAY {
        let bytes = if m.ty == PERCPU {
            stride(m.size) * m.cpus as usize
        } else {
            m.size as usize
        };
        let (pin, fd) = m.local()?;
        return Ok(Target::Kernel(pin, fd, bytes));
    }
    if k.is_null() {
        return Err(-EINVAL);
    }
    let (base, size, step, pin, i) = if m.id <= 0 {
        let i = k.cast::<u32>().read_unaligned();
        if i >= m.count {
            return Err(-ENOENT);
        }
        (
            p.cast::<Map>().add(1).cast(),
            m.size,
            m.size as usize,
            None,
            i,
        )
    } else {
        let (pin, fd) = m.local()?;
        let l = pin.0;
        let base = l.base.load(Relaxed);
        let size = l.size.load(Relaxed);
        if base.is_null() {
            return Ok(Target::Kernel(pin, fd, size as usize));
        }
        let i = k.cast::<u32>().read_unaligned();
        if i >= l.count.load(Relaxed) {
            return Err(-ENOENT);
        }
        if writing && l.readonly.load(Relaxed) {
            return Err(-EPERM);
        }
        (base, size, stride(size), Some(pin), i)
    };
    Ok(Target::Memory(
        base.add(i as usize * step),
        size as usize,
        pin,
    ))
}

// A result lives until the ring wraps back to its slot. The cursor and
// values share the map allocation across threads and processes.
unsafe fn kernel_lookup(m: &Map, p: Ptr, fd: i32, k: Key) -> *mut u8 {
    let count = m.slots as usize;
    let Some(total) = count.checked_mul(m.bytes) else {
        return null_mut();
    };
    if total == 0 || total > isize::MAX as usize {
        return null_mut();
    }
    // Other slots may still be in use. Never borrow the whole ring mutably.
    let values =
        core::slice::from_raw_parts(p.cast::<Map>().add(1).cast::<UnsafeCell<u8>>(), total);
    let cur = m.next.fetch_add(1, Relaxed);
    let idx = cur % count;
    let dst = values[idx * m.bytes..][..m.bytes]
        .as_ptr()
        .cast_mut()
        .cast::<u8>();
    if bpf_map_lookup_elem(fd, k, dst) != 0 {
        // Reclaim a failed reservation only if nobody advanced past it.
        let _ = m
            .next
            .compare_exchange(cur.wrapping_add(1), cur, Relaxed, Relaxed);
        return null_mut();
    }
    dst
}

pub(super) unsafe fn lookup(ty: i32, p: Ptr, k: Key) -> *mut u8 {
    if ty == PERF {
        return if (*p.cast::<perf::Perf>()).valid(k) {
            p.cast()
        } else {
            null_mut()
        };
    }
    let m = &*p.cast::<Map>();
    match target(m, p, k, false) {
        Ok(Target::Memory(dst, _, _pin)) => dst,
        Ok(Target::Kernel(_pin, fd, n)) if n != 0 && n <= m.bytes => kernel_lookup(m, p, fd, k),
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
        Ok(Target::Kernel(_pin, fd, _)) => match value {
            Some(v) => bpf_map_update_elem(fd, k, v, flags),
            None => bpf_map_delete_elem(fd, k),
        },
        Ok(Target::Memory(dst, n, _pin)) => {
            match value {
                Some(v) => dst.copy_from(v, n),
                None => dst.write_bytes(0, n),
            }
            0
        }
    }
}
pub(super) unsafe fn update(ty: i32, p: Ptr, k: Key, v: Key, f: u64) -> i64 {
    if v.is_null() && ty != PERF {
        return -i64::from(EINVAL);
    }
    write(ty, p, k, Some(v), f).into()
}
pub(super) unsafe fn delete(ty: i32, p: Ptr, k: Key) -> i64 {
    write(ty, p, k, None, 0).into()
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

    // Keep tests independent of a system libbpf installation.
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
            return -std::io::Error::last_os_error().raw_os_error().unwrap();
        }
        rc as i32
    }

    // Only the stand-in descriptors need synthetic metadata.
    #[export_name = "test_bpf_obj_get_info_by_fd"]
    unsafe extern "C" fn map_info(fd: i32, info: *mut Info, _: *mut u32) -> i32 {
        INFO_FD.set(Some(fd));
        let Ok(path) = std::fs::read_link(std::format!("/proc/self/fd/{fd}")) else {
            return -1;
        };
        (*info).size = VALUE_SIZE.get().0;
        (*info).id = match path.to_str() {
            Some("/dev/null") => 41,
            Some("/dev/zero") => 42,
            Some("/dev/full") => 43,
            _ => {
                // BPF_OBJ_GET_INFO_BY_FD
                let len = size_of::<Info>() as u64;
                return bpf(15, [fd as u64 | (len << 32), info as u64]);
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
            fn getpid() -> i32;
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

    // Use the real size/init hooks and share the backing store across fork.
    fn with_map(slot: i32, ty: i32, value_size: u32, width: usize, run: impl FnOnce(Ptr)) {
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
            run(p);
            destroy(ty, p);
            assert_eq!(munmap(p, len), 0);
        }
    }

    #[test]
    fn concurrent_nested_lookups_preserve_live_results() {
        with_map(14, HASH, 8, 8, |p| {
            assert_eq!(unsafe { (*p.cast::<Map>()).slots }, 256);
            let map = AtomicPtr::new(p);
            let barrier = Barrier::new(16);
            thread::scope(|scope| {
                for id in 0..16u64 {
                    let (map, barrier) = (&map, &barrier);
                    scope.spawn(move || unsafe {
                        let p = map.load(Relaxed);
                        let mut intact = true;
                        for round in 0..128 {
                            let key = (round * 16 + id) * 3;
                            let keys = [key, key + 1, key + 2];
                            let results = keys
                                .each_ref()
                                .map(|k| lookup(HASH, p, (k as *const u64).cast()));
                            barrier.wait();
                            for (i, &ptr) in results.iter().enumerate() {
                                intact &= !ptr.is_null()
                                    && !results[..i].contains(&ptr)
                                    && ptr.cast::<u64>().read() == keys[i];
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
        with_map(15, HASH, 8, 8, |p| unsafe {
            let key = 42u64;
            let live = lookup(HASH, p, (&raw const key).cast());
            assert!(!live.is_null());
            let bad = core::ptr::without_provenance::<c_void>(1);
            for _ in 0..300 {
                assert!(lookup(HASH, p, bad.cast()).is_null());
                assert_eq!(*__errno_location(), EFAULT);
            }
            assert_eq!((*p.cast::<Map>()).next.load(Relaxed), 1);
            assert_eq!(live.cast::<u64>().read(), key);
        });
    }

    #[test]
    fn wide_and_per_cpu_values_exceeding_64kib() {
        const WIDTH: usize = 96 * 1024;
        for (ty, size) in [(HASH, 96 * 1024), (PERCPU, 24 * 1024 - 1)] {
            with_map(16, ty, size, WIDTH, |p| unsafe {
                assert_eq!((*p.cast::<Map>()).slots, 16);
                let first = std::vec![0x35; WIDTH];
                let second = std::vec![0x87; WIDTH];
                let a = lookup(ty, p, first.as_ptr());
                let b = lookup(ty, p, second.as_ptr());
                assert!(!a.is_null() && !b.is_null());
                assert!(a.cast::<u64>().is_aligned());
                assert_eq!(b.addr() - a.addr(), WIDTH);
                assert_eq!(core::slice::from_raw_parts(a, WIDTH), first);
                assert_eq!(core::slice::from_raw_parts(b, WIDTH), second);
            });
        }
    }

    #[test]
    fn sustained_lookups_across_generations_and_fork() {
        for generation in 0..2u64 {
            with_map(17, HASH, 8, 8, |p| unsafe {
                let mut parent = null_mut();
                for key in 0..1024u64 {
                    parent = lookup(HASH, p, (&raw const key).cast());
                    assert!(!parent.is_null());
                    assert_eq!(parent.cast::<u64>().read(), key);
                }
                assert!(!parent.is_null());
                let pid = fork();
                if pid == 0 {
                    after_fork();
                    let child = lookup(HASH, p, (&raw const generation).cast());
                    let ok = !child.is_null()
                        && child != parent
                        && child.cast::<u64>().read() == generation;
                    _exit(i32::from(!ok));
                }
                assert!(pid > 0);
                let mut status = 0;
                assert_eq!(waitpid(pid, &mut status, 0), pid);
                assert_eq!(status, 0);
                assert_eq!(parent.cast::<u64>().read(), 1023);
                assert_eq!((*p.cast::<Map>()).next.load(Relaxed), 1025);
            });
        }
    }

    #[test]
    fn fork_does_not_inherit_pins_from_other_threads() {
        let mut m = test_map(13);
        let (pin, fd) = m.local().unwrap();
        thread::spawn(move || unsafe {
            let pid = fork();
            if pid == 0 {
                after_fork();
                destroy(m.ty, (&raw mut m).cast());
                _exit(i32::from(m.local().is_err()));
            }
            assert!(pid > 0);
            let mut status = 0;
            assert_eq!(waitpid(pid, &mut status, 0), pid);
            assert_eq!(status, 0);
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
            let mut next = Map { id: 42, ..m };
            assert_eq!(next.local().err(), Some(-EBUSY));
            unsafe { destroy(next.ty, (&raw mut next).cast()) };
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
        assert_eq!(unsafe { dup2(writer.as_raw_fd(), fd) }, fd);
        drop(writer);
        let mut host = unsafe { File::from_raw_fd(fd) };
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
