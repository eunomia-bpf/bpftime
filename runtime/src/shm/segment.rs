// SPDX-License-Identifier: MIT
//! Segment-relative addresses only. Publish magic after every fixed field is ready.
use super::lock::ShmLock;
use crate::ffi::*;
use crate::sys::{align_up, load64, shm::*, store64};
use core::{
    ffi::c_char,
    ptr,
    sync::atomic::{Ordering::*, *},
};
// The table geometry alone cannot detect incompatible out-of-line payloads.
// Bump the seed for format changes that preserve sizes and alignments.
const MAGIC: u64 = {
    use core::alloc::Layout;
    let layouts = [
        Layout::new::<Header>(),
        Layout::new::<Handler>(),
        Layout::new::<Slab>(),
        Layout::new::<MapPlan>(),
        Layout::new::<crate::map::hash::Map>(),
        Layout::new::<crate::map::lpm_trie::Header>(),
        Layout::new::<crate::map::ringbuf::Claims>(),
        Layout::new::<PerfData>(),
        Layout::new::<AsyncRing>(),
        Layout::new::<AsyncSlot>(),
    ];
    let mut tag = 0x42504654494d4506_u64;
    let mut i = 0;
    while i < layouts.len() {
        tag = (tag ^ layouts[i].size() as u64).wrapping_mul(0x100000001b3);
        tag = (tag ^ layouts[i].align() as u64).wrapping_mul(0x100000001b3);
        i += 1;
    }
    tag
};
#[repr(C)]
pub(crate) struct Header {
    magic: AtomicU64,
    pub size: usize,
    first: usize,
    pub lock: ShmLock,
    pub epoch: AtomicU64,
    pub config: RuntimeConfig,
    pub log: LogRing,
    pub clients: [AtomicI32; 1024],
    pub servers: [AtomicI32; 1024],
    pub cpus: u32,
    // In the padding before page. Only a server creating the segment opts in.
    pub managed: AtomicBool,
    pub page: usize,
    pub vcpu: [ShmLock; 1024],
    pub names: [Spill; 32],
    pub count: usize,
    pub ring: usize,
    // Followed by count status words and count Handler entries.
}
#[repr(C)]
pub struct Spill {
    pub state: AtomicU32,
    pub name: core::cell::UnsafeCell<[u8; 2048]>,
}
static CREATED: AtomicBool = AtomicBool::new(false);
pub fn created() -> bool {
    CREATED.load(Acquire)
}
static DEVICE: AtomicU64 = AtomicU64::new(0);
static INODE: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "linux")]
pub fn unlink_current(name: &[u8]) -> bool {
    let (fd, _) = super::session::acquire(name, 3);
    return_if!(fd < 0, false);
    let info = unsafe { mapping_info(fd) };
    close(fd);
    info.is_some_and(|(_, dev, ino)| dev == DEVICE.load(Acquire) && ino == INODE.load(Acquire))
        && super::session::file(name, unlink) == 0
}
static LENGTH: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicPtr<u8> = AtomicPtr::new(ptr::null_mut());
pub fn base() -> *mut u8 {
    BASE.load(Acquire)
}
pub fn state_mapping() -> Option<(*mut u8, usize)> {
    let p = base();
    (!p.is_null()).then(|| (p, LENGTH.load(Acquire)))
}
// Only unsafe callers may retain a reference until session teardown.
pub unsafe fn header() -> Option<&'static Header> {
    base().cast::<Header>().as_ref()
}
pub(crate) fn with_mapped<T>(default: T, f: impl FnOnce(*mut u8, &Header) -> T) -> T {
    let p = base();
    unsafe { p.cast::<Header>().as_ref() }.map_or(default, |h| f(p, h))
}
pub unsafe fn table() -> &'static [AtomicU64] {
    header().map_or(&[], |h| {
        core::slice::from_raw_parts(base().add(size_of::<Header>()).cast(), h.count)
    })
}
#[forbid(unsafe_code)]
pub fn slot(fd: i32) -> *mut Handler {
    with_mapped(ptr::null_mut(), |base, h| {
        let start = size_of::<Header>() + h.count * size_of::<AtomicU64>();
        let handlers: *mut Handler = base.wrapping_add(start).cast();
        handlers.wrapping_add(fd as usize)
    })
}
#[forbid(unsafe_code)]
pub fn bounds(addr: u64, n: u64) -> bool {
    let (p, len) = some_or_return!(state_mapping(), false);
    let off = addr.wrapping_sub(p as u64);
    off <= len as u64 && n <= len as u64 - off
}
/// # Safety
/// Quiesce all session users before unmapping. No references or leases may
/// remain, and no thread may access the mapping or start a session during teardown.
pub unsafe fn close_session() {
    let p = BASE.swap(ptr::null_mut(), AcqRel);
    if !p.is_null() {
        munmap(p, LENGTH.load(Acquire));
    }
}
#[forbid(unsafe_code)]
fn layout(n: usize) -> usize {
    size_of::<Header>() + n * (size_of::<AtomicU64>() + size_of::<Handler>())
}
/// # Safety
/// Keep all other session users quiescent until startup completes, including
/// concurrent start or close calls. A non-null name must be a valid C string.
pub unsafe fn start(mode: i32, name: *const c_char, cfg: RuntimeConfig) -> Result<(), i32> {
    return_if!(mode == 2, Ok(()));
    if mode == 0 {
        bpftime_rs_shm_remove(name);
    }
    let access = match mode {
        1 => 2,
        3 => 1,
        _ => 0,
    };
    let (fd, created) = super::session::acquire(name_bytes(name), access);
    return_if!(fd < 0, Err(fd));
    let rollback = || {
        if created {
            bpftime_rs_shm_remove(name);
        }
        -crate::sys::EINVAL as i32
    };
    let mb = if created { cfg.shm_memory_size } else { 0 };
    let bytes = (mb as usize) << 20;
    // The mapper uses -2 for a short object, not a failed name lookup.
    let (p, len, dev, ino) = map(fd, bytes, size_of::<Header>() + 8, 3).map_err(|_| rollback())?;
    let h = p.cast::<Header>();
    let fail = || {
        munmap(p, len);
        Err(rollback())
    };
    extern "C" {
        fn getpagesize() -> i32;
    }
    let page = getpagesize() as usize;
    if created {
        let n = (cfg.max_fd_count + 1) & !1;
        let first = layout(n);
        return_if!(first + 8 > len || !(*h).lock.init(), fail());
        (*h).count = n;
        (*h).size = len;
        (*h).first = first;
        (*h).config = cfg;
        (*h).page = page;
        (*h).cpus = bpftime_possible_cpus() as u32;
        for v in (*h).vcpu.iter().take((*h).cpus as usize) {
            return_if!(!v.init(), fail());
        }
        store64(p.add(first).cast(), ((len - first) & !7) as u64);
    } else if (*h).magic.load(Acquire) != MAGIC
        || (*h).size != len
        || (*h).page != page
        || (*h).count > 1048576
        || (*h).count & 1 != 0
        || layout((*h).count) != (*h).first
        || (*h).first + 8 > len
        || (*h).cpus > 1024
    {
        return fail();
    }
    CREATED.store(created, Release);
    DEVICE.store(dev, Release);
    INODE.store(ino, Release);
    LENGTH.store(len, Release);
    BASE.store(p, Release);
    if created {
        let Some(offset) = init_async(&(*h).config, (*h).cpus) else {
            BASE.store(ptr::null_mut(), Release);
            return fail();
        };
        (*h).ring = offset;
        (*h).magic.store(MAGIC, Release);
    }
    bind_log_ring(&raw mut (*h).log);
    Ok(())
}
// Each span includes its length word. Merge free neighbours before splitting.
// Publish the tail before setting the busy bit so owner death leaves a chain.
pub fn allocate(bytes: usize, align: usize) -> Option<*mut u8> {
    let h = unsafe { header()? };
    let _guard = h.lock.acquire(true).ok()?;
    let base = base();
    let size = h.size;
    return_if!(
        bytes == 0 || bytes > size || !align.is_power_of_two() || align > size,
        None
    );
    // Only aligned span headers in the locked, validated chain are read.
    let word = |i| unsafe { &*base.add(i).cast::<AtomicU64>() };
    let mut i = h.first;
    while i + 8 <= size {
        let mut span = word(i).load(Acquire) as usize;
        return_if!(span < 8 || span & 6 != 0 || span & !1 > size - i, None);
        if span & 1 != 0 {
            i += span - 1;
            continue;
        }
        while i + span + 8 <= size {
            let next = word(i + span).load(Acquire) as usize;
            if next & 7 != 0 || next < 8 || next > size - i - span {
                break;
            }
            span += next;
        }
        word(i).store(span as u64, Release);
        let off = align_up(i + 16, align)?;
        if off <= i + span && bytes <= i + span - off {
            let used = align_up(off + bytes - i, 8)?;
            if used < span {
                word(i + used).store((span - used) as u64, Release);
            }
            word(i).store((used | 1) as u64, Release);
            let p = base.wrapping_add(off);
            unsafe {
                p.cast::<usize>().sub(1).write(i);
                p.write_bytes(0, bytes);
            }
            return Some(p);
        }
        i += span;
    }
    None
}
pub unsafe fn deallocate(p: *mut u8) {
    let Some(h) = header() else { return };
    let Ok(_guard) = h.lock.acquire(true) else {
        return;
    };
    let base = base();
    let off = p.addr().wrapping_sub(base.addr());
    return_if!(off < h.first + 16 || off >= h.size || off & 7 != 0);
    // The back pointer precedes the allocation, so read it through the mapping.
    let i = base.add(off - 8).cast::<usize>().read();
    return_if!(i < h.first || i > h.size - 8 || i & 7 != 0);
    let word = base.add(i).cast();
    store64(word, load64(word) & !1);
}
// The two words retain the relative-pointer layout of the native buffer.
// Publish the offset last, so a dead allocator never exposes a partial page.
/// # Safety
/// Keep the event and its shared segment live for the lifetime of the returned mapping.
pub unsafe fn perf_mapping(event: *mut PerfData, bytes: usize) -> Result<*mut u8, i64> {
    return_if!(event.is_null(), Err(-crate::sys::EINVAL));
    let page = (*event).pagesize;
    return_if!(page < 1056, Err(-crate::sys::EINVAL));
    let ready = AtomicBool::from_ptr(&raw mut (*event).ready);
    let guard = (!ready.load(Acquire))
        .then(|| (*event).write_lock.acquire(true))
        .transpose()
        .map_err(|_| -crate::sys::EBUSY)?;
    let m = &raw mut (*event).mapping;
    let offset = (*m).offset;
    let result = if offset != 1 {
        return_if!(bytes > (*m).len, Err(-crate::sys::EINVAL));
        base().wrapping_add(offset)
    } else {
        let capacity = bytes.saturating_sub(page);
        return_if!(
            !capacity.is_power_of_two() || bytes > isize::MAX as usize,
            Err(-crate::sys::EINVAL)
        );
        let p = allocate(bytes, page).ok_or(-crate::sys::ENOMEM)?;
        p.add(1040).cast::<u64>().write(page as u64);
        p.add(1048).cast::<u64>().write(capacity as u64);
        (*m).len = bytes;
        (*m).offset = p as usize - base() as usize;
        p
    };
    if guard.is_some() {
        ready.store(true, Release);
    }
    Ok(result)
}

// Prefer vacant slots. Only a locked slot marked executing by a dead
// collector may be reclaimed on the second pass. Queued work stays live.
pub fn claim(hint: &core::cell::Cell<u32>) -> Option<(i32, i32)> {
    let r = bpftime_async_ring();
    let s = unsafe { r.as_ref()? };
    return_if!(s.capacity == 0 || s.capacity > 512, None);
    if hint.get() == 0 {
        hint.set(s.prod_seed.fetch_add(1, Relaxed).wrapping_add(1));
    }
    let start = hint.replace(hint.get().wrapping_add(1));
    for reclaim in [false, true] {
        for i in 0..s.capacity {
            let idx = start.wrapping_add(i) & (s.capacity - 1);
            // Borrow only the lock and atomic flags, never a producer's payload.
            let (lock, ready, executing) = unsafe {
                let p = ring_slot(r, idx as i32);
                (&(*p).lock, &(*p).frame.ready, &(*p).frame.executing)
            };
            let abandoned = || reclaim && executing.load(Relaxed) != 0;
            if ready.load(Acquire) != 0 && !abandoned() || !bpftime_shm_lock_try_acquire(lock) {
                continue;
            }
            let lease = Some((idx as i32, s.real_ncpu.wrapping_add(idx) as i32));
            return_if!(ready.load(Acquire) == 0, lease);
            if abandoned() {
                executing.store(0, Relaxed);
                ready.store(0, Release);
                s.dead_skipped.fetch_add(1, Relaxed);
                return lease;
            }
            unsafe { lock.release() };
        }
    }
    None
}
