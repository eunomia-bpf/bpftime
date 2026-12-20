// SPDX-License-Identifier: MIT
//! Layout 1. The caller supplies the size of the native header including its
//! recovering mutex, and holds that mutex for allocation, free and publication.
use crate::ffi::{
    bpftime_strncmp, host_errno, SegmentInit, ShmAllocation as Allocation, ShmMapping,
};
use crate::sys::{align_up, load64, shm::*, store64, EEXIST, EINVAL};
use core::{
    cell::UnsafeCell,
    ffi::{c_char, CStr},
    mem::size_of,
    ptr,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering::*},
};

const MAGIC: u64 = 0x42504654494d4501;
#[repr(C)]
struct Header {
    magic: AtomicU64,
    size: usize,
    available: AtomicUsize,
}
#[repr(C)]
struct Root {
    offset: AtomicUsize,
    name: UnsafeCell<[u8; 64]>,
}
type Roots = [Root; 16];

unsafe fn posix_name(name: *const c_char, buf: &mut [u8; 257]) -> Option<*const u8> {
    if name.is_null() || *name == 0 {
        return None;
    }
    if *name == b'/' as c_char {
        return Some(name.cast());
    }
    buf[0] = b'/';
    for (i, byte) in buf[1..].iter_mut().enumerate() {
        *byte = *name.add(i) as u8;
        if *byte == 0 {
            return Some(buf.as_ptr());
        }
    }
    None
}

pub unsafe fn remove(name: *const c_char) -> bool {
    let mut buf = [0; 257];
    posix_name(name, &mut buf).is_some_and(|n| shm_unlink(n) == 0)
}

pub unsafe fn exists(name: *const c_char) -> bool {
    let mut buf = [0; 257];
    let Some(n) = posix_name(name, &mut buf) else {
        return false;
    };
    let fd = shm_open(n, CLOEXEC, 0u32);
    if fd < 0 {
        return false;
    }
    close(fd);
    true
}

// Positive errno denotes shm_open failure. Distinguish unavailable (-1)
// from incompatible (-2) mappings for the compatibility constructor.
pub unsafe fn open(
    m: &mut ShmMapping,
    mode: i32,
    name: *const c_char,
    bytes: usize,
    head: usize,
    init: SegmentInit,
) -> i32 {
    let mut buf = [0; 257];
    let Some(n) = posix_name(name, &mut buf) else {
        return EINVAL as i32;
    };
    const CREATE_ONLY: i32 = 0;
    const OPEN_OR_CREATE: i32 = 1;
    const READ_ONLY: i32 = 3;
    m.readonly = mode == READ_ONLY;
    let first = head + size_of::<Roots>();
    let min = first + 8;
    let mut fd = -1;
    if matches!(mode, CREATE_ONLY | OPEN_OR_CREATE) {
        fd = shm_open(n, CREATE, 0o600u32);
        if fd < 0 {
            let err = host_errno();
            if mode != OPEN_OR_CREATE || err != EEXIST as i32 {
                return err;
            }
        }
    }
    if fd < 0 {
        fd = shm_open(n, CLOEXEC | if m.readonly { 0 } else { 2 }, 0u32);
        if fd < 0 {
            return host_errno();
        }
        match map(fd, 0, min, if m.readonly { 1 } else { 3 }) {
            Ok((base, len)) => {
                let h = base.cast::<Header>();
                if (*h).magic.load(Acquire) == MAGIC && (*h).size == len {
                    m.base = base;
                    m.len = len;
                    m.owner = false;
                    return 0;
                }
                munmap(base, len);
            }
            Err(-2) => {}
            Err(err) => return err,
        }
        // An existing name may still be owned by a live creator or client.
        // Return incompatibility without unlinking or replacing it.
        return -2;
    }
    let Ok((base, len)) = map(fd, bytes, min, 3) else {
        shm_unlink(n);
        return -1;
    };
    let h = base.cast::<Header>();
    init(base);
    let space = (len - first) & !7;
    (*h).size = len;
    (*h).available.store(space, Relaxed);
    store64(base.add(first).cast(), space as u64);
    (*h).magic.store(MAGIC, Release);
    m.base = base;
    m.len = len;
    m.owner = true;
    0
}

// Each span includes its length word. Merge free neighbours before splitting.
// Publish the tail before setting the busy bit so owner death leaves a chain.
pub unsafe fn allocate(base: *mut u8, head: usize, bytes: usize, align: usize) -> Option<*mut u8> {
    let h = &*base.cast::<Header>();
    let size = h.size;
    if bytes == 0 || bytes > size || !align.is_power_of_two() || align > size {
        return None;
    }
    let mut i = head + size_of::<Roots>();
    while i + 8 <= size {
        let word = base.add(i).cast::<u64>();
        let mut span = load64(word) as usize;
        if span < 8 || span & 6 != 0 || span & !1 > size - i {
            return None;
        }
        if span & 1 != 0 {
            i += span - 1;
            continue;
        }
        while i + span + 8 <= size {
            let next = load64(base.add(i + span).cast()) as usize;
            if next & 7 != 0 || next < 8 || next > size - i - span {
                break;
            }
            span += next;
        }
        store64(word, span as u64);
        let start = i + 8 + size_of::<Allocation>();
        let off = align_up((base as usize).checked_add(start)?, align)? - base as usize;
        if off <= i + span && bytes <= i + span - off {
            let used = align_up(off + bytes - i, 8)?;
            if used > h.available.load(Relaxed) {
                return None;
            }
            if used < span {
                store64(base.add(i + used).cast(), (span - used) as u64);
            }
            store64(word, (used | 1) as u64);
            h.available.fetch_sub(used, Relaxed);
            let p = base.add(off);
            p.cast::<Allocation>().sub(1).write(Allocation {
                start: i,
                count: 0,
                slot: 0,
            });
            return Some(p);
        }
        i += span;
    }
    None
}

unsafe fn roots<'a>(base: *mut u8, head: usize) -> &'a Roots {
    &*base.add(head).cast()
}

pub unsafe fn deallocate(base: *mut u8, head: usize, p: *mut u8) {
    let h = &*base.cast::<Header>();
    let roots = roots(base, head);
    let a = &*p.cast::<Allocation>().sub(1);
    let i = a.start;
    if a.slot > roots.len() || i < head + size_of::<Roots>() || i > h.size - 8 || i & 7 != 0 {
        return;
    }
    let word = base.add(i).cast::<u64>();
    let span = (load64(word) as usize).wrapping_sub(1);
    if span & 7 != 0 || span < 8 || span > h.size - i || h.available.load(Relaxed) > h.size - span {
        return;
    }
    if let Some(r) = roots.get(a.slot.wrapping_sub(1)) {
        r.offset.store(0, Release);
    }
    store64(word, span as u64);
    h.available.fetch_add(span, Relaxed);
}

// Readers acquire the offset before comparing the name. The session quiesces
// readers before removal, so a live slot's name and element count are stable.
impl Root {
    unsafe fn matches(&self, name: *const c_char) -> bool {
        bpftime_strncmp(self.name.get().cast(), 64, name.cast()) == 0
    }
}

pub unsafe fn publish(base: *mut u8, head: usize, name: *const c_char, p: *mut u8) -> i32 {
    let len = CStr::from_ptr(name).to_bytes_with_nul().len();
    if len > 64 {
        return -1;
    }
    let mut free = None;
    for (i, r) in roots(base, head).iter().enumerate() {
        if r.offset.load(Acquire) == 0 {
            free = Some((i, r));
        } else if r.matches(name) {
            return 0;
        }
    }
    let Some((i, r)) = free else {
        return -1;
    };
    ptr::copy_nonoverlapping(name, r.name.get().cast(), len);
    (*p.cast::<Allocation>().sub(1)).slot = i + 1;
    r.offset.store(p as usize - base as usize, Release);
    1
}

pub unsafe fn count(base: *mut u8, head: usize) -> usize {
    if base.is_null() {
        return 0;
    }
    roots(base, head)
        .iter()
        .filter(|r| r.offset.load(Acquire) != 0)
        .count()
}

pub unsafe fn find_root(
    m: &ShmMapping,
    head: usize,
    name: *const c_char,
    size: usize,
    align: usize,
) -> Option<*mut u8> {
    if m.base.is_null() || name.is_null() || size == 0 || !align.is_power_of_two() {
        return None;
    }
    for r in roots(m.base, head) {
        let off = r.offset.load(Acquire);
        if off >= head + size_of::<Roots>() + size_of::<Allocation>()
            && off <= m.len
            && (m.base as usize)
                .checked_add(off)
                .is_some_and(|addr| addr & (align.max(8) - 1) == 0)
            && size <= m.len - off
            && r.matches(name)
        {
            let p = m.base.add(off);
            let count = (*p.cast::<Allocation>().sub(1)).count;
            if count > 0 && count <= (m.len - off) / size {
                return Some(p);
            }
        }
    }
    None
}

#[test]
fn root_alignment_depends_on_the_mapping_address() {
    #[repr(align(64))]
    struct Storage([u8; 2048]);
    let name = c"root".as_ptr();
    let head = size_of::<Header>();
    for (off, valid) in [(1280, false), (1280 - 8, true)] {
        let mut storage = Storage([0; 2048]);
        unsafe {
            let base = storage.0.as_mut_ptr().add(8);
            let m = ShmMapping {
                base,
                len: 2048 - 8,
                owner: true,
                readonly: false,
            };
            let p = base.add(off);
            (*p.cast::<Allocation>().sub(1)).count = 1;
            assert_eq!(publish(base, head, name, p), 1);
            assert_eq!(find_root(&m, head, name, 64, 64), valid.then_some(p));
        }
    }
}
