// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::ffi::c_void;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};
use std::{fs::File, sync::Barrier, thread};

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
    Ok(unsafe { Fd::from_raw(File::open(path).unwrap().into_raw_fd()) }.unwrap())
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
    type Iov = [usize; 2];
    extern "C" {
        fn process_vm_readv(pid: i32, d: &Iov, n: usize, s: &Iov, m: usize, f: usize) -> isize;
    }
    let len = VALUE_SIZE.get().1;
    let dst = [value as usize, len];
    let rc = unsafe { process_vm_readv(getpid(), &dst, 1, &[key as usize, len], 1, 0) };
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
            BACKEND.after_fork();
            _exit(i32::from(!check()));
        }
        let mut status = 0;
        assert!(pid > 0 && waitpid(pid, &mut status, 0) == pid && status == 0);
    }
}

// Borrow live results only within the mapping. Shared words allow a slot
// to be reused without creating immutable references to its contents.
type Lookup<'a> = dyn Fn(Key) -> Option<&'a [AtomicU64]> + Sync + 'a;
fn with_map(
    fd: i32,
    ty: i32,
    value_size: u32,
    width: usize,
    run: impl for<'a> FnOnce(&'a Map, &'a Lookup<'a>),
) {
    let map_attr = attr(ty, value_size, 1);
    VALUE_SIZE.set((value_size, width));
    unsafe {
        let len = size(map_attr);
        let mapping = MappedRegion::map(0, len, 3, 0x21, -1).unwrap(); // MAP_SHARED | MAP_ANONYMOUS
        let ptr = mapping.as_ptr();
        assert_ne!(ptr as isize, -1);
        let mut give = |_| Some(core::slice::from_raw_parts_mut(ptr, len));
        assert_eq!(BACKEND.create(fd, &map_attr, &mut give), 0);
        let storage = core::slice::from_raw_parts(ptr.cast::<AtomicU8>(), len);
        let map_ref = &*ptr.cast::<Map>();
        assert_eq!(map_ref.width, width);
        assert_eq!(len, size_of::<Map>() + width * map_ref.copies as usize);
        drop(map_ref.local().unwrap()); // Publish the descriptor before racing lookups.
        assert!(width.is_multiple_of(8));
        let ref_view = MapRef { fd, ty, storage };
        run(map_ref, &|key| {
            let key_slice = (!key.is_null()).then(|| core::slice::from_raw_parts(key, 0));
            let slice = BACKEND.access(ref_view, key_slice, MapOp::Lookup).ok()?;
            let words = slice.as_ptr().cast::<AtomicU64>();
            (slice.len() >= width && words.is_aligned())
                .then(|| core::slice::from_raw_parts(words, width / 8))
        });
        BACKEND.destroy(ref_view);
    }
}

#[test]
fn dense_walk_restarts_only_for_array_keys_out_of_range() {
    let step = |ty, key: Option<u32>| {
        let (buf, mut out) = (key.map(u32::to_ne_bytes), [0u8; 4]);
        let res = next_idx(
            buf.as_ref().map(<[u8; 4]>::as_slice),
            3,
            ty == PERF,
            &mut out,
        );
        res.map(|_| u32::from_ne_bytes(out))
            .map_err(|code| code as i32)
    };
    for ty in [ARRAY, PERF] {
        assert_eq!(step(ty, None), Ok(0));
        assert_eq!(step(ty, Some(1)), Ok(2));
        assert_eq!(step(ty, Some(2)), Err(-ENOENT));
    }
    assert_eq!(step(ARRAY, Some(u32::MAX)), Ok(0));
    assert_eq!(step(PERF, Some(u32::MAX)), Err(-EINVAL));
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
        assert_eq!((m.cursor.load(Relaxed), live[0].load(Relaxed)), (1, key));
    });
}

#[test]
fn wide_and_per_cpu_values_exceeding_64kib() {
    const WIDTH: usize = 96 * 1024;
    for (ty, size) in [(HASH, 96 * 1024), (PERCPU, 24 * 1024 - 1)] {
        with_map(16, ty, size, WIDTH, |m, get| {
            assert_eq!(m.copies, 16);
            let [a, b] = [0x35u8, 0x87].map(|byte| get(std::vec![byte; WIDTH].as_ptr()).unwrap());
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
    assert_eq!((query(fd).unwrap()[1], INFO_FD.take()), (41, Some(fd)));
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
