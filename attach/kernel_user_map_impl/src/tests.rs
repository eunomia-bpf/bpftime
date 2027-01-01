// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::{cell::Cell, ffi::c_void};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};
use std::{fs::File, io::Read, io::Write, sync::Barrier, thread};

const HASH: i32 = 1001;
const DEVICES: [(i32, &str); 3] = [(41, "/dev/null"), (42, "/dev/zero"), (43, "/dev/full")];
const MEMFDS: [(u32, &str); 2] = [(44, "/memfd:kum_array1"), (45, "/memfd:kum_array2")];
type Iov = [usize; 2];
unsafe extern "C" {
    fn process_vm_readv(
        pid: i32,
        dst: &Iov,
        dst_cnt: usize,
        src: &Iov,
        src_cnt: usize,
        flags: usize,
    ) -> isize;
    fn fork() -> i32;
    fn waitpid(pid: i32, status: &mut i32, options: i32) -> i32;
    fn _exit(status: i32) -> !;
    fn dup2(old: i32, new: i32) -> i32;
}
std::thread_local! {
    static VALUE_SIZE: Cell<(u32, usize)> = const { Cell::new((8, 8)) };
    static INFO_FD: Cell<Option<i32>> = const { Cell::new(None) };
    static MMAP_FD: Cell<i32> = const { Cell::new(-1) };
}

// Only stand-ins need synthetic metadata. Kernel maps use the real query.
pub(crate) fn stand_in(fd: i32) -> Option<Info> {
    INFO_FD.set(Some(fd));
    let path = std::fs::read_link(std::format!("/proc/self/fd/{fd}")).ok()?;
    let text = path.to_string_lossy();
    if let Some((id, _)) = MEMFDS.into_iter().find(|(_, pfx)| text.starts_with(pfx)) {
        return Some([0, id, 4, 8, 4, 0]);
    }
    let (id, _) = DEVICES.into_iter().find(|dev| path.as_os_str() == dev.1)?;
    Some([0, id as u32, 0, VALUE_SIZE.get().0, 0, 0])
}
pub(crate) fn open(id: i32) -> Result<Fd, i32> {
    let fd = if matches!(id, 44 | 45) {
        let src = MMAP_FD.get();
        return_if!(src < 0, Err(-ENOENT));
        fcntl(src, 1030, 0) as i32 // F_DUPFD_CLOEXEC
    } else {
        let (_, path) = DEVICES.into_iter().find(|dev| dev.0 == id).ok_or(-ENOENT)?;
        File::open(path).expect("open").into_raw_fd()
    };
    unsafe { Fd::from_raw(fd) }.ok_or(fd)
}
fn attr(ty: i32, value_size: u32, max_ents: u32, kernel_bpf_map_id: u32) -> Attr {
    Attr {
        ty,
        value_size,
        max_ents,
        kernel_bpf_map_id,
        ..Attr::default()
    }
}
pub(crate) fn possible_cpus() -> i32 {
    4
}
// Echo the key via a kernel copy so a bad address produces a real EFAULT.
pub(crate) unsafe fn bpf_map_lookup_elem(_: i32, key: u64, dst: &[AtomicU8]) -> i32 {
    let len = VALUE_SIZE.get().1;
    return_if!(dst.len() < len, -EINVAL);
    let out = [dst.as_ptr() as usize, len];
    let rc = unsafe { process_vm_readv(getpid(), &out, 1, &[key as usize, len], 1, 0) };
    -i32::from(rc != len as isize)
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
type Lookup<'a> = dyn Fn(*const u8) -> Option<&'a [AtomicU64]> + Sync + 'a;
fn with_map(
    fd: i32,
    ty: i32,
    sz: u32,
    width: usize,
    run: impl for<'a> FnOnce(&'a Map, &'a Lookup<'a>),
) {
    let spec = attr(ty, sz, 1, 41);
    VALUE_SIZE.set((sz, width));
    unsafe {
        let len = size(spec);
        let mapping = MappedRegion::map(0, len, 3, 0x21, -1).expect("mmap"); // MAP_SHARED | MAP_ANONYMOUS
        let ptr = mapping.as_ptr();
        let mut give = |_| Some(core::slice::from_raw_parts_mut(ptr, len));
        assert_eq!(BACKEND.create(fd, &spec, &mut give), 0);
        let storage = from_raw_parts(ptr.cast::<AtomicU8>(), len);
        let state = &*ptr.cast::<Map>();
        assert_eq!(state.width, width);
        assert_eq!(len, size_of::<Map>() + width * state.copies as usize);
        drop(state.local().expect("pin")); // Publish the descriptor before racing lookups.
        assert!(width.is_multiple_of(8));
        let ref_view = MapRef { fd, ty, storage };
        run(state, &|key| {
            let key_slice = (!key.is_null()).then(|| from_raw_parts(key, 0));
            let slice = BACKEND.access(ref_view, key_slice, MapOp::Lookup).ok()?;
            let words = slice.as_ptr().cast::<AtomicU64>();
            (slice.len() >= width && words.is_aligned()).then(|| from_raw_parts(words, width / 8))
        });
        BACKEND.destroy(ref_view);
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

#[test]
fn concurrent_nested_lookups_preserve_live_results() {
    with_map(14, HASH, 8, 8, |state, get| {
        assert_eq!(state.copies, 256);
        let barrier = Barrier::new(16);
        thread::scope(|scope| {
            for id in 0..16u64 {
                let barrier = &barrier;
                scope.spawn(move || {
                    let mut intact = true;
                    for round in 0..128 {
                        let keys = [0, 1, 2].map(|off| (round * 16 + id) * 3 + off);
                        let got = keys.map(|item| get((&raw const item).cast()));
                        barrier.wait();
                        for (item, slot) in keys.iter().zip(got) {
                            // Distinct keys cannot all match if any two slots alias.
                            intact &= slot.is_some_and(|words| words[0].load(Relaxed) == *item);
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
    for (slot, ty) in [(15, HASH), (19, ARRAY)] {
        with_map(slot, ty, 8, 8, |state, get| {
            let key = 42u64;
            let live = get((&raw const key).cast()).expect("key");
            let bad = core::ptr::without_provenance::<c_void>(1);
            assert!((0..300).all(|_| get(bad.cast()).is_none() && errno() == EFAULT));
            assert_eq!(state.cursor.load(Relaxed), 1);
            assert_eq!(live[0].load(Relaxed), key);
        });
    }
}

#[test]
fn wide_and_per_cpu_values_exceeding_64kib() {
    const WIDTH: usize = 96 * 1024;
    for (ty, sz) in [(HASH, 96 * 1024), (PERCPU, 24 * 1024 - 1)] {
        with_map(16, ty, sz, WIDTH, |state, get| {
            assert_eq!(state.copies, 16);
            let [a, b] =
                [0x35u8, 0x87].map(|byte| get(std::vec![byte; WIDTH].as_ptr()).expect("v"));
            assert_eq!(b.as_ptr().addr() - a.as_ptr().addr(), WIDTH);
            for (slot, byte) in [(a, 0x35), (b, 0x87)] {
                let want = u64::from_ne_bytes([byte; 8]);
                assert!(slot.iter().all(|word| word.load(Relaxed) == want));
            }
        });
    }
}

#[test]
fn sustained_lookups_across_generations_and_fork() {
    for epoch in 0..2u64 {
        with_map(17, HASH, 8, 8, |state, get| {
            let read = |key: u64| get((&raw const key).cast());
            let mut parent = &[][..];
            for key in 0..1024 {
                parent = read(key).expect("read");
                assert_eq!(parent[0].load(Relaxed), key);
            }
            let same = |child: &[AtomicU64]| {
                !core::ptr::eq(child, parent) && child[0].load(Relaxed) == epoch
            };
            child_succeeds(|| read(epoch).is_some_and(same));
            assert_eq!(parent[0].load(Relaxed), 1023);
            assert_eq!(state.cursor.load(Relaxed), 1025);
        });
    }
}

#[test]
fn fork_does_not_inherit_pins_from_other_threads() {
    let state = map(13, attr(HASH, 4, 2, 41));
    let (pin, fd) = state.local().expect("pin");
    let in_child = move || {
        LOCAL[state.slot as usize].retire();
        state.local().is_ok()
    };
    let worker = thread::spawn(move || child_succeeds(in_child));
    worker.join().expect("join");
    let info = query(fd).expect("query")[1];
    assert_eq!((info, pin.0.users.load(Acquire)), (41, 1));
    pin.0.retire();
    drop(pin);
}

#[test]
fn recycle_and_destroy_cannot_close_an_in_flight_fd() {
    let state = map(12, attr(HASH, 4, 2, 41));
    let (pin, fd) = state.local().expect("pin");
    let check = move || {
        let next = Map { id: 42, ..state };
        assert_eq!(next.local().err(), Some(-EBUSY));
        LOCAL[next.slot as usize].retire();
        assert_eq!(next.local().err(), Some(-EBUSY));
    };
    thread::spawn(check).join().expect("join");
    assert_eq!((query(fd).expect("q")[1], INFO_FD.take()), (41, Some(fd)));
    drop(pin);
    assert_eq!(LOCAL[12].handle.load(Acquire), 0);
    assert_eq!(INFO_FD.take(), Some(fd));
}

#[test]
fn warm_hit_skips_info_and_recycling_closes_the_old_fd() {
    // BPF_MAP_CREATE: one array element, four-byte key and eight-byte value.
    let map = match unsafe { bpf_fd(0, &mut [pack(2, 4), pack(8, 1), 0, 0, 0, 0]) } {
        Ok(fd) => fd,
        Err(-1 | -13 | -38) => open(42).expect("open"), // EPERM, EACCES, ENOSYS
        Err(err) => panic!("map creation failed: {err}"),
    };
    let id = query(map.as_raw()).expect("query")[1] as i32;
    let slot = &LOCAL[7];
    let old = slot.get_or_open(id, || Ok(map)).expect("fd");
    let path = std::format!("/proc/self/fd/{old}");
    let before = std::fs::read_link(&path).expect("fd");
    assert_eq!(INFO_FD.take(), Some(old));
    assert_eq!(slot.get_or_open(id, || Err(-EBUSY)), Ok(old));
    assert_eq!(INFO_FD.take(), None);
    let next = id.wrapping_add(1);
    assert_eq!(slot.get_or_open(next, || Err(-ENOENT)), Err(-ENOENT));
    assert_eq!((INFO_FD.take(), slot.handle.load(Acquire)), (Some(old), 0));
    assert_ne!(std::fs::read_link(path).ok(), Some(before));
}

#[test]
fn recycled_slot_leaves_reused_host_pipe_open() {
    let slot = &LOCAL[8];
    let fd = slot.get_or_open(41, || open(41)).expect("open");
    let (mut reader, writer) = std::io::pipe().expect("pipe");
    // Atomically close the cached fd and reuse its exact number.
    assert_eq!(unsafe { dup2(writer.as_raw_fd(), fd) }, fd);
    let mut host = unsafe { File::from_raw_fd(fd) };
    drop(writer);
    let new = slot.get_or_open(43, || open(43)).expect("fd");
    assert_eq!((INFO_FD.take(), new != fd), (Some(fd), true));
    host.write_all(b"x").expect("write");
    let mut byte = [0];
    assert!(reader.read_exact(&mut byte).is_ok() && byte == *b"x");
    slot.retire();
}

#[test]
fn concurrent_first_use_fails_open_until_publication() {
    let slot = &LOCAL[9];
    let make = || {
        assert_eq!(
            slot.handle.load(Acquire),
            pack(u32::MAX, getpid().max(1) as u32)
        );
        let err = thread::spawn(|| LOCAL[9].get_or_open(41, || Err(-ENOENT))).join();
        assert_eq!(err.expect("join"), Err(-EBUSY));
        open(41)
    };
    let published = slot.get_or_open(41, make).expect("fd");
    assert_eq!(slot.get_or_open(41, || Err(-ENOENT)), Ok(published));
    slot.retire();
}

#[test]
fn mapped_array_lookup_pointer_survives_retire_and_slot_reuse() {
    let [v1, v2] = [0x1122_3344_5566_7788u64, 0x5566_7788_99aa_bbcc];
    let [b1, b2] = [(c"kum_array1", v1), (c"kum_array2", v2)].map(|(name, val)| {
        let fd = memfd_create(name, 1).expect("memfd"); // MFD_CLOEXEC
        assert_eq!(ftruncate(fd.as_raw(), 4096), 0);
        assert_eq!(pwrite(fd.as_raw(), &val.to_ne_bytes(), 0), 8);
        fd
    });
    let len = size(attr(ARRAY, 8, 4, 44));
    let shm = MappedRegion::writable(len).expect("mmap");
    let (ptr, key) = (shm.as_ptr(), 0u32.to_ne_bytes());
    let view = || MapRef {
        fd: 18,
        ty: ARRAY,
        storage: unsafe { from_raw_parts(ptr.cast(), len) },
    };
    let u64_at = |bytes: &[AtomicU8]| {
        u64::from_ne_bytes(core::array::from_fn(|idx| bytes[idx].load(Relaxed)))
    };
    let lookup = |fd, id| {
        MMAP_FD.set(fd);
        let mut give = |_| Some(unsafe { core::slice::from_raw_parts_mut(ptr, len) });
        assert_eq!(BACKEND.create(18, &attr(ARRAY, 8, 4, id), &mut give), 0);
        let res = BACKEND.access(view(), Some(&key), MapOp::Lookup);
        res.expect("lookup")
    };
    let s1 = lookup(b1.as_raw(), 44);
    assert_eq!(u64_at(s1), v1);
    // Hold an in-flight pin across concurrent retire(), then release and install a 2nd mapping.
    let hdr = header(view().storage).expect("header");
    let (pin, fd1) = hdr.local().expect("pin");
    thread::spawn(|| LOCAL[18].retire()).join().expect("join");
    assert_eq!(query(fd1).expect("query")[1], 44);
    drop(pin);
    assert_eq!(LOCAL[18].handle.load(Acquire), 0);
    let s2 = lookup(b2.as_raw(), 45);
    assert!(!core::ptr::eq(s1.as_ptr(), s2.as_ptr()) && u64_at(s2) == v2);
    BACKEND.destroy(view());
    // Both retired mappings stay live and write through to their distinct backing files.
    assert_eq!(u64_at(s1), v1);
    let check = |dst: &[AtomicU8], fd, want: u64| {
        for (byte, val) in dst.iter().zip(want.to_ne_bytes()) {
            byte.store(val, Relaxed);
        }
        let mut got = [0u8; 8];
        assert_eq!(read(fd, &mut got), 8);
        assert_eq!(u64::from_ne_bytes(got), want);
    };
    check(s1, b1.as_raw(), 0xdead_beef_cafe_babe);
    check(s2, b2.as_raw(), 0x0123_4567_89ab_cdef);
    MMAP_FD.set(-1);
}

#[test]
fn btf_load_attr_layout_is_accepted_or_permission_denied() {
    let before = errno();
    assert!(matches!(load_btf().err(), None | Some(-1 | -13 | -38)));
    assert_eq!(errno(), before);
}

#[test]
fn ring_slot_claim_converges_and_writes_user_ringbuf_records() {
    let table = [const { RingSlot::empty() }; 64];
    thread::scope(|scope| {
        let jobs = [(); 16].map(|_| {
            scope.spawn(|| {
                let first = RingSlot::claim(&table, 42).expect("slot") as *const RingSlot as usize;
                assert!((0..500).all(|_| {
                    RingSlot::claim(&table, 42).expect("slot") as *const RingSlot as usize == first
                }));
                first
            })
        });
        let addrs = jobs.map(|job| job.join().expect("join"));
        assert!(addrs.iter().all(|&addr| addr == addrs[0]));
    });
    assert_eq!(RingSlot::claim(&table, 0).err(), Some(-EPERM as i32));
    assert_eq!(RingSlot::claim(&table, -1).err(), Some(-EPERM as i32));
    assert!((1001..1064).all(|id| RingSlot::claim(&table, id).is_ok()));
    assert_eq!(RingSlot::claim(&table, 9999).err(), Some(-ENOMEM));
    // Verify user_ringbuf record header, length prefix, payload, and ENOSPC backpressure.
    let (mut cons, mut prod) = ([0u64; 1], std::vec![0u8; 4096 + 128]);
    let slot = RingSlot::empty();
    slot.meta[0].store(cons.as_mut_ptr() as usize, Relaxed);
    slot.meta[1].store(prod.as_mut_ptr() as usize, Relaxed);
    slot.meta[2].store(4096, Relaxed);
    slot.meta[3].store(63, Relaxed);
    assert_eq!(slot.write_record(b"hello"), Ok(()));
    assert_eq!(u64::from_ne_bytes(prod[..8].try_into().expect("u64")), 24);
    assert!(u32::from_ne_bytes(prod[4096..4100].try_into().expect("u32")) == 13);
    assert!(u64::from_ne_bytes(prod[4104..4112].try_into().expect("u64")) == 5);
    assert_eq!(&prod[4112..4117], b"hello");
    assert_eq!(slot.write_record(&[0u8; 40]), Err(-ENOSPC));
}
