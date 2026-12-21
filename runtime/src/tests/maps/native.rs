// SPDX-License-Identifier: MIT
//! Integration cases that require the native fixtures from the unit-test build.
use super::*;
use std::sync::atomic::AtomicUsize;

#[link(name = "bpftime_map_replay", kind = "static")]
#[link(name = "stdc++")]
extern "C" {
    fn LLVMFuzzerTestOneInput(data: *const u8, n: usize) -> i32;
    fn bpftime_map_ops_fuzzer_last_value_buffer_size() -> usize;
}
#[link(name = "bpftime_kernel_user_map_impl", kind = "static")]
extern "C" {
    fn bpftime_ringbuf_get(
        registry: *mut u8,
        k: i32,
        ctx: *mut u8,
        make: extern "C" fn(*mut u8, *mut i32) -> *mut u8,
        release: extern "C" fn(*mut u8, *mut u8),
        err: *mut i32,
    ) -> *mut u8;
}
#[link(name = "bpf", kind = "static")]
#[link(name = "elf")]
#[link(name = "z")]
extern "C" {
    fn bpf_map_create(
        ty: i32,
        name: *const core::ffi::c_char,
        k: u32,
        v: u32,
        n: u32,
        opts: *const u8,
    ) -> i32;
    fn bpf_map_update_elem(fd: i32, k: &u32, v: &u32, flags: u64) -> i32;
    fn bpf_map_lookup_elem(fd: i32, k: &u32, v: &mut u32) -> i32;
}

#[test]
fn mmapable_array_uses_kernel_stride() {
    use std::os::fd::{FromRawFd, OwnedFd};
    in_shm(|| unsafe {
        // The extensible options prefix ends with map_flags at offset 28.
        let opts = [32u64, 0, 0, (1 << 10) << 32]; // BPF_F_MMAPABLE
        let fd = bpf_map_create(ARRAY, c"stride_array".as_ptr(), 4, 4, 8, ptr(&opts));
        if fd < 0 && matches!(*__errno_location(), 1 | 13 | 19 | 38) {
            std::eprintln!("privileged BPF map creation unavailable");
            return;
        }
        assert!(fd >= 0);
        let _owner = OwnedFd::from_raw_fd(fd);
        // BPF_OBJ_GET_INFO_BY_FD has the same leading type/id words for maps.
        let id = prog_id(fd).unwrap_or_else(|e| panic!("{e:?}")) as u32;
        create(
            FD,
            MapAttr {
                kernel_bpf_map_id: id,
                ..attr(KERNEL_USER_ARRAY, 4, 4, 8)
            },
        );
        let mut got = 0;
        for k in 0..8 {
            let w = 0x9e3779b1u32.wrapping_mul(k + 1);
            assert_eq!(bpf_map_update_elem(fd, &k, &w, 0), 0);
            assert_eq!(read::<u32>(bpftime_map_lookup_elem(FD, ptr(&k))), w);
            let u = 0x85ebca77u32 ^ (k * 0x01010101);
            assert_eq!(put(FD, &k, &u, ANY, true), 0);
            assert_eq!(bpf_map_lookup_elem(fd, &k, &mut got), 0);
            assert_eq!(got, u);
        }
        assert_eq!(bpftime_map_delete_elem(FD, ptr(&4)), 0);
        assert_eq!(bpf_map_lookup_elem(fd, &4, &mut got), 0);
        assert_eq!(got, 0);
        bpftime_close(FD);
    });
}

#[test]
fn cold_registry_converges_and_releases_losers() {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    static FREED: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn make(_: *mut u8, _: *mut i32) -> *mut u8 {
        MADE.fetch_add(1, Relaxed);
        std::boxed::Box::into_raw(std::boxed::Box::new(0))
    }
    extern "C" fn release(_: *mut u8, p: *mut u8) {
        FREED.fetch_add(1, Relaxed);
        drop(unsafe { std::boxed::Box::from_raw(p) });
    }
    extern "C" fn fail(_: *mut u8, err: *mut i32) -> *mut u8 {
        unsafe { *err = -ENOMEM as i32 };
        null_mut()
    }
    let get = |registry: &[AtomicUsize; 128], k, f, err| unsafe {
        bpftime_ringbuf_get(ptr(registry).cast_mut(), k, null_mut(), f, release, err)
    };
    let registry = [const { AtomicUsize::new(0) }; 128];
    let winner = AtomicUsize::new(0);
    parallel(16, |_| {
        for _ in 0..2000 {
            let p = get(&registry, 42, make, null_mut()) as usize;
            assert_ne!(p, 0);
            let prev = winner.swap(p, Relaxed);
            assert!(prev == 0 || prev == p);
        }
    });
    assert_eq!(MADE.load(Relaxed), FREED.load(Relaxed) + 1);
    release(null_mut(), winner.load(Relaxed) as _);
    let registry = [const { AtomicUsize::new(0) }; 128];
    let mut err = 0;
    unsafe { *__errno_location().cast_mut() = EAGAIN as i32 };
    for k in [0, -1] {
        assert!(get(&registry, k, make, &mut err).is_null());
        assert_eq!(err, -EPERM as i32);
    }
    assert!(get(&registry, 7, fail, &mut err).is_null());
    assert_eq!(err, -ENOMEM as i32);
    for k in [7].into_iter().chain(1001..1064) {
        assert!(!get(&registry, k, make, &mut err).is_null());
    }
    err = 0;
    unsafe { *__errno_location().cast_mut() = EAGAIN as i32 };
    assert!(get(&registry, 9999, make, &mut err).is_null());
    assert_eq!(err, -ENOMEM as i32);
    for p in registry.iter().skip(1).step_by(2) {
        assert_ne!(p.load(Relaxed), 0);
        release(null_mut(), p.load(Relaxed) as _)
    }
    assert_eq!(MADE.load(Relaxed), FREED.load(Relaxed));
}

#[test]
fn replay_map_operations() {
    in_shm(|| unsafe {
        for n in [0, 1, 4096] {
            let b = vec![0xff; n];
            assert_eq!(
                LLVMFuzzerTestOneInput(if n == 0 { null() } else { b.as_ptr() }, n),
                0
            );
        }
        // Shapes 0..4 are keyed, 5/6 are queue/stack. Bit 7 switches origin,
        // bits 4..5 select update flags, and the low bits select the operation.
        let replay = |header: [u8; 5], ops: &[(u8, u8, u8)]| {
            let [shape, k, v, _, _] = header;
            let key = match shape {
                1 | 3 => 4,
                5 | 6 => 0,
                _ => k as usize + 1,
            };
            let mut width = v as usize + 1;
            if matches!(shape, 2 | 3) {
                width = width.next_multiple_of(8) * bpftime_possible_cpus() as usize
            }
            let mut b = header.to_vec();
            for &(op, id, fill) in ops {
                b.push(op);
                if key > 0 {
                    b.push(id);
                    b.resize(b.len() + key - 1, 0)
                }
                if op & 7 == 0 {
                    b.resize(b.len() + width, fill)
                }
            }
            assert_eq!(LLVMFuzzerTestOneInput(b.as_ptr(), b.len()), 0);
            assert_eq!(bpftime_map_ops_fuzzer_last_value_buffer_size(), width);
        };
        for shape in 0..7 {
            if shape < 5 {
                for origin in [0, 128] {
                    let mut ops: Vec<_> = (0..6).map(|k| (origin, k, k)).collect();
                    ops.extend(
                        [(0x10, 1), (0x20, 9), (0x30, 1)].map(|(op, k)| (op | origin, k, 9)),
                    );
                    let reads = [(1, 1), (1, 9), (4, 0), (3, 0), (3, 3), (3, 200)];
                    let deletes = [(5, 2), (2, 1), (2, 1), (1, 1)];
                    ops.extend(
                        reads
                            .into_iter()
                            .chain(deletes)
                            .map(|(op, k)| (op | origin, k, 0)),
                    );
                    for flags in 0..3 {
                        replay([shape, 7, 15, 3, flags], &ops)
                    }
                }
            } else {
                let mut ops = vec![(1, 0, 0), (2, 0, 0)];
                ops.extend((1..=3).map(|v| (0, 0, v)));
                ops.extend([(0x20, 0, 4), (0x30, 0, 5)]);
                ops.extend([0x82, 3, 0x81, 1].map(|op| (op, 0, 0)));
                replay([shape, 0, 7, 1, 0], &ops);
            }
            let mut ops: Vec<_> = (0..70).map(|k| (0, k, 0xab)).collect();
            if shape < 5 {
                ops.extend([(129, 10, 0), (133, 10, 0), (3, 63, 0)])
            } else {
                ops.push((129, 0, 0))
            }
            replay([shape, 63, 255, 63, 0], &ops);
        }
    });
}
