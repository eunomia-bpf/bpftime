// SPDX-License-Identifier: MIT
//! Integration cases that require the native fixtures from the unit-test build.
use super::*;

#[link(name = "bpftime_map_replay", kind = "static")]
#[link(name = "stdc++")]
extern "C" {
    fn LLVMFuzzerTestOneInput(data: *const u8, n: usize) -> i32;
    fn bpftime_map_ops_fuzzer_last_value_buffer_size() -> usize;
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

#[test]
fn preempted_scratch_and_helper_bounds() {
    static ACTIVE: AtomicU32 = AtomicU32::new(0);
    static OVERLAP: AtomicBool = AtomicBool::new(false);
    unsafe extern "C" fn scratch(token: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        let p = lookup(FD, &0, false).cast::<AtomicU64>();
        if p.is_null() {
            return 0;
        }
        if ACTIVE.fetch_add(1, Relaxed) > 0 {
            OVERLAP.store(true, Relaxed);
        }
        let words = core::slice::from_raw_parts(p, 64);
        for (i, w) in words.iter().enumerate() {
            w.store(token ^ i as u64, Relaxed);
        }
        thread::sleep(Duration::from_millis(5));
        let ok = words
            .iter()
            .enumerate()
            .all(|(i, w)| w.load(Relaxed) == token ^ i as u64);
        ACTIVE.fetch_sub(1, Relaxed);
        token * u64::from(ok)
    }
    in_shm(|| unsafe {
        create(FD, attr(PERCPU_ARRAY, 4, 512, 1));
        let cpu = bpftime_get_current_cpu();
        let workers = bpftime_possible_cpus().min(4) as u32;
        let mut code = [0x1161u64, 502 << 32 | 0x85, 0x95];
        let mut p: ProgState = core::mem::zeroed();
        p.data = code.as_mut_ptr().cast();
        p.count = code.len();
        p.name = c"scratch".as_ptr();
        let vm = (*bpftime_config()).vm_name.as_ptr();
        bpftime_rs_prog_init(&mut p, vm);
        let mut register =
            |id| bpftime_rs_register(&mut p, id, c"scratch".as_ptr(), scratch as Ptr);
        assert_eq!(register(1024), -EINVAL as i32);
        assert_eq!(register(502), 0);
        assert_eq!(bpftime_rs_load(&mut p, false, vm), 0);
        let prog = ptr(&p) as usize;
        parallel(workers, |t| {
            pin(cpu);
            for i in 0..16 {
                let mut token = 0x10000 + t * 256 + i;
                let mut result = 0;
                let ctx = out(&mut token).cast();
                let rc = bpftime_rs_exec(prog as _, ctx, 4, &mut result, false, null());
                assert_eq!(rc, 0);
                assert_eq!(result, u64::from(token));
            }
        });
        assert!(workers == 1 || OVERLAP.load(Relaxed));
        bpftime_rs_prog_unload(&mut p, true);
    });
}

#[test]
fn device_helpers_bypass_host_registration() {
    in_shm(|| unsafe {
        let vm = (*bpftime_config()).vm_name.as_ptr();
        for (name, id, jit) in [
            (c"cuda__unreg", 503, false),
            (c"helper__rocm", 506, false),
            (c"helper__rocm", 506, true),
        ] {
            let mut code = [0xb7u64, id << 32 | 0x85, 0x95];
            let mut p: ProgState = core::mem::zeroed();
            p.data = code.as_mut_ptr().cast();
            p.count = code.len();
            p.name = name.as_ptr();
            p.cuda = id == 503;
            p.rocm = id == 506;
            bpftime_rs_prog_init(&mut p, vm);
            assert_eq!(code[1] >> 32, id);
            let backend = if jit { vm } else { null() };
            assert_eq!(bpftime_rs_load(&mut p, false, backend), 0);
            assert_eq!(bpftime_rs_load(&mut p, true, null()), -ENOTSUP as i32);
            let rc = bpftime_rs_exec(&p, null_mut(), 0, &mut 0, false, null());
            assert_eq!(rc, -EINVAL as i32);
            bpftime_rs_prog_unload(&mut p, true);
        }
    });
}
