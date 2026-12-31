// SPDX-License-Identifier: MIT
//! Integration cases that require the native fixtures from the unit-test build.
use super::*;

#[link(name = "bpftime_map_replay", kind = "static")]
unsafe extern "C" {}

// In-process map-operation fuzz driver covering all map families and both origins.
fn fuzz_map_ops(input: &[u8]) -> usize {
    const TYPES: [i32; 7] = [
        HASH,
        ARRAY,
        PERCPU_HASH,
        PERCPU_ARRAY,
        LRU_HASH,
        QUEUE,
        STACK,
    ];
    const FLAGS: [u64; 3] = [0, 8, 16];
    let mut cursor = input;
    let take_byte = |rem: &mut &[u8]| match rem.split_first() {
        Some((&first, tail)) => {
            *rem = tail;
            first
        }
        None => 0,
    };
    let fill = |rem: &mut &[u8], dst: &mut [u8]| {
        let count = dst.len().min(rem.len());
        dst[..count].copy_from_slice(&rem[..count]);
        dst[count..].fill(0);
        *rem = &rem[count..];
    };
    let ty = TYPES[usize::from(take_byte(&mut cursor)) % TYPES.len()];
    let is_array = matches!(ty, ARRAY | PERCPU_ARRAY);
    let keyless = matches!(ty, QUEUE | STACK);
    let raw_key = 1 + u32::from(take_byte(&mut cursor)) % 64;
    let key_size = if is_array {
        4
    } else if keyless {
        0
    } else {
        raw_key
    };
    let attr = MapAttr {
        ty,
        key_size,
        value_size: 1 + u32::from(take_byte(&mut cursor)),
        max_ents: 1 + u32::from(take_byte(&mut cursor)) % 64,
        flags: FLAGS[usize::from(take_byte(&mut cursor)) % FLAGS.len()],
        ..Default::default()
    };
    let fd = 1;
    if create_map(fd, b"fuzz_map", attr) != fd {
        return 0;
    }
    let width = (map_value_size(fd).unwrap_or(0) as usize).max(attr.value_size as usize);
    let (mut key, mut next, mut value) = ([0u8; 64], [0u8; 64], vec![0u8; width]);
    for _ in 0..256 {
        if cursor.is_empty() {
            break;
        }
        let op = take_byte(&mut cursor);
        let from_sys = op & 0x80 != 0;
        let update_flags = u64::from((op >> 4) & 3);
        if keyless {
            const OPS: [u32; 4] = [5, 7, 6, 3];
            let action = OPS[usize::from(op & 3)];
            if action == 5 {
                fill(&mut cursor, &mut value);
            }
            let fl = if action == 5 { update_flags } else { 0 };
            unsafe { apply(fd, action, null(), value.as_mut_ptr(), fl, from_sys) };
            continue;
        }
        fill(&mut cursor, &mut key[..key_size as usize]);
        match op & 7 {
            0 => {
                fill(&mut cursor, &mut value);
                let val_ptr = value.as_mut_ptr();
                unsafe { apply(fd, 1, key.as_ptr(), val_ptr, update_flags, from_sys) };
            }
            1 => {
                let cpu = if from_sys { -1 } else { i32::MIN };
                let found = unsafe { dispatch::map_lookup(fd, key.as_ptr(), cpu, &mut 0) };
                if !found.is_null() {
                    let len = attr.value_size as usize;
                    unsafe { core::ptr::copy_nonoverlapping(found, value.as_mut_ptr(), len) };
                }
            }
            2 => unsafe {
                apply(fd, 2, key.as_ptr(), null_mut(), 0, from_sys);
            },
            3 | 4 => {
                let src = if op & 7 == 3 { key.as_ptr() } else { null() };
                unsafe { apply(fd, 4, src, next.as_mut_ptr(), 0, from_sys) };
            }
            5 if !is_array => unsafe {
                apply(fd, 3, key.as_ptr(), value.as_mut_ptr(), 0, from_sys);
            },
            _ => {}
        }
    }
    unpublish(fd, true, None);
    width
}

fixture!(in_shm, replay_map_operations, || {
    for len in [0, 1, 4096] {
        let _ = fuzz_map_ops(&vec![0xff; len]);
    }
    // Shapes 0..4 are keyed, 5/6 are queue/stack. Bit 7 switches origin,
    // bits 4..5 select update flags, and the low bits select the operation.
    let replay = |header: [u8; 5], ops: &[(u8, u8, u8)]| {
        let [shape, key_raw, val_raw, _, _] = header;
        let key = match shape {
            1 | 3 => 4,
            5 | 6 => 0,
            _ => key_raw as usize + 1,
        };
        let mut width = val_raw as usize + 1;
        if matches!(shape, 2 | 3) {
            width = width.next_multiple_of(8) * bpftime_possible_cpus() as usize
        }
        let mut buf = header.to_vec();
        for &(op, id, fill) in ops {
            buf.push(op);
            if key > 0 {
                buf.push(id);
                buf.resize(buf.len() + key - 1, 0)
            }
            if op & 7 == 0 {
                buf.resize(buf.len() + width, fill)
            }
        }
        assert_eq!(fuzz_map_ops(&buf), width);
    };
    for shape in 0..7 {
        if shape < 5 {
            for origin in [0, 128] {
                let mut ops: Vec<_> = (0..6).map(|idx| (origin, idx, idx)).collect();
                ops.extend(
                    [(0x10, 1), (0x20, 9), (0x30, 1)].map(|(op, idx)| (op | origin, idx, 9)),
                );
                let reads = [(1, 1), (1, 9), (4, 0), (3, 0), (3, 3), (3, 200)];
                let deletes = [(5, 2), (2, 1), (2, 1), (1, 1)];
                for (op, idx) in reads.into_iter().chain(deletes) {
                    ops.push((op | origin, idx, 0));
                }
                for flags in 0..3 {
                    replay([shape, 7, 15, 3, flags], &ops)
                }
            }
        } else {
            let mut ops = vec![(1, 0, 0), (2, 0, 0)];
            ops.extend((1..=3).map(|val| (0, 0, val)));
            ops.extend([(0x20, 0, 4), (0x30, 0, 5)]);
            ops.extend([0x82, 3, 0x81, 1].map(|op| (op, 0, 0)));
            replay([shape, 0, 7, 1, 0], &ops);
        }
        let mut ops: Vec<_> = (0..70).map(|idx| (0, idx, 0xab)).collect();
        if shape < 5 {
            ops.extend([(129, 10, 0), (133, 10, 0), (3, 63, 0)])
        } else {
            ops.push((129, 0, 0))
        }
        replay([shape, 63, 255, 63, 0], &ops);
    }
});

fixture!(in_shm, preempted_scratch_and_helper_bounds, || {
    static ACTIVE: AtomicU32 = AtomicU32::new(0);
    static OVERLAP: AtomicBool = AtomicBool::new(false);
    extern "C" fn scratch(token: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        let p = unsafe { lookup(FD, &0, false).cast::<AtomicU64>() };
        return_if!(p.is_null(), 0);
        if ACTIVE.fetch_add(1, Relaxed) > 0 {
            OVERLAP.store(true, Relaxed);
        }
        let words = unsafe { core::slice::from_raw_parts(p, 64) };
        let mut entries = words.iter().zip((0u64..).map(|i| token ^ i));
        for (w, value) in entries.clone() {
            w.store(value, Relaxed);
        }
        thread::sleep(Duration::from_millis(5));
        let ok = entries.all(|(w, value)| w.load(Relaxed) == value);
        ACTIVE.fetch_sub(1, Relaxed);
        token * u64::from(ok)
    }
    create(FD, attr(PERCPU_ARRAY, 4, 512, 1));
    let cpu = platform::current_cpu(execution_tls().expect("ok"));
    let workers = bpftime_possible_cpus().min(4) as u32;
    with_cpu_probe(c"scratch", 502, scratch, |run| {
        parallel(workers, |t| {
            pin(cpu);
            for i in 0..16 {
                let mut token = 0x10000 + t as i32 * 256 + i;
                assert_eq!(run(&mut token), token as u32 as u64);
            }
        });
        assert!(workers == 1 || OVERLAP.load(Relaxed));
    });
});
