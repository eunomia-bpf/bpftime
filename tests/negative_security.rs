use std::sync::atomic::{
    AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed},
};
use verihook::engine::{
    aarch64,
    elf::{self, Image, Segment},
    registry::{Registry, INITIAL},
    return_stack, x86,
};

#[test]
fn invalid_windows_and_displacements() {
    let mut rejected = 0;
    for len in 0..5 {
        assert!(x86::relocate(&[0x90; 5][..len], 0x10000, 0x20000, 5).is_err());
        assert!(x86::decode(&[0xe8, 1, 0, 0, 0][..len]).is_err());
        rejected += 2;
    }
    for len in 0..4 {
        assert!(verihook::engine::window(&[0; 4][..len], 0, 4).is_err());
        rejected += 1;
    }
    for code in [
        &[0x75, 0xff, 0x90, 0x90, 0x90][..],
        &[0xc3],
        &[0x66; 16],
        &[0xe2, 0],
    ] {
        assert!(x86::relocate(code, 0x10000, 0x20000, 5).is_err());
        rejected += 1;
    }
    for (pc, dst) in [(0x10000, 1 << 34), (1 << 34, 0x10000)] {
        assert!(x86::relocate(&[0xe9, 1, 0, 0, 0], pc, dst, 5).is_err());
        assert!(aarch64::branch(pc, dst).is_err());
        rejected += 2;
    }
    for words in [
        [0xd503233f, 0xd503233f, 0],
        [0xd503237f, 0, 0],
        [0xd503245f; 3],
    ] {
        assert!(aarch64::landing(words).is_err());
        rejected += 1;
    }
    assert!(aarch64::relocate(0x08000000, 0x10000, 0x20000).is_err());
    assert!(aarch64::relocate(0x14000000, 0x10002, 0x20000).is_err());
    rejected += 2;
    eprintln!("instruction and window negatives: {rejected}/{rejected}");
}

#[test]
fn invalid_loaded_tables() {
    let mut h = [0u8; 64];
    h[..6].copy_from_slice(b"\x7fELF\x02\x01");
    h[54] = 56;
    h[56] = 1;
    assert_eq!(elf::headers(&h), Ok((0, 1)));
    for len in 0..58 {
        assert!(elf::headers(&h[..len]).is_err());
    }
    let mut rejected = 58;
    for index in [0, 4, 5, 39, 54, 57] {
        let mut corrupt = h;
        corrupt[index] = 255;
        assert!(elf::headers(&corrupt).is_err());
        rejected += 1;
    }
    for (machine, kind) in [(62, 7u64), (183, 1026)] {
        for (tag, size) in [(7, 8), (23, 2)] {
            let mut buf = [0u8; 1024];
            for (i, (k, v)) in [
                (6u64, 256u64),
                (5, 512),
                (10, 4),
                (tag, 600),
                (size, 24),
                (4, 700),
                (0, 0),
            ]
            .into_iter()
            .enumerate()
            {
                buf[16 * i..16 * i + 8].copy_from_slice(&k.to_le_bytes());
                buf[16 * i + 8..16 * i + 16].copy_from_slice(&v.to_le_bytes());
            }
            buf[512..516].copy_from_slice(b"abs\0");
            buf[600..608].copy_from_slice(&800u64.to_le_bytes());
            buf[608..616].copy_from_slice(&((1 << 32) | kind).to_le_bytes());
            buf[704] = 2;
            let find = |b: &[u8], n| {
                Image {
                    base: 0,
                    machine,
                    segments: [Segment {
                        address: 0,
                        bytes: b,
                    }],
                }
                .find(&b[..n], b"abs")
            };
            assert_eq!(find(&buf, 112), Ok(800));
            for n in 0..112 {
                assert!(find(&buf, n).is_err());
                rejected += 1;
            }
            for (off, val) in [
                (56, u64::MAX),
                (56, 1001),
                (72, 23),
                (72, 25),
                (72, u64::MAX),
                (608, (2 << 32) | kind),
                (608, (u64::from(u32::MAX) << 32) | kind),
                (600, 801),
                (280, 4),
                (40, u64::MAX),
                (8, 1020),
                (24, 1023),
                (88, 1020),
            ] {
                let mut corrupt = buf;
                corrupt[off..off + 8].copy_from_slice(&val.to_le_bytes());
                assert!(find(&corrupt, 112).is_err(), "tag={tag} offset={off}");
                rejected += 1;
            }
        }
    }
    eprintln!("ELF negatives: {rejected}/{rejected}");
}

#[test]
fn reuse_and_rollback() {
    let mut slots: Registry = INITIAL;
    let mut ids = [0; verihook::engine::registry::CAPACITY];
    for (i, id) in ids.iter_mut().enumerate() {
        *id = slots.reserve(1 + i, 1 + i, 0).unwrap();
        assert!(slots.reserve(100, 1 + i, 0).is_err());
    }
    let next = verihook::engine::registry::CAPACITY + 1;
    assert_eq!(
        slots.reserve(next, next, 0),
        Err(verihook::engine::Error::Capacity)
    );
    for (i, id) in ids.into_iter().enumerate() {
        let address = slots.take(id).unwrap();
        let new = slots.reserve(address, 1 + i, 0).unwrap();
        assert_ne!(new, id);
        assert!(slots.find(id).is_err());
        assert!(slots.take(id).is_err());
        assert_eq!(slots.find(new).unwrap().1.site, address);
    }
    let depth = AtomicUsize::new(0);
    assert_eq!(return_stack::release_step(0), None);
    assert_eq!(return_stack::release_step(return_stack::CAPACITY + 1), None);
    for i in 0..return_stack::CAPACITY {
        assert_eq!(
            depth
                .try_update(AcqRel, Acquire, return_stack::reserve_step)
                .ok(),
            Some(i)
        );
    }
    for _ in 0..65 {
        assert_eq!(
            depth
                .try_update(AcqRel, Acquire, return_stack::reserve_step)
                .ok(),
            None
        );
        assert_eq!(depth.load(Relaxed), return_stack::CAPACITY);
    }
    for i in (0..return_stack::CAPACITY).rev() {
        depth
            .try_update(AcqRel, Acquire, return_stack::release_step)
            .unwrap();
        assert_eq!(depth.load(Relaxed), i);
    }
    eprintln!("registry negatives: 193/193, overflow rollbacks: 65/65");
}

#[test]
fn indirect_calls_do_not_relocate() {
    use verihook::engine::{x86, Error};
    for code in [
        &[0xff, 0xd0][..],
        &[0x90, 0x90, 0x90, 0xff, 0xd0],
        &[0x41, 0xff, 0xd2],
        &[0xff, 0x15, 0, 0, 0, 0],
        &[0xff, 0x18],
    ] {
        assert!(matches!(
            x86::relocate(code, 0x1000, 0x2000, code.len()),
            Err(Error::Unsupported)
        ));
    }
}

#[test]
fn unsupported_x86_windows() {
    for code in [
        &[0xf0, 0x90][..],
        &[0xf0, 0x0f, 0x1f, 0],
        &[0xf0, 0xeb, 0],
        &[0xf0, 0xe8, 0, 0, 0, 0],
        &[0xf0, 0x50],
        &[0xf0, 0x58],
        &[0xf0, 0x48, 0x89, 0],
        &[0xf0, 0x48, 0x8d, 0],
        &[0xf0, 0x01, 0xc0],
        &[0xff, 0xd0],
        &[0xff, 0x18],
        &[0xf2, 0xf3, 0x90],
        &[0x64, 0x65, 0x90],
        &[0x66, 0x66, 0x90],
        &[0x67, 0x67, 0x90],
        &[0x40, 0x48, 0x90],
        &[0x48, 0x66, 0x90],
        &[0x66, 0xc5, 0xf8, 0x77],
        &[0x66; 16],
    ] {
        assert!(
            matches!(x86::decode(code), Err(verihook::engine::Error::Unsupported)),
            "{code:x?}"
        );
        assert!(x86::relocate(code, 0x1000, 0x2000, 1).is_err());
    }
    let window = [0x90, 0x90, 0x90, 0xff, 0xd0];
    assert!(x86::relocate(&window, 0x1000, 0x2000, 5).is_err());
    assert_eq!(
        x86::relocate(&window, 0x1000, 0x2000, 3).unwrap().consumed,
        3
    );
}

#[test]
fn live_qword_and_status() {
    use verihook::engine::{lifecycle::live_quiescent, maps::single_threaded, patch::atomic_qword};
    for orig in [0, u64::MAX, 0x8877665544332211] {
        for rel in [0, u32::MAX, 0x44332211] {
            for len in 5..=8 {
                for shift in 0..=8 - len {
                    let mut expected = orig.to_le_bytes();
                    expected[shift] = 0xe9;
                    expected[shift + 1..shift + 5].copy_from_slice(&rel.to_le_bytes());
                    expected[shift + 5..shift + len].fill(0x90);
                    assert_eq!(
                        atomic_qword(orig, shift, len, rel).unwrap().to_le_bytes(),
                        expected
                    );
                }
            }
        }
    }
    for (shift, len) in [(0, 0), (0, 4), (0, 9), (1, 8), (4, 5), (usize::MAX, 5)] {
        assert!(atomic_qword(0, shift, len, 0).is_err());
    }
    for good in [
        b"Threads:\t1\n".as_slice(),
        b"Threads: 1",
        b"Name:\ttest\nThreads: \t1\r\n",
    ] {
        assert!(single_threaded(good));
    }
    for bad in [
        b"".as_slice(),
        b"Threads:",
        b"Threads:1",
        b"Threads: ",
        b"Threads: 0\n",
        b"Threads: 2\n",
        b"Threads: 10\n",
        b"Threads: 01\n",
        b"Threads: 1x\n",
        b"Threads: 1 \n",
        b"Threads: 1\rX",
        b"Threads: 1\nThreads: 1\n",
        b"XThreads: 1\n",
    ] {
        assert!(!single_threaded(bad), "{bad:?}");
    }
    for live in [false, true] {
        for threads in [false, true] {
            for masked in [false, true] {
                assert_eq!(
                    live_quiescent(live, threads, masked),
                    !live || threads && masked
                );
            }
        }
    }
}
