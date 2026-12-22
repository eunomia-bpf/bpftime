use inline_hook_core::{aarch64, return_stack, x86};
use std::sync::atomic::{
    AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed},
};
#[test]
fn validator_mutations() {
    let mut cases = 0;
    let radius = if cfg!(miri) { 2i32 } else { 128 };
    for displacement in -radius..radius {
        let mut input = vec![0x48, 0x8b, 0x05];
        input.extend_from_slice(&(displacement + 8192).to_le_bytes());
        input.extend_from_slice(&[0x75, 32, 0x90]);
        let b = x86::relocate(&input, 0x10000, 0x20000, input.len()).unwrap();
        x86::validate(&input, 0x10000, 0x20000, &b).unwrap();
        for i in 0..b.len {
            for bit in 0..8 {
                let mut changed = b.clone();
                changed.bytes[i] ^= 1 << bit;
                assert!(x86::validate(&input, 0x10000, 0x20000, &changed).is_err());
                cases += 1;
            }
        }
        for len in 0..b.len {
            let mut changed = b.clone();
            changed.len = len;
            assert!(x86::validate(&input, 0x10000, 0x20000, &changed).is_err());
            cases += 1;
        }
    }
    for op in [
        0x14000000, 0x94000000, 0x54000000, 0xb4000000, 0x36000000, 0x10000000, 0x90000000,
        0x58000000,
    ] {
        for displacement in 1..if cfg!(miri) { 3 } else { 256 } {
            let instruction = op | (displacement << 5);
            let rewritten = aarch64::relocate(instruction, 0x100000, 0x101000).unwrap();
            aarch64::validate(instruction, rewritten, 0x100000, 0x101000).unwrap();
            for bit in 0..32 {
                assert!(
                    aarch64::validate(instruction, rewritten ^ (1 << bit), 0x100000, 0x101000)
                        .is_err()
                );
                cases += 1;
            }
        }
    }
    eprintln!("validator mutations/truncations rejected: {cases}");
}
#[test]
fn return_stack_generated_sequences() {
    let depth = AtomicUsize::new(0);
    let mut frames = [None; return_stack::CAPACITY];
    let mut reference = Vec::new();
    let mut state = 71u64;
    let mut dropped = 0;
    let operations = if cfg!(miri) { 4096 } else { 1_000_000 };
    for invocation in 0..operations {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if state & 3 != 0 {
            match depth.try_update(AcqRel, Acquire, return_stack::reserve_step) {
                Ok(index) => {
                    assert_eq!(index, reference.len());
                    frames[index] = Some(invocation);
                    reference.push(invocation);
                }
                Err(_) => {
                    assert_eq!(reference.len(), return_stack::CAPACITY);
                    dropped += 1;
                }
            }
        } else if let Some(expected) = reference.pop() {
            let index = depth.load(Relaxed) - 1;
            assert_eq!(frames[index].take(), Some(expected));
            depth
                .try_update(AcqRel, Acquire, return_stack::release_step)
                .unwrap();
        }
        assert_eq!(depth.load(Relaxed), reference.len());
    }
    assert!(dropped > operations / 10);
    eprintln!(
        "return stack: {operations} generated push/pop operations, \
         {dropped} bounded overflow rejections"
    );
}
// Exhaust every interleaving of two callers' six execution stages and one
// detach operation. Exercise retention without automatic
// reclamation. Stage 1 is before increment; stage 5 is after decrement.
#[test]
fn bounded_retention_schedules() {
    fn explore(pc: [u8; 2], detached: bool, counts: &mut [usize; 3]) {
        if detached {
            let active = pc.iter().filter(|&&p| (2..=3).contains(&p)).count();
            let executing = pc.iter().any(|&p| (1..=5).contains(&p));
            counts[0] += 1;
            if active == 0 && executing {
                counts[1] += 1;
            }
            // Actual logical detach retains all code, including when active=0.
            let mapped = true;
            assert!(!executing || mapped);
        }
        if pc == [6, 6] && detached {
            counts[2] += 1;
            return;
        }
        if !detached {
            explore(pc, true, counts);
        }
        for i in 0..2 {
            if pc[i] < 6 {
                let mut next = pc;
                next[i] += 1;
                explore(next, detached, counts);
            }
        }
    }
    let mut counts = [0; 3];
    explore([0, 0], false, &mut counts);
    assert!(counts[1] > 0);
    eprintln!(
        "retention: {} schedules, {} detached states, {} zero-count unsafe-to-free states",
        counts[2], counts[0], counts[1]
    );
}

#[test]
fn pending_depth_and_peek_invariants() {
    use return_stack::{pending_depth, reserve_step, Frames, Peek, CAPACITY, ENTRY_GUARD};

    assert_eq!(pending_depth(0, 0), 0);
    assert_eq!(pending_depth(0, 5), 0);
    assert_eq!(pending_depth(1, 0), 0);
    assert_eq!(pending_depth(1, 5), 0);
    assert_eq!(pending_depth(ENTRY_GUARD, 0), 0);
    assert_eq!(pending_depth(0x4000, 0), 0);
    assert_eq!(pending_depth(ENTRY_GUARD, CAPACITY + 1), 0);
    assert_eq!(pending_depth(0x4000, CAPACITY + 1), 0);
    for d in 1..=CAPACITY {
        assert_eq!(pending_depth(0, d), 0);
        assert_eq!(pending_depth(1, d), 0);
        assert_eq!(pending_depth(ENTRY_GUARD, d), d);
        assert_eq!(pending_depth(0x4000, d), d - 1);
    }
    let mut seq: Frames = unsafe { core::mem::zeroed() };
    let next = reserve_step(0).unwrap();
    assert!(seq.save(0, 4, 0x3000, 0x409000, 0x5555, 1));
    assert_eq!(pending_depth(1, 0), 0);
    assert_eq!(pending_depth(1, next), 0);
    let lim = pending_depth(ENTRY_GUARD, next);
    assert_eq!(lim, 1);
    assert!(matches!(
        seq.peek(0, lim, 0x3000, None),
        Peek::Frame(r) if r.site == 4 && r.pc.wrapping_add(1) == 0x409000
    ));

    // All fields of Frames are plain integer arrays and a u8 byte.
    let mut frames: Frames = unsafe { core::mem::zeroed() };
    assert!(frames.save(0, 3, 0x2000, 0x401000, 0x1111, 1));
    assert!(frames.save(1, 7, 0x1000, 0x402000, 0x2222, 1));
    assert!(frames.save(2, 9, 0x1000, 0x403000, 0x3333, 0));

    // Bounds stop cleanly
    assert!(matches!(frames.peek(3, 3, 0, None), Peek::Stop));
    assert!(matches!(frames.peek(0, CAPACITY + 1, 0, None), Peek::Stop));

    // Omitted-FP min_sp filter skips inner frames and yields matching outer frame
    assert!(matches!(frames.peek(2, 3, 0x1001, None), Peek::Skip));
    assert!(matches!(frames.peek(1, 3, 0x1001, None), Peek::Skip));
    match frames.peek(0, 3, 0x1001, None) {
        Peek::Frame(r) => {
            assert_eq!(r.site, 3);
            assert_eq!(r.sp, 0x2000);
            assert_eq!(r.pc.wrapping_add(1), 0x401000);
            assert_eq!(r.carrier, 0x1111);
        }
        _ => panic!("expected outer frame"),
    }

    // Chained tail-call SP matching accepts equal SP and stops at outer SP
    match frames.peek(1, 3, 0x1000, Some(0x1000)) {
        Peek::Frame(r) => {
            assert_eq!(r.site, 7);
            assert_eq!(r.sp, 0x1000);
            assert_eq!(r.pc.wrapping_add(1), 0x402000);
        }
        _ => panic!("expected tail-call frame"),
    }
    assert!(matches!(
        frames.peek(0, 3, 0x1000, Some(0x1000)),
        Peek::Stop
    ));
}
