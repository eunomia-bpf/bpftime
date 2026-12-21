use inline_hook_core::{
    elf::{Image, Segment},
    lifecycle::{transition, Event, State},
    x86, Error,
};
#[test]
fn total_boundaries() {
    assert_eq!(inline_hook_core::delta(0, 0, 0), Err(Error::Invalid));
    assert_eq!(inline_hook_core::delta(0, 0, 129), Err(Error::Invalid));
    let i = x86::Instruction {
        len: usize::MAX,
        displacement: usize::MAX,
        width: 4,
        relative: x86::Relative::Rip,
        terminal: false,
    };
    assert!(x86::target(&[], u64::MAX, i).is_err());
    let b = x86::Block {
        bytes: [0; 256],
        len: usize::MAX,
        consumed: usize::MAX,
    };
    assert!(x86::validate(&[], u64::MAX, u64::MAX, &b).is_err());
    for active in 0..100 {
        for q in [false, true] {
            assert_eq!(
                transition(
                    State::Disabled,
                    Event::Reclaim {
                        quiescent: q,
                        active
                    }
                )
                .is_ok(),
                q && active == 0
            );
        }
    }
    assert_eq!(
        transition(State::Prepared, Event::Publish),
        Ok(State::Enabled)
    );
    assert!(transition(State::Reclaimed, Event::Enable).is_err());
}
#[test]
fn elf_generated_invalid() {
    let mut bytes = [0u8; 512];
    let mut seed = 17u64;
    for _ in 0..if cfg!(miri) { 64 } else { 10000 } {
        for b in &mut bytes {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 32) as u8;
        }
        let segments = [Segment {
            address: 0,
            bytes: &bytes,
        }];
        let i = Image {
            base: 0,
            machine: 62,
            segments: &segments,
        };
        assert!(i.find(&bytes, b"abs").is_err());
    }
}

#[test]
fn elf_relocation_lookup() {
    let mut b = [0u8; 1024];
    let tags = [
        (6u64, 256u64),
        (5, 512),
        (10, 4),
        (7, 600),
        (8, 24),
        (9, 24),
        (11, 24),
        (4, 700),
        (0, 0),
    ];
    for (n, (t, v)) in tags.into_iter().enumerate() {
        b[n * 16..n * 16 + 8].copy_from_slice(&t.to_le_bytes());
        b[n * 16 + 8..n * 16 + 16].copy_from_slice(&v.to_le_bytes());
    }
    b[512..516].copy_from_slice(b"abs\0");
    b[600..608].copy_from_slice(&800u64.to_le_bytes());
    b[608..616].copy_from_slice(&((1u64 << 32) | 7).to_le_bytes());
    b[704..708].copy_from_slice(&2u32.to_le_bytes());
    let segments = [Segment {
        address: 0,
        bytes: &b,
    }];
    let i = Image {
        base: 0,
        machine: 62,
        segments: &segments,
    };
    assert_eq!(i.find(&b[..144], b"abs"), Ok(800));
    assert!(i.find(&b[..143], b"abs").is_err());
    assert!(i.find(&b[..144], b"missing").is_err());
}
