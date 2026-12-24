use verihook::engine::abi::{page_disjoint, VerifiedProtect, READ, RW, RWX, RX};

#[test]
fn half_open_pages() {
    for p in [4096, 16384, 65536] {
        let lo = 3 * p + 17;
        let hi = 5 * p - 1;
        for (at, len, disjoint) in [
            (p, 2 * p, true),
            (p, 2 * p + 1, false),
            (lo - 1, 1, false),
            (lo, 1, false),
            (hi - 1, 1, false),
            (hi, 1, false),
            (5 * p, 1, true),
            (0, 6 * p, false),
        ] {
            assert_eq!(page_disjoint(at, len, lo, hi, p), disjoint);
            for flags in [READ, RW, RX, RWX] {
                let plan = VerifiedProtect::new(at, len, flags, lo, hi, p);
                assert_eq!(plan.is_some(), disjoint || flags & 4 != 0);
                if let Some(plan) = plan {
                    let end = (at + len).div_ceil(p) * p;
                    assert_eq!(plan.addr(), at / p * p);
                    assert_eq!(plan.addr() + plan.size(), end);
                    assert_eq!(plan.flags(), flags);
                }
            }
        }
        assert!(page_disjoint(p, p, 2 * p, 3 * p, p));
        assert!(page_disjoint(3 * p, p, 2 * p, 3 * p, p));
    }
}

#[test]
fn wrap_and_invalid_inputs_fail_closed_even_on_restore() {
    for p in [4096, 16384] {
        let last = usize::MAX - (p - 1);
        assert!(page_disjoint(last - p, p, p, 2 * p, p));
        for (at, len, lo, hi, page) in [
            (last, 1, p, 2 * p, p),
            (last - p, p + 1, p, 2 * p, p),
            (usize::MAX, 1, p, 2 * p, p),
            (1, usize::MAX, p, 2 * p, p),
            (1, 0, p, 2 * p, p),
            (1, 1, p, p, p),
            (1, 1, 2 * p, p, p),
            (1, 1, p, 2 * p, 0),
            (1, 1, p, 2 * p, 2048),
            (1, 1, p, 2 * p, p + 1),
        ] {
            assert!(!page_disjoint(at, len, lo, hi, page));
            for flags in [RW, RX] {
                assert!(VerifiedProtect::new(at, len, flags, lo, hi, page).is_none());
            }
        }
        assert!(VerifiedProtect::new(0, p, usize::MAX, p, 2 * p, p).is_none());
    }
}
