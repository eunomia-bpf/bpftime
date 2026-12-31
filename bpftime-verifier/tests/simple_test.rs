use bpftime_verifier::verify;

#[test]
fn simple() {
    verify(&[0x2000000b7, 0x95], c"uprobe/read").expect("verify");
    assert!(verify(&[0xaabbccddeeff1122, 0x1122334455667788], c"uprobe/read").is_err());
}

#[test]
fn kprobe_context_and_arithmetic() {
    // Read pt_regs at offset 8.
    verify(&[0x81079, 0xb7, 0x95], c"kprobe/").expect("verify");
    for (code, expected) in [
        (
            &[0xdeadbeef00000118, 0, 0x1079, 0x95][..],
            "Only pointers can be dereferenced",
        ),
        (&[0x10001079, 0x95], "Upper bound must be at most"),
        (
            &[0x1000000b7, 0x1b7, 0x103f, 0x95],
            "Possible division by zero",
        ),
    ] {
        let err = verify(code, c"kprobe/").expect_err("expected verifier error");
        assert!(err.contains(expected), "{err}");
    }
}
