use bpftime_verifier::{set_helpers, set_maps, verify};

#[test]
fn map_lookup() {
    // Stack key, map fd 2333, lookup, conditional load through the result.
    let mut code = vec![
        0x2000001b7,
        0xfff81a7b,
        0xa2bf,
        0xfffffff800000207,
        0x91d00001118,
        0,
        0x100000085,
        0x1bf,
        0x1000000b7,
        0x10115,
        0x1061,
        0x95,
    ];
    let reject = |code: &[u64], msg: &str| {
        let err = verify(code, c"uprobe/read").unwrap_err();
        assert!(err.contains(msg), "{err}");
    };
    reject(&code, "6: invalid helper function id");
    set_helpers([(1, None)]);
    reject(&code, "exit: Invalid map fd: 2333");
    set_maps(vec![[2333, 6, 8, 4, 8192].into()]);
    reject(&code, "Unsupported map type");
    set_maps(vec![[2333, 1, 8, 4, 8192].into()]);
    verify(&code, c"uprobe/read").unwrap();
    code.truncate(7);
    code.extend([0x61, 0x95]);
    reject(
        &code,
        "7: Possible null access (valid_access(r0.offset, width=4) for read)",
    );
}
