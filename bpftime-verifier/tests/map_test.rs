use bpftime_verifier::{set_helpers, set_maps, verify};

#[test]
fn map_lookup() {
    // Stack key, map fd 2333, lookup, conditional load through the result.
    let key = [0x2000001b7, 0xfff81a7b, 0xa2bf, 0xfffffff800000207];
    let lookup = [0x91d00001118, 0, 0x100000085];
    let checked = [0x1bf, 0x1000000b7, 0x10115, 0x1061, 0x95];
    let program = |tail: &[u64]| [key.as_slice(), &lookup, tail].concat();
    let code = program(&checked);
    let reject = |code: &[u64], msg: &str| {
        let err = verify(code, c"uprobe/read").unwrap_err();
        assert!(err.contains(msg), "{err}");
    };
    reject(&code, "6: invalid helper function id");
    set_helpers([(1, None)]);
    reject(&code, "exit: Invalid map fd: 2333");
    for (ty, error) in [(6, Some("Unsupported map type")), (1, None)] {
        set_maps(vec![[2333, ty, 8, 4, 8192].into()]);
        match error {
            Some(msg) => reject(&code, msg),
            None => verify(&code, c"uprobe/read").unwrap(),
        }
    }
    reject(
        &program(&[0x61, 0x95]),
        "7: Possible null access (valid_access(r0.offset, width=4) for read)",
    );
}
