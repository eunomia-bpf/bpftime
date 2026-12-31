use bpftime_verifier::{set_helpers, set_maps, verify};
use std::ffi::c_char;

#[test]
#[allow(unsafe_code)]
fn map_lookup() {
    extern "C" {
        fn bpftime_verify_program(
            code: *const u64,
            n: usize,
            section: *const c_char,
            helper: unsafe extern "C" fn(u32, usize, *mut i32) -> *const c_char,
            map: unsafe extern "C" fn(i32, *mut [u32; 4]) -> bool,
            report: unsafe extern "C" fn(*const u8, usize),
        ) -> bool;
    }
    // Stack key, map fd 2333, lookup, conditional load through the result.
    let key = [0x2000001b7, 0xfff81a7b, 0xa2bf, 0xfffffff800000207];
    let lookup = [0x91d00001118, 0, 0x100000085];
    let checked = [0x1bf, 0x1000000b7, 0x10115, 0x1061, 0x95];
    let prog = |mid: &[u64], tail: &[u64]| [key.as_slice(), mid, tail].concat();
    let code = prog(&lookup, &checked);
    let reject =
        |c: &[u64], m: &str| assert!(verify(c, c"uprobe/read").expect_err("reject").contains(m));
    reject(&code, "6: invalid helper function id");
    set_helpers([(1, None)]);
    reject(&code, "exit: Invalid map fd: 2333");
    for (ty, err) in [(6, Some("Unsupported map type")), (1, None)] {
        set_maps(vec![[2333, ty, 8, 4, 8192].into()]);
        if let Some(msg) = err {
            reject(&code, msg);
        } else {
            verify(&code, c"uprobe/read").expect("verify");
        }
    }
    reject(
        &prog(&lookup, &[0x61, 0x95]),
        "7: Possible null access (valid_access(r0.offset, width=4) for read)",
    );

    // Second LDDW word matching 0x1018 must not be misread as a map fd.
    unsafe extern "C" fn helper(g: u32, i: usize, id: *mut i32) -> *const c_char {
        if g == 1 && i == 0 {
            unsafe { id.write(1) };
            c"map_lookup_elem".as_ptr()
        } else {
            std::ptr::null()
        }
    }
    unsafe extern "C" fn map(fd: i32, out: *mut [u32; 4]) -> bool {
        assert_eq!(fd, 2333);
        unsafe { out.write([1, 8, 4, 8192]) };
        true
    }
    unsafe extern "C" fn report(_: *const u8, _: usize) {}
    let p = prog(
        &[0x91d00001118, 0x0000_002a_0000_1018, 0x100000085],
        &checked,
    );
    assert!(unsafe {
        bpftime_verify_program(
            p.as_ptr(),
            p.len(),
            c"uprobe/read".as_ptr(),
            helper,
            map,
            report,
        )
    });
}
