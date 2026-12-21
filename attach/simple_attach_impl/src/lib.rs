// SPDX-License-Identifier: MIT
#![no_std]

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

#[no_mangle]
extern "C" fn bpftime_simple_check(id: i32, expected: i32, kind: i32, valid: bool) -> i32 {
    match (id, kind == expected, valid) {
        (-1, true, true) => 0,
        (-1, true, false) => -22, // EINVAL
        _ => -1,
    }
}

#[no_mangle]
extern "C" fn bpftime_simple_detach(active: &mut i32, id: i32) -> i32 {
    if id == -1 || *active != id {
        return -1;
    }
    *active = -1;
    0
}

#[no_mangle]
extern "C" fn bpftime_simple_attached(id: i32) -> bool {
    id != -1
}

#[test]
fn single_registration() {
    let mut id = 1;
    assert_eq!(bpftime_simple_check(-1, 1, 2, true), -1);
    assert_eq!(bpftime_simple_check(-1, 1, 1, false), -22);
    assert_eq!(bpftime_simple_check(id, 1, 1, true), -1);
    assert_eq!(bpftime_simple_detach(&mut id, 2), -1);
    assert!(bpftime_simple_attached(id));
    assert_eq!(bpftime_simple_detach(&mut id, 1), 0);
    assert_eq!(bpftime_simple_check(id, 1, 1, true), 0);
}
