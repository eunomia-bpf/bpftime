use bpftime_verifier::{maps, set_maps, MapDescriptor};
use std::ffi::c_void;

#[cfg(not(runtime))]
extern "C" {
    fn bpftime_snapshot_maps(rows: *const [u32; 5], n: usize) -> *mut c_void;
    fn bpftime_finish_maps(p: *mut c_void, commit: bool) -> bool;
}

#[cfg(not(runtime))]
#[test]
fn descriptor_batch() {
    let original = MapDescriptor::from([8, 2, 4, 8, 1]);
    let rows = [[40, 2, 4, 8, 2], [41, 2, 4, 8, 2]];
    set_maps(vec![original]);
    for commit in [false, true] {
        let p = unsafe { bpftime_snapshot_maps(rows.as_ptr(), rows.len()) };
        assert!(!p.is_null());
        assert_eq!(maps(), [original]);
        assert!(unsafe { bpftime_finish_maps(p, commit) });
    }
    assert_eq!(maps(), [original, rows[0].into(), rows[1].into()]);
}

#[cfg(runtime)]
mod import {
    #[no_mangle]
    static process_attach_callbacks_suppressed: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);
    use super::*;
    use bpftimetool::{
        bpftime_import_global_shm_from_json as file, bpftime_import_shm_handler_from_json as single,
    };
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::{env, fs, ptr};

    extern "C" {
        fn bpftime_initialize_global_shm(mode: i32);
        fn bpftime_global_shm_is_initialized() -> bool;
        fn bpftime_destroy_global_shm();
        fn bpftime_remove_global_shm();
        fn bpftime_handler(fd: i32, kind: i32) -> *const c_void;
        fn bpftime_unpublish(fd: i32);
        fn bpftime_map_lookup_elem_with_origin(fd: i32, key: *const u32, sys: bool) -> *mut u64;
        fn __real_bpftime_snapshot_maps(rows: *const [u32; 5], n: usize) -> *mut c_void;
        fn __real_bpftime_finish_maps(p: *mut c_void, commit: bool) -> bool;
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        None,
        Snapshot,
        Commit,
    }
    thread_local! {
        static FAULT: Cell<Fault> = const { Cell::new(Fault::None) };
        static FAIL_ALLOC: Cell<bool> = const { Cell::new(false) };
        static BATCH: Cell<usize> = const { Cell::new(0) };
        static FINISHED: Cell<bool> = const { Cell::new(false) };
    }
    struct Alloc;
    #[global_allocator]
    static ALLOC: Alloc = Alloc;
    unsafe impl GlobalAlloc for Alloc {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            if FAIL_ALLOC.replace(false) {
                return ptr::null_mut();
            }
            System.alloc(l)
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            System.dealloc(p, l)
        }
    }

    #[no_mangle]
    unsafe extern "C" fn __wrap_bpftime_snapshot_maps(
        rows: *const [u32; 5],
        n: usize,
    ) -> *mut c_void {
        if (*rows)[0] == 40 {
            assert_eq!(BATCH.replace(n), 0);
            assert!((40..40 + n as i32).all(|fd| bpftime_handler(fd, 0).is_null()));
            FAIL_ALLOC.set(FAULT.get() == Fault::Snapshot);
        }
        let p = __real_bpftime_snapshot_maps(rows, n);
        assert!(!FAIL_ALLOC.replace(false));
        p
    }

    #[no_mangle]
    unsafe extern "C" fn __wrap_bpftime_finish_maps(p: *mut c_void, commit: bool) -> bool {
        if BATCH.get() == 0 {
            return __real_bpftime_finish_maps(p, commit);
        }
        assert!(commit && !FINISHED.replace(true));
        assert!((40..40 + BATCH.get() as i32).all(|fd| !bpftime_handler(fd, 1).is_null()));
        // Commit no longer allocates. Refuse it after discarding the real snapshot.
        let accept = FAULT.get() != Fault::Commit;
        __real_bpftime_finish_maps(p, accept) && accept
    }

    struct Session;
    impl Drop for Session {
        fn drop(&mut self) {
            unsafe {
                bpftime_destroy_global_shm();
                bpftime_remove_global_shm();
            }
        }
    }

    #[test]
    fn array_transactions() {
        let name = format!("bpftime-json-{}", std::process::id());
        env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
        env::set_var("BPFTIME_SHM_MEMORY_MB", "4");
        let make_array = |entries| {
            std::ffi::CString::new(format!(
                r#"{{"type":"bpf_map_handler","name":"ordinary-array","attr":{{"map_type":2,"key_size":4,"value_size":8,"max_entries":{entries}}}}}"#
            )).unwrap()
        };
        let existing = make_array(1);
        let array = make_array(2);
        let json = array.to_str().unwrap();
        let path = env::temp_dir().join(name);
        fs::create_dir(&path).unwrap();
        let input = path.join("input.json");
        fs::write(&input, format!(r#"{{"40":{json},"41":{json}}}"#)).unwrap();
        let filename = std::ffi::CString::new(input.as_os_str().as_encoded_bytes()).unwrap();
        for n in [1, 2] {
            for fault in [Fault::Snapshot, Fault::Commit, Fault::None] {
                unsafe {
                    bpftime_initialize_global_shm(4);
                    assert!(bpftime_global_shm_is_initialized());
                    let _session = Session;
                    set_maps(vec![]);
                    assert_eq!(single(8, existing.as_ptr()), 0);
                    let original = MapDescriptor::from([8, 2, 4, 8, 1]);
                    assert_eq!(maps(), [original]);
                    let lookup = |fd| bpftime_map_lookup_elem_with_origin(fd, &0, false);
                    assert!(!lookup(8).is_null());
                    let value = 0x123456789abcdef0;
                    lookup(8).write(value);
                    let load = || {
                        if n == 1 {
                            single(40, array.as_ptr())
                        } else {
                            file(filename.as_ptr())
                        }
                    };
                    let check = |fault| {
                        FAULT.set(fault);
                        assert_eq!(load(), if fault == Fault::None { 0 } else { -1 });
                        assert_eq!(BATCH.replace(0), n);
                        assert_eq!(FINISHED.replace(false), fault != Fault::Snapshot);
                    };
                    let fds = 40..40 + n as i32;
                    check(Fault::None);
                    let before: Vec<_> = fds.clone().map(lookup).collect();
                    for fd in fds.clone() {
                        bpftime_unpublish(fd);
                    }
                    set_maps(vec![original]);
                    check(fault);
                    if fault != Fault::None {
                        assert_eq!(maps(), [original]);
                        assert!((40..=41).all(|fd| bpftime_handler(fd, 0).is_null()));
                        check(Fault::None);
                    }
                    assert_eq!(lookup(8).as_ref(), Some(&value));
                    assert_eq!(fds.clone().map(lookup).collect::<Vec<_>>(), before);
                    let mut expected = vec![original];
                    expected.extend(fds.map(|fd| MapDescriptor::from([fd as u32, 2, 4, 8, 2])));
                    assert_eq!(maps(), expected);
                }
            }
        }
        fs::remove_file(input).unwrap();
        fs::remove_dir(path).unwrap();
    }
}
