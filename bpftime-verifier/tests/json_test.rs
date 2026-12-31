use bpftime_verifier::{maps, set_maps, snapshot_maps, MapDescriptor};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static FAIL_ALLOC: Cell<bool> = const { Cell::new(false) };
}
struct Alloc;
#[global_allocator]
static ALLOC: Alloc = Alloc;
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Alloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if FAIL_ALLOC.replace(false) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[test]
fn descriptor_batch() {
    let original = MapDescriptor::from([8, 2, 4, 8, 1]);
    let rows = [[40, 2, 4, 8, 2], [8, 2, 4, 8, 3]];
    set_maps(vec![original]);
    FAIL_ALLOC.set(true);
    assert!(snapshot_maps(&rows).is_err());
    let pending = snapshot_maps(&rows).expect("maps");
    assert_eq!(maps(), [original]);
    set_maps(pending);
    assert_eq!(maps(), [rows[1].into(), rows[0].into()]);
}
