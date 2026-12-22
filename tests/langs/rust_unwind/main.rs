use std::panic::catch_unwind;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::{ffi::c_void, ptr, thread};

type Target = extern "C-unwind" fn(bool) -> usize;
type Callback = extern "C" fn(*mut c_void, *mut c_void);
static mut SLOT: Target = target;
static ENTER: AtomicUsize = AtomicUsize::new(0);
static LEAVE: AtomicUsize = AtomicUsize::new(0);

#[repr(C)]
struct Options {
    entry: Callback,
    leave: Option<Callback>,
    replace: Option<Callback>,
    user: *mut c_void,
    flags: u64,
}
unsafe extern "C" {
    fn ih_got_attach(slot: *mut Target, options: &Options, out: &mut *mut c_void) -> i32;
    fn ih_detach(site: *mut c_void) -> i32;
    fn ih_reclaim_quiescent(site: *mut c_void) -> i32;
}
extern "C" fn entry(_: *mut c_void, _: *mut c_void) {
    ENTER.fetch_add(1, Relaxed);
}
extern "C" fn leave(_: *mut c_void, _: *mut c_void) {
    LEAVE.fetch_add(1, Relaxed);
}
#[inline(never)]
extern "C-unwind" fn target(fail: bool) -> usize {
    assert!(!fail, "unwind");
    42
}

fn run() {
    let call = unsafe { ptr::read_volatile(&raw const SLOT) };
    for _ in 0..100 {
        assert!(catch_unwind(|| call(true)).is_err());
        assert_eq!(call(false), 42);
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    for mode in [0, 8, 16] {
        for pending in [false, true] {
            ENTER.store(0, Relaxed);
            LEAVE.store(0, Relaxed);
            let options = Options {
                entry,
                leave: pending.then_some(leave),
                replace: None,
                user: ptr::null_mut(),
                flags: mode | 2,
            };
            let mut site = ptr::null_mut();
            unsafe { assert_eq!(ih_got_attach(&raw mut SLOT, &options, &mut site), 0) };
            run();
            thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(run);
                }
            });
            assert_eq!(ENTER.load(Relaxed), 1800);
            assert_eq!(LEAVE.load(Relaxed), if pending { 900 } else { 0 });
            unsafe {
                assert_eq!(ih_detach(site), 0);
                assert_eq!(ih_reclaim_quiescent(site), 0);
            }
            println!("Rust unwind mode {mode} pending {pending} passed");
        }
    }
}
