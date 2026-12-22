use core::{ffi::c_void, ptr::null_mut};
use verihook::*;

extern "C" fn target() -> u64 {
    42
}

unsafe extern "C" fn observe(ctx: *mut Context, user: *mut c_void) {
    *user.cast::<u64>() = (*ctx).retval;
}

#[test]
fn update_return_probe() {
    assert_eq!(verihook::x86::decode(&[0x90]).unwrap().len, 1);
    let mut result = 0u64;
    let mut slot = target as *mut c_void;
    let mut site: *mut Site = null_mut();
    let opts = Options {
        entry: None,
        leave: None,
        replace: None,
        user: (&raw mut result).cast(),
        flags: IH_LIVE,
    };
    // This thread owns the slot and keeps the callback data alive through reclaim.
    unsafe {
        assert_eq!(ih_attach(null_mut(), &opts, &raw mut site), -22);
        assert_eq!(ih_got_attach(&raw mut slot, &opts, &raw mut site), 0);
        assert_eq!(ih_set_leave(site, Some(observe)), 0);
        let call: extern "C" fn() -> u64 = core::mem::transmute(slot);
        assert_eq!(call(), 42);
        assert_eq!(result, 42);
        assert_eq!(ih_set_leave(site, None), 0);
        result = 0;
        assert_eq!(call(), 42);
        assert_eq!(result, 0);
        assert_eq!(ih_detach(site), 0);
        assert_eq!(ih_reclaim_quiescent(site), 0);
        assert_eq!(slot, target as *mut c_void);
        assert_eq!(ih_enable(site), -22);
    }
}
