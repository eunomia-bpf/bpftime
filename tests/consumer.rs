use core::sync::atomic::{AtomicU64, Ordering::*};
use verihook::*;

static RESULT: AtomicU64 = AtomicU64::new(0);

extern "C" fn target() -> u64 {
    42
}

extern "C" fn observe(ctx: &mut Context, user: usize) {
    assert_eq!(user, 0x55aa);
    RESULT.store(ctx.retval, Relaxed);
}

#[test]
fn update_return_probe() {
    assert_eq!(verihook::x86::decode(&[0x90]).unwrap().len, 1);
    let mut slot = target as *const () as usize;
    let mut site = SiteHandle::NONE;
    let opts = Options {
        user: 0x55aa,
        flags: IH_LIVE,
        ..Options::default()
    };
    assert_eq!(attach_site(0, &opts, &mut site), -22);
    assert_eq!(got_attach_site(&raw mut slot as usize, &opts, &mut site), 0);
    assert_eq!(set_leave_site(site, Some(observe)), 0);
    let call: extern "C" fn() -> u64 = unsafe { core::mem::transmute(slot) };
    assert_eq!(call(), 42);
    assert_eq!(RESULT.load(Relaxed), 42);
    assert_eq!(set_leave_site(site, None), 0);
    RESULT.store(0, Relaxed);
    assert_eq!(call(), 42);
    assert_eq!(RESULT.load(Relaxed), 0);
    assert_eq!(detach_site(site), 0);
    assert_eq!(reclaim_quiescent_site(site), 0);
    assert_eq!(slot, target as *const () as usize);
    assert_eq!(enable_site(site), -22);
}
