#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Barrier;
use std::thread;
use verihook::{
    attach_site, detach_site, enable_site, reclaim_quiescent_site, resolve_return_pc,
    saved_return_pc, set_leave_site, Context, Options, SiteHandle, IH_LIVE,
};

static ENTRY_HITS: AtomicUsize = AtomicUsize::new(0);
static LEAVE_HITS: AtomicUsize = AtomicUsize::new(0);
static LAST_ARG: AtomicU64 = AtomicU64::new(0);
static LAST_RET: AtomicU64 = AtomicU64::new(0);
static LAST_USER: AtomicUsize = AtomicUsize::new(0);
static LAST_SAVED_PC: AtomicUsize = AtomicUsize::new(0);

#[inline(never)]
extern "C" fn sample_target(a: u64, b: u64) -> u64 {
    std::hint::black_box(a.wrapping_add(b).wrapping_mul(3))
}

extern "C" fn on_entry(ctx: &mut Context, user: usize) {
    ENTRY_HITS.fetch_add(1, Relaxed);
    LAST_ARG.store(ctx.args[0], Relaxed);
    LAST_USER.store(user, Relaxed);
}

extern "C" fn on_leave(ctx: &mut Context, user: usize) {
    LEAVE_HITS.fetch_add(1, Relaxed);
    LAST_RET.store(ctx.retval, Relaxed);
    LAST_USER.store(user, Relaxed);
    let mut cursor = usize::MAX;
    let pc = resolve_return_pc(saved_return_pc(), ctx.sp as usize, &mut cursor);
    LAST_SAVED_PC.store(pc, Relaxed);
}

#[test]
fn safe_rust_api_attaches_and_cleans_up_without_unsafe() {
    let mut handle = SiteHandle::NONE;
    let opts = Options {
        entry: Some(on_entry),
        leave: Some(on_leave),
        replace: None,
        user: 0x1234,
        flags: IH_LIVE,
    };
    let target = sample_target as *const () as usize;
    let rc = attach_site(target, &opts, &mut handle);
    assert_eq!(rc, 0, "attach_site failed with {rc}");
    assert!(handle.is_valid());

    let out = std::hint::black_box(sample_target(7, 5));
    assert_eq!(out, 36);
    assert_eq!(ENTRY_HITS.load(Relaxed), 1);
    assert_eq!(LEAVE_HITS.load(Relaxed), 1);
    assert_eq!(LAST_ARG.load(Relaxed), 7);
    assert_eq!(LAST_RET.load(Relaxed), 36);
    assert_eq!(LAST_USER.load(Relaxed), 0x1234);
    assert_ne!(LAST_SAVED_PC.load(Relaxed), 0);

    assert_eq!(set_leave_site(handle, None), 0);
    assert_eq!(std::hint::black_box(sample_target(2, 3)), 15);
    assert_eq!(ENTRY_HITS.load(Relaxed), 2);
    assert_eq!(LEAVE_HITS.load(Relaxed), 1);

    assert_eq!(detach_site(handle), 0);
    assert_eq!(std::hint::black_box(sample_target(1, 1)), 6);
    assert_eq!(ENTRY_HITS.load(Relaxed), 2);

    assert_eq!(enable_site(handle), 0);
    assert_eq!(std::hint::black_box(sample_target(4, 1)), 15);
    assert_eq!(ENTRY_HITS.load(Relaxed), 3);

    // Concurrent control-plane calls must serialize safely via internal lock.
    let barrier = Barrier::new(4);
    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                barrier.wait();
                for _ in 0..64 {
                    let _ = set_leave_site(handle, Some(on_leave));
                    let _ = set_leave_site(handle, None);
                    let _ = detach_site(handle);
                    let _ = enable_site(handle);
                }
            });
        }
    });

    assert_eq!(detach_site(handle), 0);
    assert_eq!(reclaim_quiescent_site(handle), 0);
}

static STACK_ARGS_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static STACK_ARGS_LEAVES: AtomicUsize = AtomicUsize::new(0);
static STACK_ARGS_RET: AtomicU64 = AtomicU64::new(0);

extern "C" fn on_stack_entry(_: &mut Context, _: usize) {
    STACK_ARGS_ENTRIES.fetch_add(1, Relaxed);
}

extern "C" fn on_stack_leave(ctx: &mut Context, _: usize) {
    STACK_ARGS_LEAVES.fetch_add(1, Relaxed);
    STACK_ARGS_RET.store(ctx.retval, Relaxed);
}

#[inline(never)]
extern "C" fn stack_args_target(
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
    g: u64,
    h: u64,
    i: u64,
    j: u64,
) -> u64 {
    std::hint::black_box(
        a.wrapping_add(b)
            .wrapping_add(c)
            .wrapping_add(d)
            .wrapping_add(e)
            .wrapping_add(f)
            .wrapping_add(g.wrapping_mul(10))
            .wrapping_add(h.wrapping_mul(100))
            .wrapping_add(i.wrapping_mul(1000))
            .wrapping_add(j.wrapping_mul(10000)),
    )
}

#[test]
fn auto_stack_frame_preserves_stack_args_and_unwind() {
    // Verify the static analyzer distinguishes register-only vs stack-arg functions directly.
    #[cfg(target_arch = "x86_64")]
    {
        // push rbp; mov rbp, rsp; mov rax, rdi; add rax, rsi; pop rbp; ret
        let reg_fn = [
            0x55, 0x48, 0x89, 0xe5, 0x48, 0x89, 0xf8, 0x48, 0x01, 0xf0, 0x5d, 0xc3,
        ];
        assert!(verihook::engine::stack_args::register_only(
            &reg_fn, 0, false
        ));
        // mov rax, [rsp + 8]; ret  (reads 7th arg on stack)
        let stack_fn = [0x48, 0x8b, 0x44, 0x24, 0x08, 0xc3];
        assert!(!verihook::engine::stack_args::register_only(
            &stack_fn, 0, false
        ));
        // push rbp; mov rbp, rsp; mov rax, [rbp + 16]; pop rbp; ret
        let fp_stack_fn = [0x55, 0x48, 0x89, 0xe5, 0x48, 0x8b, 0x45, 0x10, 0x5d, 0xc3];
        assert!(!verihook::engine::stack_args::register_only(
            &fp_stack_fn,
            0,
            false
        ));
    }
    // Live 10-argument target reads 4 stack arguments; auto mode must fall back cleanly.
    let mut handle = SiteHandle::NONE;
    let opts = Options {
        entry: Some(on_stack_entry),
        leave: Some(on_stack_leave),
        replace: None,
        user: 0x5678,
        flags: IH_LIVE,
    };
    let target = stack_args_target as *const () as usize;
    assert_eq!(attach_site(target, &opts, &mut handle), 0);
    let expected = 1 + 2 + 3 + 4 + 5 + 6 + 70 + 800 + 9000 + 100000;
    let out = std::hint::black_box(stack_args_target(1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    assert_eq!(out, expected);
    assert_eq!(STACK_ARGS_ENTRIES.load(Relaxed), 1);
    assert_eq!(STACK_ARGS_LEAVES.load(Relaxed), 1);
    assert_eq!(STACK_ARGS_RET.load(Relaxed), expected);
    assert_eq!(detach_site(handle), 0);
    assert_eq!(reclaim_quiescent_site(handle), 0);
}
