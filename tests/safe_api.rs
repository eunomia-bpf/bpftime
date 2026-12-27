#![deny(unsafe_op_in_unsafe_fn)]

use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::thread;
use verihook::{Context, Handler, Hook, HookConfig, IH_LIVE, IH_QUIESCENT};

// Apple Silicon W^X denies transient RWX (`IH_LIVE`) on non-JIT text pages.
const ATTACH_FLAGS: u64 = if cfg!(target_os = "macos") {
    IH_QUIESCENT
} else {
    IH_LIVE
};

#[forbid(unsafe_code)]
mod safe_ops {
    use verihook::{strip_pac, Context, Handler, Hook};

    pub fn set_override(ctx: &mut Context, value: u64) {
        ctx.set_override(value);
    }
    pub fn strip(pc: u64) -> u64 {
        strip_pac(pc)
    }
    pub fn detach<H: Handler<T>, T: Sync + 'static>(hook: &Hook<H, T>) -> Result<(), i32> {
        hook.detach()
    }
    pub fn enable<H: Handler<T>, T: Sync + 'static>(hook: &Hook<H, T>) -> Result<(), i32> {
        hook.enable()
    }
    pub fn set_leave<H: Handler<T>, T: Sync + 'static>(
        hook: &Hook<H, T>,
        on: bool,
    ) -> Result<(), i32> {
        hook.set_leave(on)
    }
}

struct ProbeState {
    entries: AtomicUsize,
    leaves: AtomicUsize,
    replaces: AtomicUsize,
    last_arg0: AtomicU64,
    last_retval: AtomicU64,
    override_trigger: AtomicU64,
}

impl ProbeState {
    const fn new(trigger: u64) -> Self {
        Self {
            entries: AtomicUsize::new(0),
            leaves: AtomicUsize::new(0),
            replaces: AtomicUsize::new(0),
            last_arg0: AtomicU64::new(0),
            last_retval: AtomicU64::new(0),
            override_trigger: AtomicU64::new(trigger),
        }
    }
}

struct FullHandler;
impl Handler<ProbeState> for FullHandler {
    fn on_entry(ctx: &mut Context, state: &'static ProbeState) {
        state.entries.fetch_add(1, Relaxed);
        state.last_arg0.store(ctx.args[0], Relaxed);
    }
    fn on_leave(ctx: &mut Context, state: &'static ProbeState) {
        state.leaves.fetch_add(1, Relaxed);
        state.last_retval.store(ctx.retval, Relaxed);
    }
    fn on_replace(ctx: &mut Context, state: &'static ProbeState) {
        state.replaces.fetch_add(1, Relaxed);
        if ctx.args[0] == state.override_trigger.load(Relaxed) {
            safe_ops::set_override(ctx, 777);
        }
    }
}

static UNIT_HITS: AtomicUsize = AtomicUsize::new(0);
struct UnitHandler;
impl Handler for UnitHandler {
    fn on_entry(_ctx: &mut Context, _state: &'static ()) {
        UNIT_HITS.fetch_add(1, Relaxed);
    }
}

#[cfg(not(target_os = "macos"))]
macro_rules! define_target {
    ($name:ident, $bias:expr) => {
        #[inline(never)]
        extern "C" fn $name(a: u64, b: u64) -> u64 {
            let mut acc = a.wrapping_mul(3).wrapping_add(b).wrapping_add($bias);
            for i in 0..4u64 {
                acc = black_box(acc.wrapping_add(i));
            }
            acc
        }
    };
}

#[cfg(not(target_os = "macos"))]
define_target!(target_lifecycle, 1);
#[cfg(not(target_os = "macos"))]
define_target!(target_unit, 2);
#[cfg(not(target_os = "macos"))]
define_target!(target_shared, 3);
#[cfg(not(target_os = "macos"))]
define_target!(target_c0, 10);
#[cfg(not(target_os = "macos"))]
define_target!(target_c1, 20);
#[cfg(not(target_os = "macos"))]
define_target!(target_c2, 30);
#[cfg(not(target_os = "macos"))]
define_target!(target_c3, 40);

// On macOS static test binaries, isolate each target on its own page in a
// dedicated executable section so it never shares a page with verihook's
// `__TEXT,__text` (which `darwin::protect` refuses to drop execute on under
// `IH_QUIESCENT`).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
core::arch::global_asm!(
    ".section __TEXT,__ihprobe,regular,pure_instructions",
    ".macro VH_TARGET name, bias",
    ".p2align 14",
    ".globl _\\name",
    "_\\name:",
    "nop",
    "add x0, x0, x0, lsl #1",
    "add x0, x0, x1",
    "add x0, x0, #(\\bias + 6)",
    "ret",
    ".endm",
    "VH_TARGET target_lifecycle, 1",
    "VH_TARGET target_unit, 2",
    "VH_TARGET target_shared, 3",
    "VH_TARGET target_c0, 10",
    "VH_TARGET target_c1, 20",
    "VH_TARGET target_c2, 30",
    "VH_TARGET target_c3, 40",
    ".space 16384",
    ".text",
);

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
core::arch::global_asm!(
    ".section __TEXT,__ihprobe,regular,pure_instructions",
    ".macro VH_TARGET name, bias",
    ".p2align 12",
    ".globl _\\name",
    "_\\name:",
    ".byte 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00",
    "lea rax, [rdi + rdi*2]",
    "add rax, rsi",
    "add rax, \\bias + 6",
    "ret",
    ".endm",
    "VH_TARGET target_lifecycle, 1",
    "VH_TARGET target_unit, 2",
    "VH_TARGET target_shared, 3",
    "VH_TARGET target_c0, 10",
    "VH_TARGET target_c1, 20",
    "VH_TARGET target_c2, 30",
    "VH_TARGET target_c3, 40",
    ".space 16384",
    ".text",
);

#[cfg(target_os = "macos")]
unsafe extern "C" {
    safe fn target_lifecycle(a: u64, b: u64) -> u64;
    safe fn target_unit(a: u64, b: u64) -> u64;
    safe fn target_shared(a: u64, b: u64) -> u64;
    safe fn target_c0(a: u64, b: u64) -> u64;
    safe fn target_c1(a: u64, b: u64) -> u64;
    safe fn target_c2(a: u64, b: u64) -> u64;
    safe fn target_c3(a: u64, b: u64) -> u64;
}

fn call(f: extern "C" fn(u64, u64) -> u64, a: u64, b: u64) -> u64 {
    black_box(f)(black_box(a), black_box(b))
}

#[test]
fn safe_hook_lifecycle_and_override() {
    static STATE: ProbeState = ProbeState::new(42);
    let baseline = call(target_lifecycle, 10, 5);
    assert_eq!(baseline, 10 * 3 + 5 + 1 + 6);

    let cfg = HookConfig {
        entry: true,
        leave: true,
        replace: true,
        flags: ATTACH_FLAGS,
    };
    // SAFETY: `target_lifecycle` is a valid dedicated test function entry.
    let hook = unsafe {
        Hook::<FullHandler, ProbeState>::attach(target_lifecycle as *const () as usize, &STATE, cfg)
    }
    .unwrap_or_else(|(_, e)| panic!("attach failed: {e}"));

    assert_eq!(call(target_lifecycle, 10, 5), baseline);
    assert_eq!(STATE.entries.load(Relaxed), 1);
    assert_eq!(STATE.leaves.load(Relaxed), 1);
    assert_eq!(STATE.replaces.load(Relaxed), 1);
    assert_eq!(STATE.last_arg0.load(Relaxed), 10);
    assert_eq!(STATE.last_retval.load(Relaxed), baseline);

    // Override skips original execution and leave callback.
    assert_eq!(call(target_lifecycle, 42, 5), 777);
    assert_eq!(STATE.entries.load(Relaxed), 2);
    assert_eq!(STATE.replaces.load(Relaxed), 2);
    assert_eq!(STATE.leaves.load(Relaxed), 1);

    // Dynamic leave toggle (safe).
    safe_ops::set_leave(&hook, false).unwrap();
    assert_eq!(call(target_lifecycle, 10, 5), baseline);
    assert_eq!(STATE.entries.load(Relaxed), 3);
    assert_eq!(STATE.leaves.load(Relaxed), 1);

    safe_ops::set_leave(&hook, true).unwrap();
    assert_eq!(call(target_lifecycle, 10, 5), baseline);
    assert_eq!(STATE.leaves.load(Relaxed), 2);

    // Reclaiming an active hook must fail and return ownership of the Hook.
    // SAFETY: Single-threaded test; no concurrent calls to `target_lifecycle`.
    let Err((hook, rc)) = (unsafe { hook.reclaim_quiescent() }) else {
        panic!("reclaim of active hook unexpectedly succeeded");
    };
    assert!(rc < 0);

    // Detach disables callbacks and override; enable turns them back on (safe).
    safe_ops::detach(&hook).unwrap();
    assert_eq!(call(target_lifecycle, 42, 5), 42 * 3 + 5 + 1 + 6);
    assert_eq!(STATE.entries.load(Relaxed), 4);

    safe_ops::enable(&hook).unwrap();
    assert_eq!(call(target_lifecycle, 42, 5), 777);
    assert_eq!(STATE.entries.load(Relaxed), 5);

    safe_ops::detach(&hook).unwrap();
    // SAFETY: Single-threaded test; no concurrent calls or pending returns remain.
    if let Err((_, rc)) = unsafe { hook.reclaim_quiescent() } {
        panic!("reclaim failed: {rc}");
    }
    assert_eq!(call(target_lifecycle, 42, 5), 42 * 3 + 5 + 1 + 6);
}

#[test]
fn safe_hook_default_unit_state() {
    let cfg = HookConfig {
        entry: true,
        flags: ATTACH_FLAGS,
        ..HookConfig::default()
    };
    let before = UNIT_HITS.load(Relaxed);
    // SAFETY: `target_unit` is a valid dedicated test function entry.
    let hook = unsafe { Hook::<UnitHandler>::attach(target_unit as *const () as usize, &(), cfg) }
        .unwrap_or_else(|(_, e)| panic!("unit attach failed: {e}"));
    let _ = call(target_unit, 3, 4);
    assert!(UNIT_HITS.load(Relaxed) > before);
    safe_ops::detach(&hook).unwrap();
    // SAFETY: Single-threaded test; no concurrent calls or pending returns remain.
    if let Err((_, rc)) = unsafe { hook.reclaim_quiescent() } {
        panic!("unit reclaim failed: {rc}");
    }
}

#[test]
fn safe_context_override_and_strip_pac() {
    let mut ctx = Context {
        args: [0; 8],
        retval: 0,
        sp: 0,
        ip: 0,
        flags: 0,
        override_value: 0,
        overridden: 0,
        gpr: [0; 32],
    };
    safe_ops::set_override(&mut ctx, 0xdead_beef);
    assert_eq!(ctx.overridden, 1);
    assert_eq!(ctx.override_value, 0xdead_beef);

    assert_eq!(safe_ops::strip(0), 0);
    let sample = 0x0000_1234_5678_9abc;
    assert_eq!(safe_ops::strip(sample) & 0x0000_ffff_ffff_ffff, sample);
}

#[test]
fn safe_error_handling_and_got_find() {
    let cfg = HookConfig {
        entry: true,
        flags: ATTACH_FLAGS,
        ..HookConfig::default()
    };
    // SAFETY: Null target is explicitly rejected with -EINVAL before touching memory.
    let Err((h, rc)) = (unsafe { Hook::<UnitHandler>::attach(0, &(), cfg) }) else {
        panic!("null target attach unexpectedly succeeded");
    };
    assert!(h.is_none());
    assert_eq!(rc, -22);

    // SAFETY: Single-threaded test with no concurrent dlopen/dlclose.
    assert!(unsafe { verihook::got_find(c"/nonexistent-verihook-module.so", c"abs") }.is_err());
    assert!(unsafe { verihook::got_find(c"", c"verihook_nonexistent_got_symbol") }.is_err());

    // If a GOT slot is resolvable in the test binary, verify attach_got rejects
    // invalid flags before mutating the slot.
    let slot = unsafe {
        verihook::got_find(c"", c"__cxa_atexit").or_else(|_| verihook::got_find(c"", c"malloc"))
    };
    if let Ok(slot) = slot {
        let bad = HookConfig {
            entry: true,
            flags: u64::MAX,
            ..HookConfig::default()
        };
        // SAFETY: `bad.flags` is rejected by `lifecycle::plan` before touching the slot.
        let Err((h, rc)) = (unsafe { Hook::<UnitHandler>::attach_got(slot, &(), bad) }) else {
            panic!("invalid-flag attach_got unexpectedly succeeded");
        };
        assert!(h.is_none());
        assert_eq!(rc, -22);
    }
}

#[test]
fn safe_concurrent_control_plane() {
    static SHARED_STATE: ProbeState = ProbeState::new(u64::MAX);
    let cfg = HookConfig {
        entry: true,
        leave: true,
        replace: false,
        flags: ATTACH_FLAGS,
    };

    // Exercise Send + Sync on Hook across threads toggling detach/enable/set_leave.
    // SAFETY: `target_shared` is a valid dedicated test function entry.
    let shared = Arc::new(
        unsafe {
            Hook::<FullHandler, ProbeState>::attach(
                target_shared as *const () as usize,
                &SHARED_STATE,
                cfg,
            )
        }
        .unwrap_or_else(|(_, e)| panic!("shared attach failed: {e}")),
    );
    let mut handles = Vec::new();
    for tid in 0..4usize {
        let h = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            for iter in 0..10usize {
                let _ = safe_ops::set_leave(&h, (tid + iter) % 2 == 0);
                let _ = safe_ops::detach(&h);
                let _ = safe_ops::enable(&h);
                assert_eq!(
                    call(target_shared, iter as u64, tid as u64),
                    (iter as u64) * 3 + (tid as u64) + 3 + 6
                );
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let shared = Arc::try_unwrap(shared).ok().expect("unique owner");
    let _ = safe_ops::detach(&shared);
    // SAFETY: All worker threads joined; no thread executes `target_shared`.
    if let Err((_, rc)) = unsafe { shared.reclaim_quiescent() } {
        panic!("shared reclaim failed: {rc}");
    }

    // Exercise concurrent attach/detach/reclaim across distinct targets through the CONTROL lock.
    let targets: [extern "C" fn(u64, u64) -> u64; 4] = [target_c0, target_c1, target_c2, target_c3];
    let mut workers = Vec::new();
    for (i, f) in targets.into_iter().enumerate() {
        workers.push(thread::spawn(move || {
            for _ in 0..8 {
                // SAFETY: Each worker exclusively owns its distinct target function `f`.
                let hook =
                    unsafe { Hook::<UnitHandler>::attach(f as *const () as usize, &(), cfg) }
                        .unwrap_or_else(|(_, e)| panic!("concurrent attach {i} failed: {e}"));
                let _ = call(f, i as u64, 1);
                safe_ops::set_leave(&hook, false).unwrap();
                safe_ops::detach(&hook).unwrap();
                safe_ops::enable(&hook).unwrap();
                safe_ops::detach(&hook).unwrap();
                // SAFETY: No other thread calls `f`; all calls on this thread returned.
                if let Err((_, rc)) = unsafe { hook.reclaim_quiescent() } {
                    panic!("concurrent reclaim {i} failed: {rc}");
                }
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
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
    #[cfg(target_arch = "x86_64")]
    {
        let reg_fn = [
            0x55, 0x48, 0x89, 0xe5, 0x48, 0x89, 0xf8, 0x48, 0x01, 0xf0, 0x5d, 0xc3,
        ];
        assert!(verihook::engine::stack_args::register_only(
            &reg_fn, 0, false
        ));
        let stack_fn = [0x48, 0x8b, 0x44, 0x24, 0x08, 0xc3];
        assert!(!verihook::engine::stack_args::register_only(
            &stack_fn, 0, false
        ));
        let fp_stack_fn = [0x55, 0x48, 0x89, 0xe5, 0x48, 0x8b, 0x45, 0x10, 0x5d, 0xc3];
        assert!(!verihook::engine::stack_args::register_only(
            &fp_stack_fn,
            0,
            false
        ));
    }
    static STACK_STATE: ProbeState = ProbeState::new(u64::MAX);
    let cfg = HookConfig {
        entry: true,
        leave: true,
        flags: ATTACH_FLAGS,
        ..HookConfig::default()
    };
    let hook = unsafe {
        Hook::<FullHandler, ProbeState>::attach(
            stack_args_target as *const () as usize,
            &STACK_STATE,
            cfg,
        )
    }
    .unwrap_or_else(|(_, e)| panic!("stack_args_target attach failed: {e}"));
    let expected = 1 + 2 + 3 + 4 + 5 + 6 + 70 + 800 + 9000 + 100000;
    let out = black_box(stack_args_target(1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    assert_eq!(out, expected);
    assert_eq!(STACK_STATE.entries.load(Relaxed), 1);
    assert_eq!(STACK_STATE.leaves.load(Relaxed), 1);
    assert_eq!(STACK_STATE.last_retval.load(Relaxed), expected);
    safe_ops::detach(&hook).unwrap();
    if let Err((_, rc)) = unsafe { hook.reclaim_quiescent() } {
        panic!("stack_args_target reclaim failed: {rc}");
    }
}
