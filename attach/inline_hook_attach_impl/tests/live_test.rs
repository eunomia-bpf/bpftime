// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
const ENTRY: i32 = TYPES[0];
const LEAVE: i32 = TYPES[1];
use bpftime_attach_common::uprobe;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::{ffi::CString, format, sync::MutexGuard, thread, vec::Vec};
const FILTER: i32 = 1008;
const REPLACE: i32 = 1009;
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().expect("serial lock")
}

// Keep aligned patch windows on a page with no unrelated code. The jump
// round trip stays entirely in assembly so no Rust frame is abandoned.
core::arch::global_asm!(
    r#"
    .pushsection .text.inline_sum,"ax"; .balign 65536
    .global inline_sum, inline_nested, inline_invoke, inline_sites, jump_test, stack_call_arg
    .global stack_entry, stack_caller, stack_recursive, stack_inner, stack_outer
    .type inline_sum,%function
    "#,
    #[cfg(target_arch = "x86_64")]
    r#"
    .macro patch_window
        .byte 0x48,0x8d,0xa4,0x24,0,0,0,0
    .endm
inline_sum:      patch_window
    mov rax,rdi
    add rax,rsi; add rax,rdx
    add rax,rcx; add rax,r8; add rax,r9
    ret
    .size inline_sum,.-inline_sum

    .balign 16
inline_nested:   patch_window
    dec rdi; jz 2f
    push rbp; mov rbp,rsp
    call inline_nested
stack_recursive: pop rbp; inc rax; ret
2:  mov eax,1; ret

    .balign 16
inline_invoke:   .cfi_startproc; patch_window
    sub rsp,8; .cfi_adjust_cfa_offset 8
    call rdi
    add rsp,8; .cfi_adjust_cfa_offset -8
    ret; .cfi_endproc
stack_entry:     push rbp; mov rbp,0x4000000000000000
    call stack_caller
stack_outer:     pop rbp; ret
    .balign 16
stack_caller:    patch_window
    push rbp; mov rbp,rsp
    call inline_nested
stack_inner:     pop rbp; ret
    .balign 16
stack_call_arg:  patch_window
    call 1f; ret
1:  mov rax,[rsp+16]; ret
    .purgem patch_window

jump_test:       sub rsp,520
    mov rdi,rsp; call _setjmp
    test eax,eax; jnz 3f
    lea rdi,[rip+4f]; call inline_invoke
    xor eax,eax
3:  add rsp,520; ret
4:  lea rdi,[rsp+24]; mov esi,1; jmp longjmp

    .balign 8
inline_sites:    .rept 128
    mov eax,0; ret; .balign 8
    .endr
    .global inline_short, inline_endbr, inline_equal, inline_offset
inline_short:    .fill 16,1,0x90; ret
    .balign 8
inline_endbr:    endbr64
    push rbp; mov rbp,rsp
    pop rbp; ret
    .balign 8
inline_equal:    cmp edi,0
    .balign 8
inline_offset:   mov eax,0; sete al; ret

    .global inline_leaf, inline_note
inline_leaf:
    mov qword ptr [rsp-8],42
    mov qword ptr [rsp-16],4660
    mov qword ptr [rsp-24],5678
    mov rdi,rsp
inline_note:     nop
    mov rax,[rsp-8]
    add rax,[rsp-16]
    add rax,[rsp-24]
    ret
    "#,
    #[cfg(target_arch = "aarch64")]
    r#"
inline_sum:      nop
    add x0,x0,x1; add x0,x0,x2
    add x0,x0,x3; add x0,x0,x4; add x0,x0,x5
    ret
    .size inline_sum,.-inline_sum

    .balign 16
inline_nested:   nop
    subs x0,x0,#1; b.eq 2f
    stp x29,x30,[sp,#-16]!; mov x29,sp
    bl inline_nested
stack_recursive: ldp x29,x30,[sp],#16
2:  add x0,x0,#1; ret

    .balign 16
inline_invoke:   .cfi_startproc; nop
    str x30,[sp,#-16]!
    .cfi_adjust_cfa_offset 16; .cfi_offset x30,-16
    blr x0
    ldr x30,[sp],#16
    .cfi_adjust_cfa_offset -16; .cfi_restore x30
    ret; .cfi_endproc
stack_entry:     stp x29,x30,[sp,#-16]!
    mov x29,#0x4000000000000000
    bl stack_caller
stack_outer:     ldp x29,x30,[sp],#16; ret
    .balign 16
stack_caller:    nop
    stp x29,x30,[sp,#-16]!; mov x29,sp
    bl inline_nested
stack_inner:     ldp x29,x30,[sp],#16; ret
    .balign 16
stack_call_arg:  nop
    str x30,[sp,#-16]!; bl 1f; ldr x30,[sp],#16; ret
1:  ldr x0,[sp,#16]; ret

jump_test:       str x30,[sp,#-16]!; sub sp,sp,#512
    mov x0,sp; bl _setjmp
    cbnz w0,3f
    adr x0,4f; bl inline_invoke
    mov w0,0
3:  add sp,sp,#512; ldr x30,[sp],#16; ret
4:  add x0,sp,#16; mov w1,1; b longjmp

    .balign 8
inline_sites:    .rept 128
    nop; ret
    .endr
    "#,
    ".balign 65536",
    ".popsection",
);
unsafe extern "C-unwind" {
    safe fn inline_invoke(f: extern "C-unwind" fn());
}
unsafe extern "C" {
    safe fn inline_sum(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64;
    fn inline_nested(n: i64) -> i64;
    // The outermost record points to an aligned, inaccessible address.
    fn stack_entry(depth: i64) -> i64;
    fn stack_caller();
    fn stack_recursive();
    fn stack_inner();
    fn stack_outer();
    safe fn jump_test() -> i32;
    static mut inline_sites: [[u8; 8]; 128];
    fn __errno_location() -> *mut i32;
    fn fork() -> i32;
    fn alarm(seconds: u32);
    fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
    fn _exit(rc: i32) -> !;
    safe fn stack_call_arg(_: W, _: W, _: W, _: W, _: W, _: W, _: W, _: W, _: W) -> W;
    safe fn _Unwind_Backtrace(v: extern "C" fn(Addr, usize) -> i32, arg: usize) -> i32;
    safe fn _Unwind_GetIP(ctx: Addr) -> usize;
}
type W = i64;
#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    safe fn inline_short();
    safe fn inline_endbr();
    safe fn inline_equal(value: i32) -> i32;
    fn inline_offset();
    safe fn inline_leaf() -> i64;
    fn inline_note();
}
fn sum() -> i64 {
    inline_sum(1, 2, 3, 4, 5, 6)
}
// Always reap before the parent releases any blocked callback.
fn child_ok(check: impl FnOnce() -> bool) -> bool {
    let mut status = 0;
    unsafe {
        let child = fork();
        if child == 0 {
            alarm(5);
            _exit(i32::from(!check()));
        }
        child > 0 && waitpid(child, &mut status, 0) == child && status == 0
    }
}

#[derive(Default)]
struct Probe {
    calls: AtomicUsize,
    regs: std::sync::Mutex<Vec<u64>>,
    hold: AtomicBool,
    remove: i32,
    zero: AtomicBool,
}
impl Probe {
    fn link(&self, pc: Addr, kind: i32) -> i32 {
        fn run(ctx: usize, buf: &mut [u8]) -> Result<u64, i32> {
            unsafe {
                let p = &*(ctx as *const Probe);
                let words = if cfg!(target_arch = "x86_64") { 21 } else { 34 };
                return_if!(buf.len() != words * 8, Err(-22));
                if p.remove != 0 {
                    assert_eq!(try_detach(p.remove), -16);
                }
                *p.regs.lock().expect("probe regs") =
                    core::slice::from_raw_parts(buf.as_ptr().cast(), buf.len() / 8).to_vec();
                p.calls.fetch_add(1, Release);
                wait_while(|| p.hold.load(Acquire));
                if p.zero.load(Relaxed) {
                    assert_eq!(set_override(0), 0);
                }
                Ok(42)
            }
        }
        let cb = Callback::Fn(run, core::ptr::from_ref(self) as usize);
        let id = try_attach(pc, kind, cb);
        assert!(id > 0, "attach: {id}");
        id
    }
    fn add(&self, kind: i32) -> i32 {
        self.link(inline_sum as Addr, kind)
    }
    fn count(&self) -> usize {
        self.calls.load(Acquire)
    }
    fn reg(&self, i: usize) -> u64 {
        self.regs.lock().expect("probe regs")[i]
    }
}
fn try_attach(pc: Addr, kind: i32, cb: Callback) -> i32 {
    let r = with_attach_writer(|g| InlineHook.attach(g, cb, pc as usize, kind));
    r.unwrap_or(Err(-16)).unwrap_or_else(|e| e)
}
fn try_detach(id: i32) -> i32 {
    with_attach_writer(|g| InlineHook.detach(g, id)).unwrap_or(-16)
}
fn unlink(ids: &[i32]) {
    ids.iter().for_each(|&id| assert_eq!(try_detach(id), 0));
}
fn wait_while(f: impl Fn() -> bool) {
    while f() {
        thread::yield_now();
    }
}
fn reclaim(expected: i32) {
    assert_eq!(crate::reclaim_quiescent(), expected);
}
const RET: usize = if cfg!(target_arch = "x86_64") { 10 } else { 0 };

#[test]
fn shared_site_arguments_filters_and_detach() {
    let (_guard, [a, b, leave, filter, replace]) = (serial(), <[Probe; 5]>::default());
    let (first, second, last) = (a.add(ENTRY), b.add(ENTRY), leave.add(LEAVE));
    unsafe {
        *__errno_location() = 33;
        assert_eq!(sum(), 21);
        assert_eq!(*__errno_location(), 33);
    }
    assert_eq!([a.count(), b.count(), leave.count()], [1, 1, 1]);
    let entry = a.regs.lock().expect("entry regs");
    #[cfg(target_arch = "x86_64")]
    let (args, ip, sp) = ([14, 13, 12, 11, 9, 8], 16, 19);
    #[cfg(target_arch = "aarch64")]
    let (args, ip, sp) = ([0, 1, 2, 3, 4, 5], 32, 31);
    assert_eq!(args.map(|i| entry[i]), [1, 2, 3, 4, 5, 6]);
    let ip_v = inline_sum as Addr as u64;
    let leave_sp = if cfg!(target_arch = "x86_64") {
        entry[sp].wrapping_add(8)
    } else {
        entry[sp]
    };
    assert_eq!(
        (leave.reg(RET), entry[ip], leave.reg(sp)),
        (21, ip_v, leave_sp)
    );
    assert_ne!(leave.reg(ip), ip_v);
    #[cfg(target_arch = "x86_64")]
    assert_eq!([entry[17], entry[20]], [0x33, 0x2b]);
    #[cfg(target_arch = "aarch64")]
    assert_eq!(entry[33] & 15, 0);
    drop(entry);
    unlink(&[first, last]);
    let id = filter.add(FILTER);
    assert_eq!(sum(), 21);
    filter.zero.store(true, Relaxed);
    assert_eq!((sum(), [a.count(), b.count()]), (0, [1, 3]));
    unlink(&[id, second]);
    assert_eq!(sum(), 21);
    let id = replace.add(REPLACE);
    assert_eq!(sum(), 42);
    unlink(&[id]);
    reclaim(0);
    assert_eq!(sum(), 21);
}

#[test]
fn entry_only_allows_unwind_and_longjmp() {
    let _guard = serial();
    extern "C-unwind" fn unwind() {
        std::panic::panic_any(42);
    }
    static UNWIND: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    extern "C" fn visit(ctx: Addr, caller: usize) -> i32 {
        let ip = _Unwind_GetIP(ctx);
        UNWIND[0].fetch_add(1, Relaxed);
        UNWIND[1].fetch_add(usize::from(ip > caller && ip < caller + 256), Relaxed);
        0
    }
    extern "C-unwind" fn backtrace() {
        _Unwind_Backtrace(visit, call_probed as *const () as usize);
    }
    #[inline(never)]
    fn call_probed() -> usize {
        inline_invoke(backtrace);
        core::hint::black_box(1)
    }
    let exits = || {
        let err = std::panic::catch_unwind(|| inline_invoke(unwind)).expect_err("unwind");
        assert_eq!(err.downcast_ref::<i32>(), Some(&42));
        assert_eq!(jump_test(), 1);
    };
    let [a, b] = <[Probe; 2]>::default();
    let id = a.link(inline_invoke as Addr, ENTRY);
    exits();
    assert_eq!(a.count(), 2);
    let ret = b.link(inline_invoke as Addr, LEAVE);
    UNWIND.iter().for_each(|u| u.store(0, Relaxed));
    assert_eq!(call_probed(), 1);
    assert!(b.count() == 1 && UNWIND[0].load(Relaxed) > 5 && UNWIND[1].load(Relaxed) == 1);
    unlink(&[ret]);
    exits();
    assert_eq!([a.count(), b.count()], [5, 1]);
    unlink(&[id]);
    reclaim(0);
}

#[test]
fn direct_call_stack_arg_fails_closed() {
    let _guard = serial();
    let ok = |c: &[u8], a| vh::engine::stack_args::register_only(c, 0, a);
    // verihook#26 counterexamples (x86 call+ret, call+ud2; arm64 bl) fail closed.
    assert!(!ok(b"\xe8\x01\0\0\0\xc3\x48\x8b\x44\x24\x10\xc3", false));
    assert!(!ok(
        b"\xe8\x02\0\0\0\x0f\x0b\x48\x8b\x44\x24\x10\xc3",
        false
    ));
    let arm =
        b"\xfe\x0f\x1f\xf8\x03\0\0\x94\xfe\x07\x41\xf8\xc0\x03\x5f\xd6\xe0\x0b\x40\xf9\xc0\x03\x5f\xd6";
    assert!(!ok(arm, true));
    assert!(ok(b"\x48\x89\xf8\xc3", false) && ok(b"\0\0\x01\x8b\xc0\x03\x5f\xd6", true));
    let leave = Probe::default();
    let id = leave.link(stack_call_arg as Addr, LEAVE);
    let got = stack_call_arg(1, 2, 3, 4, 5, 6, 77, 8, 77);
    assert_eq!((got, leave.count(), leave.reg(RET)), (77, 1, 77));
    unlink(&[id]);
    reclaim(0);
}

#[test]
fn recursive_returns_and_reclaim_while_another_site_is_live() {
    let (_guard, [mut busy, entry, leave, other]) = (serial(), <[Probe; 4]>::default());

    let nested = |depth| assert_eq!(unsafe { inline_nested(depth) }, depth);
    let pc = inline_nested as Addr;
    let bytes = || unsafe { pc.cast::<[u8; 8]>().read() };
    let original = bytes();
    let (e, l) = (entry.link(pc, ENTRY), leave.link(pc, LEAVE));
    let id = other.add(ENTRY);
    assert_eq!(sum(), 21);
    unlink(&[e, l]);
    assert_eq!(sum(), 21);
    nested(2);
    assert_eq!([&other, &entry, &leave].map(Probe::count), [2, 0, 0]);
    reclaim(-16);
    assert_eq!(bytes(), original);
    unlink(&[id]);
    reclaim(0);
    // Return-stack TLS holds 22 nested frames (within 592-byte late-dlopen budget).
    let id = leave.link(pc, LEAVE);
    nested(22);
    assert_eq!((leave.count(), leave.reg(RET)), (22, 22));
    // Deeper recursion still returns cleanly without corrupting the return stack.
    nested(64);
    assert_eq!(leave.count(), 44);
    unlink(&[id]);
    reclaim(0);
    for i in 1..=2048 {
        busy.remove = busy.add(ENTRY);
        assert_eq!((sum(), busy.count()), (21, i));
        unlink(&[busy.remove]);
    }
    reclaim(0);
}

#[test]
fn map_files_and_self_resolution() {
    let maps = std::fs::read("/proc/self/maps").expect("maps");
    let (v, _) = bpftime_attach_common::maps::find(&maps, inline_sum as usize).expect("mapping");
    let path = |p: &dyn core::fmt::Display| format!("/proc/{p}/map_files/{:x}-{:x}", v.lo, v.hi);
    for module in ["", &path(&"self"), &path(&std::process::id())] {
        assert!(module.is_empty() || uprobe::is_module_mapped(&CString::new(module).expect("NUL")));
        let spec = CString::new(format!("{module}:inline_sum")).expect("spec cstring");
        assert_eq!(uprobe::parse(&spec), Ok(inline_sum as usize));
    }
}

#[test]
fn append_fork_and_detach_during_dispatch() {
    let (_guard, [a, b]) = (serial(), <[Probe; 2]>::default());
    a.hold.store(true, Release);
    let first = a.add(ENTRY);
    let worker = thread::spawn(sum);
    wait_while(|| a.count() == 0 && !worker.is_finished());
    let second = b.add(ENTRY);
    let passed = child_ok(|| {
        let rc = try_detach(first);
        unlink(&[second]);
        rc == 0 && sum() == 21 && b.count() == 0
    });
    let rc = try_detach(first);
    a.hold.store(false, Release);
    assert_eq!((worker.join().expect("join"), passed, rc), (21, true, -16));
    assert_eq!(([a.count(), b.count()], sum()), ([1, 0], 21));
    assert_eq!([a.count(), b.count()], [2, 1]);
    unlink(&[first, second]);
    reclaim(0);
    assert_eq!((sum(), [a.count(), b.count()]), (21, [2, 1]));
}

#[test]
fn live_over_64_sites() {
    let _guard = serial();
    // Each x86 site starts with a five-byte mov, followed by ret and padding.
    let probe = Probe::default();
    let base = (&raw mut inline_sites).cast::<[u8; 8]>();
    let site = |i| base.wrapping_add(i).cast();
    let ids: [_; 128] = core::array::from_fn(|i| probe.link(site(i), ENTRY));
    for i in 0..ids.len() {
        unsafe { core::mem::transmute::<Addr, extern "C" fn()>(site(i))() };
    }
    assert_eq!(probe.count(), ids.len());
    unlink(&ids);
    reclaim(0);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_mid_function_preserves_flags() {
    let _guard = serial();
    // Probe between cmp and sete. Both the callback and host need the zero flag.
    let probe = Probe::default();
    let id = probe.link(inline_offset as Addr, ENTRY);
    for value in [0, 1] {
        assert_eq!(inline_equal(value), i32::from(value == 0));
        assert_eq!(probe.reg(18) & (1 << 6) != 0, value == 0);
    }
    unlink(&[id]);
    reclaim(0);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_mid_function_preserves_usdt_red_zone() {
    let _guard = SERIAL.lock().unwrap();
    // A one-byte USDT NOP needs a relocatable patch in a single-threaded child.
    assert!(child_ok(|| {
        static HITS: AtomicUsize = AtomicUsize::new(0);
        fn capture(_: usize, buf: &mut [u8]) -> Result<u64, i32> {
            let reg = |i: usize| u64::from_ne_bytes(buf[i * 8..][..8].try_into().unwrap());
            let sp = reg(19);
            // The fixture saves the original RSP in RDI.
            let mut slots = [0; 3];
            if reg(16) == inline_note as Addr as u64
                && sp == reg(14)
                && probe_read_words(sp - 24, &mut slots)
                && slots == [5678, 4660, 42]
            {
                HITS.fetch_add(1, Relaxed);
            }
            Ok(0)
        }
        let id = try_attach(inline_note as Addr, ENTRY, Callback::Fn(capture, 0));
        assert!(id > 0, "attach: {id}");
        let result = inline_leaf();
        unlink(&[id]);
        HITS.load(Relaxed) == 1 && result == 10380
    }));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_short_prologue() {
    let _guard = serial();
    // Multi-threaded non-atomic prologues must fail -EOPNOTSUPP instead of RT-signal parking.
    let state = core::sync::atomic::AtomicU8::new(0);
    thread::scope(|s| {
        s.spawn(|| {
            state.store(1, Release);
            wait_while(|| state.load(Acquire) == 1);
        });
        wait_while(|| state.load(Acquire) == 0);
        let rc = try_attach(inline_short as Addr, ENTRY, Callback::Fn(|_, _| Ok(0), 0));
        state.store(2, Release);
        assert_eq!(rc, -95);
    });
    // Only the calling thread survives fork, so IH_LIVE can mask signals to patch.
    assert!(child_ok(|| {
        let probe = Probe::default();
        for call in [inline_short, inline_endbr] {
            let id = probe.link(call as Addr, ENTRY);
            call();
            unlink(&[id]);
        }
        probe.count() == 2
    }));
}

#[test]
fn stack_helpers_follow_the_probed_callers() {
    let _guard = serial();
    const FD: i32 = 7;
    type Frames = [u64; 7];
    const USER: u64 = 256;
    const IP_REG: usize = if cfg!(target_arch = "x86_64") { 16 } else { 32 };
    type Capture = (Frames, i64, i64, u64);
    fn run(data: usize, buf: &mut [u8]) -> Result<u64, i32> {
        unsafe {
            let mut frames = Frames::default();
            let (dst, regs) = (frames.as_mut_ptr() as u64, buf.as_ptr() as u64);
            let bytes = bpftime_get_stack(regs, dst, size_of::<Frames>(), USER, 0);
            let id = get_stackid(regs, FD as u64, USER, 0, 0);
            let reg_ip =
                core::slice::from_raw_parts(buf.as_ptr().cast::<u64>(), buf.len() / 8)[IP_REG];
            (*(data as *mut Vec<Capture>)).push((frames, bytes, id, reg_ip));
        }
        Ok(0)
    }
    let name = format!("inline-stack-{}", std::process::id());
    std::env::set_var("BPFTIME_GLOBAL_SHM_NAME", name);
    unsafe {
        bpftime_initialize_global_shm(4);
        assert!(bpftime_global_shm_is_initialized());
        bpftime_remove_global_shm();
        // BPF_MAP_TYPE_STACK_TRACE
        let mut attr = MapAttr::default();
        (attr.ty, attr.key_size, attr.value_size, attr.max_ents) =
            (7, 4, size_of::<Frames>() as u32, 128);
        assert_eq!(bpftime_maps_create(FD, c"stacks".as_ptr(), attr), FD);
        let ctx = bpftime_attach_ctx_create();
        assert_eq!(register(ctx), 0);
        let pc = inline_nested as Addr;
        for (depth, probe_outer) in [(1, false), (1, true), (4, true)] {
            let outer = Probe::default();
            let caller = probe_outer.then(|| outer.link(stack_caller as Addr, LEAVE));
            let [mut entries, mut leaves] = [(); 2].map(|_| Vec::<Capture>::with_capacity(depth));
            let links = [(ENTRY, &mut entries), (LEAVE, &mut leaves)].map(|(kind, out)| {
                let cb = Callback::Fn(run, core::ptr::from_mut(out) as usize);
                attach_callback(ctx, kind, pc as usize, cb)
            });
            assert!(links.iter().all(|&id| id > 0) && stack_entry(depth as i64) == depth as i64);
            assert!(links.iter().all(|&id| detach_callback(ctx, ENTRY, id) == 0));
            if let Some(id) = caller {
                unlink(&[id]);
                assert_eq!(outer.count(), 1);
            }
            reclaim(0);
            assert_eq!((entries.len(), leaves.len()), (depth, depth));
            for (level, (entry, leave)) in entries.iter().zip(leaves.iter().rev()).enumerate() {
                let mut expected = Frames::default();
                expected[0] = pc as u64;
                expected[1..1 + level].fill(stack_recursive as Addr as u64);
                expected[level + 1] = stack_inner as Addr as u64;
                expected[level + 2] = stack_outer as Addr as u64;
                assert_eq!(entry.3, pc as u64);
                assert_eq!(leave.3, expected[1]);
                for &(frames, bytes, id, _) in [entry, leave] {
                    assert_eq!((bytes, frames), (((level + 3) * 8) as i64, expected));
                    assert!(id >= 0, "stack ID {id}");
                    let key = id as u32;
                    let stored = bpftime_map_lookup_elem(FD, (&raw const key).cast());
                    assert!(!stored.is_null());
                    assert_eq!(stored.cast::<Frames>().read_unaligned(), expected);
                }
            }
        }
        assert_eq!(bpftime_attach_ctx_create(), ctx);
        assert_eq!(bpftime_attach_ctx_destroy(ctx), 0);
        // Two separately parsed events share one replacement. The last
        // program wins until it is detached, revealing the first cookie.
        for i in [0, 1] {
            let code = [174u64 << 32 | 0x85, 0x95];
            let p = bpftime_progs_create(i, code.as_ptr().cast(), 2, c"cookie".as_ptr(), 0);
            assert_eq!(p, i);
            assert_eq!(custom_event(i + 2, REPLACE, c":inline_sum"), i + 2);
            assert_eq!(set_event_enabled(i + 2, true), 0);
            assert_eq!(attach_link(i + 4, i + 2, i, Some(40 + i as u64), 0), i + 4);
        }
        let out = (ctx_run(ctx, 0, -1), sum(), ctx_run(ctx, 3, 5), sum());
        assert_eq!(out, (0, 41, 0, 40));
        close_context(ctx);
        assert_eq!(sum(), 21);
        reclaim(0);
        bpftime_destroy_global_shm();
    }
}
