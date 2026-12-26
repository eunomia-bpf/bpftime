// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use bpftime_attach_common::uprobe;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::{ffi::CString, format, thread, vec::Vec};
const FILTER: i32 = 1008;
const REPLACE: i32 = 1009;
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

// Keep aligned patch windows on a page with no unrelated code. The jump
// round trip stays entirely in assembly so no Rust frame is abandoned.
core::arch::global_asm!(
    r#"
    .pushsection .text.inline_sum,"ax"; .balign 65536
    .global inline_sum, inline_nested, inline_invoke, inline_sites, jump_test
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
}
#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    safe fn inline_short();
    safe fn inline_endbr();
    safe fn inline_equal(value: i32) -> i32;
    fn inline_offset();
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
                    assert_eq!(
                        with_attach_writer(|g| BACKEND.detach(g, p.remove)).unwrap_or(-16),
                        -16
                    );
                }
                *p.regs.lock().unwrap() =
                    core::slice::from_raw_parts(buf.as_ptr().cast(), buf.len() / 8).to_vec();
                p.calls.fetch_add(1, Release);
                while p.hold.load(Acquire) {
                    thread::yield_now();
                }
                if p.zero.load(Relaxed) {
                    assert_eq!(bpftime_runtime::set_override(0), 0);
                }
                Ok(42)
            }
        }
        let data = core::ptr::from_ref(self) as usize;
        let id = with_attach_writer(|g| {
            BACKEND
                .attach(g, Callback::Fn(run, data), pc as usize, kind)
                .unwrap_or_else(|e| e)
        })
        .unwrap_or(-16);
        assert!(id > 0, "attach: {id}");
        id
    }
    fn add(&self, kind: i32) -> i32 {
        self.link(inline_sum as Addr, kind)
    }
    fn count(&self) -> usize {
        self.calls.load(Acquire)
    }
    fn unlink(&self, id: i32) {
        assert_eq!(
            with_attach_writer(|g| BACKEND.detach(g, id)).unwrap_or(-16),
            0
        );
    }
}
fn reclaim(expected: i32) {
    assert_eq!(crate::reclaim_quiescent(), expected);
}
const RET: usize = if cfg!(target_arch = "x86_64") { 10 } else { 0 };

#[test]
fn shared_site_arguments_filters_and_detach() {
    let _guard = SERIAL.lock().unwrap();
    let [a, b, leave, filter, replace] = <[Probe; 5]>::default();
    let (first, second, last) = (a.add(ENTRY), b.add(ENTRY), leave.add(LEAVE));
    unsafe {
        *__errno_location() = 33;
        assert_eq!(sum(), 21);
        assert_eq!(*__errno_location(), 33);
    }
    assert_eq!([a.count(), b.count(), leave.count()], [1, 1, 1]);
    {
        let entry = a.regs.lock().unwrap();
        let exit = leave.regs.lock().unwrap();
        assert_eq!(exit[RET], 21);
        #[cfg(target_arch = "x86_64")]
        let (args, ip, sp) = ([14, 13, 12, 11, 9, 8], 16, 19);
        #[cfg(target_arch = "aarch64")]
        let (args, ip, sp) = ([0, 1, 2, 3, 4, 5], 32, 31);
        assert_eq!(args.map(|i| entry[i]), [1, 2, 3, 4, 5, 6]);
        assert_eq!(entry[ip], inline_sum as Addr as u64);
        assert_eq!(entry[sp], exit[sp]);
        #[cfg(target_arch = "x86_64")]
        assert_eq!([entry[17], entry[20]], [0x33, 0x2b]);
        #[cfg(target_arch = "aarch64")]
        assert_eq!(entry[33] & 15, 0);
    }
    a.unlink(first);
    leave.unlink(last);
    let id = filter.add(FILTER);
    assert_eq!(sum(), 21);
    filter.zero.store(true, Relaxed);
    assert_eq!(sum(), 0);
    assert_eq!([a.count(), b.count()], [1, 3]);
    filter.unlink(id);
    b.unlink(second);
    assert_eq!(sum(), 21);
    let id = replace.add(REPLACE);
    assert_eq!(sum(), 42);
    replace.unlink(id);
    reclaim(0);
    assert_eq!(sum(), 21);
}

#[test]
fn entry_only_allows_unwind_and_longjmp() {
    let _guard = SERIAL.lock().unwrap();
    extern "C-unwind" fn unwind() {
        std::panic::panic_any(42);
    }
    extern "C-unwind" fn normal() {}
    let exits = || {
        let err = std::panic::catch_unwind(|| inline_invoke(unwind)).unwrap_err();
        assert_eq!(err.downcast_ref::<i32>(), Some(&42));
        assert_eq!(jump_test(), 1);
    };
    let [a, b] = <[Probe; 2]>::default();
    let id = a.link(inline_invoke as Addr, ENTRY);
    exits();
    assert_eq!(a.count(), 2);
    let ret = b.link(inline_invoke as Addr, LEAVE);
    inline_invoke(normal);
    assert_eq!(b.count(), 1);
    b.unlink(ret);
    exits();
    assert_eq!([a.count(), b.count()], [5, 1]);
    a.unlink(id);
    reclaim(0);
}

#[test]
fn recursive_returns_and_reclaim_while_another_site_is_live() {
    let _guard = SERIAL.lock().unwrap();
    let [mut busy, entry, leave, other] = <[Probe; 4]>::default();

    let nested = |depth| assert_eq!(unsafe { inline_nested(depth) }, depth);
    let pc = inline_nested as Addr;
    let bytes = || unsafe { pc.cast::<[u8; 8]>().read() };
    let original = bytes();
    let e = entry.link(pc, ENTRY);
    let l = leave.link(pc, LEAVE);
    let id = other.add(ENTRY);
    assert_eq!(sum(), 21);
    entry.unlink(e);
    leave.unlink(l);
    assert_eq!(sum(), 21);
    nested(2);
    assert_eq!([&other, &entry, &leave].map(Probe::count), [2, 0, 0]);
    reclaim(-16);
    assert_eq!(bytes(), original);
    other.unlink(id);
    reclaim(0);
    // Return-stack TLS holds 22 nested frames (within 592-byte late-dlopen budget).
    let id = leave.link(pc, LEAVE);
    nested(22);
    assert_eq!(leave.count(), 22);
    assert_eq!(leave.regs.lock().unwrap()[RET], 22);
    // Deeper recursion still returns cleanly without corrupting the return stack.
    nested(64);
    assert_eq!(leave.count(), 44);
    leave.unlink(id);
    reclaim(0);
    for i in 1..=2048 {
        busy.remove = busy.add(ENTRY);
        assert_eq!(sum(), 21);
        assert_eq!(busy.count(), i);
        busy.unlink(busy.remove);
    }
    reclaim(0);
}

#[test]
fn map_files_and_self_resolution() {
    let pc = inline_sum as Addr;
    let maps = std::fs::read("/proc/self/maps").unwrap();
    let (v, _) = bpftime_attach_common::maps::find(&maps, pc as usize).unwrap();
    let range = format!("{:x}-{:x}", v.lo, v.hi);
    let path = |pid| format!("/proc/{pid}/map_files/{range}");
    let pid = format!("{}", std::process::id());
    for module in ["", &path("self"), &path(&pid)] {
        if !module.is_empty() {
            let name = CString::new(module).unwrap();
            assert!(uprobe::is_module_mapped(&name));
        }
        let spec = CString::new(format!("{module}:inline_sum")).unwrap();
        assert_eq!(uprobe::parse(&spec), Ok(pc as usize));
    }
}

#[test]
fn append_fork_and_detach_during_dispatch() {
    let _guard = SERIAL.lock().unwrap();
    let [a, b] = <[Probe; 2]>::default();
    a.hold.store(true, Release);
    let first = a.add(ENTRY);
    let worker = thread::spawn(sum);
    while a.count() == 0 && !worker.is_finished() {
        thread::yield_now();
    }
    let second = b.add(ENTRY);
    let passed = child_ok(|| {
        let rc = with_attach_writer(|g| BACKEND.detach(g, first)).unwrap_or(-16);
        b.unlink(second);
        rc == 0 && sum() == 21 && b.count() == 0
    });
    let rc = with_attach_writer(|g| BACKEND.detach(g, first)).unwrap_or(-16);
    a.hold.store(false, Release);
    assert_eq!(worker.join().unwrap(), 21);
    assert!(passed);
    assert_eq!(rc, -16);
    assert_eq!([a.count(), b.count()], [1, 0]);
    assert_eq!(sum(), 21);
    assert_eq!([a.count(), b.count()], [2, 1]);
    a.unlink(first);
    b.unlink(second);
    reclaim(0);
    assert_eq!(sum(), 21);
    assert_eq!([a.count(), b.count()], [2, 1]);
}

#[test]
fn live_over_64_sites() {
    let _guard = SERIAL.lock().unwrap();
    // Each x86 site starts with a five-byte mov, followed by ret and padding.
    let probe = Probe::default();
    let base = (&raw mut inline_sites).cast::<[u8; 8]>();
    let site = |i| base.wrapping_add(i).cast();
    let ids: [_; 128] = core::array::from_fn(|i| probe.link(site(i), ENTRY));
    for i in 0..ids.len() {
        let call: extern "C" fn() = unsafe { core::mem::transmute(site(i)) };
        call();
    }
    assert_eq!(probe.count(), ids.len());
    ids.into_iter().for_each(|id| probe.unlink(id));
    reclaim(0);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_mid_function_preserves_flags() {
    let _guard = SERIAL.lock().unwrap();
    // Probe between cmp and sete. Both the callback and host need the zero flag.
    let probe = Probe::default();
    let id = probe.link(inline_offset as Addr, ENTRY);
    for value in [0, 1] {
        assert_eq!(inline_equal(value), i32::from(value == 0));
        assert_eq!(probe.regs.lock().unwrap()[18] & (1 << 6) != 0, value == 0);
    }
    probe.unlink(id);
    reclaim(0);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_short_prologue() {
    let _guard = SERIAL.lock().unwrap();
    // Multi-threaded non-atomic prologues must fail -EOPNOTSUPP instead of RT-signal parking.
    let state = core::sync::atomic::AtomicU8::new(0);
    thread::scope(|s| {
        s.spawn(|| {
            state.store(1, Release);
            while state.load(Acquire) == 1 {
                thread::yield_now();
            }
        });
        while state.load(Acquire) == 0 {
            thread::yield_now();
        }
        let rc = with_attach_writer(|g| {
            BACKEND.attach(
                g,
                Callback::Fn(|_, _| Ok(0), 0),
                inline_short as *const () as usize,
                ENTRY,
            )
        });
        state.store(2, Release);
        assert_eq!(rc, Some(Err(-95)));
    });
    // Only the calling thread survives fork, so IH_LIVE can mask signals to patch.
    assert!(child_ok(|| {
        let probe = Probe::default();
        for call in [inline_short, inline_endbr] {
            let id = probe.link(call as Addr, ENTRY);
            call();
            probe.unlink(id);
        }
        probe.count() == 2
    }));
}

#[test]
fn stack_helpers_follow_the_probed_callers() {
    let _guard = SERIAL.lock().unwrap();
    use bpftime_runtime::*;
    const FD: i32 = 7;
    type Frames = [u64; 7];
    const USER: u64 = 256;
    type Capture = (Frames, i64, i64);
    fn run(data: usize, buf: &mut [u8]) -> Result<u64, i32> {
        unsafe {
            let mut frames = Frames::default();
            let dst = frames.as_mut_ptr() as u64;
            let regs = buf.as_ptr() as u64;
            let bytes = bpftime_get_stack(regs, dst, size_of::<Frames>(), USER, 0);
            let id = get_stackid(regs, FD as u64, USER, 0, 0);
            (*(data as *mut Vec<Capture>)).push((frames, bytes, id));
        }
        Ok(0)
    }
    let name = format!("inline-stack-{}", std::process::id());
    std::env::set_var("BPFTIME_GLOBAL_SHM_NAME", name);
    unsafe {
        bpftime_initialize_global_shm(4);
        assert!(bpftime_global_shm_is_initialized());
        bpftime_remove_global_shm();
        let attr = MapAttr {
            ty: 7, // BPF_MAP_TYPE_STACK_TRACE
            key_size: 4,
            value_size: size_of::<Frames>() as u32,
            max_ents: 128,
            ..Default::default()
        };
        assert_eq!(bpftime_maps_create(FD, c"stacks".as_ptr(), attr), FD);
        let ctx = bpftime_attach_ctx_create();
        assert_eq!(register(ctx), 0);
        let pc = inline_nested as Addr;
        for (depth, probe_outer) in [(1, false), (1, true), (4, true)] {
            let outer = Probe::default();
            let caller = probe_outer.then(|| outer.link(stack_caller as Addr, LEAVE));
            let [mut entries, mut leaves] = [(); 2].map(|_| Vec::<Capture>::with_capacity(depth));
            let links = [(ENTRY, &mut entries), (LEAVE, &mut leaves)].map(|(kind, samples)| {
                let ptr = core::ptr::from_mut(samples) as usize;
                let link = attach_callback(ctx, kind, pc as usize, Callback::Fn(run, ptr));
                assert!(link > 0);
                link
            });
            assert_eq!(stack_entry(depth as i64), depth as i64);
            for link in links {
                assert_eq!(detach_callback(ctx, ENTRY, link), 0);
            }
            if let Some(id) = caller {
                outer.unlink(id);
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
                for &(frames, bytes, id) in [entry, leave] {
                    if bytes != ((level + 3) * 8) as i64 {
                        std::eprintln!("FAIL depth={depth} probe_outer={probe_outer} level={level} bytes={bytes} frames={frames:#x?} expected={expected:#x?}");
                    }
                    assert_eq!(bytes, ((level + 3) * 8) as i64);
                    assert_eq!(frames, expected);
                    assert!(id >= 0, "stack ID {id}");
                    let id = id as u32;
                    let stored = bpftime_map_lookup_elem(FD, (&raw const id).cast());
                    assert!(!stored.is_null());
                    assert_eq!(stored.cast::<Frames>().read_unaligned(), expected);
                }
            }
        }
        let second = bpftime_attach_ctx_create();
        assert_eq!(ctx, second);
        assert_eq!(bpftime_attach_ctx_destroy(second), 0);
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
        assert_eq!(ctx_run(ctx, 0, -1), 0);
        assert_eq!(sum(), 41);
        assert_eq!(ctx_run(ctx, 3, 5), 0);
        assert_eq!(sum(), 40);
        close_context(ctx);
        assert_eq!(sum(), 21);
        reclaim(0);
        bpftime_destroy_global_shm();
    }
}
