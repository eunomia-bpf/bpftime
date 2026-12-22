// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::{ffi::CString, format, thread};
include!("../../base_attach_impl/test/callbacks.rs");

// Keep aligned patch windows on a page with no unrelated code. The jump
// round trip stays entirely in assembly so no Rust frame is abandoned.
#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    r#"
.pushsection .text.inline_sum,"ax"
.balign 65536
.global inline_sum
.global inline_nested,inline_invoke,jump_test
.type inline_sum,%function
inline_sum:
.byte 0x48,0x8d,0xa4,0x24,0,0,0,0
mov rax,rdi
add rax,rsi
add rax,rdx
add rax,rcx
add rax,r8
add rax,r9
ret
.size inline_sum,.-inline_sum
.balign 16
inline_nested:
.byte 0x48,0x8d,0xa4,0x24,0,0,0,0
dec rdi
jz 2f
push rbp
mov rbp,rsp
call inline_nested
.global stack_recursive
stack_recursive:
pop rbp
inc rax
ret
2: mov eax,1
ret
.balign 16
inline_invoke:
.cfi_startproc
.byte 0x48,0x8d,0xa4,0x24,0,0,0,0
sub rsp,8
.cfi_adjust_cfa_offset 8
call rdi
add rsp,8
.cfi_adjust_cfa_offset -8
ret
.cfi_endproc
.global stack_entry,stack_inner,stack_outer
stack_entry:
push rbp
mov rbp,0x4000000000000000
call stack_caller
stack_outer:
pop rbp
ret
.balign 16
.global stack_caller
stack_caller:
.byte 0x48,0x8d,0xa4,0x24,0,0,0,0
push rbp
mov rbp,rsp
call inline_nested
stack_inner:
pop rbp
ret
jump_test:
sub rsp,520
mov rdi,rsp
call _setjmp
test eax,eax
jnz 3f
lea rdi,[rip+4f]
call inline_invoke
xor eax,eax
3: add rsp,520
ret
4: lea rdi,[rsp+24]
mov esi,1
jmp longjmp
.balign 8
.global inline_sites,inline_short,inline_endbr,inline_equal,inline_offset
inline_sites:
.rept 128
mov eax,0
ret
.balign 8
.endr
inline_short:
.fill 16,1,0x90
ret
.balign 8
inline_endbr:
endbr64
push rbp
mov rbp,rsp
pop rbp
ret
.balign 8
inline_equal:
cmp edi,0
.balign 8
inline_offset:
mov eax,0
sete al
ret
.balign 65536
.popsection
"#
);
#[cfg(target_arch = "aarch64")]
core::arch::global_asm!(
    r#"
.pushsection .text.inline_sum,"ax"
.balign 65536
.global inline_sum
.global inline_nested,inline_invoke,jump_test
.type inline_sum,%function
inline_sum:
nop
add x0,x0,x1
add x0,x0,x2
add x0,x0,x3
add x0,x0,x4
add x0,x0,x5
ret
.size inline_sum,.-inline_sum
.balign 16
inline_nested:
nop
subs x0,x0,#1
b.eq 2f
stp x29,x30,[sp,#-16]!
mov x29,sp
bl inline_nested
.global stack_recursive
stack_recursive:
ldp x29,x30,[sp],#16
2: add x0,x0,#1
ret
.balign 16
inline_invoke:
.cfi_startproc
nop
str x30,[sp,#-16]!
.cfi_adjust_cfa_offset 16
.cfi_offset x30,-16
blr x0
ldr x30,[sp],#16
.cfi_adjust_cfa_offset -16
.cfi_restore x30
ret
.cfi_endproc
.global stack_entry,stack_inner,stack_outer
stack_entry:
stp x29,x30,[sp,#-16]!
mov x29,#0x4000000000000000
bl stack_caller
stack_outer:
ldp x29,x30,[sp],#16
ret
.balign 16
.global stack_caller
stack_caller:
nop
stp x29,x30,[sp,#-16]!
mov x29,sp
bl inline_nested
stack_inner:
ldp x29,x30,[sp],#16
ret
jump_test:
str x30,[sp,#-16]!
sub sp,sp,#512
mov x0,sp
bl _setjmp
cbnz w0,3f
adr x0,4f
bl inline_invoke
mov w0,0
3: add sp,sp,#512
ldr x30,[sp],#16
ret
4: add x0,sp,#16
mov w1,1
b longjmp
.balign 8
.global inline_sites
inline_sites:
.rept 128
nop
ret
.endr
.balign 65536
.popsection
"#
);
extern "C-unwind" {
    fn inline_invoke(f: extern "C-unwind" fn());
}
extern "C" {
    fn inline_sum(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64;
    fn inline_nested(n: i64) -> i64;
    // The outermost record points to an aligned, inaccessible address.
    fn stack_entry(depth: i64) -> i64;
    fn stack_caller();
    fn stack_recursive();
    fn stack_inner();
    fn stack_outer();
    fn jump_test() -> i32;
    fn __errno_location() -> *mut i32;
    fn fork() -> i32;
    fn alarm(seconds: u32);
    fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
    fn _exit(rc: i32) -> !;
}
fn sum() -> i64 {
    unsafe { inline_sum(1, 2, 3, 4, 5, 6) }
}
#[derive(Default)]
struct Probe {
    calls: AtomicUsize,
    regs: std::sync::Mutex<std::vec::Vec<u64>>,
    hold: AtomicBool,
    remove: bool,
    zero: AtomicBool,
}
impl Probe {
    fn ptr(&self) -> Addr {
        core::ptr::from_ref(self).cast_mut().cast()
    }
    fn link(&self, owner: &Self, pc: Addr, kind: i32) -> i32 {
        unsafe extern "C" fn run(ctx: Addr, mem: Addr, len: usize, out: *mut u64) -> i32 {
            let p = &*ctx.cast::<Probe>();
            let words = if cfg!(target_arch = "x86_64") { 21 } else { 34 };
            if len != words * 8 {
                return -22;
            }
            if p.remove {
                destroy(ctx);
            }
            *p.regs.lock().unwrap() = core::slice::from_raw_parts(mem.cast(), len / 8).to_vec();
            p.calls.fetch_add(1, Release);
            while p.hold.load(Acquire) {
                thread::yield_now();
            }
            if p.zero.load(Relaxed) {
                let cb = &(*state()).override_cb;
                cb.set.unwrap()(cb.data, 0, 0);
            }
            *out = 42;
            0
        }
        let id = unsafe { attach(owner.ptr(), run, self.ptr(), pc, kind) };
        assert!(id > 0, "attach: {id}");
        id
    }
    fn add(&self, kind: i32) -> i32 {
        self.link(self, inline_sum as Addr, kind)
    }
    fn count(&self) -> usize {
        self.calls.load(Acquire)
    }
    fn unlink(&self, id: i32) {
        assert_eq!(unsafe { detach(self.ptr(), id) }, 0);
    }
}
fn reclaim() {
    assert_eq!(unsafe { bpftime_inline_hook_reclaim_quiescent() }, 0);
}
#[cfg(target_arch = "x86_64")]
const RET: usize = 10;
#[cfg(target_arch = "aarch64")]
const RET: usize = 0;

#[test]
fn shared_site_arguments_filters_and_owner_cleanup() {
    let [a, b, leave, filter, replace] = core::array::from_fn(|_| Probe::default());
    let first = a.add(ENTRY);
    let second = b.add(ENTRY);
    let last = leave.add(LEAVE);
    unsafe {
        *__errno_location() = 33;
    }
    assert_eq!(sum(), 21);
    assert_eq!(unsafe { *__errno_location() }, 33);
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
    a.add(ENTRY);
    let id = b.add(ENTRY);
    unsafe {
        destroy(a.ptr());
    }
    assert_eq!(sum(), 21);
    assert_eq!([a.count(), b.count()], [1, 4]);
    b.unlink(id);
    reclaim();
    assert_eq!(sum(), 21);
}

#[test]
fn entry_only_allows_unwind_and_longjmp() {
    extern "C-unwind" fn unwind() {
        std::panic::panic_any(42);
    }
    extern "C-unwind" fn normal() {}
    let exits = || unsafe {
        let err = std::panic::catch_unwind(|| inline_invoke(unwind)).unwrap_err();
        assert_eq!(err.downcast_ref::<i32>(), Some(&42));
        assert_eq!(jump_test(), 1);
    };
    let [a, b] = core::array::from_fn(|_| Probe::default());
    let id = a.link(&a, inline_invoke as Addr, ENTRY);
    exits();
    assert_eq!(a.count(), 2);
    let ret = b.link(&b, inline_invoke as Addr, LEAVE);
    unsafe {
        inline_invoke(normal);
    }
    assert_eq!(b.count(), 1);
    b.unlink(ret);
    exits();
    assert_eq!([a.count(), b.count()], [5, 1]);
    a.unlink(id);
    reclaim();
}

#[test]
fn recursive_returns_and_reclaim_while_another_site_is_live() {
    let busy = Probe {
        remove: true,
        ..Probe::default()
    };
    let [entry, leave, other] = core::array::from_fn(|_| Probe::default());
    let pc = inline_nested as Addr;
    let bytes = || unsafe { pc.cast::<[u8; 8]>().read() };
    let original = bytes();
    busy.add(ENTRY);
    entry.link(&busy, pc, ENTRY);
    leave.link(&busy, pc, LEAVE);
    let id = other.add(ENTRY);
    assert_eq!([sum(), sum()], [21, 21]);
    assert_eq!(unsafe { inline_nested(2) }, 2);
    assert_eq!(
        [busy.count(), other.count(), entry.count(), leave.count()],
        [1, 2, 0, 0]
    );
    assert_eq!(unsafe { bpftime_inline_hook_reclaim_quiescent() }, -16);
    assert_eq!(bytes(), original);
    other.unlink(id);
    reclaim();
    // Return-stack TLS holds 22 nested frames (within 592-byte late-dlopen budget).
    let id = leave.link(&leave, pc, LEAVE);
    assert_eq!(unsafe { inline_nested(22) }, 22);
    assert_eq!(leave.count(), 22);
    assert_eq!(leave.regs.lock().unwrap()[RET], 22);
    // Deeper recursion still returns cleanly without corrupting the return stack.
    assert_eq!(unsafe { inline_nested(64) }, 64);
    assert_eq!(leave.count(), 44);
    leave.unlink(id);
    reclaim();
    for i in 1..=2048 {
        busy.add(ENTRY);
        assert_eq!(sum(), 21);
        assert_eq!(busy.count(), i + 1);
    }
    reclaim();
}

#[test]
fn map_files_and_self_resolution() {
    let pc = inline_sum as Addr;
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    let range = maps
        .lines()
        .filter_map(|l| l.split_once(' '))
        .map(|p| p.0)
        .find(|r| {
            let (lo, hi) = r.split_once('-').unwrap();
            (usize::from_str_radix(lo, 16).unwrap()..usize::from_str_radix(hi, 16).unwrap())
                .contains(&(pc as usize))
        })
        .unwrap();
    let ops = bpftime_inline_hook_ops();
    for module in [
        std::string::String::new(),
        format!("/proc/self/map_files/{range}"),
        format!("/proc/{}/map_files/{range}", std::process::id()),
    ] {
        unsafe {
            if !module.is_empty() {
                assert!(ops.mapped.unwrap()(
                    null_mut(),
                    CString::new(module.as_str()).unwrap().as_ptr()
                ));
            }
            let mut addr = null_mut();
            let spec = CString::new(format!("{module}:inline_sum")).unwrap();
            assert_eq!(ops.parse.unwrap()(null_mut(), spec.as_ptr(), &mut addr), 0);
            assert_eq!(addr, pc);
            ops.free.unwrap()(addr);
        }
    }
}

#[test]
fn append_fork_and_detach_during_dispatch() {
    let [a, b] = core::array::from_fn(|_| Probe::default());
    a.hold.store(true, Release);
    let first = a.add(ENTRY);
    let worker = thread::spawn(sum);
    while a.count() == 0 && !worker.is_finished() {
        thread::yield_now();
    }
    let second = b.add(ENTRY);
    let child = unsafe { fork() };
    let mut status = 0;
    unsafe {
        if child == 0 {
            alarm(5);
            let rc = detach(a.ptr(), first);
            destroy(b.ptr());
            _exit(i32::from(rc != 0 || sum() != 21 || b.count() != 0));
        }
        let waited = if child > 0 {
            waitpid(child, &mut status, 0)
        } else {
            -1
        };
        let rc = detach(a.ptr(), first);
        a.hold.store(false, Release);
        assert_eq!(worker.join().unwrap(), 21);
        assert!(child > 0 && waited == child && status == 0);
        assert_eq!(rc, -16);
    }
    assert_eq!([a.count(), b.count()], [1, 0]);
    assert_eq!(sum(), 21);
    assert_eq!([a.count(), b.count()], [2, 1]);
    a.unlink(first);
    b.unlink(second);
    reclaim();
    assert_eq!(sum(), 21);
    assert_eq!([a.count(), b.count()], [2, 1]);
}

#[test]
fn live_over_64_sites() {
    extern "C" {
        static mut inline_sites: [[u8; 8]; 128];
    }
    // Each x86 site starts with a five-byte mov, followed by ret and padding.
    let probe = Probe::default();
    let sites = core::ptr::addr_of_mut!(inline_sites).cast::<[u8; 8]>();
    let ids: [_; 128] =
        core::array::from_fn(|i| probe.link(&probe, sites.wrapping_add(i).cast(), ENTRY));
    for i in 0..ids.len() {
        let call: extern "C" fn() = unsafe { core::mem::transmute(sites.add(i)) };
        call();
    }
    assert_eq!(probe.count(), ids.len());
    for id in ids {
        probe.unlink(id);
    }
    reclaim();
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_mid_function_preserves_flags() {
    extern "C" {
        fn inline_equal(value: i32) -> i32;
        fn inline_offset();
    }
    // Probe between cmp and sete. Both the callback and host need the zero flag.
    let probe = Probe::default();
    let id = probe.link(&probe, inline_offset as Addr, ENTRY);
    for value in [0, 1] {
        assert_eq!(unsafe { inline_equal(value) }, i32::from(value == 0));
        assert_eq!(probe.regs.lock().unwrap()[18] & (1 << 6) != 0, value == 0);
    }
    probe.unlink(id);
    reclaim();
}

#[cfg(target_arch = "x86_64")]
#[test]
fn live_short_prologue() {
    extern "C" {
        fn inline_short();
        fn inline_endbr();
    }
    // Only the calling thread survives fork, so IH_LIVE can mask signals to patch.
    let child = unsafe { fork() };
    if child == 0 {
        unsafe { alarm(5) };
        let probe = Probe::default();
        for call in [inline_short, inline_endbr] {
            let id = probe.link(&probe, call as Addr, ENTRY);
            unsafe { call() };
            probe.unlink(id);
        }
        unsafe { _exit(i32::from(probe.count() != 2)) };
    }
    let mut status = 0;
    assert!(child > 0 && unsafe { waitpid(child, &mut status, 0) } == child && status == 0);
}

#[test]
fn stack_helpers_follow_the_probed_callers() {
    use bpftime_runtime::*;
    use std::vec::Vec;
    const FD: i32 = 7;
    type Frames = [u64; 7];
    const USER: u64 = 256;
    #[derive(Default)]
    struct Capture {
        frames: Frames,
        bytes: i64,
        id: i64,
    }
    unsafe extern "C" fn run(data: Addr, regs: Addr, _: usize, _: *mut u64) -> i32 {
        let mut c = Capture::default();
        c.bytes = bpftime_get_stack(
            regs as u64,
            c.frames.as_mut_ptr() as u64,
            size_of::<Frames>(),
            USER,
            0,
        );
        c.id = bpftime_get_stackid(regs as u64, FD as u64, USER, 0, 0);
        (*data.cast::<Vec<Capture>>()).push(c);
        0
    }
    // Keep the global attachment registry and shared memory local to this case.
    let thread = thread::current();
    let case = thread.name().unwrap();
    if std::env::var("BPFTIME_TEST_CHILD").as_deref() != Ok(case) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", case, "--nocapture"])
            .env("BPFTIME_TEST_CHILD", case)
            .env(
                "BPFTIME_GLOBAL_SHM_NAME",
                format!("inline-stack-{}", std::process::id()),
            )
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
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
            let caller = probe_outer.then(|| outer.link(&outer, stack_caller as Addr, LEAVE));
            let [mut entries, mut leaves] =
                core::array::from_fn(|_| Vec::<Capture>::with_capacity(depth));
            let links = [(ENTRY, &mut entries), (LEAVE, &mut leaves)].map(|(kind, samples)| {
                let link = attach(ctx, run, core::ptr::from_mut(samples).cast(), pc, kind);
                assert!(link > 0);
                link
            });
            assert_eq!(stack_entry(depth as i64), depth as i64);
            for link in links {
                assert_eq!(detach(ctx, link), 0);
            }
            if let Some(id) = caller {
                outer.unlink(id);
                assert_eq!(outer.count(), 1);
            }
            reclaim();
            assert_eq!((entries.len(), leaves.len()), (depth, depth));
            for (level, (entry, leave)) in entries.iter().zip(leaves.iter().rev()).enumerate() {
                let mut expected = Frames::default();
                expected[0] = pc as u64;
                expected[1..1 + level].fill(stack_recursive as Addr as u64);
                expected[level + 1] = stack_inner as Addr as u64;
                expected[level + 2] = stack_outer as Addr as u64;
                for c in [entry, leave] {
                    assert_eq!(c.bytes, ((level + 3) * 8) as i64);
                    assert_eq!(c.frames, expected);
                    assert!(c.id >= 0, "stack ID {}", c.id);
                    let id = c.id as u32;
                    let stored = bpftime_map_lookup_elem(FD, (&raw const id).cast());
                    assert!(!stored.is_null());
                    assert_eq!(stored.cast::<Frames>().read_unaligned(), expected);
                }
            }
        }
        bpftime_destroy_global_shm();
    }
}
