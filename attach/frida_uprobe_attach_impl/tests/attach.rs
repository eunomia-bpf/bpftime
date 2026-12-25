// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]

#[cfg(target_os = "linux")]
use bpftime_attach_common::{
    linux::{getpagesize, mprotect, symbol},
    maps, uprobe,
};
use bpftime_attach_common::{process_attach_callbacks_suppressed, Addr as Ptr, Helper as Set, Str};
use bpftime_frida::Manager;
use bpftime_runtime::*;
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::{env, ptr::null_mut, thread};

unsafe extern "C" {
    fn fork() -> i32;
    fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
    safe fn alarm(seconds: u32) -> u32;
    safe fn atexit(f: extern "C" fn()) -> i32;
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    fn __errno_location() -> *mut i32;
    fn dlopen(name: Str, flags: i32) -> Ptr;
    fn dlsym(handle: Ptr, name: Str) -> Ptr;
    fn dlclose(handle: Ptr) -> i32;
    fn malloc(n: usize) -> Ptr;
    fn gum_symbol_name_from_address(address: Ptr) -> Str;
    #[cfg_attr(target_os = "macos", link_name = "g_free")]
    fn _frida_g_free(p: Str);
    fn trace_1(x: u64) -> u64;
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn probe_target(a: u64, b: u64) -> u64 {
    std::hint::black_box(a) * 2 + b
}

fn call(a: u64, b: u64) -> u64 {
    std::hint::black_box(probe_target as extern "C" fn(u64, u64) -> u64)(a, b)
}
const TARGET: Ptr = probe_target as Ptr;

fn main() {
    exit_with_workers();
    observe();
    overrides();
    resolve();
    #[cfg(target_os = "linux")]
    {
        mappings();
        failures();
    }
    backtrace(env::args().any(|s| s == "~Test with backtrace"));
}

#[cfg(target_arch = "x86_64")]
const ARGS: [usize; 3] = [14, 13, 10];
#[cfg(target_arch = "aarch64")]
const ARGS: [usize; 3] = [0, 1, 0];

#[derive(Default)]
struct Capture {
    hits: usize,
    regs: [u64; 3],
    stack: bool,
}

unsafe extern "C" fn capture(p: Ptr, regs: Ptr, _: usize, _: *mut u64) -> i32 {
    unsafe {
        let c = some_or_return!(p.cast::<Capture>().as_mut(), -22);
        return_if!(regs.is_null(), -22);
        let tls = bpftime_callback_state().as_ref().unwrap();
        assert_ne!(tls.ip, 0);
        c.stack = !tls.cpu_context.is_null();
        c.hits += 1;
        c.regs = ARGS.map(|i| *regs.cast::<u64>().add(i));
    }
    0
}

unsafe extern "C" fn detach(p: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
    let owner = some_or_return!(unsafe { p.cast::<Manager>().as_mut() }, -22);
    owner.detach_address(TARGET).err().unwrap_or(0)
}

fn attach(m: &mut Manager, target: Ptr, kind: i32, cb: Run, data: Ptr) -> Result<i32, i32> {
    unsafe { m.attach(target, kind, cb, data) }
}
fn watch(m: &mut Manager, kind: i32, data: &mut Capture) -> Result<i32, i32> {
    attach(m, TARGET, kind, capture, (&raw mut *data).cast())
}

fn observe() {
    let state = bpftime_callback_state();
    assert!(!state.is_null());
    let mut m = Manager::new(false);
    assert_eq!(m.detach(1234567), Err(-2));
    for (kind, by_id) in [(6, true), (7, true), (7, false)] {
        let [mut a, mut b] = [Capture::default(), Capture::default()];
        let first = watch(&mut m, kind, &mut a).unwrap();
        assert_eq!(call(1, 2), 4);
        let second = watch(&mut m, kind, &mut b).unwrap();
        assert_eq!((call(2333, 6666), a.hits, b.hits), (11332, 2, 1));
        for c in [&a, &b] {
            let ok =
                (kind == 6 && c.regs[..2] == [2333, 6666]) || (kind == 7 && c.regs[2] == 11332);
            assert!(c.stack == (kind == 6) && ok);
        }
        assert_eq!(watch(&mut m, 1008, &mut a), Err(-17));
        if by_id {
            for id in [first, second] {
                m.detach(id).unwrap();
                assert_eq!((call(1, 2), a.hits, b.hits), (4, 2, 2));
            }
        } else {
            m.detach_address(TARGET).unwrap();
            assert_eq!((call(1, 2), a.hits, b.hits), (4, 2, 1));
        }
    }
    let [mut a, mut b] = [Capture::default(), Capture::default()];
    let id = watch(&mut m, 6, &mut a).unwrap();
    let leave = watch(&mut m, 7, &mut b).unwrap();
    let gen = move || unsafe { state.as_ref() }.unwrap().generation;
    let before = gen();
    for i in 0..100 {
        let j = 100 - i;
        assert_eq!((call(i, j), b.regs[2]), (2 * i + j, 2 * i + j));
        assert_eq!(a.regs[..2], [i, j]);
    }
    assert!(gen() == before + 200 && enter_callback().is_some() && call(1, 2) == 4);
    unsafe {
        state.as_mut().unwrap().depth = 0;
        suppress();
        assert!(enter_callback().is_none() && call(3, 4) == 10);
        process_attach_callbacks_suppressed.store(false, Relaxed);
    }
    assert_eq!((a.hits, b.hits), (100, 100));
    m.detach(leave).unwrap();
    let before = gen();
    assert_eq!((call(1, 2), gen()), (4, before + 1));

    // Keep a single pointer for the callback and setup reborrows.
    let owner = &raw mut m;
    unsafe {
        attach(&mut *owner, TARGET, 6, detach, owner.cast()).unwrap();
        watch(&mut *owner, 6, &mut a).unwrap();
    }
    assert_eq!((call(1, 2), call(2, 3)), (4, 7));
    assert_eq!((a.hits, b.hits, m.detach(id)), (102, 100, Err(-2)));
}

extern "C" fn suppress() {
    unsafe { process_attach_callbacks_suppressed.store(true, Release) }
}

fn exit_with_workers() {
    static HITS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn count(_: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
        HITS.fetch_add(1, Relaxed);
        0
    }
    let (pid, mut status) = (unsafe { fork() }, 0);
    assert!(pid >= 0);
    return_if!(
        pid != 0,
        assert!(unsafe { waitpid(pid, &mut status, 0) } == pid && status == 0)
    );
    alarm(30);
    let mut m = Manager::new(false);
    [6, 7]
        .into_iter()
        .for_each(|k| _ = attach(&mut m, TARGET, k, count, null_mut()).unwrap());
    assert_eq!(atexit(suppress), 0);
    (0..4).for_each(|i| {
        _ = thread::spawn(move || loop {
            _ = call(i, 2);
        })
    });
    while HITS.load(Relaxed) < 500 {
        thread::yield_now();
    }
    std::process::exit(0);
}

fn overrides() {
    let helper = |id| helper_entries(1).iter().find(|h| h.id == id).unwrap();
    // Helper 58 has a two-argument native signature.
    extern "C" fn replace(v: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        let h = helper_entries(1).iter().find(|h| h.id == 58).unwrap();
        unsafe {
            let f: unsafe extern "C" fn(u64, u64) -> u64 = std::mem::transmute(h.func);
            f(0, v)
        }
    }
    let set: Set = unsafe { std::mem::transmute(helper(187).func) };
    let cbs = [set, replace];
    let apply = |f: Set, v| unsafe { f(v, 0, 0, 0, 0) as i64 };
    assert_eq!(cbs.map(|f| apply(f, 1)), [-22; 2]);
    thread_local! {
        static TIMES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    unsafe extern "C" fn filter(p: Ptr, regs: Ptr, _: usize, _: *mut u64) -> i32 {
        return_if!(p.is_null() || regs.is_null(), -22);
        unsafe {
            let [a, b, _] = ARGS.map(|i| *regs.cast::<u64>().add(i));
            TIMES.set(TIMES.get() + 1);
            return_if!(a == 1 && b == 2, 0);
            let h = (*p.cast::<[Set; 2]>())[usize::from(b == 3)];
            assert_eq!(h(a + b, 0, 0, 0, 0), 0);
            if b == 3 {
                *__errno_location() = 14;
            }
        }
        0
    }
    let invoke = |a, b, want| {
        assert_eq!(
            (call(a, b), TIMES.replace(0), apply(set, 3)),
            (want, 1, -22)
        );
    };
    unsafe extern "C" fn replacement(p: Ptr, _: Ptr, _: usize, out: *mut u64) -> i32 {
        unsafe {
            assert_eq!(bpftime_callback_state().as_ref().unwrap().ip, 0);
            *out = 42;
        }
        -i32::from(p.is_null())
    }
    let mut m = Manager::new(false);
    for (p, want) in [(null_mut(), 4), (TARGET, 42)] {
        let id = attach(&mut m, TARGET, 1009, replacement, p).unwrap();
        assert_eq!(call(1, 2), want);
        m.detach(id).unwrap();
    }
    for by_id in [false, true] {
        let id = attach(&mut m, TARGET, 1008, filter, cbs.as_ptr().cast_mut().cast()).unwrap();
        invoke(1, 2, 4);
        unsafe {
            *__errno_location() = 2;
            for (b, err) in [(5, 2), (3, 14)] {
                invoke(4, b, 4 + b);
                assert_eq!(*__errno_location(), err);
            }
        }
        thread::scope(|s| {
            for start in [0, 1000, 2000, 3000] {
                s.spawn(move || (start..start + 500).for_each(|a| invoke(a, 7, a + 7)));
            }
        });
        if by_id {
            m.detach(id).unwrap();
        } else {
            m.detach_address(TARGET).unwrap();
        }
        assert_eq!((apply(set, 3), call(4, 5)), (-22, 13));
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
std::arch::global_asm!(
    ".text",
    ".balign 8",
    "empty_marker:",
    "ret",
    ".fill 7,1,0x90",
    "tiny:",
    "lea rax,[rdi+1]",
    "ret",
    ".balign 16",
    "cet_with_nop:",
    "endbr64",
    "nop",
    "ret",
    ".byte 0x66,0x2e,0x0f,0x1f,0x84,0,0,0,0,0",
    "cet_without_nop:",
    "endbr64",
    "ret",
    ".byte 0x66,0x66,0x2e,0x0f,0x1f,0x84,0,0,0,0,0",
    "cet_tight:",
    "endbr64",
    "ret",
    "cet_neighbor:",
    "endbr64",
    "mov eax,42",
    "ret"
);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
std::arch::global_asm!(".text", ".balign 4", "tiny:", "add x0,x0,#1", "ret");

fn short_target(m: &mut Manager) {
    let mut hit = Capture::default();
    let id = watch(m, 6, &mut hit).unwrap();
    assert!(call(1, 2) == 4 && hit.regs[..2] == [1, 2]);
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn tiny();
            #[cfg(target_arch = "x86_64")]
            fn empty_marker();
        }
        #[cfg(target_arch = "x86_64")]
        {
            use bpftime_frida::padded_ret;
            assert!(padded_ret(&[
                0xf3, 0x0f, 0x1e, 0xfa, 0x90, 0xc3, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0
            ])
            .is_some());
            assert!(padded_ret(&[
                0xf3, 0x0f, 0x1e, 0xfa, 0xc3, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0
            ])
            .is_some());
            assert!(padded_ret(&[
                0xf3, 0x0f, 0x1e, 0xfa, 0x8d, 0x47, 0x01, 0xc3, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0
            ])
            .is_some());
            assert!(padded_ret(&[0xf3, 0x0f, 0x1e, 0xfa, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc]).is_some());
            assert!(padded_ret(&[0xc3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]).is_none());
            assert!(padded_ret(&[0xf3, 0x0f, 0x1e, 0xfa, 0xc3, 0xf3, 0x0f, 0x1e, 0xfa]).is_none());
            assert!(padded_ret(&[0xf3, 0x0f, 0x1e, 0xfa, 0xc3, 0x90, 0x90, 0x55, 0x48]).is_none());
            assert!(padded_ret(&[0xf3, 0x0f, 0x1e, 0xfa, 0xc3]).is_none());
            assert!(padded_ret(&[0xf3, 0x0f, 0x1e, 0xfa, 0xeb, 0x00, 0x90, 0x90, 0x90]).is_none());
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            extern "C" {
                fn cet_with_nop();
                fn cet_without_nop();
                fn cet_tight();
                fn cet_neighbor() -> u32;
            }
            for addr in [empty_marker as Ptr, cet_tight as Ptr] {
                let orig = addr.cast::<u64>().read_volatile();
                assert_eq!(attach(m, addr, 6, capture, (&raw mut hit).cast()), Err(-22));
                assert_eq!(addr.cast::<u64>().read_volatile(), orig);
            }
            empty_marker();
            cet_tight();
            assert_eq!(cet_neighbor(), 42);
            for (target, call_fn) in [
                (cet_with_nop as Ptr, cet_with_nop as unsafe extern "C" fn()),
                (
                    cet_without_nop as Ptr,
                    cet_without_nop as unsafe extern "C" fn(),
                ),
            ] {
                let [mut enter, mut leave] = [Capture::default(), Capture::default()];
                let e = attach(m, target, 6, capture, (&raw mut enter).cast()).unwrap();
                let r = attach(m, target, 7, capture, (&raw mut leave).cast()).unwrap();
                call_fn();
                assert_eq!((enter.hits, leave.hits), (1, 1));
                m.detach(r).unwrap();
                m.detach(e).unwrap();
            }
            assert_eq!(cet_neighbor(), 42);
        }
        match attach(m, tiny as Ptr, 6, capture, (&raw mut hit).cast()) {
            Ok(other) => m.detach(other).unwrap(),
            rc => assert_eq!(rc, Err(-22)),
        }
    }
    assert_eq!((hit.hits, call(1, 2)), (1, 4));
    m.detach(id).unwrap();
    assert_eq!((call(1, 2), hit.hits), (4, 2));
}

fn parse(spec: impl Into<Vec<u8>>) -> (i32, usize) {
    let (spec, mut addr) = (CString::new(spec).unwrap(), null_mut());
    let rc = unsafe { bpftime_frida::bpftime_uprobe_parse(null_mut(), spec.as_ptr(), &mut addr) };
    (rc, addr as usize)
}

fn resolve() {
    let mut m = Manager::new(false);
    let bad = [
        "aaa:",
        "not-a-number",
        "12abc",
        "",
        "99999999999999999999999999",
    ];
    assert!(bad.into_iter().all(|s| parse(s).0 == -22));
    let target = TARGET as usize;
    assert_eq!(parse(target.to_string()), (0, target));
    short_target(&mut m);
    #[cfg(target_os = "linux")]
    let exe = env::current_exe().unwrap();
    #[cfg(target_os = "linux")]
    let (base, end, modules, handle) = {
        let base = uprobe::module_base(c"");
        let path = CString::new(exe.as_os_str().as_encoded_bytes()).unwrap();
        assert_eq!(symbol(&path, base, c"probe_target"), Some(target));
        (
            base,
            maps::ranges(c"", None),
            ["", "/proc/self/exe", exe.to_str().unwrap()],
            null_mut(),
        )
    };
    #[cfg(target_os = "macos")]
    let (base, end, modules, handle) = {
        let (base, end) = m.main_range().unwrap();
        (base, end, [""], -2isize as Ptr)
    };
    unsafe {
        assert_eq!(dlsym(handle, c"malloc".as_ptr()), malloc as Ptr);
        #[cfg(target_os = "macos")]
        assert_eq!(dlsym(handle, c"probe_target".as_ptr()), TARGET);
    }
    let (offset, res) = (target - base, |m: &str, n| parse(format!("{m}:{n}")).1);
    assert!(base != 0 && offset < end);
    for module in modules {
        assert_eq!((res(module, offset), res(module, usize::MAX)), (target, 0));
    }
    assert!(res("", end - 1) != 0 && res("", end) == 0 && res("/missing.so", 0) == 0);
}

#[cfg(target_os = "linux")]
fn mappings() {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn mmap(addr: Ptr, n: usize, prot: i32, flags: i32, fd: i32, off: usize) -> Ptr;
        fn munmap(p: Ptr, n: usize) -> i32;
    }
    let n = getpagesize() as usize;
    #[repr(align(65536))]
    struct Pages([u8; 3 * 65536]);
    static PAGES: Pages = Pages([1; 3 * 65536]);
    let gap = (&raw const PAGES.0[65536]).cast_mut().cast();
    assert!(maps::ranges(c"", Some(gap as usize)) != 0);
    let accepted = unsafe {
        assert_eq!(mprotect(gap, n, 0), 0);
        let ok = maps::ranges(c"", Some(gap as usize)) != 0;
        assert_eq!(mprotect(gap, n, 1), 0);
        ok
    };
    assert!(!accepted);
    // Force a real maps record across several 512-byte reads.
    let pid = std::process::id();
    let root = format!("/tmp/attach-{pid}");
    let dir = format!("{root}/{}", format!("{}/", "a".repeat(200)).repeat(5));
    std::fs::create_dir_all(&dir).unwrap();
    let path = format!("{dir}module.so");
    let file = std::fs::File::create_new(&path).unwrap();
    file.set_len((2 * n) as u64).unwrap();
    let name = CString::new(path.as_str()).unwrap();
    let map = |len, prot, off| unsafe { mmap(null_mut(), len, prot, 2, file.as_raw_fd(), off) };
    let (ro, rx) = (map(2 * n, 1, 0), map(n, 5, n));
    assert!([ro, rx].iter().all(|&p| p as isize != -1));
    let (offset, expected) = (n + 0x123, rx as usize + 0x123);
    assert_eq!(uprobe::module_offset(&name, offset), Some(expected));
    assert_eq!(unsafe { mprotect(ro.byte_add(n), n, 0) }, 0);
    let ((lo, hi), mut buf) = ((ro as usize, ro as usize + 2 * n), [0; 4096]);
    assert!(maps::resolve(lo as u64, hi as u64, &mut buf));
    assert_eq!(CStr::from_bytes_until_nul(&buf).unwrap(), name.as_c_str());
    let spec = format!("/proc/{pid}/map_files/{lo:x}-{hi:x}:{offset}");
    let w = thread::Builder::new()
        .stack_size(16 * 1024)
        .spawn(move || parse(spec))
        .unwrap();
    assert_eq!(w.join().unwrap(), (0, expected));
    assert_eq!(unsafe { (munmap(ro, 2 * n), munmap(rx, n)) }, (0, 0));
    std::fs::remove_dir_all(root).unwrap();
}

type Chain = unsafe extern "C" fn(u64) -> u64;

fn trace(target: Ptr, chain: Chain, fuzzy: bool) -> usize {
    struct Walk {
        manager: Manager,
        frames: [u64; 16],
        n: usize,
    }
    unsafe extern "C" fn walk(p: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
        let w = some_or_return!(unsafe { p.cast::<Walk>().as_mut() }, -22);
        w.n = w.manager.stack(&mut w.frames);
        0
    }
    let mut w = Walk {
        manager: Manager::new(fuzzy),
        frames: [0; 16],
        n: 0,
    };
    let data = &raw mut w;
    unsafe {
        attach(&mut (*data).manager, target, 6, walk, data.cast()).unwrap();
        assert_eq!(chain(5), 20);
    }
    let frames = &w.frames[..w.n];
    assert!(!frames.is_empty());
    let matches = |pc: u64, symbol: &str| unsafe {
        let name = gum_symbol_name_from_address(pc as Ptr);
        return_if!(name.is_null(), false);
        let found =
            CStr::from_ptr(name).to_bytes().split(|&b| b == b'+').next() == Some(symbol.as_bytes());
        _frida_g_free(name);
        found
    };
    // On Linux arm64 Gum recovers the link register but can lose the
    // caller chain when unwinding through the interceptor. The fuzzy
    // walk still sees the saved return addresses in the frame records.
    let arm64 = cfg!(all(target_os = "linux", target_arch = "aarch64"));
    let expected: &[&str] = match (target == TARGET, arm64, fuzzy) {
        (false, _, _) | (true, false, true) => &[],
        (true, true, false) => &["trace_4"],
        _ => &["trace_4", "trace_3", "trace_2", "trace_1"],
    };
    assert!(frames.len() >= expected.len());
    for (i, sym) in expected.iter().enumerate() {
        assert!(matches(frames[i], sym), "frame {i}: expected {sym}");
    }
    frames.iter().filter(|&&pc| matches(pc, "chain")).count()
}

fn backtrace(skip_symbol_test: bool) {
    let path = format!("{}/fixture{}", env!("OUT_DIR"), env::consts::DLL_SUFFIX);
    let name = CString::new(path.as_str()).unwrap();
    #[cfg(target_os = "linux")]
    {
        assert_eq!(
            (parse("/missing.so:16").0, parse(format!("{path}:16")).0),
            (-2, -2)
        );
        assert!(!std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .contains(&path));
    }
    let (h, leaf, chain) = unsafe {
        let h = dlopen(name.as_ptr(), 2);
        let [leaf, chain] = [c"leaf", c"chain"].map(|s| dlsym(h, s.as_ptr()));
        assert!(!h.is_null() && !chain.is_null() && !leaf.is_null());
        (h, leaf, std::mem::transmute::<Ptr, Chain>(chain))
    };
    #[cfg(target_os = "linux")]
    assert_eq!(parse(format!("{path}:16")).0, 0);
    let both = |t, c: Chain| [false, true].map(|fuzzy| trace(t, c, fuzzy));
    if !skip_symbol_test {
        both(TARGET, trace_1);
    }
    let [accurate, fuzzy] = both(leaf, chain);
    assert!(
        fuzzy >= 3 && fuzzy > accurate,
        "fuzzy {fuzzy} vs accurate {accurate}"
    );
    assert_eq!(unsafe { dlclose(h) }, 0);
}

#[cfg(target_os = "linux")]
fn failures() {
    fn scan(ctx: Ptr, expected: i32) {
        let mut failed = -1;
        let rc = unsafe { bpftime_attach_ctx_init_from_handlers(ctx, &mut failed) };
        assert_eq!((rc, failed), (0, expected));
    }
    let expected = b"bpftime: 2 handler(s) could not be instantiated: 1 (-2), 2 (-2)";
    let warnings = || {
        let mut records = [LogRecord::EMPTY; 64];
        let n = drain_logs(&mut records);
        records[..n]
            .iter()
            .filter(|r| r.level == 3 && &r.data[..r.len as usize] == expected)
            .count()
    };
    let name = format!("attach-{}", std::process::id());
    env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
    let name = CString::new(name).unwrap();
    for (prog, first) in [(c"prog", 0xb7u64), (c"bad", 99999 << 32 | 0x85)] {
        let code = [first, 0x95];
        unsafe {
            bpftime_initialize_global_shm(4); // create only
            let fd = bpftime_progs_create(0, code.as_ptr().cast(), 2, prog.as_ptr(), 0);
            let ctx = bpftime_attach_ctx_create();
            assert!(!ctx.is_null() && fd == 0);
            if prog == c"bad" {
                scan(ctx, 1);
                assert!(bpftime_program(ctx, 0).is_null());
            } else {
                let ev = bpftime_uprobe_create(1, -1, c"".as_ptr(), 0, false, 0);
                assert_eq!((ev, set_event_enabled(ev, true)), (1, 0));
                assert_eq!(attach_link(2, ev, 0, None, 0), 2);
                scan(ctx, 2);
                assert!(!bpftime_program(ctx, 0).is_null() && warnings() == 1);
                [ev, 2].into_iter().for_each(bpftime_close);
                assert_eq!(bpftime_ctx_run(ctx, 5, -1), 0);
                scan(ctx, 0);
                assert_eq!(bpftime_attach_ctx_init_from_handlers(ctx, null_mut()), 0);
                assert_eq!(warnings(), 0);
                bpftime_close(0);
            }
            bpftime_ctx_destroy(ctx);
            bpftime_destroy_global_shm();
            assert!(bpftime_rs_shm_remove(name.as_ptr()));
        }
    }
}
