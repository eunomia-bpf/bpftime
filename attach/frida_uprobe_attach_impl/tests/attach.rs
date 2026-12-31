// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]

#[cfg(target_os = "linux")]
use bpftime_attach_common::{
    linux::{getpagesize, mprotect, symbol},
    maps, uprobe,
};
use bpftime_attach_common::{process_attach_callbacks_suppressed, Addr as Ptr, Str};
type Set = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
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
    #[cfg(target_os = "linux")]
    fn free(p: Ptr);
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
static HITS: AtomicUsize = AtomicUsize::new(0);
fn count(_: usize, _: &mut [u8]) -> Result<u64, i32> {
    HITS.fetch_add(1, Relaxed);
    Ok(0)
}

fn main() {
    exit_with_workers();
    observe();
    overrides();
    resolve();
    #[cfg(target_os = "linux")]
    {
        small_stack();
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

fn capture(p: usize, regs: &mut [u8]) -> Result<u64, i32> {
    unsafe {
        let c = some_or_return!((p as *mut Capture).as_mut(), Err(-22));
        return_if!(regs.is_empty(), Err(-22));
        let tls = bpftime_callback_state().as_ref().expect("state");
        assert_ne!(tls.ip, 0);
        type Cpu = [u64; if cfg!(target_arch = "x86_64") { 17 } else { 34 }];
        c.stack = with_callback_context::<Cpu, _>(|_| true).unwrap_or(false);
        c.hits += 1;
        c.regs = ARGS.map(|i| *regs.as_ptr().cast::<u64>().add(i));
    }
    Ok(0)
}

fn detach(p: usize, _: &mut [u8]) -> Result<u64, i32> {
    let owner = some_or_return!(unsafe { (p as *mut Manager).as_mut() }, Err(-22));
    owner.detach_address(TARGET).map(|()| 0)
}

fn attach(
    m: &mut Manager,
    target: Ptr,
    kind: i32,
    cb: fn(usize, &mut [u8]) -> Result<u64, i32>,
    data: Ptr,
) -> Result<i32, i32> {
    m.attach(target, kind, Callback::Fn(cb, data as usize))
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
        let first = watch(&mut m, kind, &mut a).expect("attach");
        assert_eq!(call(1, 2), 4);
        let second = watch(&mut m, kind, &mut b).expect("attach");
        assert_eq!((call(2333, 6666), a.hits, b.hits), (11332, 2, 1));
        for c in [&a, &b] {
            let ok =
                (kind == 6 && c.regs[..2] == [2333, 6666]) || (kind == 7 && c.regs[2] == 11332);
            assert!(c.stack == (kind == 6) && ok);
        }
        assert_eq!(watch(&mut m, 1008, &mut a), Err(-17));
        if by_id {
            for id in [first, second] {
                m.detach(id).expect("detach");
                assert_eq!((call(1, 2), a.hits, b.hits), (4, 2, 2));
            }
        } else {
            m.detach_address(TARGET).expect("detach");
            assert_eq!((call(1, 2), a.hits, b.hits), (4, 2, 1));
        }
    }
    let [mut a, mut b] = [Capture::default(), Capture::default()];
    let id = watch(&mut m, 6, &mut a).expect("attach");
    let leave = watch(&mut m, 7, &mut b).expect("attach");
    let gen = move || unsafe { state.as_ref() }.expect("state").generation;
    let before = gen();
    for i in 0..100 {
        let j = 100 - i;
        assert_eq!((call(i, j), b.regs[2]), (2 * i + j, 2 * i + j));
        assert_eq!(a.regs[..2], [i, j]);
    }
    assert!(gen() == before + 200 && with_callback((), |()| assert_eq!(call(1, 2), 4)).is_ok());
    suppress();
    assert!(with_callback((), |()| ()).is_err() && call(3, 4) == 10);
    process_attach_callbacks_suppressed.store(false, Relaxed);
    assert_eq!((a.hits, b.hits), (100, 100));
    m.detach(leave).expect("detach");
    let before = gen();
    assert_eq!((call(1, 2), gen()), (4, before + 1));

    // Keep a single pointer for the callback and setup reborrows.
    let owner = &raw mut m;
    unsafe {
        attach(&mut *owner, TARGET, 6, detach, owner.cast()).expect("attach");
        watch(&mut *owner, 6, &mut a).expect("attach");
    }
    assert_eq!((call(1, 2), call(2, 3)), (4, 7));
    assert_eq!((a.hits, b.hits, m.detach(id)), (102, 100, Err(-2)));
}

extern "C" fn suppress() {
    process_attach_callbacks_suppressed.store(true, Release);
}

fn exit_with_workers() {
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
        .for_each(|k| _ = attach(&mut m, TARGET, k, count, null_mut()).expect("attach"));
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
    let entries = helper_entries(1);
    let helper = |id| entries.iter().find(|h| h.id == id).expect("helper");
    // Helper 58 has a two-argument native signature.
    extern "C" fn replace(v: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        let entries = helper_entries(1);
        let h = entries.iter().find(|h| h.id == 58).expect("helper");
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
    fn filter(p: usize, regs: &mut [u8]) -> Result<u64, i32> {
        return_if!(p == 0 || regs.is_empty(), Err(-22));
        unsafe {
            let [a, b, _] = ARGS.map(|i| *regs.as_ptr().cast::<u64>().add(i));
            TIMES.set(TIMES.get() + 1);
            return_if!(a == 1 && b == 2, Ok(0));
            let h = (*(p as *const [Set; 2]))[usize::from(b == 3)];
            assert_eq!(h(a + b, 0, 0, 0, 0), 0);
            if b == 3 {
                *__errno_location() = 14;
            }
        }
        Ok(0)
    }
    let invoke = |a, b, want| {
        assert_eq!(
            (call(a, b), TIMES.replace(0), apply(set, 3)),
            (want, 1, -22)
        );
    };
    fn replacement(p: usize, _: &mut [u8]) -> Result<u64, i32> {
        unsafe {
            assert_eq!(bpftime_callback_state().as_ref().expect("state").ip, 0);
        }
        if p == 0 {
            Err(-1)
        } else {
            Ok(42)
        }
    }
    let mut m = Manager::new(false);
    for (p, want) in [(null_mut(), 4), (TARGET, 42)] {
        let id = attach(&mut m, TARGET, 1009, replacement, p).expect("attach");
        assert_eq!(call(1, 2), want);
        m.detach(id).expect("detach");
    }
    for by_id in [false, true] {
        let data = cbs.as_ptr().cast_mut().cast();
        let id = attach(&mut m, TARGET, 1008, filter, data).expect("attach");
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
            m.detach(id).expect("detach");
        } else {
            m.detach_address(TARGET).expect("detach");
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
    "ret"
);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
std::arch::global_asm!(".text", ".balign 4", "tiny:", "add x0,x0,#1", "ret");

fn short_target(m: &mut Manager) {
    let mut hit = Capture::default();
    let id = watch(m, 6, &mut hit).expect("attach");
    assert!(call(1, 2) == 4 && hit.regs[..2] == [1, 2]);
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn tiny();
            #[cfg(target_arch = "x86_64")]
            fn empty_marker();
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let addr = empty_marker as Ptr;
            let orig = addr.cast::<u64>().read_volatile();
            assert_eq!(attach(m, addr, 6, capture, (&raw mut hit).cast()), Err(-22));
            assert_eq!(addr.cast::<u64>().read_volatile(), orig);
            empty_marker();
        }
        match attach(m, tiny as Ptr, 6, capture, (&raw mut hit).cast()) {
            Ok(other) => m.detach(other).expect("detach"),
            rc => assert_eq!(rc, Err(-22)),
        }
    }
    assert_eq!((hit.hits, call(1, 2)), (1, 4));
    m.detach(id).expect("detach");
    assert_eq!((call(1, 2), hit.hits), (4, 2));
}

fn parse(spec: impl Into<Vec<u8>>) -> (i32, usize) {
    let spec = CString::new(spec).expect("CString");
    match bpftime_frida::parse(&spec) {
        Ok(addr) => (0, addr),
        Err(rc) => (rc, 0),
    }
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
    let exe = env::current_exe().expect("exe");
    #[cfg(target_os = "linux")]
    let (base, end, modules, handle) = {
        let base = uprobe::module_base(c"");
        let path = CString::new(exe.as_os_str().as_encoded_bytes()).expect("CString");
        assert_eq!(symbol(&path, base, c"probe_target"), Some(target));
        (
            base,
            maps::ranges(c"", None),
            ["", "/proc/self/exe", exe.to_str().expect("UTF-8")],
            null_mut(),
        )
    };
    #[cfg(target_os = "macos")]
    let (base, end, modules, handle) = {
        let (base, end) = m.main_range().expect("range");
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
fn small_stack() {
    #[inline(never)]
    fn worker() {
        let mut pad = [0u8; 2048];
        std::hint::black_box(&mut pad[0]);
        for _ in 0..16 {
            let p = std::hint::black_box(unsafe { malloc(std::hint::black_box(64)) });
            assert!(!p.is_null());
            unsafe { free(p) };
        }
    }
    let mut m = Manager::new(false);
    let ids = [6, 7].map(|k| attach(&mut m, malloc as Ptr, k, count, null_mut()).expect("attach"));
    // _SC_THREAD_STACK_MIN (75) is 16 KiB on x86_64 and 128 KiB on aarch64 glibc.
    let spawn = || thread::Builder::new().stack_size(16 * 1024);
    let threads = [(); 8].map(|()| spawn().spawn(worker).expect("spawn"));
    threads.into_iter().for_each(|t| t.join().expect("join"));
    ids.into_iter().for_each(|id| m.detach(id).expect("detach"));
    assert!(HITS.load(Relaxed) >= 8 * 16 * 2);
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
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = format!("{dir}module.so");
    let file = std::fs::File::create_new(&path).expect("create");
    file.set_len((2 * n) as u64).expect("truncate");
    let name = CString::new(path.as_str()).expect("CString");
    let map = |len, prot, off| unsafe { mmap(null_mut(), len, prot, 2, file.as_raw_fd(), off) };
    let (ro, rx) = (map(2 * n, 1, 0), map(n, 5, n));
    assert!([ro, rx].iter().all(|&p| p as isize != -1));
    let (offset, expected) = (n + 0x123, rx as usize + 0x123);
    assert_eq!(uprobe::module_offset(&name, offset), Some(expected));
    assert_eq!(unsafe { mprotect(ro.byte_add(n), n, 0) }, 0);
    let ((lo, hi), mut buf) = ((ro as usize, ro as usize + 2 * n), [0; 4096]);
    assert!(maps::resolve(lo as u64, hi as u64, &mut buf));
    let module = CStr::from_bytes_until_nul(&buf).expect("CStr");
    assert_eq!(module, name.as_c_str());
    let spec = format!("/proc/{pid}/map_files/{lo:x}-{hi:x}:{offset}");
    let w = thread::Builder::new()
        .stack_size(16 * 1024)
        .spawn(move || parse(spec))
        .expect("spawn");
    assert_eq!(w.join().expect("join"), (0, expected));
    assert_eq!(unsafe { (munmap(ro, 2 * n), munmap(rx, n)) }, (0, 0));
    std::fs::remove_dir_all(root).expect("remove");
}

type Chain = unsafe extern "C" fn(u64) -> u64;

fn trace(target: Ptr, chain: Chain, fuzzy: bool) -> usize {
    struct Walk {
        manager: Manager,
        frames: [u64; 16],
        n: usize,
    }
    fn walk(p: usize, _: &mut [u8]) -> Result<u64, i32> {
        let w = some_or_return!(unsafe { (p as *mut Walk).as_mut() }, Err(-22));
        w.n = w.manager.stack(&mut w.frames);
        Ok(0)
    }
    let mut w = Walk {
        manager: Manager::new(fuzzy),
        frames: [0; 16],
        n: 0,
    };
    let data = &raw mut w;
    unsafe {
        attach(&mut (*data).manager, target, 6, walk, data.cast()).expect("attach");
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
    let name = CString::new(path.as_str()).expect("CString");
    #[cfg(target_os = "linux")]
    {
        assert_eq!(
            (parse("/missing.so:16").0, parse(format!("{path}:16")).0),
            (-2, -2)
        );
        assert!(!std::fs::read_to_string("/proc/self/maps")
            .expect("maps")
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
        let rc = bpftime_attach_ctx_init_from_handlers(ctx, Some(&mut failed));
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
    let name = CString::new(name).expect("CString");
    for (prog, first) in [(c"prog", 0xb7u64), (c"bad", 99999 << 32 | 0x85)] {
        let code = [first, 0x95];
        unsafe {
            bpftime_initialize_global_shm(4); // create only
            let fd = bpftime_progs_create(0, code.as_ptr().cast(), 2, prog.as_ptr(), 0);
            let ctx = bpftime_attach_ctx_create();
            assert!(!ctx.is_null() && fd == 0);
            if prog == c"bad" {
                scan(ctx, 1);
                assert!(with_program(ctx, 0, |_| ()).is_none());
            } else {
                let ev = bpftime_uprobe_create(1, -1, c"".as_ptr(), 0, false, 0);
                assert_eq!((ev, set_event_enabled(ev, true)), (1, 0));
                assert_eq!(attach_link(2, ev, 0, None, 0), 2);
                scan(ctx, 2);
                assert!(with_program(ctx, 0, |_| ()).is_some() && warnings() == 1);
                for fd in [ev, 2] {
                    bpftime_close(fd);
                }
                assert_eq!(ctx_run(ctx, 5, -1), 0);
                scan(ctx, 0);
                assert_eq!(bpftime_attach_ctx_init_from_handlers(ctx, None), 0);
                assert_eq!(warnings(), 0);
                bpftime_close(0);
                assert_eq!(bpftime_frida::register(ctx), 0);
                let off = (TARGET as usize - uprobe::module_base(c"")) as u64;
                // r2 = 999999 (OOB), r3 = r10 - 8, call bpf_get_func_arg(183), exit.
                let insns = [
                    0x000f_423f_0000_02b7u64,
                    0xa3bf,
                    0xffff_fff8_0000_0307,
                    0xb7_0000_0085,
                    0x95,
                ];
                let p = bpftime_progs_create(0, insns.as_ptr().cast(), 5, c"oob".as_ptr(), 0);
                let e = bpftime_uprobe_create(1, -1, c"".as_ptr(), off, false, 0);
                assert_eq!((p, e, set_event_enabled(e, true)), (0, 1, 0));
                assert_eq!(attach_link(2, e, p, None, 0), 2);
                scan(ctx, 0);
                assert_eq!(call(1, 2), 4);
                for fd in [2, e, p] {
                    bpftime_close(fd);
                }
            }
            close_context(ctx);
            bpftime_destroy_global_shm();
            assert!(remove_shm(name.as_bytes()));
        }
    }
}
