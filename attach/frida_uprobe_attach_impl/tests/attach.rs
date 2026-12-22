// SPDX-License-Identifier: MIT
include!("common.rs");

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
    unsafe {
        exit_with_workers();
        observe();
        overrides();
        resolve();
        #[cfg(target_os = "linux")]
        {
            mappings();
            failures();
        }
        backtrace(std::env::args().any(|s| s == "~Test with backtrace"));
        #[cfg(target_os = "linux")]
        short_target();
    }
}

#[cfg(target_arch = "x86_64")]
const ARGS: [usize; 3] = [14, 13, 10];
#[cfg(target_arch = "aarch64")]
const ARGS: [usize; 3] = [0, 1, 0];

#[derive(Default)]
struct Capture {
    hits: usize,
    regs: [u64; 3],
}

unsafe extern "C" fn capture(p: Ptr, regs: Ptr, _: usize, _: *mut u64) -> i32 {
    let c = &mut *p.cast::<Capture>();
    c.hits += 1;
    c.regs = ARGS.map(|i| *regs.cast::<u64>().add(i));
    0
}

unsafe extern "C" fn detach(m: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
    (*m.cast::<Manager>())
        .detach_address(TARGET)
        .err()
        .unwrap_or(0)
}

unsafe fn observe() {
    let mut m = Manager::new(false);
    assert_eq!(m.detach(1234567), Err(-2));
    let mut a = Capture::default();
    let mut b = Capture::default();
    let state = bpftime_callback_state();
    for (kind, by_id) in [(6, true), (7, true), (7, false)] {
        a.hits = 0;
        b.hits = 0;
        let first = m
            .attach(TARGET, kind, capture, (&raw mut a).cast())
            .unwrap();
        assert_eq!(call(1, 2), 4);
        let second = m
            .attach(TARGET, kind, capture, (&raw mut b).cast())
            .unwrap();
        assert_eq!(call(2333, 6666), 11332);
        assert_eq!((a.hits, b.hits), (2, 1));
        for c in [&a, &b] {
            if kind == 6 {
                assert_eq!(c.regs[..2], [2333, 6666]);
            } else {
                assert_eq!(c.regs[2], 11332);
            }
        }
        assert_eq!(
            m.attach(TARGET, 1008, capture, (&raw mut a).cast()),
            Err(-17)
        );
        if by_id {
            m.detach(first).unwrap();
            m.detach(second).unwrap();
        } else {
            m.detach_address(TARGET).unwrap();
        }
        assert_eq!(call(1, 2), 4);
        assert_eq!((a.hits, b.hits), (2, 1));
    }
    let id = m.attach(TARGET, 6, capture, (&raw mut a).cast()).unwrap();
    m.attach(TARGET, 7, capture, (&raw mut b).cast()).unwrap();
    let generation = (*state).generation;
    for i in 0..100 {
        let j = 100 - i;
        assert_eq!(call(i, j), 2 * i + j);
        assert_eq!(a.regs[..2], [i, j]);
        assert_eq!(b.regs[2], 2 * i + j);
    }
    assert_eq!((*state).generation, generation + 200);
    assert!(enter().is_some());
    assert_eq!(call(1, 2), 4);
    (*state).depth = 0;
    suppress();
    assert!(enter().is_none());
    assert_eq!(call(3, 4), 10);
    process_attach_callbacks_suppressed.store(false, Relaxed);
    assert_eq!((a.hits, b.hits), (102, 101));
    // Keep a single pointer for the callback and setup reborrows.
    let owner = &raw mut m;
    (*owner).attach(TARGET, 6, detach, owner.cast()).unwrap();
    (*owner)
        .attach(TARGET, 6, capture, (&raw mut a).cast())
        .unwrap();
    assert_eq!(call(1, 2), 4);
    assert_eq!(call(2, 3), 7);
    assert_eq!((a.hits, b.hits), (103, 101));
    assert_eq!(m.detach(id), Err(-2));
}

extern "C" fn suppress() {
    unsafe { process_attach_callbacks_suppressed.store(true, std::sync::atomic::Ordering::Release) }
}

unsafe fn exit_with_workers() {
    use std::sync::atomic::AtomicUsize;
    static HITS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn count(_: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
        HITS.fetch_add(1, Relaxed);
        0
    }
    extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    child(|| {
        let mut m = Manager::new(false);
        for k in [6, 7] {
            m.attach(TARGET, k, count, null_mut()).unwrap();
        }
        assert_eq!(atexit(suppress), 0);
        for i in 0..4 {
            std::thread::spawn(move || loop {
                call(i, 2);
            });
        }
        while HITS.load(Relaxed) < 500 {
            std::thread::yield_now();
        }
        std::process::exit(0);
    });
}

extern "C" {
    #[cfg_attr(target_os = "macos", link_name = "__error")]
    fn __errno_location() -> *mut i32;
}

unsafe fn overrides() {
    type Set = unsafe extern "C" fn(u64) -> u64;
    type Replace = unsafe extern "C" fn(u64, u64) -> u64;
    let helper = |id| helpers(1).iter().find(|h| h.id == id).unwrap().func;
    let set: Set = std::mem::transmute(helper(187));
    let replace: Replace = std::mem::transmute(helper(58));
    assert_eq!(set(1) as i64, -22);
    assert_eq!(replace(0, 1) as i64, -22);
    thread_local! {
        static INVOKE_TIMES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    unsafe extern "C" fn filter(p: Ptr, regs: Ptr, _: usize, _: *mut u64) -> i32 {
        let [a, b, _] = ARGS.map(|i| *regs.cast::<u64>().add(i));
        INVOKE_TIMES.set(INVOKE_TIMES.get() + 1);
        let (set, replace) = *p.cast::<(Set, Replace)>();
        if a == 1 && b == 2 {
            return 0;
        }
        if b == 3 {
            assert_eq!(replace(0, a + b), 0);
            *__errno_location() = 14;
        } else {
            assert_eq!(set(a + b), 0);
        }
        0
    }
    let mut m = Manager::new(false);
    let invoke = |a, b| {
        let result = call(a, b);
        assert_eq!(INVOKE_TIMES.replace(0), 1);
        assert_eq!(set(3) as i64, -22);
        result
    };
    let callbacks = (set, replace);
    for by_id in [false, true] {
        let id = m
            .attach(
                TARGET,
                1008,
                filter,
                (&raw const callbacks).cast_mut().cast(),
            )
            .unwrap();
        assert_eq!(invoke(1, 2), 4);
        *__errno_location() = 2;
        assert_eq!(invoke(4, 5), 9);
        assert_eq!(*__errno_location(), 2);
        assert_eq!(invoke(4, 3), 7);
        assert_eq!(*__errno_location(), 14);
        std::thread::scope(|s| {
            for t in 0..4 {
                s.spawn(move || {
                    for i in 0..500 {
                        let a = 1000 * t + i;
                        assert_eq!(invoke(a, 7), a + 7);
                    }
                });
            }
        });
        if by_id {
            m.detach(id).unwrap();
        } else {
            m.detach_address(TARGET).unwrap();
        }
        assert_eq!(set(3) as i64, -22);
        assert_eq!(call(4, 5), 13);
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

#[cfg(target_os = "linux")]
unsafe fn short_target() {
    extern "C" {
        fn tiny();
    }
    let mut m = Manager::new(false);
    let mut a = Capture::default();
    let data = (&raw mut a).cast();
    let id = m.attach(TARGET, 6, capture, data).unwrap();
    let mut attach = |p| m.attach(p, 6, capture, data);
    #[cfg(target_arch = "x86_64")]
    {
        extern "C" {
            fn empty_marker();
        }
        let addr = empty_marker as Ptr;
        let original = addr.cast::<u64>().read_volatile();
        assert_eq!(attach(addr), Err(-22));
        assert_eq!(addr.cast::<u64>().read_volatile(), original);
        empty_marker();
    }
    match attach(tiny as Ptr) {
        Ok(other) => m.detach(other).unwrap(),
        rc => assert_eq!(rc, Err(-22)),
    }
    assert_eq!(call(1, 2), 4);
    m.detach(id).unwrap();
    assert_eq!(call(1, 2), 4);
    assert_eq!(a.hits, 1);
}

extern "C" {
    #[cfg(target_os = "linux")]
    fn module_mapped_extent(module: Str) -> usize;
    #[cfg(target_os = "linux")]
    fn resolve_function_addr_by_module_offset(module: Str, offset: usize) -> Ptr;
    fn dlopen(name: Str, flags: i32) -> Ptr;
    fn dlclose(handle: Ptr) -> i32;
    fn malloc(n: usize) -> Ptr;
    fn gum_symbol_name_from_address(address: Ptr) -> Str;
    #[cfg_attr(target_os = "macos", link_name = "g_free")]
    fn _frida_g_free(p: Str);
}

unsafe fn resolve() {
    let mut manager = Manager::new(false);
    let mut addr = null_mut();
    for s in [
        c"aaa:",
        c"not-a-number",
        c"12abc",
        c"",
        c"99999999999999999999999999",
    ] {
        assert_eq!(
            bpftime_frida::bpftime_uprobe_parse(null_mut(), s.as_ptr(), &mut addr),
            -22
        );
    }
    let spec = CString::new((TARGET as usize).to_string()).unwrap();
    assert_eq!(
        bpftime_frida::bpftime_uprobe_parse(null_mut(), spec.as_ptr(), &mut addr),
        0
    );
    assert_eq!(addr, TARGET);
    let mut hit = Capture::default();
    let id = manager
        .attach(addr, 6, capture, (&raw mut hit).cast())
        .unwrap();
    assert_eq!(call(1, 2), 4);
    assert_eq!(hit.regs[..2], [1, 2]);
    manager.detach(id).unwrap();
    #[cfg(target_os = "macos")]
    let find_function = |name| manager.find_function(name).unwrap().as_ptr();
    assert_eq!(find_function(c"probe_target"), TARGET);
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn find_module_export_by_name(module: Str, name: Str) -> Ptr;
        }
        assert_eq!(
            find_module_export_by_name(null(), c"malloc".as_ptr()),
            malloc as Ptr
        );
    }
    assert_eq!(find_function(c"malloc"), malloc as Ptr);

    #[cfg(target_os = "linux")]
    let (base, end) = (
        get_module_base_addr(c"".as_ptr()) as usize,
        module_mapped_extent(c"".as_ptr()),
    );
    #[cfg(target_os = "macos")]
    let (base, end) = manager.main_range().unwrap();
    assert_ne!(base, 0);
    let offset = TARGET as usize - base;
    assert!(offset < end);
    let resolve = |module: &CStr, n: usize| {
        let spec = CString::new(format!("{}:{n}", module.to_str().unwrap())).unwrap();
        let mut addr = null_mut();
        bpftime_frida::bpftime_uprobe_parse(null_mut(), spec.as_ptr(), &mut addr);
        addr
    };
    assert_eq!(resolve(c"", offset), TARGET);
    assert!(!resolve(c"", end - 1).is_null());
    assert!(resolve(c"", end).is_null());
    assert!(resolve(c"", usize::MAX).is_null());
    assert!(resolve(c"/missing.so", 0).is_null());
    #[cfg(target_os = "linux")]
    {
        let path = CString::new(
            std::env::current_exe()
                .unwrap()
                .as_os_str()
                .as_encoded_bytes(),
        )
        .unwrap();
        for p in [c"/proc/self/exe", &path] {
            assert_eq!(resolve(p, offset), TARGET);
            assert!(resolve(p, usize::MAX).is_null());
        }
    }
}

#[cfg(target_os = "linux")]
unsafe fn mappings() {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn getpagesize() -> i32;
        fn mmap(addr: Ptr, n: usize, prot: i32, flags: i32, fd: i32, off: usize) -> Ptr;
        fn mprotect(p: Ptr, n: usize, prot: i32) -> i32;
        fn munmap(p: Ptr, n: usize) -> i32;
        fn module_contains_address(name: Str, addr: usize) -> bool;
    }
    let n = getpagesize() as usize;
    #[repr(align(65536))]
    struct Pages([u8; 3 * 65536]);
    static PAGES: Pages = Pages([1; 3 * 65536]);
    let gap = PAGES.0.as_ptr().add(65536).cast_mut().cast();
    assert!(module_contains_address(c"".as_ptr(), gap as usize));
    assert_eq!(mprotect(gap, n, 0), 0);
    let accepted = module_contains_address(c"".as_ptr(), gap as usize);
    assert_eq!(mprotect(gap, n, 1), 0);
    assert!(!accepted);
    // Force a real maps record across several 512-byte reads.
    let root = format!("/tmp/attach-{}", std::process::id());
    std::fs::create_dir(&root).unwrap();
    let dir = format!("{root}/{}", format!("{}/", "a".repeat(200)).repeat(5));
    std::fs::create_dir_all(&dir).unwrap();
    let path = format!("{dir}module.so");
    let file = std::fs::File::create_new(&path).unwrap();
    file.set_len((2 * n) as u64).unwrap();
    let name = CString::new(path.as_str()).unwrap();
    let ro = mmap(null_mut(), 2 * n, 1, 2, file.as_raw_fd(), 0);
    let rx = mmap(null_mut(), n, 5, 2, file.as_raw_fd(), n);
    assert_ne!(ro as isize, -1);
    assert_ne!(rx as isize, -1);
    assert_eq!(
        resolve_function_addr_by_module_offset(name.as_ptr(), n + 0x123),
        rx.byte_add(0x123)
    );
    assert_eq!(mprotect(ro.byte_add(n), n, 0), 0);
    let range = CString::new(format!(
        "/proc/{}/map_files/{:x}-{:x}",
        std::process::id(),
        ro as usize,
        ro as usize + 2 * n
    ))
    .unwrap();
    let mut buf = [0; 4096];
    let p = bpftime_frida::bpftime_uprobe_path(range.as_ptr(), buf.as_mut_ptr().cast());
    assert!(!p.is_null());
    assert_eq!(CStr::from_ptr(p), name.as_c_str());
    let spec = CString::new(format!("{}:{}", range.to_str().unwrap(), n + 0x123)).unwrap();
    let pc = std::thread::Builder::new()
        .stack_size(16 * 1024)
        .spawn(move || {
            let mut addr = null_mut();
            assert_eq!(
                bpftime_frida::bpftime_uprobe_parse(null_mut(), spec.as_ptr(), &mut addr),
                0
            );
            addr as usize
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(pc, rx as usize + 0x123);
    assert_eq!(munmap(ro, 2 * n), 0);
    assert_eq!(munmap(rx, n), 0);
    std::fs::remove_dir_all(root).unwrap();
}

extern "C" {
    fn trace_1(x: u64) -> u64;
}

unsafe fn trace(target: Ptr, chain: unsafe extern "C" fn(u64) -> u64, fuzzy: bool) -> usize {
    struct Walk {
        m: *const Manager,
        frames: [u64; 16],
        n: usize,
    }
    unsafe extern "C" fn walk(p: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
        let w = &mut *p.cast::<Walk>();
        w.n = (*w.m).stack(&mut w.frames);
        0
    }
    let mut m = Manager::new(fuzzy);
    let owner = &raw mut m;
    let mut w = Walk {
        m: owner,
        frames: [0; 16],
        n: 0,
    };
    (*owner)
        .attach(target, 6, walk, (&raw mut w).cast())
        .unwrap();
    assert_eq!(chain(5), 20);
    assert!(w.n > 0);
    let frames = &w.frames[..w.n];
    let matches = |pc: u64, symbol: &str| {
        let name = gum_symbol_name_from_address(pc as Ptr);
        if name.is_null() {
            return false;
        }
        let found =
            CStr::from_ptr(name).to_bytes().split(|&b| b == b'+').next() == Some(symbol.as_bytes());
        _frida_g_free(name);
        found
    };
    if target == TARGET {
        // On Linux arm64 Gum recovers the link register but can lose the
        // caller chain when unwinding through the interceptor. The fuzzy
        // walk still sees the saved return addresses in the frame records.
        let arm64_linux = cfg!(all(target_os = "linux", target_arch = "aarch64"));
        let expected: &[&str] = match (arm64_linux, fuzzy) {
            (true, false) => &["trace_4"],
            (false, true) => &[],
            _ => &["trace_4", "trace_3", "trace_2", "trace_1"],
        };
        assert!(frames.len() >= expected.len());
        for (i, symbol) in expected.iter().enumerate() {
            assert!(matches(frames[i], symbol), "frame {i}: expected {symbol}");
        }
    }
    frames.iter().filter(|&&pc| matches(pc, "chain")).count()
}

unsafe fn backtrace(skip_symbol_test: bool) {
    #[cfg(target_os = "linux")]
    let path = concat!(env!("OUT_DIR"), "/fixture.so");
    #[cfg(target_os = "macos")]
    let path = concat!(env!("OUT_DIR"), "/fixture.dylib");
    let name = CString::new(path).unwrap();
    #[cfg(target_os = "linux")]
    let parse = || {
        let spec = CString::new(format!("{path}:16")).unwrap();
        bpftime_frida::bpftime_uprobe_parse(null_mut(), spec.as_ptr(), &mut null_mut())
    };
    #[cfg(target_os = "linux")]
    {
        assert_eq!(
            bpftime_frida::bpftime_uprobe_parse(
                null_mut(),
                c"/missing.so:16".as_ptr(),
                &mut null_mut()
            ),
            -2
        );
        assert_eq!(parse(), -2);
        assert!(!std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .contains(path));
    }
    let h = dlopen(name.as_ptr(), 2);
    assert!(!h.is_null());
    #[cfg(target_os = "linux")]
    assert_eq!(parse(), 0);
    let leaf = dlsym(h, c"leaf".as_ptr());
    let chain = dlsym(h, c"chain".as_ptr());
    assert!(!chain.is_null() && !leaf.is_null());
    let chain = std::mem::transmute::<Ptr, extern "C" fn(u64) -> u64>(chain);
    if !skip_symbol_test {
        trace(TARGET, trace_1, false);
        trace(TARGET, trace_1, true);
    }
    let accurate = trace(leaf, chain, false);
    let fuzzy = trace(leaf, chain, true);
    assert!(
        fuzzy >= 3 && fuzzy > accurate,
        "accurate {accurate}, fuzzy {fuzzy}"
    );
    assert_eq!(dlclose(h), 0);
}

#[cfg(target_os = "linux")]
unsafe fn failures() {
    use bpftime_runtime::LogRecord as Record;
    let warnings = || {
        let mut records: [Record; 64] = std::mem::zeroed();
        let n = drain_logs(&mut records);
        records[..n]
            .iter()
            .filter(|r| {
                r.level == 3
                    && &r.data[..r.len as usize]
                        == b"bpftime: 2 handler(s) could not be instantiated: 1 (-2), 2 (-2)"
            })
            .count()
    };
    session(|ctx| {
        assert_eq!(
            bpftime_progs_create(0, [0xb7u64, 0x95].as_ptr().cast(), 2, c"prog".as_ptr(), 0),
            0
        );
        assert_eq!(bpftime_uprobe_create(1, -1, c"".as_ptr(), 0, false, 0), 1);
        link(1, 2);
        scan(ctx, 2);
        assert!(!bpftime_program(ctx, 0).is_null());
        assert_eq!(warnings(), 1);
        bpftime_close(1);
        bpftime_close(2);
        assert_eq!(bpftime_ctx_run(ctx, 5, -1), 0);
        scan(ctx, 0);
        assert_eq!(bpftime_attach_ctx_init_from_handlers(ctx, null_mut()), 0);
        assert_eq!(warnings(), 0);
        bpftime_close(0);
    });
    session(|ctx| {
        let bad: [u64; 2] = [99999 << 32 | 0x85, 0x95];
        assert_eq!(
            bpftime_progs_create(0, bad.as_ptr().cast(), 2, c"bad".as_ptr(), 0),
            0
        );
        scan(ctx, 1);
        assert!(bpftime_program(ctx, 0).is_null());
    });
}
