// SPDX-License-Identifier: MIT
include!("common.rs");

include!(concat!(env!("TEST_DIR"), "/abi.rs"));

extern "C" {
    fn strdup(s: Str) -> *mut c_char;
    fn free(p: Ptr);
}

const VM: Str = c"ubpf".as_ptr();

fn program(file: &str, name: &CStr) -> Vec<u64> {
    let path = CString::new(format!("{}/{file}.bpf.o", env!("TEST_DIR"))).unwrap();
    let obj = bpftime_object::Object::open(&path).unwrap();
    let (_, code) = obj
        .programs()
        .find(|(n, _)| name.is_empty() || *n == name)
        .unwrap();
    code.iter().copied().map(u64::from_ne_bytes).collect()
}

struct Program(Box<ProgState>);
impl std::ops::Deref for Program {type Target=ProgState;fn deref(&self)->&ProgState{&self.0}}
impl std::ops::DerefMut for Program {fn deref_mut(&mut self)->&mut ProgState{&mut self.0}}
impl Program {
    unsafe fn new(code: &mut [u64], vm: Str) -> Self {
        let mut p: Box<ProgState> = Box::new(std::mem::zeroed());
        p.name = c"probe".as_ptr();
        p.data = code.as_mut_ptr().cast();
        p.count = code.len();
        p.owner = (&raw const *p).cast();
        bpftime_rs_prog_init(&mut *p, vm);
        Self(p)
    }
    unsafe fn group(&mut self, id: u32) {
        for h in helpers(id) {
            assert_eq!(register_helper(&mut **self, h.id, h.name, h.func as Ptr), 0);
        }
    }
    unsafe fn exec<T>(&self, context: &mut T) -> u64 {
        let mut out = u64::MAX;
        assert_eq!(
            bpftime_rs_exec(
                &**self,
                (context as *mut T).cast(),
                size_of::<T>(),
                &mut out,
                false,
                null_mut()
            ),
            0
        );
        out
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        unsafe {
            bpftime_rs_prog_unload(&mut **self, true);
        }
    }
}

#[no_mangle]
pub extern "C" fn add_func(a: Ptr, b: Ptr, _: Ptr, _: Ptr, _: Ptr) -> Ptr {
    (a as usize + b as usize) as Ptr
}
#[no_mangle]
unsafe extern "C" fn print_func(s: Ptr, _: Ptr, _: Ptr, _: Ptr, _: Ptr) -> Ptr {
    if CStr::from_ptr(s.cast()).to_bytes().starts_with(b"hello") {
        null_mut()
    } else {
        std::ptr::dangling_mut()
    }
}

unsafe fn register(mut install: impl FnMut(u64, Ufunc)) {
    for (id, name, func, ret, args) in [
        (1, "add_func", add_func as Ptr, 6, &[6, 6][..]),
        (2, "print_func", print_func as Ptr, 8, &[12][..]),
    ] {
        let mut info: Ufunc = std::mem::zeroed();
        info.name[..name.len()].copy_from_slice(name.as_bytes());
        info.func = func;
        info.ret = ret;
        info.args[..args.len()].copy_from_slice(args);
        info.count = args.len() as i32;
        install(id, info);
    }
}

#[cfg(frida)]
unsafe fn resolve_ufuncs(#[cfg(target_os = "macos")] m: &Manager) {
    #[cfg(target_os = "macos")]
    let find_function = |name: &CStr| m.find_function(name).map_or(null_mut(), |p| p.as_ptr());
    register(|_, info| {
        assert_eq!(
            resolve_ufunc(info, |name| find_function(name)),
            0
        )
    });
}

unsafe fn ufunc() {
    register(register_ufunc);
    let mut code = program("ufunc", c"");
    let mut p = Program::new(&mut code, VM);
    p.group(3);
    for vm in [null(), VM] {
        assert_eq!(bpftime_rs_load(&mut *p, false, vm), 0);
        assert_eq!(p.exec(&mut [5i32, 2]), 17);
        assert_eq!(bpftime_rs_prog_unload(&mut *p, false), 0);
    }
}

#[inline(never)]
extern "C" fn target(x: u64, s: Str, ch: u64) -> u64 {
    std::hint::black_box((x, s, ch));
    35
}
fn call() -> u64 {
    std::hint::black_box(target as extern "C" fn(u64, Str, u64) -> u64)(
        1,
        c"hello aaa".as_ptr(),
        99,
    )
}

struct Probe {
    program: *mut ProgState,
    signal: bool,
    hits: u32,
    error: i32,
    result: u64,
}

impl Probe {
    fn new(program: &mut ProgState, signal: bool) -> Self {
        Self {
            program,
            signal,
            hits: 0,
            error: 0,
            result: 0,
        }
    }
}

unsafe extern "C" fn run(data: Ptr, mem: Ptr, n: usize, out: *mut u64) -> i32 {
    let p = &mut *data.cast::<Probe>();
    p.error = bpftime_rs_exec(p.program, mem, n, out, p.signal, null_mut());
    p.hits += 1;
    p.result = *out;
    p.error
}

#[cfg(frida)]
unsafe fn filter() {
    use std::sync::atomic::AtomicBool;
    static SEEN: AtomicBool = AtomicBool::new(false);
    unsafe extern "C" fn check(s: Str, ch: u64, n: u64, _: u64, _: u64) -> u64 {
        SEEN.store(
            CStr::from_ptr(s) == c"hello aaa" && ch == 99 && n == 182,
            Relaxed,
        );
        0
    }
    #[inline(never)]
    extern "C" fn filter(s: Str, ch: u64, n: u64) -> i32 {
        std::hint::black_box((s, ch, n));
        n as i32
    }
    let mut m = Manager::new(false);
    let mut code = program("filter", c"");
    let mut p = Program::new(&mut code, VM);
    p.group(1);
    assert_eq!(
        register_helper(&mut *p, 40, c"check".as_ptr(), check as Ptr),
        0
    );
    assert_eq!(bpftime_rs_load(&mut *p, false, null()), 0);
    let mut probe = Probe::new(&mut p, false);
    let f = std::hint::black_box(filter as extern "C" fn(Str, u64, u64) -> i32);
    assert_eq!(f(c"hello aaa".as_ptr(), 99, 182), 182);
    m.attach(filter as Ptr, 1008, run, (&raw mut probe).cast()).unwrap();
    assert_eq!(f(c"hello aaa".as_ptr(), 99, 182), 182);
    assert!(SEEN.swap(false, Relaxed));
    assert_eq!(f(null(), 99, 1), -22);
    assert_eq!((probe.error, probe.hits), (0, 2));
    m.detach_address(filter as Ptr).unwrap();
    assert_eq!(f(c"hello aaa".as_ptr(), 99, 182), 182);
    assert!(!SEEN.load(Relaxed));
}

#[cfg(frida)]
unsafe fn replace() {
    let mut m = Manager::new(false);
    resolve_ufuncs(#[cfg(target_os = "macos")] &m);
    let mut code = program("replace", c"");
    let mut p = Program::new(&mut code, VM);
    p.group(3);
    assert_eq!(bpftime_rs_load(&mut *p, false, null()), 0);
    let mut probe = Probe::new(&mut p, false);
    assert_eq!(call(), 35);
    let id = m.attach(target as Ptr, 1009, run, (&raw mut probe).cast()).unwrap();
    assert_eq!(call(), 100);
    m.detach(id).unwrap();
    assert_eq!(call(), 35);
}

#[cfg(frida)]
unsafe fn shm() {
    #[inline(never)]
    extern "C" fn observed(x: u64, s: Str, ch: u64) -> u64 {
        std::hint::black_box((x, s, ch));
        36
    }
    let init = |ctx| {
        assert_eq!(bpftime_frida::register(ctx), 0);
        scan(ctx, 0);
        assert_eq!(call(), 100);
        assert!(!bpftime_program(ctx, 0).is_null());
        let generation = (*bpftime_callback_state()).generation;
        let probe = std::hint::black_box(observed as extern "C" fn(u64, Str, u64) -> u64);
        assert_eq!(probe(2, c"hello uprobe".as_ptr(), 100), 36);
        assert_eq!((*bpftime_callback_state()).generation, generation + 1);
    };
    session(|ctx| {
        #[cfg(target_os = "macos")]
        let m = Manager::new(false);
        resolve_ufuncs(#[cfg(target_os = "macos")] &m);
        let code = program("replace", c"");
        #[cfg(target_os = "macos")]
        let base = m.main_range().unwrap().0;
        #[cfg(target_os = "macos")]
        drop(m);
        #[cfg(target_os = "linux")]
        let base = get_module_base_addr(c"".as_ptr()) as usize;
        let offset = |p: Ptr| p as usize - base;
        assert_eq!(
            bpftime_progs_create(0, code.as_ptr().cast(), code.len(), c"replace".as_ptr(), 0),
            0
        );
        assert_eq!(
            probe_event(3, -1, c"".as_ptr(), offset(target as Ptr) as u64, 1009, 0),
            3
        );
        assert_eq!(
            bpftime_uprobe_create(4, -1, c"".as_ptr(), offset(observed as Ptr) as u64, false, 0),
            4
        );
        link(3, 5);
        link(4, 6);
        init(ctx);
        for id in [5, 6] {
            assert_eq!(bpftime_ctx_run(ctx, 3, id), 0);
        }
        assert_eq!(call(), 35);
        child(|| {
            assert_eq!(call(), 35);
            bpftime_ctx_destroy(ctx);
            bpftime_destroy_global_shm();
            bpftime_initialize_global_shm(1);
            let ctx = bpftime_attach_ctx_create();
            init(ctx);
            bpftime_ctx_destroy(ctx);
            bpftime_close(0);
        });
        assert!(!is_program(0));
    });
}

#[cfg(trap)]
#[repr(C)]
struct Call(Run, Ptr, usize);

#[cfg(trap)]
use bpftime_trap::bpftime_trap_detach;

#[cfg(trap)]
unsafe fn trap_hook(addr: Ptr, id: i32, kind: i32, cb: &mut Call) {
    assert_eq!(bpftime_trap::bpftime_trap_attach(1, id, addr as usize, kind, (&raw mut *cb).cast()), id);
}

#[cfg(trap)]
unsafe fn unhook(addr: Ptr, id: i32) {
    let mut removed = false;
    assert_eq!(bpftime_trap_detach(1, addr as usize, id, &mut removed), 0);
    assert!(removed);
}

// Exercise the server compiler and the consumer without a shared session.
#[cfg(all(trap, llvm))]
unsafe fn load_aot(p: &mut ProgState) {
    type Publish = unsafe extern "C" fn(i32, *const u8, usize, Str, i32, *const u8, usize) -> i32;
    type Compile = unsafe extern "C" fn(i32, *const u8, usize, Str, i32, Publish) -> i32;
    extern "C" {
        fn dlopen(path: Str, flags: i32) -> Ptr;
    }
    thread_local! {
        static ELF: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
    }
    unsafe extern "C" fn publish(
        _: i32,
        _: *const u8,
        _: usize,
        _: Str,
        _: i32,
        data: *const u8,
        len: usize,
    ) -> i32 {
        ELF.set(std::slice::from_raw_parts(data, len).to_vec());
        0
    }
    static COMPILE: std::sync::OnceLock<Compile> = std::sync::OnceLock::new();
    let compile = COMPILE.get_or_init(|| {
        let module = dlopen(AOT_MODULE.as_ptr(), 2);
        assert!(!module.is_null());
        let symbol = dlsym(module, c"bpftime_compile_prog".as_ptr());
        assert!(!symbol.is_null());
        std::mem::transmute::<Ptr, Compile>(symbol)
    });
    assert_eq!(compile(-1, p.data, p.count, p.name, 0, publish), 0);
    let elf = ELF.take();
    assert_eq!(bpftime_rs_prog_aot(p, elf.as_ptr(), elf.len()), 0);
    assert!(p.aot && p.native.is_some());
}

#[cfg(any(frida, trap))]
unsafe fn probes(signal: bool, libc: bool) {
    let file = if signal { "uprobe_trap" } else { "uprobe" };
    let addr = if libc { strdup as Ptr } else { target as Ptr };
    let names = if libc {
        [c"strdup_uprobe", c"strdup_uretprobe"]
    } else {
        [c"my_function_uprobe", c"my_function_uretprobe"]
    };
    let mut code = names.map(|s| program(file, s));
    let mut programs = code.each_mut().map(|c| {
        let mut p = Program::new(c, VM);
        p.group(1);
        assert_eq!(bpftime_rs_load(&mut *p, false, null()), 0);
        if signal {
            #[cfg(all(trap, llvm))]
            load_aot(&mut p);
            assert_eq!(bpftime_rs_load(&mut *p, true, null()), 0);
        }
        p
    });
    let mut regs = [0u64; 34];
    if !libc {
        assert_eq!(programs[1].exec(&mut regs), 0);
    }
    let mut probes = programs.each_mut().map(|p| Probe::new(p, signal));
    #[cfg(frida)]
    let mut hooks = (!signal).then(|| Manager::new(false));
    let count = if libc { 2 } else { 3 };
    #[cfg(trap)]
    let mut calls = [0, 1, 0].map(|i| {
        Call(
            run,
            (&raw mut probes[i]).cast(),
            if cfg!(target_arch = "x86_64") {
                size_of::<[u64; 21]>()
            } else if cfg!(target_arch = "riscv64") {
                size_of::<[u64; 32]>()
            } else {
                size_of::<[u64; 34]>()
            },
        )
    });
    for (i, kind) in [6, 7, 6].into_iter().take(count).enumerate() {
        let id = i as i32 + 1;
        #[cfg(trap)]
        if signal {
            if i == 2 {
                assert_eq!(bpftime_rs_load(probes[0].program, true, null()), 0);
            }
            trap_hook(addr, id, kind, &mut calls[i]);
        }
        #[cfg(frida)]
        if let Some(m) = &mut hooks {
            assert_eq!(m.attach(addr, kind, run, (&raw mut probes[i % 2]).cast()), Ok(id));
        }
    }
    if libc {
        let s = strdup(c"aabbccdd".as_ptr());
        assert!(!s.is_null());
        assert_eq!(CStr::from_ptr(s), c"aabbccdd");
        free(s.cast());
    } else {
        assert_eq!(call(), 35);
    }
    for id in 1..=count as i32 {
        #[cfg(trap)]
        if signal {
            unhook(addr, id);
        }
        #[cfg(frida)]
        if let Some(m) = &mut hooks {
            m.detach(id).unwrap();
        }
    }
    assert_eq!(
        [probes[0].hits, probes[1].hits],
        [if libc { 1 } else { 2 }, 1]
    );
    for p in probes {
        assert_eq!((p.error, p.result), (0, if libc { 0 } else { addr as u64 }));
    }
    if !libc {
        assert_eq!(programs[1].exec(&mut regs), 0);
    }
}

#[cfg(trap)]
unsafe fn admission() {
    extern "C" fn unaudited(_: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
        123
    }
    for id in [1, 2, 6, 12, 27, 67, 173, 174, 999] {
        let mut code = [(id as u64) << 32 | 0x85, 0x95];
        let mut p = Program::new(&mut code, VM);
        assert_eq!(
            register_helper(&mut *p, id, c"unaudited".as_ptr(), unaudited as Ptr),
            0
        );
        assert_eq!(bpftime_rs_load(&mut *p, false, null()), 0);
        assert_eq!(bpftime_rs_load(&mut *p, true, null()), -95);
        assert_eq!(p.exec(&mut [0u64; 34]), 123);
        #[cfg(llvm)]
        if id == 1 {
            // Reject an unsafe helper in either the image or the bytecode alone.
            let mut plain = [0xb7, 0x95];
            let mut safe = Program::new(&mut plain, VM);
            load_aot(&mut safe);
            load_aot(&mut p);
            std::mem::swap(&mut p.data, &mut safe.data);
            for prog in [&mut *p, &mut *safe] {
                assert_eq!(bpftime_rs_load(prog, true, null()), -95);
                assert!(!prog.signal_ready);
            }
        }
    }
    #[cfg(llvm)]
    for code in [
        // r0 = 2; do { r0 -= 1; } while (r0 != 0)
        &mut [2 << 32 | 0xb7, 1 << 32 | 0x17, 0xfffe0055, 0x95][..],
        #[cfg(target_arch = "x86_64")]
        // Fetch-add through r0.
        &mut [0x10bf, 1 << 32 | 0x2b7, 1 << 32 | 0x20db, 0x20bf, 0x95],
    ] {
        let mut p = Program::new(code, VM);
        assert_eq!(bpftime_rs_load(&mut *p, false, VM), 0);
        assert_eq!(bpftime_rs_load(&mut *p, true, null()), -95);
        load_aot(&mut p);
        assert_eq!(bpftime_rs_load(&mut *p, true, null()), 0);
        assert!(p.signal_ready);
    }
    let mut code = [123 << 32 | 0xb7, 0x95];
    let mut p = Program::new(&mut code, VM);
    assert_eq!(bpftime_rs_load(&mut *p, false, null()), 0);
    let mut probe = Probe::new(&mut p, true);
    let mut cb = Call(run, (&raw mut probe).cast(), 0);
    trap_hook(target as Ptr, 1, 6, &mut cb);
    assert_eq!(call(), 35);
    unhook(target as Ptr, 1);
    assert_eq!((probe.hits, probe.error), (1, -95));
}

#[cfg(trap)]
unsafe fn trap_links() {
    std::env::set_var("BPFTIME_DISABLE_JIT", "1");
    let addr = target as Ptr;
    let spec = CString::new((addr as usize).to_string()).unwrap();
    let text = || addr.cast::<[u8; 4]>().read_volatile();
    let before = text();
    for id in [6u64, 67, 173] {
        session(|ctx| {
            let code = [id << 32 | 0x85, 0x95];
            assert_eq!(
                bpftime_progs_create(0, code.as_ptr().cast(), 2, c"admission".as_ptr(), 0),
                0
            );
            let event = bpftime_add_custom_perf_event(6, spec.as_ptr());
            assert!(event >= 0);
            link(event, 2);
            assert_eq!(bpftime_trap::register(ctx), 0);
            scan(ctx, i32::from(id != 173));
            assert!(!bpftime_program(ctx, 0).is_null());
            assert_eq!(text() != before, id == 173);
            assert_eq!(call(), 35);
            // Remove the one admitted link, then check the manager for any stray entries.
            assert_eq!(bpftime_ctx_run(ctx, 3, 2), if id == 173 { 0 } else { -2 });
            assert_eq!(bpftime_trap_detach(ctx as usize, addr as usize, 0, &mut false), -2);
        });
        assert_eq!(text(), before);
    }
}

#[cfg(all(ubpf, target_os = "linux"))]
unsafe fn bounded_execution() {
    let vm = c"ubpf".as_ptr();
    // Backward JA uses off, JA32 uses imm.
    for jump in [0xfffe0005, 0xfffffffe00000006] {
        let mut code = [1 << 32 | 0x07, jump, 0x95];
        let mut p = Program::new(&mut code, vm);
        assert_eq!(bpftime_rs_load(&mut *p, false, vm), 0);
        assert_eq!(bpftime_rs_load(&mut *p, true, null()), -95);
        child(|| {
            assert_ne!(
                bpftime_rs_exec(&*p, null_mut(), 0, &mut 0, false, null_mut()),
                0
            )
        });
    }
    #[cfg(all(trap, target_arch = "x86_64"))]
    for r0 in [true, false] {
        // Fetch-add through r0 must fall back to the interpreter.
        let dst = if r0 { 0 } else { 1 };
        let mut code = [
            0x10bf,
            1 << 32 | 0x2b7,
            1 << 32 | 0x20db | dst << 8,
            0x20bf,
            0x95,
        ];
        let mut p = Program::new(&mut code[dst as usize..], vm);
        assert_eq!(
            bpftime_rs_load(&mut *p, false, if r0 { vm } else { null() }),
            0
        );
        assert_eq!(
            bpftime_rs_load(&mut *p, true, null()),
            if r0 { -95 } else { 0 }
        );
        let mut cell = 41u64;
        assert_eq!(p.exec(&mut cell), 41);
        assert_eq!(cell, 42);
    }
}

#[no_mangle]
pub extern "C" fn main() -> i32 {
    // The architecture-specific jobs invoke this executable directly.
    let selector = std::env::args().skip(1).last().unwrap_or_default();
    let all = selector.is_empty();
    let mut ran = false;
    unsafe {
        if all || selector == "Test ufunc register" {
            ran = true;
            ufunc();
        }
        #[cfg(frida)]
        if all || selector.contains("[#test_attach_uprobe_with_ebpf]") {
            ran = true;
            probes(false, false);
            probes(false, true);
        }
        #[cfg(frida)]
        if all || selector.contains("[#test_attach_filter_with_ebpf]") {
            ran = true;
            filter();
        }
        #[cfg(frida)]
        if all || selector.contains("[#test_attach_replace]") {
            ran = true;
            replace();
        }
        #[cfg(frida)]
        if all || selector.contains("[#test_shm_progs_attach]") {
            ran = true;
            shm();
        }
        #[cfg(trap)]
        if all || selector.contains("Trap BPF") {
            ran = true;
            probes(true, false);
            probes(true, true);
            admission();
            if all {
                trap_links();
            }
        }
        #[cfg(all(ubpf, target_os = "linux"))]
        if all {
            bounded_execution();
        }
    }
    assert!(ran, "unrecognized test selection {selector}");
    0
}
