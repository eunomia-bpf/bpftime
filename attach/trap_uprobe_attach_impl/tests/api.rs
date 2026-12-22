// SPDX-License-Identifier: MIT
#![cfg(trap_module)]
pub mod common;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

type Ptr = *mut c_void;
type Str = *const c_char;
const ENTRY: i32 = 6;
const RETURN: i32 = 7;
const OVERRIDE: i32 = 1008;
const REPLACE: i32 = 1009;
type Run = unsafe extern "C" fn(Ptr, u64, u64, u64, usize, *mut u64) -> i32;
type Release = unsafe extern "C" fn(Ptr);
#[link(name = "bpftime_trap_late_module")]
extern "C" {
    fn open_manager() -> Ptr;
    fn close_manager(m: Ptr);
    fn add_probe(
        m: Ptr,
        p: Ptr,
        k: i32,
        run: Option<Run>,
        ctx: Ptr,
        drop: Release,
        spec: Str,
    ) -> i32;
    fn remove_id(m: Ptr, id: i32) -> i32;
    fn remove_site(m: Ptr, p: Ptr) -> i32;
    fn visit(m: Ptr, f: extern "C" fn(i32, Ptr, i32));
    fn stack(m: Ptr) -> Ptr;
    fn set_result(v: u64) -> u64;
    fn symbol(s: Str) -> Ptr;
    fn module_base(s: Str) -> Ptr;
    fn module_symbol(s: Str, n: Str) -> Ptr;
    fn mapped_path(name: Str, out: *mut c_char) -> bool;
    fn parse_target(s: Str, addr: &mut usize, path: *mut c_char, text: *mut c_char) -> i32;
    fn bpftime_trap_count(which: i32) -> u64;
    fn bpftime_trap_detach(owner: usize, p: usize, id: i32, removed: &mut bool) -> i32;
    fn dlsym(handle: Ptr, s: Str) -> Ptr;
    fn dladdr(addr: Ptr, info: &mut [Ptr; 4]) -> i32;
}

struct Manager(Ptr);
impl Drop for Manager {
    fn drop(&mut self) {
        unsafe { close_manager(self.0) }
    }
}
type Hook = Box<dyn Fn(u64, u64, u64, usize, *mut u64) -> i32>;
unsafe extern "C" fn run(ctx: Ptr, a: u64, b: u64, rc: u64, n: usize, out: *mut u64) -> i32 {
    (*ctx.cast::<Hook>())(a, b, rc, n, out)
}
unsafe extern "C" fn release(ctx: Ptr) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx.cast::<Hook>()));
    }
}
impl Manager {
    fn new() -> Self {
        Self(unsafe { open_manager() })
    }
    // No spec selects a direct probe. With a spec, a null address selects
    // the unified interface and a concrete address selects the eBPF callback.
    fn attach(&self, p: Ptr, kind: i32, spec: Option<&CStr>, cb: Hook) -> i32 {
        let data = Box::into_raw(Box::new(cb)).cast();
        let spec = spec.map_or(null(), CStr::as_ptr);
        unsafe { add_probe(self.0, p, kind, Some(run), data, release, spec) }
    }
    fn probe(&self, p: Ptr, kind: i32, cb: impl Fn(u64, u64, u64) + 'static) -> i32 {
        let id = self.attach(
            p,
            kind,
            None,
            Box::new(move |a, b, r, _, _| {
                cb(a, b, r);
                0
            }),
        );
        assert!(id > 0, "attach failed: {id}");
        id
    }
    fn remove(&self, id: i32) {
        assert_eq!(unsafe { remove_id(self.0, id) }, 0);
    }
}

#[no_mangle]
#[inline(never)]
extern "C" fn trap_add(a: u64, b: u64) -> u64 {
    common::probe_point();
    2 * a + b
}
#[no_mangle]
#[inline(never)]
extern "C" fn trap_filter(a: u64, b: u64) -> u64 {
    common::probe_point();
    (a << 32) | b
}
#[inline(never)]
extern "C" fn sum(a: u64, b: u64) -> u64 {
    common::probe_point();
    a + b
}
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[derive(Default)]
struct Capture {
    hits: AtomicU64,
    a: AtomicU64,
    b: AtomicU64,
    rc: AtomicU64,
}
impl Capture {
    fn watch(self: &Arc<Self>, m: &Manager, p: Ptr, k: i32) -> i32 {
        let c = self.clone();
        m.probe(p, k, move |a, b, rc| {
            c.hits.fetch_add(1, Relaxed);
            c.a.store(a, Relaxed);
            c.b.store(b, Relaxed);
            c.rc.store(rc, Relaxed);
        })
    }
    fn check(&self, k: i32, hits: u64, a: u64, b: u64) {
        assert_eq!(self.hits.load(Relaxed), hits);
        if k == ENTRY {
            assert_eq!((self.a.load(Relaxed), self.b.load(Relaxed)), (a, b))
        } else {
            assert_eq!(self.rc.load(Relaxed), 2 * a + b)
        }
    }
}

#[test]
fn attach_and_revert() {
    let _guard = SERIAL.lock().unwrap();
    let p = unsafe { symbol(c"trap_add".as_ptr()) };
    assert_eq!(p, trap_add as Ptr);
    for kind in [ENTRY, RETURN] {
        for by_id in [true, false] {
            let m = Manager::new();
            let [a, b] = [(); 2].map(|_| Arc::new(Capture::default()));
            let first = a.watch(&m, p, kind);
            assert_eq!(trap_add(2333, 6666), 11332);
            a.check(kind, 1, 2333, 6666);
            let second = b.watch(&m, p, kind);
            assert_ne!(first, second);
            assert_eq!(trap_add(2333, 6666), 11332);
            a.check(kind, 2, 2333, 6666);
            b.check(kind, 1, 2333, 6666);
            if by_id {
                m.remove(first);
                m.remove(second);
                assert!(unsafe { remove_id(m.0, second) } < 0);
            } else {
                assert_eq!(unsafe { remove_site(m.0, p) }, 0);
                assert!(unsafe { remove_site(m.0, p) } < 0);
            }
            assert_eq!(trap_add(2333, 6666), 11332);
            a.check(kind, 2, 2333, 6666);
            b.check(kind, 1, 2333, 6666);
        }
    }
}

#[test]
fn mixed_and_independent() {
    let _guard = SERIAL.lock().unwrap();
    let p = trap_add as Ptr;
    let m = Manager::new();
    let [a, b] = [(); 2].map(|_| Arc::new(Capture::default()));
    let one = a.watch(&m, p, ENTRY);
    let two = b.watch(&m, p, RETURN);
    static LINKS: std::sync::Mutex<Vec<(i32, usize, i32)>> = std::sync::Mutex::new(Vec::new());
    extern "C" fn record(id: i32, p: Ptr, ty: i32) {
        LINKS.lock().unwrap().push((id, p as usize, ty));
    }
    // Repeatable 10 by 10 input matrix, including both endpoints.
    let mut n = 0;
    let inputs = [0, 1, 17, 98, 233, 348, 555, 666, 999, 1000];
    for x in inputs {
        for y in inputs {
            assert_eq!(trap_add(x, y), 2 * x + y);
            n += 1;
            a.check(ENTRY, n, x, y);
            b.check(RETURN, n, x, y);
        }
    }
    unsafe { visit(m.0, record) };
    let mut links = std::mem::take(&mut *LINKS.lock().unwrap());
    links.sort();
    assert_eq!(
        *links,
        [(one, p as usize, ENTRY), (two, p as usize, RETURN)]
    );
    m.remove(two);
    let other = Manager::new();
    b.watch(&other, p, ENTRY);
    trap_add(1, 2);
    a.check(ENTRY, 101, 1, 2);
    b.check(ENTRY, 101, 1, 2);
    drop(other);
    trap_add(1, 2);
    a.check(ENTRY, 102, 1, 2);
    b.check(ENTRY, 101, 1, 2);
}

#[test]
fn recursive_returns() {
    #[inline(never)]
    extern "C" fn recurse(n: u64) -> u64 {
        common::probe_point();
        if n == 0 {
            0
        } else {
            n + std::hint::black_box(recurse as extern "C" fn(u64) -> u64)(n - 1)
        }
    }
    let _guard = SERIAL.lock().unwrap();
    let m = Manager::new();
    let [a, b] = [(); 2].map(|_| Arc::new(Capture::default()));
    a.watch(&m, recurse as Ptr, ENTRY);
    b.watch(&m, recurse as Ptr, RETURN);
    assert_eq!(recurse(20), 210);
    assert_eq!(a.hits.load(Relaxed), 21);
    assert_eq!(b.hits.load(Relaxed), 21);
    assert_eq!(b.rc.load(Relaxed), 210);
}

fn noop() -> Hook {
    Box::new(|_, _, _, _, _| 0)
}

#[test]
fn override_and_conflicts() {
    let _guard = SERIAL.lock().unwrap();
    let m = Manager::new();
    let p = unsafe { symbol(c"trap_filter".as_ptr()) };
    assert_eq!(p, trap_filter as Ptr);
    let (a, b) = (0xabce, 0x1234);
    #[inline(never)]
    fn indirect(a: u64, b: u64) -> u64 {
        trap_filter(a, b)
    }
    for by_id in [true, false] {
        assert_eq!(trap_filter(a, b), a << 32 | b);
        let id = m.probe(p, OVERRIDE, move |x, y, _| {
            if x == a {
                unsafe {
                    set_result(x + y);
                }
            }
        });
        assert_eq!(trap_filter(1, 2), 1 << 32 | 2);
        assert_eq!(indirect(a, b), a + b);
        assert_eq!(trap_filter(a, b), a + b);
        for kind in [ENTRY, RETURN] {
            assert_eq!(m.attach(p, kind, None, noop()), -17);
        }
        if by_id {
            m.remove(id)
        } else {
            assert_eq!(unsafe { remove_site(m.0, p) }, 0);
        }
        assert_eq!(trap_filter(1, 2), 1 << 32 | 2);
        assert_eq!(trap_filter(a, b), a << 32 | b);
    }
    let id = m.probe(p, ENTRY, |_, _, _| {});
    assert_eq!(m.attach(p, OVERRIDE, None, noop()), -17);
    m.remove(id);
    assert_eq!(trap_filter(1, 1), 1 << 32 | 1);
    let id = m.attach(
        p,
        OVERRIDE,
        Some(c""),
        Box::new(|a, b, _, _, out| unsafe {
            *out = a * 1000 + b;
            set_result(*out) as i32
        }),
    );
    assert!(id > 0);
    assert_eq!(trap_filter(7, 9), 7009);
    m.remove(id);
    assert_eq!(trap_filter(7, 9), 7 << 32 | 9);
}

fn parse(spec: &CStr) -> Result<(usize, String, String), i32> {
    let (mut addr, mut path, mut text) = (0, [0; 4096], [0; 4096]);
    unsafe {
        let rc = parse_target(
            spec.as_ptr(),
            &mut addr,
            path.as_mut_ptr(),
            text.as_mut_ptr(),
        );
        if rc != 0 {
            return Err(rc);
        }
        let string = |s| CStr::from_ptr(s).to_str().unwrap().to_owned();
        Ok((addr, string(path.as_ptr()), string(text.as_ptr())))
    }
}

#[test]
fn unified_interface() {
    let _guard = SERIAL.lock().unwrap();
    let m = Manager::new();
    let p = sum as Ptr;
    let spec = CString::new((p as usize).to_string()).unwrap();
    assert_eq!(parse(&spec).unwrap().0, p as usize);
    for kind in [ENTRY, RETURN, REPLACE] {
        let seen = Arc::new(AtomicU64::new(0));
        let hits = seen.clone();
        let id = m.attach(
            null_mut(),
            kind,
            Some(&spec),
            Box::new(move |a, b, rc, n, out| {
                let words = if cfg!(target_arch = "x86_64") {
                    21
                } else if cfg!(target_arch = "aarch64") {
                    34
                } else {
                    32
                };
                let valid = match kind {
                    ENTRY => (a, b, n) == (1, 2, 8 * words),
                    RETURN => rc == 3,
                    _ => {
                        unsafe { *out = 42 };
                        true
                    }
                };
                hits.fetch_add(if valid { 1 } else { 2 }, Relaxed);
                0
            }),
        );
        assert!(id > 0);
        assert_eq!(sum(1, 2), if kind == REPLACE { 42 } else { 3 });
        assert_eq!(seen.load(Relaxed), 1);
        m.remove(id);
        assert_eq!(sum(1, 2), 3);
        assert_eq!(seen.load(Relaxed), 1);
    }
    assert_eq!(m.attach(null_mut(), ENTRY, Some(c""), noop()), -22);
    assert_eq!(m.attach(null_mut(), 12345, Some(&spec), noop()), -95);
    assert_eq!(m.attach(null_mut(), ENTRY, None, noop()), -22);
}

#[test]
fn manager_lifetime() {
    let _guard = SERIAL.lock().unwrap();
    let p = sum as Ptr;
    let m = Manager::new();
    for kind in [ENTRY, RETURN, OVERRIDE] {
        assert_eq!(
            unsafe { add_probe(m.0, p, kind, None, null_mut(), release, null()) },
            -22
        );
    }
    assert_eq!(sum(41, 1), 42);
    let owner = m.0;
    static ERROR: AtomicI32 = AtomicI32::new(0);
    static ID: AtomicI32 = AtomicI32::new(0);
    let id = m.probe(p, ENTRY, move |_, _, _| {
        ERROR.store(unsafe { remove_id(owner, ID.load(Relaxed)) }, Relaxed)
    });
    ID.store(id, Relaxed);
    assert_eq!(sum(41, 1), 42);
    assert_eq!(ERROR.load(Relaxed), -95);
    m.remove(id);
    let id = m.probe(p, ENTRY, |_, _, _| {});
    let mut removed = false;
    assert_eq!(
        unsafe { bpftime_trap_detach(owner as usize, p as usize, id, &mut removed) },
        0
    );
    assert!(removed);
    assert_eq!(unsafe { remove_site(owner, p) }, -2);
    drop(m);
    assert_eq!(sum(41, 1), 42);
}

#[test]
fn callback_errors_and_self_teardown() {
    let _guard = SERIAL.lock().unwrap();
    #[inline(never)]
    extern "C" fn target(x: u64) -> u64 {
        common::probe_point();
        x + 1
    }
    let errors = || unsafe { bpftime_trap_count(2) };
    let before = errors();
    let m = Manager::new();
    let id = m.attach(
        target as Ptr,
        ENTRY,
        Some(c""),
        Box::new(|_, _, _, _, _| -5),
    );
    assert!(id > 0);
    assert_eq!(target(41), 42);
    assert_eq!(errors(), before + 1);
    m.remove(id);
    let ok = Arc::new(Capture::default());
    let id = ok.watch(&m, target as Ptr, ENTRY);
    assert_eq!(target(7), 8);
    assert_eq!(ok.hits.load(Relaxed), 1);
    assert_eq!(errors(), before + 1);
    m.remove(id);

    // Self-destruction retires this site without disarming it.
    let m = std::mem::ManuallyDrop::new(m);
    let owner = m.0;
    let values = Arc::new([42u64; 64]);
    let weak = Arc::downgrade(&values);
    let live = weak.clone();
    static OBSERVED: AtomicU64 = AtomicU64::new(0);
    static HITS: AtomicU64 = AtomicU64::new(0);
    m.probe(target as Ptr, ENTRY, move |_, _, _| {
        if HITS.fetch_add(1, Relaxed) == 0 {
            unsafe { close_manager(owner) };
        }
        if live.strong_count() > 0 {
            OBSERVED.store(values[0], Relaxed);
        }
    });
    assert_eq!(target(41), 42);
    assert_eq!(OBSERVED.load(Relaxed), 42);
    assert!(weak.upgrade().is_none());
    assert_eq!(target(42), 43);
    assert_eq!(HITS.load(Relaxed), 1);
}

#[test]
fn stack_unavailable() {
    #[inline(never)]
    extern "C" fn leaf(x: u64) -> u64 {
        common::probe_point();
        x * 7
    }
    #[inline(never)]
    fn caller(x: u64) -> u64 {
        leaf(x) + 1
    }
    let _guard = SERIAL.lock().unwrap();
    let m = Manager::new();
    let owner = m.0;
    static SEEN: AtomicU64 = AtomicU64::new(0);
    for kind in [ENTRY, RETURN] {
        m.probe(leaf as Ptr, kind, move |_, _, _| {
            if unsafe { stack(owner) }.is_null() {
                SEEN.fetch_or(1 << kind, Relaxed);
            }
        });
    }
    assert_eq!(caller(3), 22);
    assert_eq!(SEEN.load(Relaxed), 1 << ENTRY | 1 << RETURN);
    assert!(unsafe { stack(owner) }.is_null());
}

#[test]
fn targets_and_symbols() {
    let _guard = SERIAL.lock().unwrap();
    let exe = std::env::current_exe().unwrap();
    let path = exe.to_str().unwrap();
    let name = CString::new(path).unwrap();
    assert_eq!(
        parse(c"123456").unwrap(),
        (123456, String::new(), "123456".into())
    );
    for (spec, err) in [
        (c"/bin/ls:", -22),
        (c"not-a-number", -22),
        (c"/proc/1/map_files/0-0:1", -2),
    ] {
        assert_eq!(parse(spec).unwrap_err(), err);
    }
    unsafe {
        let base = module_base(c"".as_ptr());
        assert!(!base.is_null());
        assert_eq!(module_base(name.as_ptr()), base);
        let addr = trap_add as Ptr as usize;
        let spec = CString::new(format!("{path}:{}", addr - base as usize)).unwrap();
        let (pc, module, _) = parse(&spec).unwrap();
        assert_eq!((pc, module.as_str()), (addr, path));
        let mut buf = [0; 4096];
        let libc = c"/usr/lib/libc.so.6";
        assert!(mapped_path(libc.as_ptr(), buf.as_mut_ptr()));
        assert_eq!(CStr::from_ptr(buf.as_ptr()), libc);
        assert!(!mapped_path(
            c"/proc/1/map_files/1000-2000".as_ptr(),
            buf.as_mut_ptr()
        ));
        let sym = c"trap_add".as_ptr();
        assert!(dlsym(null_mut(), sym).is_null());
        assert_eq!(symbol(sym), trap_add as Ptr);
        assert!(symbol(c"__trap_does_not_exist".as_ptr()).is_null());
        assert!(symbol(null()).is_null());
        let alloc = c"malloc".as_ptr();
        let p = symbol(alloc);
        assert!(!p.is_null());
        assert_eq!(p, dlsym(null_mut(), alloc));
        let mut info = [null_mut(); 4];
        assert_ne!(dladdr(p, &mut info), 0);
        let file = info[0].cast();
        assert_eq!(module_symbol(file, alloc), p);
        assert!(module_symbol(file, c"__no_such__".as_ptr()).is_null());
        assert!(module_symbol(c"/no/such/lib.so".as_ptr(), alloc).is_null());
        assert!(!info[1].is_null());
        assert_eq!(module_base(file), info[1]);
        assert!(p > info[1]);
    }
}
