// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::probes::{common, try_detach};
use super::*;
use bpftime_attach_common::uprobe::{
    bpftime_local_symbol, bpftime_uprobe_path, bpftime_uprobe_target,
};
use bpftime_runtime::bpftime_callback_state;
use std::{
    cell::{Cell, RefCell},
    ffi::{CStr, CString},
    format,
    prelude::v1::*,
    rc::Rc,
};
extern "C" {
    #[link_name = "get_module_base_addr"]
    fn module_base(s: Str) -> Ptr;
    #[link_name = "find_module_export_by_name"]
    fn module_symbol(s: Str, n: Str) -> Ptr;
    fn dlsym(handle: Ptr, s: Str) -> Ptr;
    fn dladdr(addr: Ptr, info: &mut [Ptr; 4]) -> i32;
}

unsafe fn symbol(name: Str) -> Ptr {
    let addr = unsafe { module_symbol(null(), name) };
    if addr.is_null() {
        unsafe { bpftime_local_symbol(name) }
    } else {
        addr
    }
}

fn active() -> Ptr {
    unsafe { bpftime_callback_state().as_ref() }.map_or(null_mut(), |s| s.signal)
}
type Hook = dyn Fn(u64, u64, u64, usize, Option<&mut u64>) -> i32;
struct Probe {
    addr: Ptr,
    id: i32,
    direct: bool,
    hook: Rc<Hook>,
}

// These API cases invoke probes on their registering thread. Keep the active
// callback alive even if it drops the last manager reference during dispatch.
unsafe extern "C" fn run(data: Ptr, regs: Ptr, n: usize, out: *mut u64) -> i32 {
    let state = bpftime_callback_state();
    return_if!(
        state.is_null() || data.is_null() || regs.is_null(),
        -os::EINVAL
    );
    let probe = unsafe { &*data.cast::<Probe>() };
    let hook = probe.hook.clone();
    unsafe { (*state).signal = data };
    let regs = unsafe { &*regs.cast::<arch::Regs>() };
    let arg = |i| arch::arg(regs, i).unwrap();
    let out = if probe.direct {
        None
    } else {
        unsafe { out.as_mut() }
    };
    let rc = hook(arg(0), arg(1), arch::retval(regs), n, out);
    unsafe { (*state).signal = null_mut() };
    rc
}

#[derive(Default)]
struct Manager {
    probes: RefCell<Vec<Rc<Probe>>>,
    next: Cell<i32>,
}
impl Drop for Manager {
    fn drop(&mut self) {
        let active = active();
        while let Some(p) = self.probes.get_mut().pop() {
            if self.detach(p.addr, 0) != 0 {
                bpftime_trap_retire(self.owner(), p.addr as usize, active);
            }
        }
    }
}
impl Manager {
    fn owner(&self) -> usize {
        from_ref(self) as usize
    }
    fn detach(&self, addr: Ptr, id: i32) -> i32 {
        return_if!(!active().is_null(), -os::EOPNOTSUPP);
        let (rc, removed) = try_detach(self.owner(), addr as usize, id);
        if removed {
            self.probes
                .borrow_mut()
                .retain(|p| p.addr != addr || id != 0 && p.id != id);
        }
        rc
    }
    fn remove_id(&self, id: i32) -> i32 {
        let addr = {
            let probes = self.probes.borrow();
            probes.iter().find(|p| p.id == id).map(|p| p.addr)
        };
        addr.map_or(-os::ENOENT, |p| self.detach(p, id))
    }
    fn attach(
        &self,
        mut addr: Ptr,
        kind: i32,
        spec: Option<&CStr>,
        hook: impl Fn(u64, u64, u64, usize, Option<&mut u64>) -> i32 + 'static,
    ) -> i32 {
        return_if!(!active().is_null(), -os::EOPNOTSUPP);
        if let Some(s) = spec.filter(|_| addr.is_null()) {
            addr = match parse(s) {
                Err(rc) => return rc,
                Ok(_) if !matches!(kind, ENTRY | RETURN | OVERRIDE | REPLACE) => {
                    return -os::EOPNOTSUPP
                }
                Ok((pc, _)) => pc as Ptr,
            };
        }
        let id = self.next.get() + 1;
        self.next.set(id);
        let p = Rc::new(Probe {
            addr,
            id,
            direct: spec.is_none(),
            hook: Rc::new(hook),
        });
        let call = Call(
            run,
            Rc::as_ptr(&p).cast_mut().cast(),
            size_of::<arch::Regs>(),
        );
        let rc = unsafe { attach(self.owner(), id, addr as usize, kind, call) };
        if rc >= 0 {
            self.probes.borrow_mut().push(p);
        }
        rc
    }
    fn probe(&self, p: Ptr, kind: i32, cb: impl Fn(u64, u64, u64) + 'static) -> i32 {
        let id = self.attach(p, kind, None, move |a, b, r, _, _| {
            cb(a, b, r);
            0
        });
        assert!(id > 0, "attach failed: {id}");
        id
    }
    fn remove(&self, id: i32) {
        assert_eq!(self.remove_id(id), 0);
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

#[derive(Default)]
struct Capture {
    hits: Cell<u64>,
    args: Cell<(u64, u64)>,
    rc: Cell<u64>,
}
impl Capture {
    fn watch(self: &Rc<Self>, m: &Manager, p: Ptr, k: i32) -> i32 {
        let c = self.clone();
        m.probe(p, k, move |a, b, rc| {
            c.hits.set(c.hits.get() + 1);
            c.args.set((a, b));
            c.rc.set(rc);
        })
    }
    fn check(&self, k: i32, hits: u64, a: u64, b: u64) {
        assert_eq!(self.hits.get(), hits);
        if k == ENTRY {
            assert_eq!(self.args.get(), (a, b))
        } else {
            assert_eq!(self.rc.get(), 2 * a + b)
        }
    }
}

#[test]
fn attach_and_revert() {
    let _guard = REGISTRY.lock().unwrap();
    let p = trap_add as Ptr;
    for kind in [ENTRY, RETURN] {
        for by_id in [true, false] {
            let m = Rc::<Manager>::default();
            let [a, b] = [(); 2].map(|_| Rc::new(Capture::default()));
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
                assert!(m.remove_id(second) < 0);
            } else {
                assert_eq!(m.detach(p, 0), 0);
                assert!(m.detach(p, 0) < 0);
            }
            assert_eq!(trap_add(2333, 6666), 11332);
            a.check(kind, 2, 2333, 6666);
            b.check(kind, 1, 2333, 6666);
        }
    }
}

#[test]
fn mixed_and_independent() {
    let _guard = REGISTRY.lock().unwrap();
    let p = trap_add as Ptr;
    let m = Rc::<Manager>::default();
    let [a, b] = [(); 2].map(|_| Rc::new(Capture::default()));
    let one = a.watch(&m, p, ENTRY);
    let two = b.watch(&m, p, RETURN);
    assert_ne!(one, two);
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
    m.remove(two);
    let other = Rc::new(Manager::default());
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
    let _guard = REGISTRY.lock().unwrap();
    let m = Rc::<Manager>::default();
    let [a, b] = [(); 2].map(|_| Rc::new(Capture::default()));
    a.watch(&m, recurse as Ptr, ENTRY);
    b.watch(&m, recurse as Ptr, RETURN);
    assert_eq!(recurse(20), 210);
    assert_eq!(a.hits.get(), 21);
    assert_eq!(b.hits.get(), 21);
    assert_eq!(b.rc.get(), 210);
}

fn noop(_: u64, _: u64, _: u64, _: usize, _: Option<&mut u64>) -> i32 {
    0
}

#[test]
fn override_and_conflicts() {
    let _guard = REGISTRY.lock().unwrap();
    let m = Rc::<Manager>::default();
    let p = trap_filter as Ptr;
    let (a, b) = (0xabce, 0x1234);
    #[inline(never)]
    fn indirect(a: u64, b: u64) -> u64 {
        trap_filter(a, b)
    }
    for by_id in [true, false] {
        assert_eq!(trap_filter(a, b), a << 32 | b);
        let id = m.probe(p, OVERRIDE, move |x, y, _| {
            if x == a {
                set_result(x + y);
            }
        });
        assert_eq!(trap_filter(1, 2), 1 << 32 | 2);
        assert_eq!(indirect(a, b), a + b);
        assert_eq!(trap_filter(a, b), a + b);
        for kind in [ENTRY, RETURN] {
            assert_eq!(m.attach(p, kind, None, noop), -17);
        }
        if by_id {
            m.remove(id)
        } else {
            assert_eq!(m.detach(p, 0), 0);
        }
        assert_eq!(trap_filter(1, 2), 1 << 32 | 2);
        assert_eq!(trap_filter(a, b), a << 32 | b);
    }
    let id = m.probe(p, ENTRY, |_, _, _| {});
    assert_eq!(m.attach(p, OVERRIDE, None, noop), -17);
    m.remove(id);
    assert_eq!(trap_filter(1, 1), 1 << 32 | 1);
    let id = m.attach(p, OVERRIDE, Some(c""), |a, b, _, _, out| {
        let value = a * 1000 + b;
        *out.unwrap() = value;
        set_result(value) as i32
    });
    assert!(id > 0);
    assert_eq!(trap_filter(7, 9), 7009);
    m.remove(id);
    assert_eq!(trap_filter(7, 9), 7 << 32 | 9);
}

fn parse(spec: &CStr) -> Result<(usize, String), i32> {
    let mut path = [0; 4096];
    let mut pc = null_mut();
    let rc = unsafe { bpftime_uprobe_target(spec.as_ptr(), path.as_mut_ptr(), &mut pc) };
    return_if!(rc != 0, Err(rc));
    let module = CStr::from_bytes_until_nul(&path).unwrap().to_str().unwrap();
    Ok((pc as usize, module.into()))
}

#[test]
fn unified_interface() {
    let _guard = REGISTRY.lock().unwrap();
    let m = Rc::<Manager>::default();
    let p = sum as Ptr;
    let spec = CString::new((p as usize).to_string()).unwrap();
    assert_eq!(parse(&spec).unwrap().0, p as usize);
    for kind in [ENTRY, RETURN, REPLACE] {
        let seen = Rc::new(Cell::new(0));
        let hits = seen.clone();
        let id = m.attach(null_mut(), kind, Some(&spec), move |a, b, rc, n, out| {
            let words = match std::env::consts::ARCH {
                "x86_64" => 21,
                "aarch64" => 34,
                _ => 32,
            };
            let valid = match kind {
                ENTRY => (a, b, n) == (1, 2, 8 * words),
                RETURN => rc == 3,
                _ => {
                    *out.unwrap() = 42;
                    true
                }
            };
            hits.set(hits.get() + if valid { 1 } else { 2 });
            0
        });
        assert!(id > 0);
        assert_eq!(sum(1, 2), if kind == REPLACE { 42 } else { 3 });
        assert_eq!(seen.get(), 1);
        m.remove(id);
        assert_eq!(sum(1, 2), 3);
        assert_eq!(seen.get(), 1);
    }
    assert_eq!(m.attach(null_mut(), ENTRY, Some(c""), noop), -22);
    assert_eq!(m.attach(null_mut(), 12345, Some(&spec), noop), -95);
    assert_eq!(m.attach(null_mut(), ENTRY, None, noop), -22);
}

#[test]
fn manager_lifetime() {
    let _guard = REGISTRY.lock().unwrap();
    let p = sum as Ptr;
    let m = Rc::<Manager>::default();
    for kind in [ENTRY, RETURN, OVERRIDE] {
        assert_eq!(
            unsafe { bpftime_trap_attach(m.owner(), 1, p as usize, kind, null_mut()) },
            -22
        );
    }
    assert_eq!(sum(41, 1), 42);
    let owner = Rc::downgrade(&m);
    let result = Rc::new(Cell::new(0));
    let error = result.clone();
    let id = m.probe(p, ENTRY, move |_, _, _| {
        let m = owner.upgrade().unwrap();
        error.set(m.remove_id(m.next.get()));
    });
    assert_eq!(sum(41, 1), 42);
    assert_eq!(result.get(), -95);
    m.remove(id);
    let id = m.probe(p, ENTRY, |_, _, _| {});
    assert_eq!(try_detach(m.owner(), p as usize, id), (0, true));
    assert_eq!(m.detach(p, 0), -2);
    drop(m);
    assert_eq!(sum(41, 1), 42);
}

#[test]
fn callback_errors_and_self_teardown() {
    use super::probes::add_one as target;
    let _guard = REGISTRY.lock().unwrap();
    let addr = target as Ptr;
    let errors = || bpftime_trap_count(2);
    let before = errors();
    let m = Rc::<Manager>::default();
    let id = m.attach(addr, ENTRY, Some(c""), |_, _, _, _, _| -5);
    assert!(id > 0);
    assert_eq!(target(41), 42);
    assert_eq!(errors(), before + 1);
    m.remove(id);
    let ok = Rc::new(Capture::default());
    let id = ok.watch(&m, addr, ENTRY);
    assert_eq!(target(7), 8);
    assert_eq!(ok.hits.get(), 1);
    assert_eq!(errors(), before + 1);
    m.remove(id);

    // Self-destruction retires this site without disarming it.
    let owner_id = m.owner();
    let owner = Cell::new(Some(m.clone()));
    let values = Rc::new([42u64; 64]);
    let weak = Rc::downgrade(&values);
    static OBSERVED: AtomicU64 = AtomicU64::new(0);
    static HITS: AtomicU64 = AtomicU64::new(0);
    m.probe(addr, ENTRY, move |_, _, _| {
        if HITS.fetch_add(1, Relaxed) == 0 {
            drop(owner.take());
        }
        OBSERVED.store(values[0], Relaxed);
    });
    drop(m);
    assert_eq!(target(41), 42);
    assert_eq!(OBSERVED.load(Relaxed), 42);
    assert!(weak.upgrade().is_none());
    assert_eq!(target(42), 43);
    assert_eq!(HITS.load(Relaxed), 1);
    // Unlink the retired entry before other tests reuse this probe site.
    assert_eq!(try_detach(owner_id, addr as usize, 0), (0, true));
}

#[test]
fn targets_and_symbols() {
    let _guard = REGISTRY.lock().unwrap();
    let exe = std::env::current_exe().unwrap();
    let path = exe.to_str().unwrap();
    let name = CString::new(path).unwrap();
    assert_eq!(parse(c"123456").unwrap(), (123456, String::new()));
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
        let (pc, module) = parse(&spec).unwrap();
        assert_eq!((pc, module.as_str()), (addr, path));
        let mut buf = [0; 4096];
        let libc = c"/usr/lib/libc.so.6";
        let mut resolve = |s: &CStr| bpftime_uprobe_path(s.as_ptr(), &mut buf);
        assert_eq!(resolve(libc), libc.as_ptr());
        assert!(resolve(c"/proc/1/map_files/1000-2000").is_null());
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
