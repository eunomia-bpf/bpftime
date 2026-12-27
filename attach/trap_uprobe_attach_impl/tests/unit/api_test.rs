// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::probes::common;
use super::*;
use bpftime_attach_common::{elf, linux::symbol, uprobe};
use std::cell::{Cell, RefCell};
use std::ffi::{CStr, CString};
use std::{format, prelude::v1::*, rc::Rc};

std::thread_local! { static ACTIVE: Cell<Ptr> = const { Cell::new(null_mut()) }; }
fn active() -> Ptr {
    ACTIVE.with(Cell::get)
}
type Hook = dyn Fn(u64, u64, u64, usize, Option<&mut u64>) -> i32;
struct Probe {
    addr: Ptr,
    id: Cell<i32>,
    hook: RefCell<Option<Rc<Hook>>>,
}

// These API cases invoke probes on their registering thread. Keep the active
// callback alive even if it drops the last manager reference during dispatch.
fn run(data: usize, buf: &mut [u8]) -> Result<u64, i32> {
    unsafe {
        let probe = some_or_return!((data as *const Probe).as_ref(), Err(-os::EINVAL));
        let regs = some_or_return!(buf.as_ptr().cast::<arch::Regs>().as_ref(), Err(-os::EINVAL));
        let hook = some_or_return!(probe.hook.borrow().clone(), Err(-os::ENOENT));
        ACTIVE.with(|s| s.set(data as Ptr));
        let arg = |i| arch::arg(regs, i).unwrap();
        let mut out = 0u64;
        let rc = hook(
            arg(0),
            arg(1),
            arch::retval(regs),
            buf.len(),
            Some(&mut out),
        );
        if rc < 0 {
            FAILURES.fetch_add(1, Relaxed);
        }
        ACTIVE.with(|s| s.set(null_mut()));
        (rc >= 0).then_some(out).ok_or(rc)
    }
}

#[derive(Default)]
struct Manager {
    probes: RefCell<Vec<Rc<Probe>>>,
}
impl Drop for Manager {
    fn drop(&mut self) {
        for p in self.probes.get_mut().drain(..) {
            let rc = probes::remove(p.id.get());
            if !active().is_null() {
                // Native data stays live until the caller retries after dispatch.
                assert_eq!(rc, -os::EBUSY);
                p.hook.borrow_mut().take();
            }
        }
    }
}
impl Manager {
    fn detach(&self, matches: impl Fn(&Probe) -> bool) -> i32 {
        return_if!(!active().is_null(), -os::EOPNOTSUPP);
        let mut rc = -os::ENOENT;
        self.probes.borrow_mut().retain(|p| {
            if !matches(p) {
                return true;
            }
            rc = probes::remove(p.id.get());
            rc != 0
        });
        rc
    }
    fn remove_id(&self, id: i32) -> i32 {
        self.detach(|p| p.id.get() == id)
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
            let pc = match parse(s) {
                Ok(v) => v,
                Err(rc) => return rc,
            };
            return_if!(!UPROBE_TYPES.contains(&kind), -os::EOPNOTSUPP);
            addr = pc as Ptr;
        }
        let p = Rc::new(Probe {
            addr,
            id: Cell::new(0),
            hook: RefCell::new(Some(Rc::new(hook))),
        });
        let data = Rc::as_ptr(&p) as usize;
        let rc = with_attach_writer(|g| {
            BACKEND
                .attach(
                    g,
                    bpftime_runtime::Callback::Fn(run, data),
                    addr as usize,
                    kind,
                )
                .unwrap_or_else(|e| e)
        })
        .unwrap_or(-os::EBUSY);
        if rc >= 0 {
            p.id.set(rc);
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
            let m = Manager::default();
            let [a, b] = <[Rc<Capture>; 2]>::default();
            let first = a.watch(&m, p, kind);
            assert_eq!(trap_add(2333, 6666), 11332);
            a.check(kind, 1, 2333, 6666);
            let second = b.watch(&m, p, kind);
            assert_ne!(first, second);
            let check = || {
                assert_eq!(trap_add(2333, 6666), 11332);
                a.check(kind, 2, 2333, 6666);
                b.check(kind, 1, 2333, 6666);
            };
            check();
            if by_id {
                m.remove(first);
                m.remove(second);
                assert!(m.remove_id(second) < 0);
            } else {
                assert_eq!(m.detach(|probe| probe.addr == p), 0);
                assert!(m.detach(|probe| probe.addr == p) < 0);
            }
            check();
        }
    }
}

#[test]
fn mixed_and_independent() {
    let _guard = REGISTRY.lock().unwrap();
    let p = trap_add as Ptr;
    let m = Manager::default();
    let [a, b] = <[Rc<Capture>; 2]>::default();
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
    let other = Manager::default();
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
    let (m, [a, b]) = (Manager::default(), <[Rc<Capture>; 2]>::default());
    a.watch(&m, recurse as Ptr, ENTRY);
    b.watch(&m, recurse as Ptr, RETURN);
    assert_eq!(recurse(20), 210);
    assert_eq!((a.hits.get(), b.hits.get(), b.rc.get()), (21, 21, 210));
}

fn noop(_: u64, _: u64, _: u64, _: usize, _: Option<&mut u64>) -> i32 {
    0
}

#[test]
fn override_and_conflicts() {
    let _guard = REGISTRY.lock().unwrap();
    let m = Manager::default();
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
        assert_eq!(
            (trap_filter(1, 2), indirect(a, b), trap_filter(a, b)),
            (1 << 32 | 2, a + b, a + b)
        );
        for kind in [ENTRY, RETURN] {
            assert_eq!(m.attach(p, kind, None, noop), -17);
        }
        let rc = if by_id {
            m.remove_id(id)
        } else {
            m.detach(|probe| probe.addr == p)
        };
        assert_eq!(rc, 0);
        assert_eq!(
            (trap_filter(1, 2), trap_filter(a, b)),
            (1 << 32 | 2, a << 32 | b)
        );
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
    assert!(id > 0 && trap_filter(7, 9) == 7009);
    m.remove(id);
    assert_eq!(trap_filter(7, 9), 7 << 32 | 9);
}

fn parse(spec: &CStr) -> Result<usize, i32> {
    uprobe::parse(spec)
}

#[test]
fn unified_interface() {
    let _guard = REGISTRY.lock().unwrap();
    let m = Manager::default();
    let p = sum as Ptr;
    let spec = CString::new((p as usize).to_string()).unwrap();
    assert_eq!(parse(&spec).unwrap(), p as usize);
    for kind in [ENTRY, RETURN, REPLACE] {
        let seen = Rc::new(Cell::new(0));
        let hits = seen.clone();
        let id = m.attach(null_mut(), kind, Some(&spec), move |a, b, rc, n, out| {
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
        assert_eq!((sum(1, 2), seen.get()), (3, 1));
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
    assert!([ENTRY, RETURN, OVERRIDE].into_iter().all(|k| {
        with_attach_writer(|g| {
            BACKEND
                .attach(g, bpftime_runtime::Callback::Fn(run, 0), 0, k)
                .unwrap_or_else(|e| e)
        }) == Some(-22)
    }));
    assert_eq!(sum(41, 1), 42);
    let owner = Rc::downgrade(&m);
    let result = Rc::new(Cell::new(0));
    let error = result.clone();
    let id = m.probe(p, ENTRY, move |_, _, _| {
        let m = owner.upgrade().unwrap();
        let id = m.probes.borrow().last().unwrap().id.get();
        error.set(m.remove_id(id));
    });
    assert_eq!((sum(41, 1), result.get()), (42, -95));
    m.remove(id);
    let id = m.probe(p, ENTRY, |_, _, _| {});
    assert_eq!(probes::remove(id), 0);
    assert_eq!(m.detach(|probe| probe.addr == p), -2);
    drop(m);
    assert_eq!(sum(41, 1), 42);
}

#[test]
fn callback_errors_and_self_teardown() {
    use super::probes::add_one as target;
    let _guard = REGISTRY.lock().unwrap();
    let addr = target as Ptr;
    let errors = || FAILURES.load(Relaxed);
    let before = errors();
    let m = Rc::<Manager>::default();
    let id = m.attach(addr, ENTRY, Some(c""), |_, _, _, _, _| -5);
    assert!(id > 0 && target(41) == 42 && errors() == before + 1);
    m.remove(id);
    let ok = Rc::new(Capture::default());
    let id = ok.watch(&m, addr, ENTRY);
    assert_eq!((target(7), ok.hits.get(), errors()), (8, 1, before + 1));
    m.remove(id);

    // Self-destruction retires this site without disarming it.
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
    let data = m.probes.borrow()[0].clone();
    drop(m);
    assert_eq!((target(41), OBSERVED.load(Relaxed)), (42, 42));
    assert!(weak.upgrade().is_none());
    assert_eq!((target(42), HITS.load(Relaxed)), (43, 1));
    // Unlink the retired entry before other tests reuse this probe site.
    assert_eq!(probes::remove(data.id.get()), 0);
}

#[test]
fn targets_and_symbols() {
    let _guard = REGISTRY.lock().unwrap();
    let exe = std::env::current_exe().unwrap();
    let path = exe.to_str().unwrap();
    let name = CString::new(path).unwrap();
    assert_eq!(parse(c"123456").unwrap(), 123456);
    for (spec, err) in [
        (c"/bin/ls:", -22),
        (c"not-a-number", -22),
        (c"/proc/1/map_files/0-0:1", -2),
        (c"/proc/1/map_files/1000-2000:1", -2),
    ] {
        assert_eq!(parse(spec).unwrap_err(), err);
    }
    let base = uprobe::module_base(c"");
    assert_ne!(base, 0);
    assert_eq!(uprobe::module_base(&name), base);
    let addr = trap_add as Ptr as usize;
    let spec = CString::new(format!("{path}:{}", addr - base)).unwrap();
    assert_eq!(parse(&spec).unwrap(), addr);
    assert_eq!(symbol(&name, base, c"trap_add"), Some(addr));
    assert_eq!(symbol(&name, base, c"__trap_does_not_exist"), None);
    let alloc = c"malloc";
    let mut info = elf::DlInfo::default();
    let (p, file) = unsafe {
        let p = bpftime_attach_common::linux::dlsym(null_mut(), alloc.as_ptr()) as usize;
        assert_ne!(elf::dladdr(p as Ptr, &mut info), 0);
        assert!(!info.file.is_null());
        (p, CStr::from_ptr(info.file))
    };
    assert!(!info.base.is_null());
    assert_eq!(uprobe::module_base(file), info.base as usize);
    assert!(p > info.base as usize);
}
