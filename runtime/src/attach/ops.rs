// SPDX-License-Identifier: MIT
//! Shared C layout and backend operations built separately from the runtime.
#![allow(unsafe_code)]
use super::*;
pub type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
pub type Register = unsafe extern "C" fn(Ptr, u32, Name, Ptr) -> i32;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Ops {
    pub attach: Option<unsafe extern "C" fn(Ptr, Run, Ptr, Ptr, i32) -> i32>,
    pub detach: Option<unsafe extern "C" fn(Ptr, i32) -> i32>,
    pub parse: Option<unsafe extern "C" fn(Ptr, Name, *mut Ptr) -> i32>,
    pub free: Option<unsafe extern "C" fn(Ptr)>,
    pub mapped: Option<unsafe extern "C" fn(Ptr, Name) -> bool>,
    pub destroy: Option<unsafe extern "C" fn(Ptr)>,
    pub signal: bool,
    pub helpers: Option<unsafe extern "C" fn(Ptr, Register, Ptr) -> i32>,
    pub allow_helper: Option<unsafe extern "C" fn(Ptr, u32, Ptr) -> bool>,
    pub stack: Option<unsafe extern "C" fn(Ptr, *mut u64, usize) -> i32>,
}

pub(super) struct Backend {
    pub(super) types: core::ops::Range<usize>,
    pub(super) ops: Ops,
    pub(super) object: Ptr,
    pub(super) points: Option<Points<i32>>,
}

impl Ops {
    fn add(&self, c: Ptr, ids: &[i32], p: Ptr, init: Option<impl FnOnce()>) -> i32 {
        let miss = self.attach.is_none() || self.detach.is_none() || self.parse.is_none();
        return_if!(miss, INVALID);
        self.publish(c, ids, p, init)
    }
    /// # Safety
    /// Keep `ctx`, `obj`, and callbacks in `self` live through detach.
    pub unsafe fn register(&self, ctx: Ptr, types: &[i32], obj: Ptr) -> i32 {
        self.add(ctx, types, obj, None::<fn()>)
    }
    /// Adapters supplying an initializer manage their own grouped Points.
    /// # Safety
    /// Keep `c`, `p`, and callbacks in `self` live through detach.
    pub unsafe fn install<F: FnOnce()>(&self, c: Ptr, ids: &[i32], p: Ptr, init: Option<F>) -> i32 {
        self.add(c, ids, p, init)
    }
    pub(super) fn publish(&self, c: Ptr, ids: &[i32], p: Ptr, init: Option<impl FnOnce()>) -> i32 {
        with_attach_writer(|| {
            return_if!(!live(c) || ids.is_empty(), INVALID);
            return_if!(!p.is_null() && CTX.backends().any(|b| b.object == p), EXIST);
            let start = CTX.backends().last().map_or(0, |b| b.types.end);
            for (idx, &ty) in ids.iter().enumerate() {
                return_if!(backend(ty).is_some() || ids[..idx].contains(&ty), EXIST);
                some_or_return!(CTX.types.get(start + idx), NOMEM).store(ty, Relaxed);
            }
            let len = CTX.len.load(Relaxed);
            let slot = some_or_return!(CTX.backends.get(len), NOMEM);
            let points = if let Some(f) = init {
                f();
                None
            } else {
                Some(Points::new())
            };
            let types = start..start + ids.len();
            let entry = Backend {
                ops: *self,
                object: p,
                types,
                points,
            };
            // WRITER initializes one unpublished slot. A single release publishes all aliases.
            unsafe { (*slot.get()).write(entry) };
            CTX.len.store(len + 1, Release);
            0
        })
        .unwrap_or(BUSY)
    }
}

pub(super) struct Message<'a>(pub(super) &'a mut [u8], pub(super) usize);
impl Write for Message<'_> {
    fn write_str(&mut self, text: &str) -> core::fmt::Result {
        let end = self.1 + text.len();
        let dst = self.0.get_mut(self.1..end).ok_or(core::fmt::Error)?;
        dst.copy_from_slice(text.as_bytes());
        self.1 = end;
        Ok(())
    }
}

unsafe extern "C" fn dispatch(p: Ptr, mem: Ptr, len: usize, o: *mut u64) -> i32 {
    let pair = unsafe { p.cast::<Dispatch>().as_ref().zip(o.as_mut()) };
    let ((c, o), mut rc) = (some_or_return!(pair, INVALID), MISSING);
    c.visit(|_, f, ctx| {
        let mut val = 0;
        if let st @ 0.. = unsafe { f(ctx, mem, len, &mut val) } {
            (rc, *o) = (st, val);
        }
    });
    rc
}

impl Backend {
    pub(super) fn attach(&self, target: Ptr, ty: i32, data: Ptr) -> i32 {
        let arm = some_or_return!(self.ops.attach, MISSING);
        let call = |cb, ctx| unsafe { arm(self.object, cb, ctx, target, ty) };
        let points = some_or_return!(&self.points, call(run, data));
        let install = |id: &mut i32, calls: &Dispatch, _| {
            *id = call(dispatch, core::ptr::from_ref(calls).cast_mut().cast());
            (*id, false)
        };
        unsafe { points.attach((target, ty), ty, (run, data), install) }.unwrap_or_else(|e| e)
    }
    pub(super) fn detach(&self, id: i32, device: bool) -> i32 {
        let remove = some_or_return!(self.ops.detach, INVALID);
        let drop_id = |handle| unsafe { remove(self.object, handle) };
        match self.points.as_ref().filter(|_| !device) {
            Some(points) => unsafe { points.detach(id, |handle, _, _| drop_id(*handle)) },
            None => drop_id(id),
        }
    }
    pub(super) fn parse(&self, h: &Handler, late: bool) -> Result<Ptr, i32> {
        let (obj, mut arg, mut buf) = (self.object, h.label(), [0u8; 2070]);
        if !h.custom && !matches!(h.ty, 8 | 9) {
            let mut off = 0;
            if h.ty != 2 {
                let unmapped = self.ops.mapped.is_some_and(|f| !unsafe { f(obj, arg) });
                return_if!(late && unmapped, Err(MISSING));
                let label = unsafe { name_bytes(arg) };
                return_if!(label.len() >= 2048, Err(MISSING));
                buf[..label.len()].copy_from_slice(label);
                buf[label.len()] = b':';
                off = label.len() + 1;
            }
            let _ = write!(Message(&mut buf[off..2069], 0), "{}", h.value);
            arg = buf.as_ptr().cast();
        }
        let mut data = null_mut();
        let rc = unsafe { self.ops.parse.ok_or(MISSING)?(obj, arg, &mut data) };
        (rc >= 0).then_some(data).ok_or(rc)
    }
}

pub fn with_backend_ops<T>(ctx: Ptr, ty: i32, f: impl FnOnce(Ops, Ptr) -> T) -> Option<T> {
    with_attach_writer(|| {
        let b = backend(ty).filter(|_| live(ctx))?;
        Some(f(b.ops, b.object))
    })
    .flatten()
}

pub(crate) fn signal_helper(id: u32, addr: Ptr) -> Option<bool> {
    extern "C" fn check(ctx: Ptr, got: u32, _: Name, f: Ptr) -> i32 {
        let p = some_or_return!(unsafe { ctx.cast::<(u32, Ptr, bool)>().as_mut() }, 0);
        p.2 |= got == p.0 && f == p.1;
        i32::from(p.2)
    }
    return_if!(addr.is_null(), Some(false));
    CTX.readers.with_lease(|| {
        let mut decided = None;
        for b in CTX.backends().filter(|b| b.ops.signal) {
            if let Some(allow) = b.ops.allow_helper {
                return_if!(unsafe { allow(b.object, id, addr) }, Some(true));
                decided = Some(false);
            } else if let Some(helpers) = b.ops.helpers {
                let mut state = (id, addr, false);
                unsafe { helpers(b.object, check, (&raw mut state).cast()) };
                return_if!(state.2, Some(true));
            }
        }
        decided
    })
}
pub(crate) fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let stack = |b: &Backend| b.ops.stack.map(|walk| (walk, b.object));
    CTX.readers.with_lease(|| {
        let found = link(|l| stack(l.backend)).flatten();
        let found = found.or_else(|| CTX.backends().find_map(stack));
        let (walk, obj) = some_or_return!(found, -ENOTSUP as i32);
        let count = unsafe { walk(obj, out.as_mut_ptr(), out.len()) };
        return_if!(count > out.len() as i32, -EFAULT as i32);
        count
    })
}

#[test]
fn uprobe_parser_receives_module_and_offset() {
    unsafe extern "C" fn parse(_: Ptr, arg: Name, _: *mut Ptr) -> i32 {
        return_if!(unsafe { name_bytes(arg) } != b"/proc/self/exe:123", INVALID);
        0
    }
    // Empty ops and an inline handler with no spilled name.
    let (mut backend, mut h): (Backend, Handler) = unsafe { core::mem::zeroed() };
    backend.ops.parse = Some(parse);
    h.ty = 6;
    h.spill = -1;
    h.value = 123;
    for (dst, &b) in h.name.iter_mut().zip(b"/proc/self/exe") {
        *dst = b as c_char;
    }
    assert!(backend.parse(&h, false).is_ok());
}
