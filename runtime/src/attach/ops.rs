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
    pub stack: Option<unsafe extern "C" fn(Ptr, *mut u64, usize) -> i32>,
}

pub(super) struct Backend {
    pub(super) types: core::ops::Range<usize>,
    pub(super) ops: Ops,
    pub(super) object: Ptr,
    pub(super) points: Option<Points<i32>>,
}

impl Ops {
    /// # Safety
    /// Keep `ctx`, `obj`, and callbacks in `self` live through detach.
    pub unsafe fn register(&self, ctx: Ptr, types: &[i32], obj: Ptr) -> i32 {
        unsafe { self.install(ctx, types, obj, None::<fn()>) }
    }
    /// Adapters supplying an initializer manage their own grouped Points.
    /// # Safety
    /// Keep `c`, `p`, and callbacks in `self` live through detach.
    pub unsafe fn install<F: FnOnce()>(&self, c: Ptr, ids: &[i32], p: Ptr, init: Option<F>) -> i32 {
        let miss = self.attach.is_none() || self.detach.is_none() || self.parse.is_none();
        return_if!(miss, INVALID);
        self.publish(c, ids, p, init)
    }
    pub(super) fn publish(
        &self,
        ctx: Ptr,
        types: &[i32],
        obj: Ptr,
        init: Option<impl FnOnce()>,
    ) -> i32 {
        with_attach_writer(|| {
            return_if!(!live(ctx) || types.is_empty(), INVALID);
            return_if!(
                !obj.is_null() && CTX.backends().any(|b| b.object == obj),
                EXIST
            );
            let start = CTX.backends().last().map_or(0, |b| b.types.end);
            for (idx, &ty) in types.iter().enumerate() {
                return_if!(backend(ty).is_some() || types[..idx].contains(&ty), EXIST);
                some_or_return!(CTX.types.get(start + idx), NOMEM).store(ty, Relaxed);
            }
            let len = CTX.len.load(Relaxed);
            let slot = some_or_return!(CTX.backends.get(len), NOMEM);
            let points = if init.is_none() {
                Some(Points::new())
            } else {
                None
            };
            let entry = Backend {
                ops: *self,
                object: obj,
                types: start..start + types.len(),
                points,
            };
            if let Some(f) = init {
                f();
            }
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
        self.0
            .get_mut(self.1..end)
            .ok_or(core::fmt::Error)?
            .copy_from_slice(text.as_bytes());
        self.1 = end;
        Ok(())
    }
}

impl Backend {
    pub(super) fn attach(&self, target: Ptr, ty: i32, data: Ptr) -> i32 {
        /// # Safety
        /// `ptr` must point to a live `Dispatch` and `out` must be writable.
        unsafe extern "C" fn dispatch(ptr: Ptr, mem: Ptr, len: usize, out: *mut u64) -> i32 {
            let (calls, out) = unsafe { (ptr.cast::<Dispatch>().as_ref(), out.as_mut()) };
            let (calls, out) = some_or_return!(calls.zip(out), INVALID);
            let mut rc = MISSING;
            calls.visit(|_, func, ctx| {
                let mut val = 0;
                let st = unsafe { func(ctx, mem, len, &mut val) };
                if st >= 0 {
                    (rc, *out) = (st, val);
                }
            });
            rc
        }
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
