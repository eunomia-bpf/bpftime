// SPDX-License-Identifier: MIT
//! Single safe attach interface implemented by Rust backends and the C FFI adapter.
#![allow(unsafe_code)]
use super::*;

pub const ATTACH_SIGNAL: u8 = 1;
pub const ATTACH_UPROBE: u8 = 2;
pub const ATTACH_DEVICE: u8 = 4;
pub const ATTACH_UPROBE_SYM: u8 = 8;
pub type HelperList = &'static [(u32, &'static CStr, Helper)];

/// Single attach interface for all backends.
pub trait Attach: Sync {
    fn parse(&self, _arg: &CStr) -> Result<usize, i32> {
        #[cfg(target_os = "linux")]
        if self.flags() & ATTACH_UPROBE != 0 {
            return crate::maps::uprobe_parse(_arg, self.flags() & ATTACH_UPROBE_SYM != 0);
        }
        Err(INVALID)
    }
    fn attach(&self, _: &mut AttachGuard, _: Callback, _: usize, _: i32) -> Result<i32, i32> {
        Err(INVALID)
    }
    fn attach_device(
        &self,
        _: &mut AttachGuard,
        _: usize,
        _: &CStr,
        _: &[[u8; 8]],
        _: i32,
    ) -> Result<i32, i32> {
        Err(INVALID)
    }
    fn detach(&self, _guard: &mut AttachGuard, _id: i32) -> i32 {
        INVALID
    }
    fn free_event(&self, _: usize) {}
    fn is_mapped(&self, _module: &CStr) -> bool {
        #[cfg(target_os = "linux")]
        if self.flags() & ATTACH_UPROBE != 0 {
            return crate::maps::uprobe_mapped(_module, self.flags() & ATTACH_UPROBE_SYM != 0);
        }
        true
    }
    fn destroy(&self, _: &mut AttachGuard, _close: bool) {}
    fn flags(&self) -> u8 {
        0
    }
    fn helpers(&self) -> HelperList {
        &[]
    }
    fn stack(&self, _frames: &mut [u64]) -> Option<i32> {
        None
    }
    fn notify(&self, _args: Option<&[u8]>, _start: bool) {}
}

pub(super) struct Backend {
    pub(super) types: core::ops::Range<usize>,
    pub(super) impl_: &'static dyn Attach,
}

/// Register one attach backend for `types` on a live attach context.
pub fn register_attach(ctx: Ptr, types: &[i32], backend_impl: &'static dyn Attach) -> i32 {
    with_attach_writer(|g| register_attach_locked(g, ctx, types, backend_impl)).unwrap_or(BUSY)
}

pub fn register_attach_locked(
    _: &mut AttachGuard,
    ctx: Ptr,
    types: &[i32],
    b_impl: &'static dyn Attach,
) -> i32 {
    return_if!(!live(ctx) || types.is_empty(), INVALID);
    let dup =
        size_of_val(b_impl) != 0 && CTX.backends().any(|b| core::ptr::addr_eq(b.impl_, b_impl));
    return_if!(dup, EXIST);
    let start = CTX.backends().last().map_or(0, |b| b.types.end);
    for (idx, &ty) in types.iter().enumerate() {
        return_if!(backend(ty).is_some() || types[..idx].contains(&ty), EXIST);
        some_or_return!(CTX.types.get(start + idx), NOMEM).store(ty, Relaxed);
    }
    let len = CTX.len.load(Relaxed);
    let slot = some_or_return!(CTX.backends.get(len), NOMEM);
    let entry = Backend {
        types: start..start + types.len(),
        impl_: b_impl,
    };
    // WRITER initializes one unpublished slot. A single release publishes all aliases.
    unsafe { (*slot.get()).write(entry) };
    CTX.len.store(len + 1, Release);
    0
}

pub fn has_backend(ctx: Ptr, ty: i32) -> bool {
    CTX.readers
        .with_lease(|| live(ctx) && backend(ty).is_some())
}

pub fn attach_callback(ctx: Ptr, ty: i32, event: usize, cb: Callback) -> i32 {
    let run = |guard: &mut AttachGuard| {
        backend(ty).filter(|_| live(ctx)).map_or(MISSING, |entry| {
            entry
                .impl_
                .attach(guard, cb, event, ty)
                .unwrap_or_else(|err| err)
        })
    };
    with_attach_writer(run).unwrap_or(BUSY)
}

pub fn detach_callback(ctx: Ptr, ty: i32, id: i32) -> i32 {
    with_attach_writer(|guard| {
        backend(ty)
            .filter(|_| live(ctx))
            .map_or(MISSING, |entry| entry.impl_.detach(guard, id))
    })
    .unwrap_or(BUSY)
}

impl Backend {
    pub(super) fn parse(&self, handler: &Handler, late: bool) -> Result<usize, i32> {
        let raw = handler.label();
        let label = (!raw.is_null()).then(|| unsafe { CStr::from_ptr(raw) });
        if handler.custom || matches!(handler.ty, 8 | 9) {
            return self.impl_.parse(label.ok_or(INVALID)?);
        }
        let (mut buf, mut num) = ([0u8; 2070], core::fmt::NumBuffer::new());
        let mut parts: [&[u8]; 3] = [&[], &[], handler.value.format_into(&mut num).as_bytes()];
        if handler.ty != 2 {
            let name = label.unwrap_or(c"");
            let skip = name.to_bytes().len() >= 2048 || (late && !self.impl_.is_mapped(name));
            return_if!(skip, Err(MISSING));
            (parts[0], parts[1]) = (name.to_bytes(), b":");
        }
        maps::join(&mut buf, &parts).ok_or(INVALID)?;
        self.impl_
            .parse(CStr::from_bytes_until_nul(&buf).map_err(|_| INVALID)?)
    }
}

pub fn iter_slot() -> *mut u8 {
    unsafe { tls().as_ref() }.map_or(null_mut(), |state| state.iter)
}

/// # Safety
/// `ptr` must remain valid for the active iterator consumer's expected state type during `run`.
pub unsafe fn with_iter_slot<R>(ptr: *mut u8, run: impl FnOnce() -> R) -> Option<R> {
    let state = unsafe { tls().as_mut() }?;
    let prev = (state.sample, state.iter);
    (state.sample, state.iter) = (core::ptr::null(), ptr);
    let out = run();
    if let Some(live) = unsafe { tls().as_mut() } {
        (live.sample, live.iter) = prev;
    }
    Some(out)
}

pub fn notify_backends(args: Option<&[u8]>, start: bool) {
    let notify = |entry: &Backend| entry.impl_.notify(args, start);
    CTX.readers.with_lease(|| CTX.backends().for_each(notify));
}

pub(super) fn register_helpers(prog: &mut ProgState, extra: Option<&dyn Attach>) -> i32 {
    let one = extra.map_or(&[][..], Attach::helpers);
    let list = CTX.backends().filter(|_| extra.is_none());
    for &(id, name, func) in one
        .iter()
        .chain(list.flat_map(|entry| entry.impl_.helpers()))
    {
        let rc = unsafe { register_helper(prog, id, name.as_ptr(), func as Ptr) };
        return_if!(rc != 0, rc);
    }
    0
}

pub(crate) fn allow_helper(id: u32, addr: Ptr) -> bool {
    let allows = |entry: &Backend| {
        let imp = entry.impl_;
        let has = |&(hid, _, func): &(u32, &CStr, Helper)| hid == id && func as Ptr == addr;
        imp.flags() & ATTACH_SIGNAL != 0 && imp.helpers().iter().any(has)
    };
    !addr.is_null() && CTX.readers.with_lease(|| CTX.backends().any(allows))
}

pub(crate) fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let frames = CTX.readers.with_lease(|| {
        let active = link(|item| item.backend.impl_.stack(out)).flatten();
        active.or_else(|| CTX.backends().find_map(|entry| entry.impl_.stack(out)))
    });
    let count = some_or_return!(frames, -ENOTSUP as i32);
    return_if!(count > out.len() as i32, -EFAULT as i32);
    count
}

#[test]
fn uprobe_parser_receives_module_and_offset() {
    struct TestAttach;
    impl Attach for TestAttach {
        fn parse(&self, arg: &CStr) -> Result<usize, i32> {
            return_if!(arg.to_bytes() != b"/proc/self/exe:123", Err(INVALID));
            Ok(1)
        }
        fn attach(&self, _: &mut AttachGuard, _: Callback, _: usize, _: i32) -> Result<i32, i32> {
            Ok(0)
        }
        fn detach(&self, _: &mut AttachGuard, _: i32) -> i32 {
            0
        }
    }
    static TEST: TestAttach = TestAttach;
    let backend = Backend {
        types: 0..0,
        impl_: &TEST,
    };
    let mut h: Handler = unsafe { core::mem::zeroed() };
    (h.ty, h.spill, h.value) = (6, -1, 123);
    for (dst, &b) in h.name.iter_mut().zip(b"/proc/self/exe") {
        *dst = b as c_char;
    }
    assert_eq!(backend.parse(&h, false), Ok(1));
}
