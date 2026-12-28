// SPDX-License-Identifier: MIT
//! Single safe attach interface implemented by Rust backends and the C FFI adapter.
#![allow(unsafe_code)]
use super::*;
use core::ptr::{from_mut, without_provenance, without_provenance_mut};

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

fn with_backend(ctx: Ptr, ty: i32, run: impl FnOnce(&mut AttachGuard, &dyn Attach) -> i32) -> i32 {
    with_attach_writer(|guard| {
        backend(ty)
            .filter(|_| live(ctx))
            .map_or(MISSING, |entry| run(guard, entry.impl_))
    })
    .unwrap_or(BUSY)
}

pub fn attach_callback(ctx: Ptr, ty: i32, event: usize, cb: Callback) -> i32 {
    with_backend(ctx, ty, |guard, imp| {
        imp.attach(guard, cb, event, ty).unwrap_or_else(|err| err)
    })
}

pub fn detach_callback(ctx: Ptr, ty: i32, id: i32) -> i32 {
    with_backend(ctx, ty, |guard, imp| imp.detach(guard, id))
}

impl Backend {
    pub(super) fn parse(&self, handler: &Handler, late: bool) -> Result<usize, i32> {
        let name = handler.label_cstr();
        if handler.custom || matches!(handler.ty, 8 | 9) {
            return self.impl_.parse(name);
        }
        let (mut buf, mut num) = ([0u8; 2070], core::fmt::NumBuffer::new());
        let mut parts: [&[u8]; 3] = [&[], &[], handler.value.format_into(&mut num).as_bytes()];
        if handler.ty != 2 {
            let skip = name.to_bytes().len() >= 2048 || (late && !self.impl_.is_mapped(name));
            return_if!(skip, Err(MISSING));
            (parts[0], parts[1]) = (name.to_bytes(), b":");
        }
        maps::join(&mut buf, &parts).ok_or(INVALID)?;
        let spec = CStr::from_bytes_until_nul(&buf).map_err(|_| INVALID)?;
        self.impl_.parse(spec)
    }
}

pub type IterSlot<'a> = (&'a mut [u8], &'a mut usize, [u64; 2]);

/// Bind a stack-local iterator buffer for `run` and pass its token ID.
pub fn with_iter_buf<R>(slot: &mut IterSlot<'_>, run: impl FnOnce(u64) -> R) -> Option<R> {
    let (live, ptr) = (unsafe { tls().as_mut() }?, from_mut(slot).cast());
    let saved = (live.sample, live.iter);
    (live.sample, live.iter) = (without_provenance(0), ptr);
    let _guard = core::mem::DropGuard::new(saved, |prev| {
        if let Some(cur) = unsafe { tls().as_mut() } {
            (cur.sample, cur.iter) = prev;
        }
    });
    Some(run(ptr as u64))
}

/// Borrow the active thread-local iterator buffer exclusively (rejecting reentrant calls).
pub fn with_active_iter<R>(run: impl FnOnce(u64, &mut IterSlot<'_>) -> R) -> Option<R> {
    let live = unsafe { tls().as_mut() }.filter(|st| st.iter.addr() > 1)?;
    let ptr = core::mem::replace(&mut live.iter, without_provenance_mut(1));
    let _guard = core::mem::DropGuard::new(ptr, |iter| {
        if let Some(cur) = unsafe { tls().as_mut() } {
            cur.iter = iter;
        }
    });
    let slot = unsafe { ptr.cast::<IterSlot<'_>>().as_mut() }?;
    Some(run(ptr as u64, slot))
}

pub fn notify_backends(args: Option<&[u8]>, start: bool) {
    let notify = |entry: &Backend| entry.impl_.notify(args, start);
    CTX.readers.with_lease(|| CTX.backends().for_each(notify));
}

pub(super) fn register_helpers(prog: &mut ProgState, extra: Option<&dyn Attach>) -> i32 {
    let one = extra.map_or(&[][..], Attach::helpers);
    let list = CTX.backends().filter(|_| extra.is_none());
    for &(id, name, func) in one.iter().chain(list.flat_map(|ent| ent.impl_.helpers())) {
        let rc = register_helper(prog, id, name, func);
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
    let read = || {
        let active = link(|item| item.backend.impl_.stack(out)).flatten();
        active.or_else(|| CTX.backends().find_map(|entry| entry.impl_.stack(out)))
    };
    let count = some_or_return!(CTX.readers.with_lease(read), -ENOTSUP as i32);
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
