// SPDX-License-Identifier: MIT
//! Single safe attach interface implemented by Rust backends and the C FFI adapter.
#![allow(unsafe_code)]
use super::*;

pub const ATTACH_SIGNAL: u8 = 1;
pub const ATTACH_UPROBE: u8 = 2;
pub const ATTACH_DEVICE: u8 = 4;
pub const ATTACH_UPROBE_SYM: u8 = 8;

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
    fn detach(&self, g: &mut AttachGuard, id: i32) -> i32;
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
    fn uprobe(&self, _arg: Option<u32>) -> Option<u64> {
        None
    }
    fn stack(&self, _: &mut [u64]) -> Option<i32> {
        None
    }
    fn signal_helper(&self, _id: u32, _addr: usize) -> bool {
        false
    }
}

pub(super) struct Backend {
    pub(super) types: core::ops::Range<usize>,
    pub(super) impl_: &'static dyn Attach,
}

/// Register one attach backend for `types` on a live attach context.
pub fn register_attach(ctx: Ptr, types: &[i32], backend_impl: &'static dyn Attach) -> i32 {
    with_attach_writer(|g| register_attach_locked(g, ctx, types, backend_impl)).unwrap_or(BUSY)
}

pub(crate) fn register_attach_locked(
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
    let run = |g: &mut AttachGuard| {
        backend(ty).filter(|_| live(ctx)).map_or(MISSING, |b| {
            b.impl_.attach(g, cb, event, ty).unwrap_or_else(|e| e)
        })
    };
    with_attach_writer(run).unwrap_or(BUSY)
}

pub fn detach_callback(ctx: Ptr, ty: i32, id: i32) -> i32 {
    with_attach_writer(|g| {
        backend(ty)
            .filter(|_| live(ctx))
            .map_or(MISSING, |b| b.impl_.detach(g, id))
    })
    .unwrap_or(BUSY)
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

impl Backend {
    pub(super) fn parse(&self, h: &Handler, late: bool) -> Result<usize, i32> {
        let (raw, mut buf) = (h.label(), [0u8; 2070]);
        let arg = if h.custom || matches!(h.ty, 8 | 9) {
            return_if!(raw.is_null(), Err(INVALID));
            unsafe { CStr::from_ptr(raw) }
        } else {
            let mut msg = Message(&mut buf[..2069], 0);
            if h.ty != 2 {
                let name = if raw.is_null() {
                    c""
                } else {
                    unsafe { CStr::from_ptr(raw) }
                };
                return_if!(late && !self.impl_.is_mapped(name), Err(MISSING));
                let label = name.to_bytes();
                return_if!(label.len() >= 2048, Err(MISSING));
                msg.0.iter_mut().zip(label).for_each(|(d, &b)| *d = b);
                msg.1 = label.len();
                let _ = msg.write_str(":");
            }
            let _ = write!(msg, "{}", h.value);
            CStr::from_bytes_until_nul(&buf).map_err(|_| INVALID)?
        };
        self.impl_.parse(arg)
    }
}

fn active_backend<R>(mut f: impl FnMut(&'static dyn Attach) -> Option<R>) -> Option<R> {
    CTX.readers.with_lease(|| {
        link(|l| f(l.backend.impl_))
            .flatten()
            .or_else(|| CTX.backends().find_map(|b| f(b.impl_)))
    })
}

// One shared uprobe helper set for inline_hook, frida, and trap.
unsafe extern "C" fn uprobe_helper<const ID: u32>(_: u64, a: u64, b: u64, _: u64, _: u64) -> u64 {
    let (req, out) = (
        (ID == 183).then_some(a as u32),
        if ID == 183 { b } else { a },
    );
    let miss = if ID == 183 || (ID == 184 && out == 0) {
        -EINVAL
    } else {
        -ENOTSUP
    } as u64;
    let v = some_or_return!(active_backend(|b| b.uprobe(req)), miss);
    return_if!(ID == 186, v);
    return_if!(out == 0, -EINVAL as u64);
    unsafe { (out as *mut u64).write_unaligned(v) };
    0
}

const UPROBE_HELPERS: [(u32, &CStr, Ptr); 3] = [
    (183, c"bpf_get_func_arg", uprobe_helper::<183> as Ptr),
    (184, c"bpf_get_func_ret_id", uprobe_helper::<184> as Ptr),
    (186, c"bpf_get_retval", uprobe_helper::<186> as Ptr),
];

pub(super) fn register_uprobe_helpers(prog: &mut ProgState) -> i32 {
    for (id, name, f) in UPROBE_HELPERS {
        let rc = unsafe { register_helper(prog, id, name.as_ptr(), f) };
        return_if!(rc != 0, rc);
    }
    0
}

pub(crate) fn signal_helper(id: u32, addr: Ptr) -> bool {
    return_if!(addr.is_null(), false);
    CTX.readers.with_lease(|| {
        CTX.backends().any(|b| {
            let f = b.impl_.flags();
            f & ATTACH_SIGNAL != 0
                && (b.impl_.signal_helper(id, addr as usize)
                    || (f & ATTACH_UPROBE != 0
                        && UPROBE_HELPERS.iter().any(|&(h, _, p)| h == id && p == addr)))
        })
    })
}
pub(crate) fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let n = some_or_return!(active_backend(|b| b.stack(out)), -ENOTSUP as i32);
    if n > out.len() as i32 {
        -EFAULT as i32
    } else {
        n
    }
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
