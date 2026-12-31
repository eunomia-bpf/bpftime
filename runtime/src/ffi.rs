// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Native C ABI for external consumers. Rust callers use the owning modules directly.
use crate::map::Key;
use crate::sys::{EEXIST, ENOMEM, ENOTSUP};
use crate::*;
use core::slice::{from_raw_parts, from_raw_parts_mut};
use core::sync::atomic::{AtomicBool, Ordering::Acquire};

unsafe fn name_bytes<'a>(p: Name) -> &'a [u8] {
    return_if!(p.is_null(), &[]);
    unsafe { CStr::from_ptr(p) }.to_bytes()
}
#[cfg(not(test))]
#[used]
#[cfg_attr(target_os = "linux", link_section = ".init_array.00101")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
static START: extern "C" fn() = startup;
pub(crate) extern "C" fn startup() {
    #[cfg(target_os = "linux")]
    for (slot, addr) in sys::os::VDSO.iter().zip(elf::vdso()) {
        slot.store(addr, Release);
    }
    unsafe { defaults(false) };
    let rc = sys::os::pthread_atfork(before_fork, parent_fork, after_fork);
    PROCESS.fork_ready.store(rc == 0, Release);
}

type CRun = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct COps {
    attach: Option<unsafe extern "C" fn(Ptr, CRun, Ptr, Ptr, i32) -> i32>,
    detach: Option<unsafe extern "C" fn(Ptr, i32) -> i32>,
    parse: Option<unsafe extern "C" fn(Ptr, Name, *mut Ptr) -> i32>,
    free: Option<unsafe extern "C" fn(Ptr)>,
    destroy: Option<unsafe extern "C" fn(Ptr)>,
}
struct CAttach(AtomicBool, Bss<Option<(COps, Ptr)>>);
impl CAttach {
    fn live(&self) -> Option<(COps, Ptr)> {
        // SAFETY: `ops` and `obj` are written under CTX.writer before publication
        // and cleared in `destroy` only after all readers have quiesced.
        self.0.load(Acquire).then(|| unsafe { *self.1 .0.get() })?
    }
}
// All C_POOL mutations are serialized under CTX.writer (`AttachGuard`).
static C_POOL: [CAttach; 64] = [const { CAttach(AtomicBool::new(false), Bss::new(None)) }; 64];

fn link_fits(fd: i32, ticket: u64) -> bool {
    fd as u32 <= 0xffff && ticket < (1 << 48)
}
impl Attach for CAttach {
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        let ((ops, obj), mut data) = (self.live().ok_or(MISSING)?, null_mut());
        let rc = unsafe { ops.parse.ok_or(MISSING)?(obj, arg.as_ptr(), &mut data) };
        (rc >= 0).then_some(data as usize).ok_or(rc)
    }
    fn free_event(&self, event: usize) {
        if let Some((ops, _)) = self.live() {
            if let Some(fun) = ops.free {
                unsafe { fun(event as Ptr) };
            }
        }
    }
    fn attach(&self, _: &mut AttachGuard, cb: Callback, event: usize, ty: i32) -> Result<i32, i32> {
        unsafe extern "C" fn dispatch(data: Ptr, mem: Ptr, len: usize, out: *mut u64) -> i32 {
            let out = some_or_return!(unsafe { out.as_mut() }, INVALID);
            let cnt = usize::from(!mem.is_null()) * len;
            let ptr = if cnt == 0 {
                core::ptr::dangling_mut()
            } else {
                mem.cast()
            };
            let (raw, slice) = (data as usize as u64, unsafe {
                from_raw_parts_mut(ptr, cnt)
            });
            let res = attach::owner::run_link((raw & 0xffff) as i32, raw >> 16, slice);
            res.map(|val| *out = val).err().unwrap_or(0)
        }
        let Callback::Link(fd, tkt) = cb else {
            return Err(-ENOTSUP as i32);
        };
        return_if!(!link_fits(fd, tkt), Err(INVALID));
        let (ops, obj) = self.live().ok_or(MISSING)?;
        let data = ((tkt << 16) | fd as u64) as usize as Ptr;
        let rc = unsafe { ops.attach.ok_or(MISSING)?(obj, dispatch, data, event as Ptr, ty) };
        (rc >= 0).then_some(rc).ok_or(rc)
    }
    fn detach(&self, _: &mut AttachGuard, id: i32) -> i32 {
        let run = |(ops, obj): (COps, Ptr)| ops.detach.map(|fun| unsafe { fun(obj, id) });
        self.live().and_then(run).unwrap_or(INVALID)
    }
    fn destroy(&self, _: &mut AttachGuard, close: bool) {
        return_if!(!close);
        if let Some((ops, obj)) = self.live() {
            if let Some(fun) = ops.destroy {
                unsafe { fun(obj) };
            }
        }
        self.0.store(false, Release);
    }
}
fn register_c_ops(ctx: Ptr, types: &[i32], ops: COps, obj: Ptr) -> i32 {
    let bad = ops.attach.is_none() || ops.detach.is_none() || ops.parse.is_none();
    return_if!(bad || types.is_empty(), INVALID);
    return_if!(types.len() > 64, -ENOMEM as i32);
    with_attach_writer(|guard| {
        let same = |slot: &CAttach| slot.live().is_some_and(|pair| pair.1 == obj);
        return_if!(!obj.is_null() && C_POOL.iter().any(same), -EEXIST as i32);
        let free = C_POOL.iter().find(|ent| !ent.0.load(Acquire));
        let slot = some_or_return!(free, -ENOMEM as i32);
        unsafe { *slot.1 .0.get() = Some((ops, obj)) };
        slot.0.store(true, Release);
        let rc = register_attach_locked(guard, ctx, types, slot);
        if rc < 0 {
            slot.0.store(false, Release);
        }
        rc
    })
    .unwrap_or(-sys::EBUSY as i32)
}

// Public C entry points; every signature stays under 100 columns for header parsing.
// Internal workspace crates call safe Rust APIs in the owning runtime modules directly.
export!(unsafe fn bpftime_rs_shm_status(nm: Name) -> i32 => shm_status(unsafe { name_bytes(nm) }));
export!(fn bpftime_global_shm_is_initialized() -> bool => is_shm_initialized());
export!(unsafe fn bpftime_initialize_global_shm(mode: i32) => {
    _ = unsafe { initialize_global_shm(mode, false) };
});
export!(unsafe fn bpftime_destroy_global_shm() => { unsafe { detach_global_shm() }; });
export!(fn bpftime_remove_global_shm() => { remove_global_shm(); });
export!(unsafe fn bpftime_progs_create(
    fd: i32, code: *const u8, cnt: usize, name: Name, ty: i32,
) -> i32 => {
    let bytes = some_or_return!(prog::instruction_bytes(code as usize, cnt), INVALID);
    return_if!(bytes == 0, INVALID);
    let (insns, title) = unsafe { (from_raw_parts(code, bytes), name_bytes(name)) };
    publish_program(fd, insns, title, ty, &[])
});
export!(fn bpftime_link_create(fd: i32, prog: i32, target: i32, ty: u32, cookie: u64) -> i32 =>
    create_link(fd, prog, target, ty, cookie));
export!(fn bpftime_attach_perf_to_bpf(perf: i32, prog: i32) -> i32 =>
    attach_link(-1, perf, prog, None, 0));
export!(unsafe fn bpftime_uprobe_create(
    fd: i32, pid: i32, name: Name, value: u64, ret: bool, aux: usize,
) -> i32 => probe_event(fd, pid, unsafe { name_bytes(name) }, value, 6 + ret as i32, aux));
export!(unsafe fn bpftime_add_custom_perf_event(ty: i32, name: Name) -> i32 =>
    event(-1, ty, unsafe { name_bytes(name) }, None));
export!(unsafe fn bpftime_map_lookup_elem(fd: i32, key: Key) -> Key =>
    unsafe { lookup(fd, key, -1, &mut 0) });
export!(unsafe fn bpftime_map_update_elem(
    fd: i32, key: *const u8, val: *const u8, flags: u64,
) -> i64 => unsafe { apply(fd, 1, key, val.cast_mut(), flags, true) });
export!(fn bpftime_close(fd: i32) => unpublish(fd, true, None));
export!(unsafe fn bpftime_poll_from_ringbuf(
    fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>,
) -> i32 => poll_ringbuf(fd, ctx, cb));
export!(unsafe fn bpftime_attach_ctx_register_ops(
    ctx: Ptr, types: *const i32, count: usize, ops: Option<&COps>, obj: Ptr,
) -> i32 => {
    let ops = some_or_return!(ops.filter(|_| !types.is_null()), INVALID);
    register_c_ops(ctx, unsafe { from_raw_parts(types, count) }, *ops, obj)
});
export!(fn bpftime_attach_ctx_init_from_handlers(ctx: Ptr, failed: Option<&mut i32>) -> i32 => {
    let res = ctx_run(ctx, 0, -1);
    if let Some(out) = failed { *out = res.max(0); }
    res.min(0)
});
export!(fn bpftime_attach_ctx_detach_all(ctx: Ptr) -> i32 => ctx_run(ctx, 4, -1));
export!(fn bpftime_attach_ctx_destroy(ctx: Ptr) -> i32 => close_context(ctx));
export!(fn bpftime_attach_ctx_create() -> Ptr => create_context());
export!(unsafe fn bpftime_maps_create(fd: i32, name: Name, attr: MapAttr) -> i32 =>
    create_map(fd, unsafe { name_bytes(name) }, attr));
export!(fn bpftime_get_array_map_raw_data(fd: i32) -> *mut u8 => map::with_slab(fd, |slab|
    (slab.plan.ty == map::dispatch::ARRAY && slab.plan.bytes != 0).then(|| slab.data())
).flatten().unwrap_or_default());
