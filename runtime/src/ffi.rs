// SPDX-License-Identifier: MIT
//! Native ABI. Rust callers use the owning modules directly.
use crate::map::Key;
use crate::shm::session;
use crate::sys::{EEXIST, ENOMEM, ENOTSUP};
use crate::*;
use core::slice::{from_raw_parts, from_raw_parts_mut};
use core::sync::atomic::{AtomicBool, Ordering::Acquire};

type CRun = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
#[repr(C)]
#[derive(Clone, Copy)]
struct COps {
    attach: Option<unsafe extern "C" fn(Ptr, CRun, Ptr, Ptr, i32) -> i32>,
    detach: Option<unsafe extern "C" fn(Ptr, i32) -> i32>,
    parse: Option<unsafe extern "C" fn(Ptr, Name, *mut Ptr) -> i32>,
    free: Option<unsafe extern "C" fn(Ptr)>,
    mapped: Option<unsafe extern "C" fn(Ptr, Name) -> bool>,
    destroy: Option<unsafe extern "C" fn(Ptr)>,
    signal: bool,
    helpers: Ptr,
    stack: Option<unsafe extern "C" fn(Ptr, *mut u64, usize) -> i32>,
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

unsafe fn raw_mut<'a, T>(ptr: Ptr, len: usize) -> &'a mut [T] {
    return_if!(ptr.is_null() || len == 0, &mut []);
    unsafe { from_raw_parts_mut(ptr.cast(), len) }
}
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
        self.live()
            .and_then(|(ops, _)| ops.free.map(|fun| unsafe { fun(event as Ptr) }));
    }
    fn is_mapped(&self, module: &CStr) -> bool {
        let map = self.live().and_then(|(ops, obj)| Some((ops.mapped?, obj)));
        map.is_none_or(|(fun, obj)| unsafe { fun(obj, module.as_ptr()) })
    }
    fn attach(&self, _: &mut AttachGuard, cb: Callback, event: usize, ty: i32) -> Result<i32, i32> {
        unsafe extern "C" fn dispatch(data: Ptr, mem: Ptr, len: usize, out: *mut u64) -> i32 {
            let out = some_or_return!(unsafe { out.as_mut() }, INVALID);
            let (raw, slice) = (data as usize as u64, unsafe { raw_mut(mem, len) });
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
        self.live()
            .and_then(|(ops, obj)| ops.destroy.map(|fun| unsafe { fun(obj) }));
        self.0.store(false, Release);
    }
    fn stack(&self, frames: &mut [u64]) -> Option<i32> {
        let (ops, obj) = self.live()?;
        Some(unsafe { ops.stack?(obj, frames.as_mut_ptr(), frames.len()) })
    }
}
fn register_c_ops(ctx: Ptr, types: &[i32], ops: COps, obj: Ptr) -> i32 {
    return_if!(ops.signal || !ops.helpers.is_null(), -ENOTSUP as i32);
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
        (rc < 0).then(|| slot.0.store(false, Release));
        rc
    })
    .unwrap_or(-sys::EBUSY as i32)
}
export!(unsafe fn bpftime_rs_config_defaults(vm: Name, log: Name) -> RuntimeConfig => crate::config::defaults(unsafe { name_bytes(vm) }, unsafe { name_bytes(log) }));
export!(unsafe fn bpftime_rs_shm_remove(name: Name) -> bool => session::path(&mut [0; 265], unsafe { name_bytes(name) }).is_ok_and(|shm| sys::shm::unlink(shm) == 0));
export!(unsafe fn bpftime_rs_shm_status(name: Name) -> i32 => shm_status(unsafe { name_bytes(name) }));
export!(fn bpftime_global_shm_is_initialized() -> bool => session::INITIALIZED.load(Acquire));
export!(unsafe fn bpftime_initialize_global_shm(mode: i32) => { let _ = unsafe { initialize_global_shm(mode, false) }; });
export!(unsafe fn bpftime_destroy_global_shm() => { unsafe { detach_global_shm() }; });
export!(fn bpftime_remove_global_shm() => { unsafe { bpftime_rs_shm_remove(shm_name()) }; });
export!(unsafe fn bpftime_publish_prog(
    fd: i32, code: Key, cnt: usize, name: Name, ty: i32, obj: Key, len: usize,
) -> i32 => {
    let bytes = some_or_return!(prog::instruction_bytes(code, cnt), INVALID);
    return_if!(bytes == 0 || !helper::valid_buffer(obj as u64, len as u64), INVALID);
    let extra = if len == 0 { &[] } else { unsafe { from_raw_parts(obj, len) } };
    unsafe { publish_program(fd, from_raw_parts(code, bytes), name_bytes(name), ty, extra) }
});
export!(unsafe fn bpftime_progs_create(fd: i32, code: *const u8, cnt: usize, name: Name, ty: i32) -> i32 => unsafe { bpftime_publish_prog(fd, code, cnt, name, ty, core::ptr::null(), 0) });
export!(unsafe fn bpftime_link_create(fd: i32, args: *mut c_void) -> i32 => {
    return_if!(args.is_null(), INVALID);
    let [prog, target, ty] = unsafe { args.cast::<[u32; 3]>().read_unaligned() };
    // Non-perf targets can be ifindices. Only BPF_PERF_EVENT has a cookie.
    return_if!(ty == 41 && !is_perf_event(target as i32) || !is_program(prog as i32), -sys::EBADF);
    let cookie = (ty == 41).then(|| unsafe { args.cast::<u64>().add(2).read_unaligned() });
    Handler::link(fd, prog as i32, target as i32, 0, cookie)
});
export!(fn bpftime_attach_perf_to_bpf(perf: i32, prog: i32) -> i32 => attach_link(-1, perf, prog, None, 0));
export!(unsafe fn bpftime_uprobe_create(fd: i32, pid: i32, name: Name, value: u64, ret: bool, aux: usize) -> i32 => probe_event(fd, pid, unsafe { name_bytes(name) }, value, 6 + ret as i32, aux));
export!(unsafe fn bpftime_add_custom_perf_event(ty: i32, name: Name) -> i32 => event(-1, ty, unsafe { name_bytes(name) }, None));
export!(unsafe fn bpftime_map_lookup_elem(fd: i32, key: Key) -> Key =>
    unsafe { lookup(fd, key, -1, &mut 0) });
export!(unsafe fn bpftime_map_update_elem(fd: i32, key: *const u8, val: *const u8, flags: u64) -> i64 => unsafe { bpftime_map_update_elem_with_origin(fd, key, val, flags, true) });
export!(fn bpftime_config() -> *mut RuntimeConfig => config_ptr());
export!(unsafe fn bpftime_shm_open() -> Name => unsafe { open_shm() }.unwrap_or(core::ptr::null()));
export!(fn bpftime_handler(fd: i32, kind: i32) -> *const Handler => handler_fields(fd, kind, core::ptr::from_ref).unwrap_or(core::ptr::null()));
export!(fn bpftime_handler_data(fd: i32, kind: i32) -> *mut u8 => handler_fields(fd, kind, Handler::data).unwrap_or(null_mut()));
export!(unsafe fn bpftime_aot(fd: i32, src: Key, len: usize) -> *mut u8 => unsafe { aot(fd, src, len) });
export!(fn bpftime_close(fd: i32) => unpublish(fd, true, None));
export!(unsafe fn bpftime_poll_from_ringbuf(fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 => unsafe { poll_ringbuf(fd, ctx, cb) });
export!(unsafe fn bpftime_rs_prog_init(prog: Program, backend: Name) => {
    let st = some_or_return!(unsafe { prog.as_mut() }.filter(|it| it.count == 0 || it.code_ok()));
    let vm = (!backend.is_null()).then(|| unsafe { CStr::from_ptr(backend) });
    unsafe { st.init_vm(name_bytes(st.name), raw_mut(st.data.cast(), st.count), vm) };
});
export!(unsafe fn bpftime_rs_load(prog: Program, signal: bool, backend: Name) -> i32 => {
    return_if!(prog.is_null() || !prog.is_aligned(), INVALID);
    let tgt = if signal { Err(unsafe { &*prog }) } else { Ok(unsafe { &mut *prog }) };
    prog::vm::load_prog(tgt, !signal && !backend.is_null())
});
export!(unsafe fn bpftime_rs_prog_unload(prog: Program, destroy: bool) -> i32 =>
    unsafe { prog.as_mut() }.map_or(INVALID, |state| rs_prog_unload(state, destroy)));
export!(unsafe fn bpftime_load_program(prog: Program) -> i32 =>
    unsafe { prog.as_mut() }.map_or(INVALID, load_program));
export!(unsafe fn bpftime_rs_exec(
    prog: *const ProgState, ctx: Ptr, len: usize, out: *mut u64, sig: bool, _link: *const c_void,
) -> i32 => {
    let prog = some_or_return!(unsafe { prog.as_ref() }, INVALID);
    let err = if sig { -ENOTSUP as i32 } else { INVALID };
    let out = some_or_return!(unsafe { out.as_mut() }, err);
    unsafe { rs_exec(prog, raw_mut(ctx, len), out, sig) }
});
export!(unsafe fn bpftime_attach_ctx_register_ops(
    ctx: Ptr, types: *const i32, count: usize, ops: Ptr, obj: Ptr,
) -> i32 => {
    let ops = some_or_return!(unsafe { ops.cast::<COps>().as_ref() }, INVALID);
    return_if!(types.is_null(), INVALID);
    register_c_ops(ctx, unsafe { from_raw_parts(types, count) }, *ops, obj)
});
export!(unsafe fn bpftime_attach_ctx_init_from_handlers(ctx: Ptr, failed: *mut i32) -> i32 => {
    let res = ctx_run(ctx, 0, -1);
    if let Some(out) = unsafe { failed.as_mut() } { *out = res.max(0); }
    res.min(0)
});
export!(fn bpftime_attach_ctx_attach_uninstantiated(ctx: Ptr) -> i32 => ctx_run(ctx, 1, -1));
export!(fn bpftime_attach_ctx_detach_all(ctx: Ptr) -> i32 => ctx_run(ctx, 4, -1));
export!(fn bpftime_attach_ctx_destroy_all(ctx: Ptr) -> i32 => ctx_run(ctx, 5, -1));
export!(fn bpftime_attach_ctx_destroy(ctx: Ptr) -> i32 => close_context(ctx));
export!(fn bpftime_attach_ctx_create() -> Ptr => create_context());
export!(unsafe fn bpftime_maps_create(fd: i32, name: Name, attr: MapAttr) -> i32 => create_map(fd, unsafe { name_bytes(name) }, attr));
export!(fn bpftime_map_value_size_from_syscall(fd: i32) -> u32 => map_value_size(fd).unwrap_or(0));
export!(fn bpftime_get_array_map_raw_data(fd: i32) -> *mut u8 => map::with_slab(fd, |slab| {
    (slab.plan.backend == ARRAY_MAP && slab.plan.bytes != 0).then(|| slab.data())
}).flatten().unwrap_or_default());
export!(unsafe fn bpftime_map_lookup_elem_with_origin(fd: i32, key: Key, sys: bool) -> Key =>
    unsafe { lookup(fd, key, if sys { -1 } else { i32::MIN }, &mut 0) });
export!(unsafe fn bpftime_map_apply(fd: i32, op: u32, k: Key, v: *mut u8, flags: u64, sys: bool) -> i64 => unsafe { apply(fd, op, k, v, flags, sys) });
export!(unsafe fn bpftime_map_update_elem_with_origin(fd: i32, key: Key, val: Key, flags: u64, sys: bool) -> i64 => unsafe { apply(fd, 1, key, val.cast_mut(), flags, sys) });
export!(unsafe fn bpftime_map_delete_elem_with_origin(fd: i32, key: Key, sys: bool) -> i64 => unsafe { apply(fd, 2, key, null_mut(), 0, sys) });
