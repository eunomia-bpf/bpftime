// SPDX-License-Identifier: MIT
//! Native ABI. Rust callers use the owning modules directly.
use crate::map::Key;
use crate::shm::session;
use crate::sys::{EEXIST, ENOMEM, ENOTSUP};
use crate::*;
use core::sync::atomic::Ordering::Acquire;

type CRun = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
#[repr(C)]
#[derive(Clone, Copy, Default)]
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
struct CAttach(COps, Ptr);
unsafe impl Sync for CAttach {}
// All C_POOL mutations are serialized under CTX.writer (`AttachGuard`).
static C_POOL: Bss<[Option<CAttach>; 64]> = Bss::new([const { None }; 64]);

impl Attach for CAttach {
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        let mut data = null_mut();
        let rc = unsafe { self.0.parse.ok_or(MISSING)?(self.1, arg.as_ptr(), &mut data) };
        (rc >= 0).then_some(data as usize).ok_or(rc)
    }
    fn free_event(&self, event: usize) {
        if let Some(f) = self.0.free {
            unsafe { f(event as Ptr) };
        }
    }
    fn is_mapped(&self, module: &CStr) -> bool {
        self.0
            .mapped
            .is_none_or(|f| unsafe { f(self.1, module.as_ptr()) })
    }
    fn attach(&self, _: &mut AttachGuard, cb: Callback, event: usize, ty: i32) -> Result<i32, i32> {
        unsafe extern "C" fn dispatch(data: Ptr, mem: Ptr, len: usize, out: *mut u64) -> i32 {
            let out = some_or_return!(unsafe { out.as_mut() }, INVALID);
            let raw = data as usize as u64;
            attach::owner::run_link((raw & 0xffff) as i32, raw >> 16, mem, len)
                .map_or_else(|e| e, |v| (*out = v, 0).1)
        }
        let Callback::Link(fd, t) = cb else {
            return Err(-ENOTSUP as i32);
        };
        return_if!(fd as u32 > u16::MAX as u32 || t >= (1 << 48), Err(INVALID));
        let data = ((t << 16) | fd as u64) as usize as Ptr;
        let rc = unsafe { self.0.attach.ok_or(MISSING)?(self.1, dispatch, data, event as Ptr, ty) };
        (rc >= 0).then_some(rc).ok_or(rc)
    }
    fn detach(&self, _: &mut AttachGuard, id: i32) -> i32 {
        self.0.detach.map_or(INVALID, |f| unsafe { f(self.1, id) })
    }
    fn destroy(&self, _: &mut AttachGuard, close: bool) {
        return_if!(!close);
        if let Some(f) = self.0.destroy {
            unsafe { f(self.1) };
        }
        unsafe { &mut *C_POOL.0.get() }.iter_mut().for_each(|s| {
            s.take_if(|c| core::ptr::eq(c, self));
        });
    }
    fn stack(&self, frames: &mut [u64]) -> Option<i32> {
        Some(unsafe { self.0.stack?(self.1, frames.as_mut_ptr(), frames.len()) })
    }
}
export!(unsafe fn bpftime_rs_config_defaults(vm: Name, log: Name) -> RuntimeConfig =>
    crate::config::defaults(unsafe { name_bytes(vm) }, unsafe { name_bytes(log) }));
export!(unsafe fn bpftime_rs_shm_remove(name: Name) -> bool =>
    session::path(&mut [0; 265], unsafe { name_bytes(name) }).is_ok_and(|p| sys::shm::unlink(p) == 0));
export!(unsafe fn bpftime_rs_shm_status(name: Name) -> i32 => {
    let mut buf = [0; 265];
    let path = status!(session::path(&mut buf, unsafe { name_bytes(name) }));
    let fd = sys::shm::segment(path, false, true);
    return_if!(fd < 0, fd);
    sys::shm::close(fd)
});
export!(fn bpftime_global_shm_is_initialized() -> bool => session::INITIALIZED.load(Acquire));
export!(unsafe fn bpftime_initialize_global_shm(mode: i32) => { let _ = unsafe { initialize_global_shm(mode, false) }; });
export!(unsafe fn bpftime_destroy_global_shm() => { unsafe { detach_global_shm() }; });
export!(unsafe fn bpftime_remove_global_shm() => { unsafe { bpftime_rs_shm_remove(shm_name()) }; });
export!(unsafe fn bpftime_progs_create(fd: i32, code: *const u8, n: usize, name: Name, ty: i32) -> i32 =>
    unsafe { bpftime_publish_prog(fd, code, n, name, ty, core::ptr::null(), 0) });
export!(unsafe fn bpftime_link_create(fd: i32, args: *mut c_void) -> i32 => {
    return_if!(args.is_null(), INVALID);
    let [prog, target, ty] = unsafe { args.cast::<[u32; 3]>().read_unaligned() };
    // Non-perf targets can be ifindices. Only BPF_PERF_EVENT has a cookie.
    let (prog, target) = (prog as i32, target as i32);
    return_if!(!is_program(prog) || (ty == 41 && !is_perf_event(target)), -sys::EBADF);
    let cookie = (ty == 41).then(|| unsafe { args.cast::<u64>().add(2).read_unaligned() });
    Handler::link(fd, prog, target, 0, cookie)
});
export!(fn bpftime_attach_perf_to_bpf(perf: i32, prog: i32) -> i32 => attach_link(-1, perf, prog, None, 0));
export!(unsafe fn bpftime_uprobe_create(fd: i32, pid: i32, name: Name, value: u64,
    ret: bool, aux: usize) -> i32 =>
    unsafe { probe_event(fd, pid, name, value, 6 + ret as i32, aux) });
export!(unsafe fn bpftime_add_custom_perf_event(ty: i32, name: Name) -> i32 => event(-1, ty, unsafe { name_bytes(name) }, None));
export!(unsafe fn bpftime_map_lookup_elem(fd: i32, k: *const u8) -> *const u8 => unsafe { lookup(fd, k, true) });
export!(unsafe fn bpftime_map_update_elem(fd: i32, k: *const u8, v: *const u8, flags: u64) -> i64 =>
    unsafe { bpftime_map_update_elem_with_origin(fd, k, v, flags, true) });
export!(fn bpftime_config() -> *mut RuntimeConfig => config_ptr());
export!(unsafe fn bpftime_shm_open() -> Name => unsafe { open_shm() }.unwrap_or(core::ptr::null()));
export!(fn bpftime_handler(fd: i32, kind: i32) -> *const Handler => handler_fields(fd, kind, core::ptr::from_ref).unwrap_or(core::ptr::null()));
export!(fn bpftime_handler_name(fd: i32) -> Name => handler_fields(fd, 0, Handler::label).unwrap_or(core::ptr::null()));
export!(fn bpftime_handler_data(fd: i32, kind: i32) -> *mut u8 => handler_fields(fd, kind, Handler::data).unwrap_or(null_mut()));
export!(unsafe fn bpftime_aot(fd: i32, src: Key, len: usize) -> *mut u8 => unsafe { aot(fd, src, len) });
export!(fn bpftime_close(fd: i32) => unpublish(fd, true, None));
export!(unsafe fn bpftime_poll_from_ringbuf(fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 => unsafe { poll_ringbuf(fd, ctx, cb) });
export!(unsafe fn bpftime_rs_prog_init(p: Program, backend: Name) => {
    if let Some(p) = unsafe { p.as_mut() } { unsafe { rs_prog_init(p, backend) } }
});
export!(unsafe fn bpftime_rs_load(p: Program, signal: bool, backend: Name) -> i32 => unsafe { rs_load(p, signal, backend) });
export!(unsafe fn bpftime_rs_prog_unload(p: Program, destroy: bool) -> i32 =>
    unsafe { p.as_mut().map_or(INVALID, |p| rs_prog_unload(p, destroy)) });
export!(unsafe fn bpftime_load_program(p: Program) -> i32 =>
    unsafe { p.as_mut().map_or(INVALID, |p| load_program(p)) });
export!(unsafe fn bpftime_rs_exec(p: *const ProgState, ctx: Ptr, len: usize, out: *mut u64, signal: bool, link: *const c_void) -> i32 => {
    let p = some_or_return!(unsafe { p.as_ref() }, INVALID);
    let out = some_or_return!(unsafe { out.as_mut() }, if signal { -ENOTSUP as i32 } else { INVALID });
    unsafe { rs_exec(p, ctx, len, out, signal, link) }
});
export!(unsafe fn bpftime_attach_ctx_register_ops(ctx: Ptr, types: *const i32, n: usize, ops: Ptr, obj: Ptr) -> i32 => {
    let ops = some_or_return!(unsafe { ops.cast::<COps>().as_ref() }, INVALID);
    return_if!(ops.signal || !ops.helpers.is_null(), -ENOTSUP as i32);
    return_if!(ops.attach.is_none() || ops.detach.is_none() || ops.parse.is_none() || types.is_null() || n == 0, INVALID);
    return_if!(n > 64, -ENOMEM as i32);
    let types = unsafe { core::slice::from_raw_parts(types, n) };
    with_attach_writer(|g| {
        let slots = unsafe { &mut *C_POOL.0.get() };
        return_if!(!obj.is_null() && slots.iter().flatten().any(|c| c.1 == obj), -EEXIST as i32);
        let slot = some_or_return!(slots.iter_mut().find(|s| s.is_none()), -ENOMEM as i32);
        let ptr: *const CAttach = slot.insert(CAttach(*ops, obj));
        let rc = register_attach_locked(g, ctx, types, unsafe { &*ptr });
        if rc < 0 { *slot = None; }
        rc
    })
    .unwrap_or(-sys::EBUSY as i32)
});
export!(unsafe fn bpftime_attach_ctx_init_from_handlers(ctx: Ptr, failed: *mut i32) -> i32 => {
    let r = ctx_run(ctx, 0, -1);
    if let Some(f) = unsafe { failed.as_mut() } {
        *f = r.max(0);
    }
    r.min(0)
});
export!(fn bpftime_attach_ctx_attach_uninstantiated(ctx: Ptr) -> i32 => ctx_run(ctx, 1, -1));
export!(fn bpftime_attach_ctx_detach_all(ctx: Ptr) -> i32 => ctx_run(ctx, 4, -1));
export!(fn bpftime_attach_ctx_destroy_all(ctx: Ptr) -> i32 => ctx_run(ctx, 5, -1));
export!(fn bpftime_attach_ctx_destroy(ctx: Ptr) -> i32 => close_context(ctx));
export!(fn bpftime_attach_ctx_create() -> Ptr => create_context());
export!(unsafe fn bpftime_maps_create(fd: i32, name: Name, attr: MapAttr) -> i32 => {
    let name = unsafe { name_bytes(name) };
    return_if!(name.len() >= 40, -sys::ENAMETOOLONG);
    let mut h = Handler::new(1, name);
    (h.id, h.ty, h.attr) = (-1, attr.ty, attr);
    h.install(fd)
});
export!(fn bpftime_map_value_size_from_syscall(fd: i32) -> u32 => map_value_size(fd).unwrap_or(0));
export!(fn bpftime_get_array_map_raw_data(fd: i32) -> *mut u8 => array_data(fd));
export!(unsafe fn bpftime_map_lookup_elem_with_origin(fd: i32, k: Key, sys: bool) -> Key => unsafe { lookup(fd, k, sys) });
export!(unsafe fn bpftime_map_apply(fd: i32, op: u32, k: Key, v: *mut u8, flags: u64, sys: bool) -> i64 => unsafe { apply(fd, op, k, v, flags, sys) });
export!(unsafe fn bpftime_map_update_elem_with_origin(fd: i32, k: Key, v: Key, f: u64, sys: bool) -> i64 =>
    unsafe { apply(fd, 1, k, v.cast_mut(), f, sys) });
export!(unsafe fn bpftime_map_delete_elem_with_origin(fd: i32, k: Key, sys: bool) -> i64 =>
    unsafe { apply(fd, 2, k, null_mut(), 0, sys) });

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use crate::helper::iter::*;
    use crate::sys::{self, task::tls, EFAULT, EINVAL};
    use core::ptr::null_mut;

    #[test]
    fn iter_helpers_require_the_active_record() {
        unsafe {
            let write = |seq, data, len| seq_write(seq, data, len, 0, 0);
            let t = tls();
            assert!(!t.is_null());
            let mut task = crate::TaskStruct {
                pid: sys::os::getpid() as u32,
                ..Default::default()
            };
            let mut buf = [0x55u8; 8];
            let dst = buf.as_mut_ptr() as usize;
            let mut s = Seq {
                out: buf.as_mut_ptr(),
                used: 0,
                task: &raw mut task,
                tid: task.pid as i32,
            };
            let seq = &raw mut s as u64;
            assert_eq!(write(seq, 0, 0) as i64, -sys::EOPNOTSUPP);
            (*t).iter = seq as *mut u8;
            let data = b"abc".as_ptr() as u64;
            assert_eq!(write(1, data, 3) as i64, -EINVAL);
            assert_eq!(write(seq, 0, 0), 0);
            assert_eq!(write(seq, 1, 3) as i64, -EFAULT);
            assert_eq!(seq_printf(seq, 1, 4, 0, 0), -EFAULT);
            assert_eq!(write(seq, data, 3), 0);
            assert_eq!(write(seq, data, CAP as u64) as i64, -EOVERFLOW);
            assert_eq!(s.used, 3);
            assert_eq!(&buf, b"abcUUUUU");
            let ptr = s.task as usize;
            assert_eq!(copy_from_user_task(dst, 8, 1, ptr + 1, 0), -EINVAL);
            assert_eq!(copy_from_user_task(dst, 8, 1, ptr, 1), -EINVAL);
            let before = crate::host_errno();
            assert_eq!(copy_from_user_task(dst, 8, 1, ptr, 0), -EFAULT);
            assert_eq!(crate::host_errno(), before);
            assert_eq!(buf, [0; 8]);
            (*t).iter = null_mut();
        }
    }
}
