// SPDX-License-Identifier: MIT
//! Native ABI. Rust callers use the owning modules directly.
use crate::map::Key;
use crate::shm::session;
use crate::sys::{ENOMEM, ENOTSUP};
use crate::*;
use core::sync::atomic::Ordering::Acquire;
export!(unsafe fn bpftime_rs_config_defaults(vm: Name, log: Name) -> RuntimeConfig =>
    crate::config::defaults(unsafe { name_bytes(vm) }, unsafe { name_bytes(log) }));
export!(unsafe fn bpftime_rs_shm_remove(name: Name) -> bool => session::file(unsafe { name_bytes(name) }, sys::shm::unlink) == 0);
export!(unsafe fn bpftime_rs_shm_status(name: Name) -> i32 => {
    let (fd, _) = session::acquire(unsafe { name_bytes(name) }, 3);
    return_if!(fd < 0, fd);
    sys::shm::close(fd)
});
export!(fn bpftime_global_shm_is_initialized() -> bool => session::INITIALIZED.load(Acquire));
export!(unsafe fn bpftime_initialize_global_shm(mode: i32) => { let _ = unsafe { initialize_global_shm(mode) }; });
export!(unsafe fn bpftime_destroy_global_shm() => { unsafe { detach_global_shm() }; });
export!(unsafe fn bpftime_remove_global_shm() => { unsafe { bpftime_rs_shm_remove(shm_name()) }; });
export!(unsafe fn bpftime_progs_create(fd: i32, code: *const u8, n: usize, name: Name, ty: i32) -> i32 =>
    unsafe { bpftime_publish_prog(fd, code, n, name, ty, core::ptr::null(), 0) });
export!(unsafe fn bpftime_link_create(fd: i32, args: *mut c_void) -> i32 => {
    return_if!(args.is_null(), INVALID);
    let [prog, target, ty] = unsafe { args.cast::<[u32; 3]>().read_unaligned() };
    // Non-perf targets can be ifindices. Only BPF_PERF_EVENT has a cookie.
    return_if!(!is_program(prog as i32), -sys::EBADF);
    let cookie = if ty == 41 {
        return_if!(!is_perf_event(target as i32), -sys::EBADF);
        Some(unsafe { args.cast::<u64>().add(2).read_unaligned() })
    } else {
        None
    };
    Init::Link(prog as i32, target as i32, 0, cookie).install(fd)
});
export!(unsafe fn bpftime_attach_perf_to_bpf(perf: i32, prog: i32) -> i32 => attach_link(-1, perf, prog, None, 0));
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
export!(unsafe fn bpftime_close(fd: i32) => unsafe { close_handler(fd) });
export!(unsafe fn bpftime_poll_from_ringbuf(fd: i32, ctx: Ptr, cb: Option<RingbufFetchCb>) -> i32 => unsafe { poll_ringbuf(fd, ctx, cb) });
export!(unsafe fn bpftime_rs_prog_init(p: Program, backend: Name) => {
    if let Some(p) = unsafe { p.as_mut() } { unsafe { rs_prog_init(p, backend) } }
});
export!(unsafe fn bpftime_rs_load(p: Program, signal: bool, backend: Name) -> i32 => unsafe { rs_load(p, signal, backend) });
export!(unsafe fn bpftime_rs_prog_unload(p: Program, destroy: bool) -> i32 => {
    let p = some_or_return!(unsafe { p.as_mut() }, INVALID);
    unsafe { rs_prog_unload(p, destroy) }
});
export!(unsafe fn bpftime_load_program(p: Program) -> i32 => {
    let p = some_or_return!(unsafe { p.as_mut() }, INVALID);
    unsafe { load_program(p) }
});
export!(unsafe fn bpftime_rs_exec(p: *const ProgState, ctx: Ptr, len: usize, out: *mut u64, signal: bool, link: *const c_void) -> i32 => {
    let p = some_or_return!(unsafe { p.as_ref() }, INVALID);
    let out = some_or_return!(unsafe { out.as_mut() }, if signal { -ENOTSUP as i32 } else { INVALID });
    unsafe { rs_exec(p, ctx, len, out, signal, link) }
});
export!(unsafe fn bpftime_attach_ctx_register_ops(ctx: Ptr, types: *const i32, n: usize, ops: Ptr, obj: Ptr) -> i32 => {
    let ops = some_or_return!(unsafe { ops.cast::<Ops>().as_ref() }, INVALID);
    return_if!(ops.signal, -ENOTSUP as i32);
    return_if!(types.is_null() || n == 0, INVALID);
    return_if!(n > 64, -ENOMEM as i32);
    let types = unsafe { core::slice::from_raw_parts(types, n) };
    unsafe { ops.register(ctx, types, obj) }
});
export!(unsafe fn bpftime_attach_ctx_init_from_handlers(ctx: Ptr, failed: *mut i32) -> i32 => {
    let r = unsafe { ctx_run(ctx, 0, -1) };
    if let Some(f) = unsafe { failed.as_mut() } {
        *f = r.max(0);
    }
    r.min(0)
});
export!(unsafe fn bpftime_attach_ctx_attach_uninstantiated(ctx: Ptr) -> i32 => unsafe { ctx_run(ctx, 1, -1) });
export!(unsafe fn bpftime_attach_ctx_detach_all(ctx: Ptr) -> i32 => unsafe { ctx_run(ctx, 4, -1) });
export!(unsafe fn bpftime_attach_ctx_destroy_all(ctx: Ptr) -> i32 => unsafe { ctx_run(ctx, 5, -1) });
export!(unsafe fn bpftime_attach_ctx_destroy(ctx: Ptr) -> i32 => {
    return_if!(ctx.is_null(), 0);
    let rc = unsafe { bpftime_attach_ctx_destroy_all(ctx) };
    return_if!(rc < 0, rc);
    unsafe { close_context(ctx) }
});
export!(unsafe fn bpftime_ctx_destroy(ctx: Ptr) => { unsafe { close_context(ctx) }; });

export!(fn bpftime_attach_ctx_create() -> Ptr => create_context());
export!(unsafe fn bpftime_ctx_run(ctx: Ptr, action: i32, fd: i32) -> i32 => unsafe { ctx_run(ctx, action, fd) });
export!(unsafe fn bpftime_maps_create(fd: i32, name: Name, attr: MapAttr) -> i32 => {
    let name = unsafe { name_bytes(name) };
    return_if!(name.len() >= 40, -sys::ENAMETOOLONG);
    Init::Map(name, attr).install(fd)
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
    use crate::prog::helpers::algorithms::EFAULT;
    use crate::prog::iter::*;
    use crate::sys::{self, task::tls, EINVAL};
    use core::ptr::null_mut;

    #[test]
    fn iter_helpers_require_the_active_record() {
        unsafe {
            let write = |seq, data, len| seq_write(seq, data, len, 0, 0);
            let t = tls();
            assert!(!t.is_null());
            let mut task = crate::TaskStruct {
                pid: sys::helpers::getpid() as u32,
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
