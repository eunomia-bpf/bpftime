// SPDX-License-Identifier: MIT
//! Runtime records have the same layout in both archives. Only opaque
//! pointers cross the boundary for storage owned by other components.
use super::*;

unsafe extern "C" {
    pub fn bpftime_fd_hooks(
        reserve: Option<unsafe extern "C" fn(i32) -> i32>,
        release: Option<unsafe extern "C" fn(i32)>,
        epoll: extern "C" fn(i32) -> i32,
    );
    pub fn bpftime_close(fd: i32);
    pub fn bpftime_is_map_referenced_by_prog(fd: i32) -> i32;
    pub fn bpftime_is_prog_fd(fd: i32) -> i32;
    pub fn bpftime_is_map_fd(fd: i32) -> i32;
    pub fn bpftime_is_perf_event_fd(fd: i32) -> i32;
    pub fn bpftime_is_software_perf_event(fd: i32) -> i32;
    pub fn bpftime_maps_create(fd: i32, name: Name, attr: MapAttr) -> i32;
    pub fn bpftime_unpublish(fd: i32);
    pub fn bpftime_map_dup3(
        fd: i32,
        to: i32,
        flags: i32,
        dup: unsafe extern "C" fn(i32, i32, i32, Ptr) -> i32,
    ) -> i32;
    pub fn bpftime_maps_dup(fd: i32, to: i32) -> i32;
    pub fn bpftime_map_get_info(fd: i32, a: *mut MapAttr, name: *mut Name, ty: *mut i32) -> i32;
    pub fn bpftime_map_refs(fd: i32) -> u32;
    pub fn bpftime_map_value_size_from_syscall(fd: i32) -> u32;
    pub fn bpftime_map_lookup(fd: i32, key: Ptr, err: *mut i32) -> Ptr;
    pub fn bpftime_map_lookup_elem_with_origin(fd: i32, key: Ptr, sys: bool) -> Ptr;
    pub fn bpftime_map_apply(fd: i32, op: u32, k: Ptr, v: Ptr, flags: u64, sys: bool) -> i64;
    pub fn bpftime_map_get_next_key(fd: i32, key: Ptr, next: Ptr) -> i32;
    pub fn bpftime_map_lookup_and_delete_elem(fd: i32, key: Ptr, value: Ptr) -> i64;
    pub fn bpftime_map_update_elem(fd: i32, key: Ptr, value: Ptr, flags: u64) -> i64;
    pub fn bpftime_map_delete_elem(fd: i32, key: Ptr) -> i64;
    pub fn bpftime_translate_shared_map_type_to_kernel_map_type(ty: i32) -> i32;
    pub fn bpftime_get_current_pid_tgid(a: u64, b: u64, c: u64, d: u64, e: u64) -> u64;
    pub fn bpftime_get_current_task(a: u64, b: u64, c: u64, d: u64, e: u64) -> u64;
    pub fn bpftime_probe_read(dst: usize, n: isize, src: usize, d: u64, e: u64) -> i64;
    pub fn bpftime_progs_create(fd: i32, code: Ptr, n: usize, name: Name, ty: i32) -> i32;
    pub fn bpftime_link_create(fd: i32, args: Ptr) -> i32;
    pub fn bpftime_rs_attach_link(
        fd: i32,
        target: i32,
        prog: i32,
        cookie: *const u64,
        pid: i32,
    ) -> i32;
    pub fn bpftime_log_level(console: bool) -> i32;
    pub fn bpftime_config() -> *mut RuntimeConfig;
    pub fn bpftime_rs_config_from_env(cfg: *mut RuntimeConfig);
    pub fn bpftime_handler_data(fd: i32, kind: i32) -> Ptr;
    pub fn bpftime_rs_prog_init(p: *mut ProgState, vm: Name);
    pub fn bpftime_rs_prog_unload(p: *mut ProgState, destroy: bool) -> i32;
    pub fn bpftime_load_program(p: *mut ProgState) -> i32;
    pub fn bpftime_rs_exec(
        p: *const ProgState,
        mem: Ptr,
        n: usize,
        out: *mut u64,
        signal: bool,
        link: Ptr,
    ) -> i32;
    pub fn bpftime_enter_bpf_exec(prefer_async: bool) -> bool;
    pub fn bpftime_leave_bpf_exec();
    pub fn bpftime_tls_state() -> *mut HelperTls;
    pub fn bpftime_rs_drop_targets(head: *const u8);
    pub fn bpftime_in_shm(addr: Ptr) -> bool;
    pub fn bpftime_is_array_map(fd: i32) -> i32;
    pub fn bpftime_get_array_map_raw_data(fd: i32) -> Ptr;
    pub fn bpftime_get_ringbuf_consumer_page(fd: i32) -> Ptr;
    pub fn bpftime_get_ringbuf_producer_page(fd: i32) -> Ptr;
    pub fn bpftime_get_software_perf_event_raw_buffer(fd: i32, len: usize, err: *mut i32) -> Ptr;
    pub fn bpftime_uprobe_create(
        fd: i32,
        pid: i32,
        name: Name,
        offset: u64,
        ret: bool,
        ref_ctr: usize,
    ) -> i32;
    pub fn bpftime_kprobe_create(fd: i32, name: Name, addr: u64, ret: bool, ref_ctr: usize) -> i32;
    pub fn bpftime_tracepoint_create(fd: i32, pid: i32, id: i32) -> i32;
    pub fn bpftime_add_ureplace_or_override(
        fd: i32,
        pid: i32,
        name: Name,
        offset: u64,
        replace: bool,
    ) -> i32;
    #[cfg(feature = "rocm")]
    pub fn bpftime_rocm_attach_create(fd: i32, name: Name, ret: bool) -> i32;
    pub fn bpftime_add_software_perf_event_at(fd: i32, cpu: i32, sample: i32, config: i64) -> i32;
    pub fn bpftime_configure_software_perf_event(
        fd: i32,
        rate: u64,
        freq: bool,
        pid: i32,
        enabled: bool,
    ) -> i32;
    pub fn bpftime_perf_event_enable(fd: i32) -> i32;
    pub fn bpftime_perf_event_disable(fd: i32) -> i32;
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
unsafe extern "C" {
    pub fn bpftime_async_ring() -> Ptr;
    pub fn bpftime_attach_ctx_create() -> Ptr;
    pub fn bpftime_ctx_destroy(ctx: Ptr);
    pub fn bpftime_perf_event_new() -> Ptr;
    pub fn bpftime_perf_event_drop(s: Ptr);
    pub fn bpftime_perf_event_poll(s: Ptr, ctx: Ptr, only_async: bool) -> usize;
}
