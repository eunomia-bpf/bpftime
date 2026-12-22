// SPDX-License-Identifier: MIT
//! Convert native arguments at the public boundary.
use crate::*;
#[export_name = "bpftime_rs_config_defaults"]
pub unsafe extern "C" fn bpftime_rs_config_defaults(vm: Name, log: Name) -> RuntimeConfig {
    config::defaults(name_bytes(vm), name_bytes(log))
}
#[export_name = "bpftime_rs_map_is_gpu"]
pub extern "C" fn bpftime_rs_map_is_gpu(t: i32) -> bool {
    dispatch::is_gpu(t)
}
#[export_name = "bpftime_rs_hash_hash"]
pub unsafe extern "C" fn bpftime_rs_hash_hash(key: *const u8, key_size: usize) -> u64 {
    hash::hash(key_size, |n| hash::read(key, n))
}
#[export_name = "bpftime_rs_hash_next_prime"]
pub extern "C" fn bpftime_rs_hash_next_prime(n: usize) -> usize {
    hash::next_prime(n)
}
#[export_name = "bpftime_map_lookup_elem"]
pub unsafe extern "C" fn bpftime_map_lookup_elem(fd: i32, k: *const u8) -> *const u8 {
    map::lookup(fd, k, true)
}
#[export_name = "bpftime_map_update_elem"]
pub unsafe extern "C" fn bpftime_map_update_elem(
    fd: i32,
    k: *const u8,
    v: *const u8,
    flags: u64,
) -> i64 {
    map::update(fd, k, v, flags, true)
}
#[export_name = "bpftime_rs_shm_remove"]
pub unsafe extern "C" fn bpftime_rs_shm_remove(name: Name) -> bool {
    shm::unlink(name_bytes(name))
}
#[export_name = "bpftime_rs_shm_status"]
pub unsafe extern "C" fn bpftime_rs_shm_status(name: Name) -> i32 {
    shm::status(name_bytes(name))
}

#[export_name = "bpftime_initialize_global_shm"]
pub unsafe extern "C" fn bpftime_initialize_global_shm(mode: i32) {
    let _ = initialize(mode);
}

#[export_name = "bpftime_destroy_global_shm"]
pub unsafe extern "C" fn bpftime_destroy_global_shm() {
    detach();
}

#[export_name = "bpftime_shm_lock_acquire"]
pub unsafe extern "C" fn bpftime_shm_lock_acquire(m: *const ShmLock, blocking: bool) -> i32 {
    (*m).acquire(blocking)
        .map(core::mem::forget)
        .err()
        .unwrap_or(0)
}

#[export_name = "bpftime_shm_lock_release"]
pub unsafe extern "C" fn bpftime_shm_lock_release(m: *const ShmLock) {
    (*m).release()
}

#[export_name = "bpftime_link_create"]
pub unsafe extern "C" fn create_link(fd: i32, args: *mut c_void) -> i32 {
    return_if!(args.is_null(), -EINVAL as i32);
    let [prog, target, ty] = args.cast::<[i32; 3]>().read_unaligned();
    let cookie = (ty == 41).then(|| args.cast::<u64>().add(2).read_unaligned());
    handler::create_link(fd, prog, target, cookie)
}
