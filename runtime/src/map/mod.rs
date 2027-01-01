// SPDX-License-Identifier: MIT
// Raw spans into shared storage or caller-provided (possibly unaligned) buffers.
pub(crate) type Data = *mut u8;
pub(crate) type Key = *const u8;
pub(crate) mod array;
pub(crate) mod dispatch;
#[cfg(test)]
pub(crate) use crate::shm::perf;
pub(crate) use crate::shm::{hash, ring as ringbuf};

pub use dispatch::*;
pub(crate) use dispatch::{map_apply as apply, map_lookup as lookup};
pub(crate) use hash::StackTraceMap;

#[derive(Clone, Copy)]
pub struct MapRef<'a> {
    pub fd: i32,
    pub ty: i32,
    pub storage: &'a [core::sync::atomic::AtomicU8],
}
pub type Alloc<'a> = dyn FnMut(usize) -> Option<&'a mut [u8]> + 'a;
pub type MapResult<'a> = Result<&'a [core::sync::atomic::AtomicU8], i64>;
/// Element operation routed to a `MapBackend`.
pub enum MapOp<'a> {
    Lookup,
    Update(Option<&'a [u8]>, u64),
    Delete,
    NextKey(&'a mut [u8]),
}
/// Safe backend interface for built-in device, kernel-shared, and external maps.
/// Backends own their slab payload layout and stay installed through context teardown.
pub trait MapBackend: Sync {
    fn create<'a>(&self, _fd: i32, _attr: &MapAttr, _alloc: &mut Alloc<'a>) -> i32 {
        0
    }
    fn destroy(&self, _map: MapRef<'_>) {}
    fn access<'a>(&self, _map: MapRef<'a>, _key: Option<&[u8]>, _op: MapOp<'_>) -> MapResult<'a> {
        Err(-crate::sys::EOPNOTSUPP)
    }
    fn sizes(&self, _map: MapRef<'_>, key: u32, value: u32) -> (usize, usize) {
        (key as usize, value as usize)
    }
    fn before_unmap(&self) {}
    fn output(&self, _storage: &[core::sync::atomic::AtomicU8], _data: &[u8]) -> i32 {
        -crate::sys::ENOTSUP as i32
    }
    fn poll_ringbuf(&self, _id: i32, _emit: &mut dyn FnMut(&[u8])) -> i32 {
        -crate::sys::ENOTSUP as i32
    }
    fn run_prog(&self, _fd: i32, _ctx: &[u8]) -> Result<u64, i32> {
        Err(-crate::sys::ENOTSUP as i32)
    }
    fn prog_id(&self, _fd: i32) -> Result<i32, i64> {
        Err(-i64::from(crate::sys::EBADF))
    }
    fn prog_fd(&self, _id: u32) -> i64 {
        -i64::from(crate::sys::EBADF)
    }
    fn after_fork(&self) {}
}

#[cfg(all(test, target_os = "linux"))]
#[path = "../tests/maps.rs"]
mod tests;

record! { MapAttr {
    ty: i32, key_size: u32, value_size: u32, max_ents: u32, flags: u64, ifindex: u32,
    btf_vmlinux_value_type_id: u32, btf_id: u32, btf_key_type_id: u32, btf_value_type_id: u32,
    map_extra: u64, kernel_bpf_map_id: u32, gpu_thread_count: u64,
}, Clone, Copy, Default }
record! { MapPlan {
    ty: i32, id: i32, key: u32, size: u32, entries: u32, flags: u64, bytes: usize,
    backend: i32, ncpu: u32, slots: u32, lru: bool, hashes: u8,
}, Default, Clone, Copy }
