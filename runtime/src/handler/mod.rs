// SPDX-License-Identifier: MIT
//! Resolve operations before the ABI boundary touches any shared bytes.
use crate::*;
mod table;
use crate::map::{array::stride, dispatch::*};
use crate::sys::{platform, EINVAL, ENOTSUP, EOPNOTSUPP};
pub use table::*;
#[forbid(unsafe_code)]
impl MapPlan {
    #[inline]
    pub(crate) fn route(&self, op: u32, sys: bool, out: bool) -> Result<i32, i64> {
        let rc = check_op(op, self.ty, self.backend, self.flags, sys, out);
        return_if!(rc != 0, Err(rc as i64));
        Ok(match self.backend {
            // Preserve the concrete lookup path for hash variants. All
            // mutations use the same striped table.
            HASH if op == 0 && self.ty == HASH_OF_MAPS => HASH_OF_MAPS,
            HASH if op == 0 && !sys && self.slots != 0 => PERCPU_HASH,
            ARRAY if op == 4 && self.non_linux_libbpf && self.ty == PROG_ARRAY => self.ty,
            QUEUE if matches!(op, 2 | 4) => return Err(-EINVAL),
            BLOOM_FILTER if !matches!(op, 1 | 5 | 6) => return Err(-EOPNOTSUPP),
            STACK_TRACE if op == 1 => return Err(-ENOTSUP),
            backend => backend,
        })
    }
    // Private vCPU slots never cross the syscall boundary.
    #[inline(always)]
    pub(crate) fn hash_slice(
        &self,
        op: u32,
        sys: bool,
        flags: u64,
    ) -> Result<(u64, usize, usize), i64> {
        return_if!(op != 1, Ok((0, 0, self.ncpu as usize * stride(self.size))));
        let f = if self.slots == 0 {
            flags
        } else {
            flags as u32 as u64
        };
        return_if!(f > 2, Err(-EINVAL));
        return_if!(self.slots == 0, Ok((f, 0, self.size as usize)));
        let width = stride(self.size);
        return_if!(sys, Ok((f, 0, self.ncpu as usize * width)));
        let cpu = platform::my_sched_getcpu() as u32;
        return_if!(cpu >= self.slots, Err(-EINVAL));
        Ok((f, cpu as usize * width, self.size as usize))
    }
}
type Reserve = fn(i32) -> i32;
type ReleaseFd = fn(i32);

// The native variant is constructed once, after validation and fd reservation.
#[derive(Default)]
pub(crate) struct HandlerInit {
    pub(crate) kind: i32,
    pub(crate) ty: i32,
    pub(crate) id: i32,
    pub(crate) slot: i32,
    pub(crate) name: Name,
    pub(crate) payload: *const u8,
    pub(crate) object: *const u8,
    pub(crate) object_len: usize,
    pub(crate) value: u64,
    pub(crate) has_cookie: bool,
    pub(crate) aux: usize,
}
impl HandlerInit {
    pub(crate) fn new(kind: i32) -> Self {
        Self {
            kind,
            slot: -1,
            ..Self::default()
        }
    }
    fn link(ty: i32, id: i32, slot: i32, cookie: Option<u64>) -> Self {
        Self {
            ty,
            id,
            slot,
            value: cookie.unwrap_or_default(),
            has_cookie: cookie.is_some(),
            ..Self::new(2)
        }
    }
    pub(crate) fn alias(id: i32, slot: i32) -> Self {
        Self {
            id,
            slot,
            ..Self::new(1)
        }
    }
    pub(crate) unsafe fn install(self, fd: i32) -> i32 {
        return_if!(segment::header().is_none(), -sys::ENOENT as i32);
        let slot = if fd < 0 { handler::reserve_fd() } else { fd };
        return_if!(slot < 0, slot);
        let rc = install(slot, &self);
        if rc < 0 && fd < 0 {
            handler::release_fd(slot);
        }
        rc
    }
}
#[export_name = "bpftime_progs_create"]
pub unsafe extern "C" fn create_program(
    fd: i32,
    code: *const u8,
    n: usize,
    name: Name,
    ty: i32,
) -> i32 {
    handler::publish(fd, code, n, name, ty, core::ptr::null(), 0)
}
pub unsafe extern "C" fn publish(
    fd: i32,
    code: *const u8,
    n: usize,
    name: Name,
    ty: i32,
    object: *const u8,
    object_len: usize,
) -> i32 {
    return_if!(
        n == 0 || prog::instruction_bytes(code, n).is_none(),
        -EINVAL as i32
    );
    return_if!(name_bytes(name).len() >= 40, -sys::ENAMETOOLONG);
    HandlerInit {
        ty,
        payload: code,
        object,
        object_len,
        aux: n,
        name,
        ..HandlerInit::new(3)
    }
    .install(fd)
}
pub fn create_link(fd: i32, prog: i32, target: i32, cookie: Option<u64>) -> i32 {
    // Non-perf targets can be ifindices.
    return_if!(
        !is_program(prog) || (cookie.is_some() && !is_perf_event(target)),
        -sys::EBADF
    );
    unsafe { HandlerInit::link(prog, target, 0, cookie).install(fd) }
}
pub fn attach_link(fd: i32, perf: i32, prog: i32, cookie: Option<u64>, owner: i32) -> i32 {
    return_if!(
        !is_program(prog) || !is_perf_event(perf),
        -sys::ENOENT as i32
    );
    unsafe { HandlerInit::link(prog, perf, owner, cookie).install(fd) }
}
#[export_name = "bpftime_attach_perf_to_bpf"]
pub unsafe extern "C" fn attach_perf_to_bpf(perf: i32, prog: i32) -> i32 {
    handler::attach_link(-1, perf, prog, None, 0)
}
unsafe fn event(
    fd: i32,
    (ty, id): (i32, i32),
    name: Name,
    value: u64,
    aux: usize,
    custom: bool,
) -> i32 {
    let init = HandlerInit {
        ty,
        id,
        name,
        value,
        aux,
        ..HandlerInit::new(if custom { 5 } else { 4 })
    };
    shm::perf::create(
        ty,
        custom,
        name_bytes(name).len(),
        value,
        || spill(name, -1),
        |slot| HandlerInit { slot, ..init }.install(fd),
        |idx| {
            spill(null_mut(), idx);
        },
    )
}
pub unsafe fn probe(fd: i32, pid: i32, name: Name, value: u64, ty: i32, aux: usize) -> i32 {
    let rc = event(fd, (ty, pid), name, value, aux, false);
    return_if!(rc < 0 || !matches!(ty, 6 | 7), rc);
    if let Some(ring) = LOG_RING.load(Acquire).as_ref() {
        log_named(
            ring,
            2,
            c"Created uprobe/uretprobe perf event handler, module name %s, offset %llx",
            name_bytes(name),
            value,
        );
    }
    rc
}
#[export_name = "bpftime_uprobe_create"]
pub unsafe extern "C" fn uprobe_create(
    fd: i32,
    pid: i32,
    name: Name,
    value: u64,
    ret: bool,
    aux: usize,
) -> i32 {
    handler::probe(fd, pid, name, value, 6 + ret as i32, aux)
}
#[cfg_attr(native_tests, export_name = "bpftime_kprobe_create")]
pub unsafe extern "C" fn kprobe_create(
    fd: i32,
    name: Name,
    value: u64,
    ret: bool,
    aux: usize,
) -> i32 {
    handler::probe(fd, 0, name, value, 8 + ret as i32, aux)
}
#[export_name = "bpftime_add_custom_perf_event"]
pub unsafe extern "C" fn add_custom_perf_event(ty: i32, name: Name) -> i32 {
    event(-1, (ty, 0), name, 0, 0, true)
}
pub unsafe fn rocm_attach_create(fd: i32, name: Name, ret: bool) -> i32 {
    let mut buf = [0u8; 2048];
    let prefix: &[u8] = if ret { b"rocm:exit:" } else { b"rocm:entry:" };
    let name = name_bytes(name);
    return_if!(name.len() >= buf.len() - prefix.len(), -sys::ENAMETOOLONG);
    for (out, &b) in buf.iter_mut().zip(prefix.iter().chain(name)) {
        *out = b;
    }
    event(fd, (1018, 0), buf.as_ptr().cast(), 0, 0, true)
}
pub fn tracepoint_create(fd: i32, pid: i32, id: i32) -> i32 {
    unsafe { event(fd, (2, pid), null_mut(), id as u64, 0, false) }
}
pub unsafe fn software_event(fd: i32, cpu: i32, sample: i32, config: i64) -> i32 {
    event(
        fd,
        (1, cpu),
        null_mut(),
        config as u64,
        sample as usize,
        false,
    )
}
pub fn is_map(fd: i32) -> bool {
    contains(fd, 1)
}
pub fn is_program(fd: i32) -> bool {
    contains(fd, 3)
}
pub fn is_perf_event(fd: i32) -> bool {
    contains(fd, 4)
}
pub unsafe fn set_event_enabled(fd: i32, value: bool) -> i32 {
    let h = some_or_return!(get(fd, 4), -sys::ENOENT as i32);
    perf_set_enabled((&raw const h.enabled).cast_mut(), value)
}
