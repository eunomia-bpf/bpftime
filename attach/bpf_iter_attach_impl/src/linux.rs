// SPDX-License-Identifier: MIT
use bpftime_attach_common::linux;
use bpftime_perf_event::os::*;
use bpftime_runtime::return_if;
use bpftime_runtime::{
    bpftime_progs_create, iter_exec, iter_prepare, iter_release, pid_slots, ProgState, Seq, CAP,
};
use core::{
    ffi::{c_char, CStr},
    ptr::null_mut,
    sync::atomic::{AtomicU64, Ordering::*},
};
mod check;
mod registry;
mod task;
#[cfg(test)]
mod tests;
use bpftime_runtime::{btf::ITER_TASK, TaskStruct};
use core::mem::offset_of;
use registry::{Lease, PROGRAM};
type Ptr = *mut u8;
use bpftime_attach_common::linux::{MappedRegion, OwnedFd};
#[allow(unsafe_code)]
fn from_caller(src: u64, dst: &mut [u8]) -> Result<(), i32> {
    let pid = unsafe { linux!(39, 172, 0, 0, 0, 0, 0, 0) } as i32;
    if dst.is_empty() || copy(pid, src, dst) {
        Ok(())
    } else {
        Err(-14)
    }
}

/// # Safety
/// The server owns the reserved descriptor and keeps the runtime session live.
#[allow(unsafe_code)]
pub unsafe fn load(fd: i32, btf: u32, code: u64, count: u32, name: &CStr) -> i32 {
    unsafe { prepare(fd, btf, code, count as usize, name) }.unwrap_or_else(|e| e)
}

#[allow(unsafe_code)]
unsafe fn prepare(fd: i32, btf: u32, code: u64, n: usize, name: &CStr) -> Result<i32, i32> {
    return_if!(btf != ITER_TASK, Err(-38));
    return_if!(n == 0 || n > 1 << 20, Err(-22));
    // Validate the exact private bytes handed to the VM, never the caller's
    // mutable mapping. The second half holds temporary control-flow states.
    let memory = MappedRegion::writable(n * 16)?;
    // The mapping is page-aligned and zero-filled. The slices are disjoint.
    let bytes = unsafe { core::slice::from_raw_parts_mut(memory.as_ptr(), n * 8) };
    from_caller(code, bytes)?;
    let states = unsafe { core::slice::from_raw_parts_mut(memory.as_ptr().add(n * 8).cast(), n) };
    return_if!(!check::loads(bytes, states), Err(-95));
    let p = unsafe { iter_prepare(fd, name, bytes) }?;
    let Some(owner) = Lease::new(p) else {
        unsafe { iter_release(p) };
        return Err(-28);
    };
    let id = unsafe { bpftime_progs_create(fd, memory.as_ptr(), n, name.as_ptr(), 26) };
    if id >= 0 {
        owner.publish(id, PROGRAM)
    }
    Ok(id)
}

pub use registry::close;

fn selector(ptr: u64, len: u32) -> Result<i32, i32> {
    return_if!(ptr == 0 && len != 0, Err(-14));
    return_if!((ptr != 0 && len == 0) || !len.is_multiple_of(4), Err(-22));
    let mut info = [[0u8; 4]; 4];
    from_caller(
        ptr,
        info.as_flattened_mut().get_mut(..len as usize).ok_or(-14)?,
    )?;
    let [tid, pid, pidfd, pad] = info.map(u32::from_ne_bytes);
    if pad != 0
        || [tid, pid, pidfd].iter().filter(|&&v| v != 0).count() > 1
        || tid > i32::MAX as u32
        || pid > i32::MAX as u32
    {
        return Err(-22);
    }
    if pidfd != 0 {
        task::pidfd(pidfd)
    } else {
        Ok(pid as i32 - tid as i32)
    }
}

// The server owns the reserved descriptor and keeps the runtime session live.
pub fn link(fd: i32, prog: i32, ptr: u64, len: u32) -> i32 {
    let Some((owner, PROGRAM)) = Lease::get(prog) else {
        return -38;
    };
    match selector(ptr, len) {
        Ok(target) => {
            owner.publish(fd, target);
            fd
        }
        Err(e) => e,
    }
}

#[repr(C)]
struct Meta {
    seq: *mut Seq,
    session: u64,
    number: u64,
}
#[repr(C)]
struct Context {
    meta: *mut Meta,
    task: Ptr,
}

#[allow(unsafe_code)]
unsafe fn sweep(owner: &Lease, target: i32) -> Result<i32, i32> {
    static SESSION: AtomicU64 = AtomicU64::new(1);
    let p = owner.program();
    let buf = MappedRegion::writable(CAP + 8)?;
    let mut seq = Seq {
        out: buf.as_ptr(),
        used: 0,
        task: null_mut(),
        tid: 0,
    };
    let mut meta = Meta {
        seq: null_mut(),
        session: SESSION.fetch_add(1, Relaxed),
        number: 0,
    };
    let mut rc = 0;
    let mut run = |pid, tid| {
        return_if!(rc < 0);
        let mut task = if tid > 0 {
            task::snapshot(pid, tid)
        } else {
            None
        };
        return_if!(tid > 0 && task.is_none());
        let task_ptr = task.as_mut().map_or(null_mut(), core::ptr::from_mut);
        seq.tid = tid;
        seq.task = task_ptr;
        // Refresh both pointers after updating the cursor for this record.
        let cursor = &raw mut seq;
        meta.seq = cursor;
        let mut ctx = Context {
            meta: &raw mut meta,
            task: task_ptr.cast(),
        };
        rc = unsafe { iter_exec(p, (&raw mut ctx).cast(), cursor) };
        meta.number += 1;
    };
    unsafe { task::visit(target, &mut run) };
    run(0, 0); // EOF, including empty selections.
    return_if!(rc < 0, Err(rc));
    // A fresh anonymous descriptor starts at offset zero. Positional writes
    // leave it there, ready for read(2), even on a partial write.
    let fd = unsafe { linux!(319, 279, c"iter/task".as_ptr(), 1, 0, 0, 0, 0) } as i32;
    let file = unsafe { OwnedFd::from_raw(fd) }.ok_or(fd)?;
    let mut done = 0;
    while done < seq.used {
        let src = buf.as_ptr().wrapping_add(done);
        let n = unsafe { linux!(18, 68, fd, src, seq.used - done, done, 0, 0) };
        if n == -4 {
            continue;
        }
        return_if!(n <= 0, Err(if n == 0 { -5 } else { n as i32 }));
        done += n as usize;
    }
    Ok(file.into_raw())
}

/// # Safety
/// The runtime session must remain mapped throughout the sweep.
#[allow(unsafe_code)]
pub unsafe fn create(fd: i32, flags: u32) -> i32 {
    match Lease::get(fd) {
        None | Some((_, PROGRAM)) => -38,
        Some(_) if flags != 0 => -22,
        Some((owner, target)) => unsafe { sweep(&owner, target) }.unwrap_or_else(|e| e),
    }
}
