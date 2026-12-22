// SPDX-License-Identifier: MIT
use bpftime_perf_event::{os::*, raw};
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
use registry::{Lease, PROGRAM};
use task::Layout;
type Ptr = *mut u8;
#[forbid(unsafe_code)]
fn nr(x86: i64, arm: i64) -> i64 {
    if cfg!(target_arch = "x86_64") {
        x86
    } else {
        arm
    }
}

struct Buffer(Ptr, usize);
impl Buffer {
    fn new(n: usize) -> Result<Self, i32> {
        let p = map(n, -1);
        if p <= 0 {
            Err(-12)
        } else {
            Ok(Self(p as Ptr, n))
        }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            raw(nr(11, 215), self.0 as i64, self.1 as i64, 0, 0, 0, 0);
        }
    }
}

fn from_caller(src: u64, dst: &mut [u8]) -> Result<(), i32> {
    let pid = unsafe { raw(nr(39, 172), 0, 0, 0, 0, 0, 0) } as i32;
    if dst.is_empty() || copy(pid, src, dst) {
        Ok(())
    } else {
        Err(-14)
    }
}

/// # Safety
/// The server owns the reserved descriptor and keeps the runtime session live.
pub unsafe fn load(fd: i32, btf: u32, code: u64, count: u32, name: &CStr) -> i32 {
    let layout = match Layout::resolve(btf) {
        Ok(l) => l,
        Err(e) => return e,
    };
    let n = count as usize;
    if n == 0 || n > 1 << 20 {
        return -22;
    }
    // Validate the exact private bytes handed to the VM, never the caller's
    // mutable mapping. The second half holds temporary control-flow states.
    let memory = match Buffer::new(n * 16) {
        Ok(b) => b,
        Err(e) => return e,
    };
    // Private anonymous mmap is zero-filled, including the u64 state table.
    let bytes = core::slice::from_raw_parts_mut(memory.0, n * 8);
    if let Err(e) = from_caller(code, bytes) {
        return e;
    }
    if !check::loads(
        bytes,
        core::slice::from_raw_parts_mut(memory.0.add(n * 8).cast(), n),
        &layout,
    ) {
        return -95;
    }
    let p = match iter_prepare(fd, name, bytes) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let Some(owner) = Lease::new(p, layout) else {
        iter_release(p);
        return -28;
    };
    let id = bpftime_progs_create(fd, memory.0, n, name.as_ptr(), 26);
    if id >= 0 {
        owner.publish(id, PROGRAM)
    }
    id
}

pub fn close(fd: i32) {
    registry::close(fd)
}

#[forbid(unsafe_code)]
fn selector(ptr: u64, len: u32) -> Result<i32, i32> {
    if ptr == 0 && len != 0 {
        return Err(-14);
    }
    if (ptr != 0 && len == 0) || !len.is_multiple_of(4) {
        return Err(-22);
    }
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

/// # Safety
/// The server owns the reserved descriptor and keeps the runtime session live.
pub unsafe fn link(fd: i32, prog: i32, ptr: u64, len: u32) -> i32 {
    let Some((owner, PROGRAM)) = Lease::get(prog) else {
        return -38;
    };
    let target = match selector(ptr, len) {
        Ok(v) => v,
        Err(e) => return e,
    };
    owner.publish(fd, target);
    fd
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

unsafe fn sweep(owner: &Lease, target: i32) -> Result<i32, i32> {
    static SESSION: AtomicU64 = AtomicU64::new(1);
    let (p, l) = owner.program();
    if l.size == 0 {
        return Err(-95);
    }
    let buf = Buffer::new(CAP + 8 + l.size)?;
    let task = buf.0.add(CAP + 8);
    let mut seq = Seq {
        out: buf.0,
        used: 0,
        task,
        pid_offset: l.pid,
        tid: 0,
    };
    let cursor = &raw mut seq;
    let mut meta = Meta {
        seq: cursor,
        session: SESSION.fetch_add(1, Relaxed),
        number: 0,
    };
    let mut rc = 0;
    let mut run = |pid, tid| {
        if rc < 0 {
            return;
        }
        // Only borrow our zero-filled private mapping between VM invocations.
        if tid > 0 && !l.snapshot(core::slice::from_raw_parts_mut(task, l.size), pid, tid) {
            return;
        }
        seq.tid = tid;
        seq.task = if tid == 0 { null_mut() } else { task };
        let mut ctx = Context {
            meta: &raw mut meta,
            task: seq.task,
        };
        rc = iter_exec(p, (&raw mut ctx).cast(), cursor);
        meta.number += 1;
    };
    task::visit(target, &mut run);
    run(0, 0); // EOF, including empty selections.
    if rc < 0 {
        return Err(rc);
    }
    // A fresh anonymous descriptor starts at offset zero. Positional writes
    // leave it there, ready for read(2), even on a partial write.
    let fd = raw(nr(319, 279), c"iter/task".as_ptr() as i64, 1, 0, 0, 0, 0);
    if fd < 0 {
        return Err(fd as i32);
    }
    let mut done = 0;
    while done < seq.used {
        let n = raw(
            nr(18, 68),
            fd,
            buf.0.add(done) as i64,
            (seq.used - done) as i64,
            done as i64,
            0,
            0,
        );
        if n == -4 {
            continue;
        }
        if n <= 0 {
            raw(nr(3, 57), fd, 0, 0, 0, 0, 0);
            return Err(if n == 0 { -5 } else { n as i32 });
        }
        done += n as usize;
    }
    Ok(fd as i32)
}

/// # Safety
/// The runtime session must remain mapped throughout the sweep.
pub unsafe fn create(fd: i32, flags: u32) -> i32 {
    match Lease::get(fd) {
        None | Some((_, PROGRAM)) => -38,
        Some(_) if flags != 0 => -22,
        Some((owner, target)) => sweep(&owner, target).unwrap_or_else(|e| e),
    }
}
