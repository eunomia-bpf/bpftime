// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
// A sweep owns this cursor and both buffers until the last invocation returns.
// The 8 MiB limit is local policy. Reserve one extra byte for formatting.
pub const CAP: usize = 8 << 20;
#[repr(C)]
pub struct Seq {
    pub out: crate::map::Data,
    pub used: usize,
    pub task: *mut crate::TaskStruct,
    pub tid: i32,
}

use super::adapters::{clear_fault, snprintf, valid_args};
use super::valid_buffer;
use crate::sys::{self, os::probe_copy, task::tls, EFAULT, EINVAL, ENOSPC};
use crate::{
    bpftime_publish_prog, destroy_program, iter_prepare, pid_slots, rs_exec, PerfSample, Program,
};
use core::ptr::{null, null_mut};
use core::{ffi::CStr, sync::atomic::Ordering::Acquire};
pub(crate) const EOVERFLOW: i64 = 75;

fn swap_iter(next: (*const PerfSample, *mut u8)) -> Option<(*const PerfSample, *mut u8)> {
    let t = unsafe { tls().as_mut() }?;
    let prev = (t.sample, t.iter);
    (t.sample, t.iter) = next;
    Some(prev)
}

fn with_seq(f: impl FnOnce(&mut Seq) -> i64) -> i64 {
    // SAFETY: `tls().iter` points to the active sweep's stack-local `Seq` on this thread.
    let s = unsafe { tls().as_ref().and_then(|t| t.iter.cast::<Seq>().as_mut()) };
    s.map_or(-sys::EOPNOTSUPP, f)
}

fn copy_in(tid: i32, dst: usize, src: usize, n: usize) -> i64 {
    unsafe { probe_copy(tid, dst, src, n, false) }
}

// The sweep owns the cursor. Only advance it after a complete transfer.
fn append(seq: u64, write: impl FnOnce(usize, usize) -> i64) -> i64 {
    with_seq(|s| {
        return_if!(seq != core::ptr::from_mut(s) as u64, -EINVAL);
        let remaining = CAP.saturating_sub(s.used);
        let n = write(s.out.wrapping_add(s.used) as usize, remaining);
        return_if!(n <= 0, n);
        return_if!(n as usize > remaining, -EOVERFLOW);
        s.used += n as usize;
        0
    })
}

// The kernel checks the source even for unchecked builds.
pub(crate) extern "C" fn seq_write(seq: u64, data: u64, len: u64, _: u64, _: u64) -> u64 {
    append(seq, |dst, remaining| {
        return_if!(len == 0, 0);
        return_if!(len as usize > remaining, -EOVERFLOW);
        return_if!(!valid_buffer(data, len), -EINVAL);
        let rc = copy_in(0, dst, data as usize, len as usize);
        return_if!(rc != 0, rc);
        len as i64
    }) as u64
}

pub(crate) extern "C" fn seq_printf(seq: u64, fmt: u64, size: u64, data: u64, len: u64) -> i64 {
    append(seq, |out, remaining| {
        let bad = size == 0 || !valid_buffer(fmt, size) || !valid_args(len);
        return_if!(bad, -EINVAL);
        let mut args = [0u64; 12];
        let words = args.as_mut_ptr() as usize;
        let read = |d, s, n| copy_in(0, d, s as usize, n as usize);
        return_if!(len != 0 && read(words, data, len) != 0, -EFAULT);
        let run = |buf: &mut [u8]| {
            let dst = buf.as_mut_ptr() as usize;
            return_if!(read(dst, fmt, buf.len() as u64) != 0, -EFAULT);
            return_if!(buf.last() != Some(&0), -EINVAL);
            let (cap, p) = (remaining as u64 + 1, buf.as_ptr() as u64);
            let n = unsafe { snprintf(out as u64, cap, p, words as u64, len) } as i64;
            n - i64::from(n > 0)
        };
        let mut short = [0u8; 1024];
        match short.get_mut(..size as usize) {
            Some(buf) => run(buf),
            None => status!(bpftime_attach_common::memfd::with_anon(size as usize, run)),
        }
    })
}

fn task_copy_tid(dst: usize, n: u32, task: usize, flags: u64) -> i64 {
    with_seq(|s| {
        return_if!(flags != 0 || task == 0 || task != s.task as usize, -EINVAL);
        return_if!(!valid_buffer(dst as u64, n as u64), -EINVAL);
        let pid = unsafe { (*s.task).pid };
        return_if!(s.tid <= 0 || pid != s.tid as u32, -EINVAL);
        s.tid as i64
    })
}

pub(crate) unsafe extern "C" fn copy_from_user_task(
    dst: usize,
    n: u32,
    src: usize,
    task: usize,
    flags: u64,
) -> i64 {
    let tid = task_copy_tid(dst, n, task, flags);
    return_if!(tid < 0, tid);
    return_if!(n == 0 || copy_in(tid as i32, dst, src, n as usize) == 0, 0);
    unsafe { clear_fault(dst, n as usize, true) }
}

pub fn publish_prog(fd: i32, code: &[u8], name: &CStr) -> i32 {
    let (p, n, s) = (code.as_ptr(), code.len() / 8, name.as_ptr());
    unsafe { bpftime_publish_prog(fd, p, n, s, 26, null(), 0) }
}

pub fn visit_clients(mut f: impl FnMut(i32)) -> bool {
    let slots = some_or_return!(unsafe { pid_slots(false) }, false);
    let mut seen = false;
    for p in slots.iter().map(|s| s.load(Acquire)).filter(|&p| p > 0) {
        (seen, ()) = (true, f(p));
    }
    seen
}

pub struct IterProg(Program);
impl Drop for IterProg {
    fn drop(&mut self) {
        unsafe { destroy_program(self.0.cast()) };
    }
}
impl IterProg {
    pub fn prepare(fd: i32, name: &CStr, code: &[u8]) -> Result<Self, i32> {
        iter_prepare(fd, name, code).map(Self)
    }
    pub fn exec(
        &self,
        ids: (u64, u64),
        out: &mut [u8],
        used: &mut usize,
        tid: i32,
        task: Option<&mut crate::TaskStruct>,
    ) -> i32 {
        return_if!(out.len() < CAP + 8 || *used > CAP, -22);
        return_if!(self.0.is_null(), crate::INVALID);
        #[repr(C)]
        struct Meta(*mut Seq, u64, u64);
        let tp = task.map_or(null_mut(), core::ptr::from_mut);
        let mut seq = Seq {
            out: out.as_mut_ptr(),
            used: *used,
            task: tp,
            tid,
        };
        let mut meta = Meta(&raw mut seq, ids.0, ids.1);
        let mut ctx: [*mut u8; 2] = [(&raw mut meta).cast(), tp.cast()];
        let saved = some_or_return!(swap_iter((null(), (&raw mut seq).cast())), -ENOSPC as i32);
        let p = ctx.as_mut_ptr().cast();
        // SAFETY: `self.0` is non-null and owned by `Self`; `seq`/`meta`/`ctx` outlive `rs_exec`.
        let rc = unsafe { rs_exec(&*self.0, p, 16, &mut 0, false, null_mut()) };
        swap_iter(saved);
        *used = seq.used;
        rc
    }
}
