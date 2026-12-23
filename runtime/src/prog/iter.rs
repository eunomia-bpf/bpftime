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

use super::{
    adapters::format_output,
    helpers::{algorithms::EFAULT, valid_buffer},
};
use crate::{
    destroy_program, local, null_mut, rs_exec,
    sys::{self, helpers::probe_copy, task::tls, EINVAL},
    Program, Ptr,
};
pub(crate) const EOVERFLOW: i64 = 75;

fn active_seq(seq: Option<u64>) -> Result<*mut Seq, i64> {
    let p = unsafe { tls().as_ref() }.ok_or(-sys::EOPNOTSUPP)?.iter;
    return_if!(p.is_null(), Err(-sys::EOPNOTSUPP));
    return_if!(seq.is_some_and(|addr| addr != p as u64), Err(-EINVAL));
    Ok(p.cast())
}

// The sweep owns the cursor. The kernel checks the source even for unchecked builds.
pub(crate) extern "C" fn seq_write(seq: u64, data: u64, len: u64, _: u64, _: u64) -> u64 {
    let s = status!(active_seq(Some(seq)));
    return_if!(len == 0, 0);
    let used = unsafe { (*s).used };
    return_if!(len as usize > CAP.saturating_sub(used), -EOVERFLOW as u64);
    return_if!(!valid_buffer(data, len), -EINVAL as u64);
    let dst = unsafe { (*s).out }.wrapping_add(used) as usize;
    let rc = unsafe { probe_copy(0, dst, data as usize, len as usize, false) };
    return_if!(rc != 0, rc as u64);
    unsafe { (*s).used = used + len as usize };
    0
}

pub(crate) unsafe extern "C" fn seq_printf(
    seq: u64,
    fmt: u64,
    size: u64,
    data: u64,
    len: u64,
) -> i64 {
    let s = status!(active_seq(Some(seq)));
    return_if!(
        size == 0 || !valid_buffer(fmt, size) || len > 96 || !len.is_multiple_of(8),
        -EINVAL
    );
    // Snapshot format and arguments before parsing, even for a mutable source.
    let mut args = [0u64; 12];
    let words = args.as_mut_ptr() as usize;
    return_if!(
        len != 0 && unsafe { probe_copy(0, words, data as usize, len as usize, false) } != 0,
        -EFAULT
    );
    let mut short = [0u8; 1024];
    let size = size as usize;
    let large = size > short.len();
    let text = if large {
        local::<u8>(size)
    } else {
        short.as_mut_ptr()
    };
    return_if!(text.is_null(), -sys::ENOMEM);
    let used = unsafe { (*s).used };
    let remaining = CAP.saturating_sub(used);
    let n = if unsafe { probe_copy(0, text as usize, fmt as usize, size, false) } != 0 {
        -EFAULT
    } else if unsafe { *text.add(size - 1) } != 0 {
        -EINVAL
    } else {
        let out = unsafe { (*s).out }.wrapping_add(used) as u64;
        let cap = remaining as u64 + 1;
        unsafe { format_output(out, cap, text as u64, words as u64, len, false) }
    };
    if large {
        unsafe { sys::shm::munmap(text, size) };
    }
    return_if!(n < 0, n);
    return_if!(n as usize > remaining + 1, -EOVERFLOW);
    unsafe { (*s).used = used + (n as usize).saturating_sub(1) };
    0
}

pub(crate) unsafe extern "C" fn copy_from_user_task(
    dst: usize,
    n: u32,
    src: usize,
    task: usize,
    flags: u64,
) -> i64 {
    let n = n as usize;
    let s = status!(active_seq(None));
    let (seq_task, seq_tid) = unsafe { ((*s).task, (*s).tid) };
    return_if!(
        flags != 0 || task == 0 || task != seq_task as usize,
        -EINVAL
    );
    return_if!(!valid_buffer(dst as u64, n as u64), -EINVAL);
    let tid = unsafe { (*seq_task).pid } as i32;
    return_if!(tid <= 0 || tid != seq_tid, -EINVAL);
    return_if!(n == 0, 0);
    if unsafe { probe_copy(tid, dst, src, n, false) } != 0 {
        // A failed read may also mean the destination is inaccessible.
        let zeros = [0u8; 512];
        for offset in (0..n).step_by(zeros.len()) {
            let len = (n - offset).min(zeros.len());
            if unsafe { probe_copy(0, dst + offset, zeros.as_ptr() as usize, len, true) } != 0 {
                break;
            }
        }
        return -EFAULT;
    }
    0
}

pub unsafe fn iter_release(p: Program) {
    unsafe { destroy_program(p.cast()) }
}

pub unsafe fn iter_exec(p: Program, ctx: Ptr, seq: *mut Seq) -> i32 {
    let p = some_or_return!(unsafe { p.as_ref() }, crate::INVALID);
    let t = tls();
    return_if!(t.is_null(), -sys::ENOSPC as i32);
    // An iterator runs in the collector. Only copy_from_user_task reads the target.
    let saved = unsafe { ((*t).sample, (*t).iter) };
    unsafe { ((*t).sample, (*t).iter) = (core::ptr::null(), seq.cast()) };
    let rc = unsafe { rs_exec(p, ctx, 16, &mut 0, false, null_mut()) };
    unsafe { ((*t).sample, (*t).iter) = saved };
    rc
}
