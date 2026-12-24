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
use crate::sys::{self, os::probe_copy, task::tls, EFAULT, EINVAL};
use bpftime_attach_common::linux::MappedRegion;
pub(crate) const EOVERFLOW: i64 = 75;

fn active_seq() -> Result<*mut Seq, i64> {
    let p = unsafe { tls().as_ref() }.ok_or(-sys::EOPNOTSUPP)?.iter;
    return_if!(p.is_null(), Err(-sys::EOPNOTSUPP));
    Ok(p.cast())
}

// The sweep owns the cursor. Only advance it after a complete transfer.
fn append(seq: u64, write: impl FnOnce(usize, usize) -> i64) -> i64 {
    let s = status!(active_seq());
    return_if!(seq != s as u64, -EINVAL);
    let out = unsafe { (*s).out };
    let used = unsafe { (*s).used };
    let remaining = CAP.saturating_sub(used);
    let n = write(out.wrapping_add(used) as usize, remaining);
    return_if!(n <= 0, n);
    return_if!(n as usize > remaining, -EOVERFLOW);
    unsafe { (*s).used = used + n as usize };
    0
}

// The kernel checks the source even for unchecked builds.
pub(crate) extern "C" fn seq_write(seq: u64, data: u64, len: u64, _: u64, _: u64) -> u64 {
    append(seq, |dst, remaining| {
        return_if!(len == 0, 0);
        return_if!(len as usize > remaining, -EOVERFLOW);
        return_if!(!valid_buffer(data, len), -EINVAL);
        let rc = unsafe { probe_copy(0, dst, data as usize, len as usize, false) };
        return_if!(rc != 0, rc);
        len as i64
    }) as u64
}

pub(crate) unsafe extern "C" fn seq_printf(
    seq: u64,
    fmt: u64,
    size: u64,
    data: u64,
    len: u64,
) -> i64 {
    append(seq, |out, remaining| {
        return_if!(
            size == 0 || !valid_buffer(fmt, size) || !valid_args(len),
            -EINVAL
        );
        // Snapshot format and arguments before parsing, even for a mutable source.
        let mut args = [0u64; 12];
        let words = args.as_mut_ptr() as usize;
        let read = |dst, src, n| unsafe { probe_copy(0, dst, src as usize, n as usize, false) };
        return_if!(len != 0 && read(words, data, len) != 0, -EFAULT);

        let mut short = [0u8; 1024];
        let large = size as usize > short.len();
        let region = status!(large
            .then(|| MappedRegion::writable(size as usize))
            .transpose());
        let text = region
            .as_ref()
            .map_or(short.as_mut_ptr(), MappedRegion::as_ptr);
        return_if!(read(text as usize, fmt, size) != 0, -EFAULT);
        return_if!(unsafe { *text.add(size as usize - 1) } != 0, -EINVAL);
        let cap = remaining as u64 + 1;
        let n = unsafe { snprintf(out as u64, cap, text as u64, words as u64, len) } as i64;
        n - i64::from(n > 0)
    })
}

pub(crate) unsafe extern "C" fn copy_from_user_task(
    dst: usize,
    n: u32,
    src: usize,
    task: usize,
    flags: u64,
) -> i64 {
    let s = status!(active_seq());
    let (seq_task, seq_tid) = unsafe { ((*s).task, (*s).tid) };
    return_if!(
        flags != 0 || task == 0 || task != seq_task as usize,
        -EINVAL
    );
    return_if!(!valid_buffer(dst as u64, n as u64), -EINVAL);
    let tid = unsafe { (*seq_task).pid } as i32;
    return_if!(tid <= 0 || tid != seq_tid, -EINVAL);
    let n = n as usize;
    return_if!(
        n == 0 || unsafe { probe_copy(tid, dst, src, n, false) } == 0,
        0
    );
    unsafe { clear_fault(dst, n, true) }
}
