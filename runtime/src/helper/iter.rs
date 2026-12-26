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
use crate::{bpftime_publish_prog, destroy_program, iter_prepare, pid_slots, rs_exec};
use crate::{Program, TaskStruct};
use bpftime_attach_common::linux::with_anon;
use core::mem::{offset_of, replace};
use core::ptr::{null, null_mut};
use core::{ffi::CStr, sync::atomic::Ordering::Acquire};
pub(crate) const EOVERFLOW: i64 = 75;

const CTX: u64 = 1;
const META: u64 = 2;
const MAYBE_TASK: u64 = 4;
const TASK: u64 = 12;
const REACH: u64 = 1 << 63;

fn with_seq(f: impl FnOnce(&mut Seq) -> i64) -> i64 {
    // A null cursor and an unavailable thread slot both mean no active sweep.
    // SAFETY: `tls().iter` points to the active sweep's stack-local `Seq` on this thread.
    let s = unsafe { tls().as_ref().and_then(|t| t.iter.cast::<Seq>().as_mut()) };
    s.map_or(-sys::EOPNOTSUPP, f)
}

// Copy from `src` in `tid` into a caller-owned mutable byte slice.
fn copy_into(tid: i32, dst: &mut [u8], src: usize) -> i64 {
    // SAFETY: `dst` is a valid exclusively borrowed writable slice of `dst.len()` bytes.
    unsafe { probe_copy(tid, dst.as_mut_ptr() as usize, src, dst.len(), false) }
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
        let rc = unsafe { probe_copy(0, dst, data as usize, len as usize, false) };
        return_if!(rc != 0, rc);
        len as i64
    }) as u64
}

pub(crate) extern "C" fn seq_printf(seq: u64, fmt: u64, size: u64, data: u64, len: u64) -> i64 {
    #[repr(align(8))]
    struct Args([u8; 96]);
    append(seq, |out, remaining| {
        let bad = size == 0 || !valid_buffer(fmt, size) || !valid_args(len);
        return_if!(bad, -EINVAL);
        // Snapshot format and arguments before parsing, even for a mutable source.
        let mut args = Args([0; 96]);
        let arg_dst = some_or_return!(args.0.get_mut(..len as usize), -EINVAL);
        return_if!(
            len != 0 && copy_into(0, arg_dst, data as usize) != 0,
            -EFAULT
        );
        let words = args.0.as_ptr() as u64;
        let run = |buf: &mut [u8]| {
            return_if!(copy_into(0, buf, fmt as usize) != 0, -EFAULT);
            return_if!(buf.last() != Some(&0), -EINVAL);
            let (cap, p) = (remaining as u64 + 1, buf.as_ptr() as u64);
            let n = unsafe { snprintf(out as u64, cap, p, words, len) } as i64;
            n - i64::from(n > 0)
        };
        let mut short = [0u8; 1024];
        match short.get_mut(..size as usize) {
            Some(buf) => run(buf),
            None => status!(with_anon(size as usize, run)),
        }
    })
}

fn task_copy_tid(dst: usize, n: u32, task: usize, flags: u64) -> i64 {
    with_seq(|s| {
        return_if!(flags != 0 || task == 0 || task != s.task as usize, -EINVAL);
        return_if!(!valid_buffer(dst as u64, n as u64), -EINVAL);
        let pid = unsafe { (*s.task).pid };
        return_if!(s.tid <= 0 || pid != s.tid as u32, -EINVAL);
        if n == 0 {
            0
        } else {
            s.tid as i64
        }
    })
}

pub(crate) unsafe extern "C" fn copy_from_user_task(
    dst: usize,
    n: u32,
    src: usize,
    task: usize,
    flags: u64,
) -> i64 {
    let t = task_copy_tid(dst, n, task, flags);
    return_if!(t <= 0, t);
    let (t, n) = (t as i32, n as usize);
    return_if!(unsafe { probe_copy(t, dst, src, n, false) } == 0, 0);
    unsafe { clear_fault(dst, n, true) }
}

// Synthetic tasks have no kernel pointer graph. Only allow direct loads from
// known objects; CO-RE helper reads use the fault-safe runtime path.
fn populated(start: usize, end: usize) -> bool {
    const FIELDS: [(usize, usize); 7] = [
        (offset_of!(TaskStruct, pid), 4),
        (offset_of!(TaskStruct, tgid), 4),
        (offset_of!(TaskStruct, comm), 16),
        (offset_of!(TaskStruct, __state), 4),
        (offset_of!(TaskStruct, nvcsw), 8),
        (offset_of!(TaskStruct, nivcsw), 8),
        (offset_of!(TaskStruct, se.sum_exec_runtime), 8),
    ];
    FIELDS.iter().any(|&(o, w)| start >= o && end <= o + w)
}

// Four bits per register. A forward join retains only facts common to both
// paths, including whether the EOF null check dominates a task load.
fn check_loads(code: &[u8], states: &mut [[u8; 8]]) -> bool {
    let join = |dest: &mut [u8; 8], from: u64| {
        let cur = u64::from_ne_bytes(*dest);
        *dest = (if cur == 0 { from } else { cur & from }).to_ne_bytes();
    };
    let (mut regs, mut payload) = (REACH | (CTX << 4), false);
    for (pc, w) in code.as_chunks::<8>().0.iter().enumerate() {
        let state = some_or_return!(states.get_mut(pc), false);
        if core::mem::take(&mut payload) {
            return_if!(*state != [0; 8] || w[0] != 0, false);
            continue;
        }
        (regs != 0).then(|| join(state, regs));
        (regs, payload) = (u64::from_ne_bytes(*state), w[0] == 0x18);
        if regs == 0 {
            continue;
        }
        let (op, d, s) = (w[0], (w[1] & 15) * 4, (w[1] >> 4) * 4);
        return_if!(d > 40 || s > 40, false);
        let (off, src, mut res) = (i16::from_le_bytes([w[2], w[3]]), (regs >> s) & 15, 0);
        let width = [4, 2, 1, 8][(op as usize >> 3) & 3];
        let mem_ok = matches!(op & 0xe0, 0x60 | 0x80);
        match op & 7 {
            1 if s == 40 => return_if!(!mem_ok || off < -512 || off > -width, false),
            1 => {
                let end = i32::from(off) + i32::from(width);
                return_if!(!mem_ok || off < 0, false);
                res = match (src, width, off) {
                    (CTX, 8, 0) => META,
                    (CTX, 8, 8) => MAYBE_TASK,
                    (CTX, _, _) if end <= 16 => 0,
                    (META, _, _) if end <= 24 => 0,
                    (TASK, _, _) if populated(off as usize, end as usize) => 0,
                    _ => return false,
                };
            }
            2 | 3 => {
                let bad = d != 40 || off < -512 || off > -width || op & 0xe0 != 0x60;
                return_if!(bad, false);
                continue;
            }
            5 | 6 if op == 0x95 => {
                regs = 0;
                continue;
            }
            5 | 6 if op == 0x85 => {
                return_if!(s != 0, false);
                regs &= !0xffffff;
                continue;
            }
            5 | 6 => {
                // Only JA and conditional jumps use the signed 16-bit offset.
                // JMP32 JA (0x06) uses imm32 instead.
                let bad = off < 0 || (op != 0x05 && !matches!(op >> 4, 1..=7 | 10..=13));
                return_if!(bad, false);
                let branch = some_or_return!(states.get_mut(pc + 1 + off as usize), false);
                let mut taken = regs;
                if (regs >> d) & 15 == MAYBE_TASK && w[4..] == [0; 4] {
                    regs |= u64::from(op == 0x15) * (TASK << d);
                    taken |= u64::from(op == 0x55) * (TASK << d);
                }
                join(branch, taken);
                regs *= u64::from(op != 5);
                continue;
            }
            _ if op == 0xbf && off == 0 => res = src,
            _ => {}
        }
        return_if!(d == 40, false);
        regs = (regs & !(15 << d)) | (res << d);
    }
    !payload
}

pub fn verify_iter(code: &[u8]) -> Result<(), i32> {
    let ok = with_anon(code.len(), |b| check_loads(code, b.as_chunks_mut::<8>().0))?;
    ok.then_some(()).ok_or(-95)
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

// An iterator runs in the collector. Only copy_from_user_task reads the target.
fn with_active_seq(seq: &mut Seq, f: impl FnOnce() -> i32) -> i32 {
    let swap = |v: (*const crate::PerfSample, *mut u8)| {
        let t = unsafe { tls().as_mut() }?;
        Some((replace(&mut t.sample, v.0), replace(&mut t.iter, v.1)))
    };
    let cur = (null(), core::ptr::from_mut(seq).cast());
    let saved = some_or_return!(swap(cur), -ENOSPC as i32);
    let rc = f();
    swap(saved);
    rc
}

pub struct IterProg(Program);
impl Drop for IterProg {
    fn drop(&mut self) {
        unsafe { destroy_program(self.0.cast()) };
    }
}
impl IterProg {
    // Verify direct loads before compiling so every IterProg is provably safe to exec.
    pub fn prepare(fd: i32, name: &CStr, code: &[u8]) -> Result<Self, i32> {
        verify_iter(code)?;
        unsafe { iter_prepare(fd, name, code) }.map(Self)
    }
    pub fn exec(
        &self,
        ids: (u64, u64),
        out: &mut [u8],
        used: &mut usize,
        task: Option<&mut TaskStruct>,
    ) -> i32 {
        return_if!(out.len() < CAP + 8 || *used > CAP, -22);
        return_if!(self.0.is_null(), crate::INVALID);
        #[repr(C)]
        struct Meta(*mut Seq, u64, u64);
        let tid = task.as_ref().map_or(0, |t| t.pid as i32);
        let task = task.map_or(null_mut(), core::ptr::from_mut);
        let mut seq = Seq {
            out: out.as_mut_ptr(),
            used: *used,
            task,
            tid,
        };
        let mut meta = Meta(&raw mut seq, ids.0, ids.1);
        let mut ctx: [*mut u8; 2] = [(&raw mut meta).cast(), task.cast()];
        let p = ctx.as_mut_ptr().cast();
        // SAFETY: `self.0` was verified by `prepare` and `seq`/`meta`/`ctx` outlive `rs_exec`.
        let run = || unsafe { rs_exec(&*self.0, p, 16, &mut 0, false, null_mut()) };
        let rc = with_active_seq(&mut seq, run);
        *used = seq.used;
        rc
    }
}
