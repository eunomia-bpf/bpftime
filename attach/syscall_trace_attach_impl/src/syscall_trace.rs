// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use super::syscall_ffi::{self as ffi, Trace};
use super::syscall_table::*;
use bpftime_attach_common::linux::{errno_slot, EINVAL, EOPNOTSUPP};
use bpftime_runtime::{return_if, with_callback, with_override, Callback};

const SYSCALLS: usize = 512;
const GLOBAL: usize = SYSCALLS * 2;

const FORK_EVENT: usize = GLOBAL + 2;
pub(crate) const EXEC_EVENT: usize = GLOBAL + 3;
pub(crate) const EXIT_EVENT: usize = GLOBAL + 4;
// Attach types and probe ABIs match the public headers. A tracepoint has
// no register ABI, so give it a distinct tag after the five kprobe ABIs.
const TRACEPOINT: i32 = 2;
const KPROBE: i32 = 8;
const KRETPROBE: i32 = 9;
const TRACE: u8 = 5;

pub fn preserve_errno(run: impl FnOnce() -> i64) -> i64 {
    let slot = errno_slot();
    let saved = slot.get();
    let ret = run();
    slot.set(saved);
    ret
}

impl Probe {
    pub(super) fn channel(self, kind: i32) -> Result<(usize, u8), i32> {
        let nr = self.nr;
        let key = match (kind, self.event) {
            (TRACEPOINT | KPROBE | KRETPROBE, 0) => {
                return_if!(!(-1..SYSCALLS as i32).contains(&nr), Err(-EINVAL));
                let base = if nr == -1 { GLOBAL } else { nr as usize * 2 };
                base + usize::from(kind == KRETPROBE || (kind == TRACEPOINT && !self.enter))
            }
            (TRACEPOINT, 1..=3) => GLOBAL + 1 + self.event as usize,
            (TRACEPOINT, _) => return Err(-EINVAL),
            _ => return Err(-EOPNOTSUPP),
        };
        Ok((key, if kind == TRACEPOINT { TRACE } else { self.abi }))
    }
}

impl Trace {
    fn process(&self, key: usize, child: i32) {
        let tid = ffi::tid();
        self.visit(key, |i, _| {
            let mut ctx = [0i32; 12];
            [ctx[1], ctx[6], ctx[11]] = [tid, tid, child];
            let _ = i.call(&mut ctx[..if key == FORK_EVENT { 12 } else { 2 }]);
        });
    }

    pub fn lifecycle(&self, key: usize) {
        if self.event(key).is_some() {
            let _ = with_callback((), |_| self.process(key, 0));
        }
    }

    // __sys_accept4 is also called by accept, with a zero flags argument.
    fn channels(key: usize) -> impl Iterator<Item = usize> {
        let phase = key & 1;
        let alias = (key as i32 / 2 == ACCEPT).then_some(EXIT_EVENT + 1 + phase);
        core::iter::once(key).chain(alias).chain([GLOBAL + phase])
    }
    fn phase(&self, key: usize, call: &[i64; 10], ret: Option<i64>) {
        for event in Self::channels(key) {
            self.visit(event, |i, abi| {
                if abi != TRACE {
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    self.kprobe(i, abi, call, ret);
                } else if let Some(value) = ret {
                    let _ = i.call(&mut [0, call[0], value]);
                } else {
                    let [nr, a, b, c, d, e, f, ..] = *call;
                    let _ = i.call(&mut [0, nr, a, b, c, d, e, f]);
                }
            });
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(never)]
    fn kprobe(&self, i: Callback, abi: u8, call: &[i64; 10], ret: Option<i64>) {
        let [nr, a, b, c, d, e, f, ip, sp, bp] = *call;
        // bpftime_pt_regs.h word offsets: function arguments, syscall argument
        // four (r10 rather than cx on x86), and the return register.
        #[cfg(target_arch = "x86_64")]
        let (mut regs, [p1, p2, p3, p4, p5, p6, sys4, rv]) = {
            let mut r = [0i64; 21];
            [r[4], r[16], r[17], r[19], r[20]] = [bp, ip, 0x33, sp, 0x2b];
            if ret.is_some() || !matches!(abi, 1 | 2) {
                [r[15], r[10]] = [nr; 2];
            }
            (r, [14, 13, 12, 11, 9, 8, 7, 10])
        };
        #[cfg(target_arch = "aarch64")]
        let (mut regs, [p1, p2, p3, p4, p5, p6, sys4, rv]) = {
            let mut r = [0i64; 34];
            [r[29], r[31], r[32]] = [bp, sp, ip];
            (r, [0, 1, 2, 3, 4, 5, 3, 0])
        };
        let mut inner;
        if let Some(value) = ret {
            regs[rv] = value;
        } else if matches!(abi, 1 | 2) {
            [regs[p2], regs[p3], regs[p4], regs[p5], regs[p6]] = [a, b, c, d, e];
        } else if matches!(abi, 3 | 4) {
            [regs[p1], regs[p2], regs[p3]] = [a, b, c];
            if abi == 4 && nr != i64::from(ACCEPT) {
                regs[p4] = d;
            }
        } else {
            inner = regs.map(|_| 0);
            let r = &mut inner;
            [r[p1], r[p2], r[p3], r[sys4], r[p5], r[p6]] = [a, b, c, d, e, f];
            regs[p1] = inner.as_mut_ptr() as i64;
        }
        let _ = i.call(&mut regs);
    }

    pub fn dispatch(&self, call: &[i64; 10], original: impl FnOnce() -> i64) -> i64 {
        return_if!(!(0..SYSCALLS as i64).contains(&call[0]), original());
        let nr = call[0] as i32;
        let key = nr as usize * 2;
        let active = |k| self.event(k).is_some();
        let [enter, exit] = [0, 1].map(|i| Self::channels(key + i).any(active));
        let fork = [CLONE, CLONE3, FORK, VFORK].contains(&nr) && active(FORK_EVENT);
        let exiting = nr == EXIT || nr == EXIT_GROUP;
        let active_call = enter || exit || fork || exiting && active(EXIT_EVENT);
        // Sole host errno boundary, including overrides and returning exit calls (#1452).
        return_if!(!active_call, original());
        with_callback(original, |original| {
            preserve_errno(|| {
                if exiting {
                    if active(EXIT_EVENT) {
                        self.process(EXIT_EVENT, 0);
                    }
                    return original();
                }
                let phase =
                    |key, ret| with_override(|| self.phase(key, call, ret)).map(|v| v as i64);
                if let Some(value) = enter.then(|| phase(key, None)).flatten() {
                    return value;
                }
                let ret = original();
                if fork && ret > 0 {
                    self.process(FORK_EVENT, ret as i32);
                }
                exit.then(|| phase(key + 1, Some(ret)))
                    .flatten()
                    .unwrap_or(ret)
            })
        })
        .unwrap_or_else(|orig| orig())
    }
}
