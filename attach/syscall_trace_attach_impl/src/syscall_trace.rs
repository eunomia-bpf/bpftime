// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use super::{syscall_ffi as ffi, syscall_ffi::Trace, syscall_table::*};
use bpftime_runtime::linux::{errno_slot, EINVAL, EOPNOTSUPP};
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

impl Probe {
    pub(super) fn channel(word: usize, kind: i32) -> Result<(usize, u8), i32> {
        let [b0, b1, b2, b3, enter, event, abi, _] = word.to_ne_bytes();
        let nr = i32::from_ne_bytes([b0, b1, b2, b3]);
        let key = match (kind, event) {
            (TRACEPOINT | KPROBE | KRETPROBE, 0) => {
                return_if!(!(-1..SYSCALLS as i32).contains(&nr), Err(-EINVAL));
                let base = if nr == -1 { GLOBAL } else { nr as usize * 2 };
                base + usize::from(kind == KRETPROBE || (kind == TRACEPOINT && enter == 0))
            }
            (TRACEPOINT, 1..=3) => GLOBAL + 1 + event as usize,
            (TRACEPOINT, _) => return Err(-EINVAL),
            _ => return Err(-EOPNOTSUPP),
        };
        Ok((key, if kind == TRACEPOINT { TRACE } else { abi }))
    }
}

impl Trace {
    fn process(&self, key: usize, child: i32) {
        self.visit(key, |cb, _| {
            let tid = ffi::tid();
            let mut ctx = [0, tid, 0, 0, 0, 0, tid, 0, 0, 0, 0, child];
            let _ = cb.call(&mut ctx[..if key == FORK_EVENT { 12 } else { 2 }]);
        });
    }

    pub fn lifecycle(&self, key: usize) {
        if self.0.get(key).is_some() {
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
            self.visit(event, |cb, abi| {
                if abi != TRACE {
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    self.kprobe(cb, abi, call, ret);
                } else if let Some(value) = ret {
                    let _ = cb.call(&mut [0, call[0], value]);
                } else {
                    let [nr, a0, a1, a2, a3, a4, a5, ..] = *call;
                    let _ = cb.call(&mut [0, nr, a0, a1, a2, a3, a4, a5]);
                }
            });
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(never)]
    fn kprobe(&self, cb: Callback, abi: u8, call: &[i64; 10], ret: Option<i64>) {
        let [nr, a0, a1, a2, a3, a4, a5, ip, sp, bp] = *call;
        // bpftime_pt_regs.h word offsets: function arguments, syscall argument
        // four (r10 rather than cx on x86), and the return register.
        #[cfg(target_arch = "x86_64")]
        let (mut regs, [p1, p2, p3, p4, p5, p6, sys4, rv]) = {
            let mut buf = [0i64; 21];
            [buf[4], buf[16], buf[17], buf[19], buf[20]] = [bp, ip, 0x33, sp, 0x2b];
            if ret.is_some() || !matches!(abi, 1 | 2) {
                [buf[15], buf[10]] = [nr; 2];
            }
            (buf, [14, 13, 12, 11, 9, 8, 7, 10])
        };
        #[cfg(target_arch = "aarch64")]
        let (mut regs, [p1, p2, p3, p4, p5, p6, sys4, rv]) = {
            let mut buf = [0i64; 34];
            [buf[29], buf[31], buf[32]] = [bp, sp, ip];
            (buf, [0, 1, 2, 3, 4, 5, 3, 0])
        };
        let mut inner;
        if let Some(value) = ret {
            regs[rv] = value;
        } else if matches!(abi, 1 | 2) {
            [regs[p2], regs[p3], regs[p4], regs[p5], regs[p6]] = [a0, a1, a2, a3, a4];
        } else if matches!(abi, 3 | 4) {
            [regs[p1], regs[p2], regs[p3]] = [a0, a1, a2];
            if abi == 4 && nr != i64::from(ACCEPT) {
                regs[p4] = a3;
            }
        } else {
            inner = regs.map(|_| 0);
            let dst = &mut inner;
            [dst[p1], dst[p2], dst[p3], dst[sys4], dst[p5], dst[p6]] = [a0, a1, a2, a3, a4, a5];
            regs[p1] = inner.as_mut_ptr() as i64;
        }
        let _ = cb.call(&mut regs);
    }

    pub fn dispatch(&self, call: &[i64; 10], original: impl FnOnce() -> i64) -> i64 {
        return_if!(!(0..SYSCALLS as i64).contains(&call[0]), original());
        let (nr, key) = (call[0] as i32, call[0] as usize * 2);
        let active = |chan| self.0.get(chan).is_some();
        let [enter, exit] = [0, 1].map(|idx| Self::channels(key + idx).any(active));
        let fork = [CLONE, CLONE3, FORK, VFORK].contains(&nr) && active(FORK_EVENT);
        let exiting = nr == EXIT || nr == EXIT_GROUP;
        let tracked = enter || exit || fork || exiting && active(EXIT_EVENT);
        // Sole host errno boundary, including overrides and returning exit calls (#1452).
        return_if!(!tracked, original());
        with_callback(original, |original| {
            let slot = errno_slot();
            let saved = slot.get();
            let run = |ch, ret| with_override(|| self.phase(ch, call, ret)).map(|val| val as i64);
            let ret = if exiting {
                self.process(EXIT_EVENT, 0);
                original()
            } else if let Some(value) = enter.then(|| run(key, None)).flatten() {
                value
            } else {
                let ret = original();
                if fork && ret > 0 {
                    self.process(FORK_EVENT, ret as i32);
                }
                let post = exit.then(|| run(key + 1, Some(ret))).flatten();
                post.unwrap_or(ret)
            };
            slot.set(saved);
            ret
        })
        .unwrap_or_else(|orig| orig())
    }
}
