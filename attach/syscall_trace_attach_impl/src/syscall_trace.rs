// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use super::syscall_ffi::{self as ffi, Trace};
use super::syscall_table::*;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

const SYSCALLS: usize = 512;
const GLOBAL: usize = SYSCALLS * 2;
const CAPACITY: usize = 1024;
const FORK_EVENT: usize = GLOBAL + 2;
pub const EXEC_EVENT: usize = GLOBAL + 3;
pub const EXIT_EVENT: usize = GLOBAL + 4;
// Attach types and probe ABIs match the public headers. A tracepoint has
// no register ABI, so give it a distinct tag after the five kprobe ABIs.
const TRACEPOINT: i32 = 2;
const KPROBE: i32 = 8;
const KRETPROBE: i32 = 9;
const TRACE: u8 = 5;

// Only writers change an entry: zero is free, one is reserved, and a
// published word contains the attachment id, event key and ABI. Stripe
// reader counts by stack page so threads need not dirty the same cache line.
const RESERVED: u64 = 1;
const STRIPES: usize = 8;
#[repr(C)]
pub struct Slots {
    entries: [AtomicU64; CAPACITY],
    readers: [[AtomicU32; CAPACITY]; STRIPES],
    counts: [AtomicU32; EXIT_EVENT + 1],
    used: AtomicU32,
    next: AtomicU32,
}

const _: () =
    assert!(core::mem::size_of::<Slots>() == 45088 && core::mem::align_of::<Slots>() == 8);

fn channels(word: u64) -> (usize, Option<usize>) {
    let key = (word as u32 >> 8) as usize;
    let alias =
        (word as u8 == 4 && ACCEPT >= 0).then_some((ACCEPT as usize).wrapping_mul(2) | (key & 1));
    (key, alias.filter(|&k| k != key))
}

impl Slots {
    fn count(&self, key: usize) -> u32 {
        self.counts.get(key).map_or(0, |n| n.load(Acquire))
    }

    fn update_counts(&self, word: u64, delta: u32) {
        let (key, alias) = channels(word);
        for index in [Some(key), alias].into_iter().flatten() {
            if let Some(n) = self.counts.get(index) {
                n.fetch_add(delta, Release);
            }
        }
    }

    fn pinned(&self, i: usize) -> bool {
        self.readers
            .iter()
            .any(|stripe| stripe.get(i).is_none_or(|n| n.load(SeqCst) != 0))
    }

    pub fn attach(&self, kind: i32, data: Option<&Probe>, store: impl FnOnce(usize)) -> i32 {
        if !matches!(kind, TRACEPOINT | KPROBE | KRETPROBE) {
            return -95;
        }
        let Some(&Probe {
            nr,
            enter,
            event,
            abi,
        }) = data
        else {
            return -22;
        };
        if event != 0 && kind != TRACEPOINT {
            return -95;
        }
        let key = match event {
            0 if (-1..SYSCALLS as i32).contains(&nr) => {
                let base = if nr == -1 { GLOBAL } else { nr as usize * 2 };
                base + usize::from(kind == KRETPROBE || (kind == TRACEPOINT && !enter))
            }
            1..=3 => GLOBAL + 1 + event as usize,
            _ => return -22,
        };
        let abi = if kind == TRACEPOINT { TRACE } else { abi };
        for (i, slot) in self.entries.iter().enumerate() {
            if slot.compare_exchange(0, RESERVED, SeqCst, Relaxed).is_ok() {
                if self.pinned(i) {
                    slot.store(0, Release);
                    continue;
                }
                // Keep live ids distinct even after the generation wraps.
                let generation =
                    self.next.fetch_add(1, Relaxed) % (i32::MAX as u32 / CAPACITY as u32);
                let id = generation * CAPACITY as u32 + i as u32 + 1;
                let word = (u64::from(id) << 32) | ((key as u64) << 8) | u64::from(abi);
                store(i);
                self.used.fetch_max(i as u32 + 1, Relaxed);
                self.update_counts(word, 1);
                slot.store(word, Release);
                return id as i32;
            }
        }
        -28
    }

    pub fn detach(&self, id: i32, clear: impl FnOnce(usize)) -> i32 {
        if id <= 0 {
            return -2;
        }
        let i = (id as usize - 1) % CAPACITY;
        let slot = &self.entries[i];
        let word = slot.load(Relaxed);
        if (word >> 32) as i32 != id
            || slot
                .compare_exchange(word, RESERVED, SeqCst, Relaxed)
                .is_err()
        {
            return -2;
        }
        self.update_counts(word, u32::MAX);
        // Never destroy a callback on a dispatching thread. If pinned,
        // its next writer (or the owner destructor) releases it.
        if !self.pinned(i) {
            clear(i);
        }
        slot.store(0, Release);
        0
    }

    fn visit(&self, key: usize, mut run: impl FnMut(usize, u8)) {
        if self.count(key) == 0 {
            return;
        }
        let stripe = (core::ptr::from_ref(&key) as usize >> 12) % STRIPES;
        let used = (self.used.load(Relaxed) as usize).min(CAPACITY);
        for (i, (slot, readers)) in self.entries[..used]
            .iter()
            .zip(&self.readers[stripe])
            .enumerate()
        {
            let word = slot.load(Acquire);
            let (primary, alias) = channels(word);
            if word <= RESERVED || (primary != key && alias != Some(key)) {
                continue;
            }
            // Either detach sees this pin, or the recheck sees the
            // unpublication. No callback storage is read before the recheck.
            readers.fetch_add(1, SeqCst);
            if slot.load(SeqCst) == word {
                run(i, word as u8);
            }
            readers.fetch_sub(1, Release);
        }
    }
}

impl Trace {
    fn process(&self, key: usize, child: i32) {
        let tid = ffi::tid();
        self.slots.visit(key, |i, _| {
            let mut ctx = [0i32; 12];
            ctx[1] = tid;
            ctx[6] = tid;
            ctx[11] = child;
            self.run(i, &mut ctx, if key == FORK_EVENT { 48 } else { 8 });
        });
    }

    pub fn lifecycle(&self, key: usize) {
        if self.slots.count(key) != 0 && ffi::begin() {
            self.process(key, 0);
            ffi::leave();
        }
    }

    fn phase(&self, key: usize, call: &[i64; 10], ret: Option<i64>) -> Option<i64> {
        self.with_override(|| {
            for event in [key, GLOBAL + (key & 1)] {
                self.slots.visit(event, |i, abi| {
                    if abi != TRACE {
                        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                        self.kprobe(i, abi, call, ret);
                    } else if let Some(value) = ret {
                        self.run(i, &mut [0, call[0], value], 24);
                    } else {
                        let [nr, a, b, c, d, e, f, ..] = *call;
                        self.run(i, &mut [0, nr, a, b, c, d, e, f], 64);
                    }
                });
            }
        })
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(never)]
    fn kprobe(&self, i: usize, abi: u8, call: &[i64; 10], ret: Option<i64>) {
        let [nr, a, b, c, d, e, f, ip, sp, bp] = *call;
        // bpftime_pt_regs.h word offsets: function arguments, syscall argument
        // four (r10 rather than cx on x86), and the return register.
        #[cfg(target_arch = "x86_64")]
        let (mut regs, [p1, p2, p3, p4, p5, p6, sys4, rv]) = {
            let mut r = [0i64; 21];
            r[4] = bp;
            r[16] = ip;
            r[17] = 0x33;
            r[19] = sp;
            r[20] = 0x2b;
            if ret.is_some() || !matches!(abi, 1 | 2) {
                r[15] = nr;
                r[10] = nr;
            }
            (r, [14, 13, 12, 11, 9, 8, 7, 10])
        };
        #[cfg(target_arch = "aarch64")]
        let (mut regs, [p1, p2, p3, p4, p5, p6, sys4, rv]) = {
            let mut r = [0i64; 34];
            r[29] = bp;
            r[31] = sp;
            r[32] = ip;
            (r, [0, 1, 2, 3, 4, 5, 3, 0])
        };
        let mut inner = regs;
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
            inner.fill(0);
            [
                inner[p1],
                inner[p2],
                inner[p3],
                inner[sys4],
                inner[p5],
                inner[p6],
            ] = [a, b, c, d, e, f];
            regs[p1] = inner.as_mut_ptr() as i64;
        }
        let size = size_of_val(&regs);
        self.run(i, &mut regs, size);
    }

    pub fn dispatch(&self, call: &[i64; 10], original: impl FnOnce() -> i64) -> i64 {
        if !(0..SYSCALLS as i64).contains(&call[0]) {
            return original();
        }
        let nr = call[0] as i32;
        let key = nr as usize * 2;
        let active = |k| self.slots.count(k) != 0;
        let enter = active(key) || active(GLOBAL);
        let exit = active(key + 1) || active(GLOBAL + 1);
        let fork = [CLONE, CLONE3, FORK, VFORK].contains(&nr) && active(FORK_EVENT);
        let exiting = nr == EXIT || nr == EXIT_GROUP;
        if !(enter || exit || fork || exiting && active(EXIT_EVENT)) || !ffi::begin() {
            return original();
        }
        // Sole host errno boundary, including overrides and returning exit calls (#1452).
        let result = ffi::preserve_errno(|| {
            if exiting {
                if active(EXIT_EVENT) {
                    self.process(EXIT_EVENT, 0);
                }
                return original();
            }
            if enter {
                if let Some(value) = self.phase(key, call, None) {
                    return value;
                }
            }
            let ret = original();
            if fork && ret > 0 {
                self.process(FORK_EVENT, ret as i32);
            }
            if exit {
                return self.phase(key + 1, call, Some(ret)).unwrap_or(ret);
            }
            ret
        });
        ffi::leave();
        result
    }
}
