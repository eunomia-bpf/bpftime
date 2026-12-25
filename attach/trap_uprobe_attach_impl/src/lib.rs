// SPDX-License-Identifier: MIT
#![no_std]
#![allow(unsafe_code)]
#[cfg(test)]
use bpftime_attach_common::linux::EBUSY;
use bpftime_attach_common::linux::{
    flush_icache, getpagesize, raise, sigaction, MappedRegion, EEXIST, EINVAL, EIO, ENOENT,
    EOPNOTSUPP,
};
use bpftime_attach_common::{register_helpers, Addr as Ptr};
#[cfg(test)]
use bpftime_runtime::with_attach_writer;
use bpftime_runtime::{
    return_if, some_or_return, Dispatch, Ops, Points, Register, Run, UPROBE_TYPES,
};
use core::ptr::{from_ref, null, null_mut};
use core::sync::atomic::{Ordering::*, *};
use patch::{code_for, Code};

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;

mod patch;
mod signal;

#[forbid(unsafe_code)]
mod arch {
    pub(crate) use isa::*;
    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) use {
        core::{convert::identity as snapshot, sync::atomic::AtomicU32 as Word},
        isa::{Regs as Gprs, RESULT as RETVAL},
    };

    #[cfg(target_arch = "x86_64")]
    mod isa {
        pub(crate) type Regs = [u64; 21];
        pub(crate) type Gprs = [u64; 23];
        pub(crate) type Word = core::sync::atomic::AtomicU8;
        pub(crate) const ALIGN: usize = 1;
        pub(crate) const BREAK: u32 = 0xcc;
        pub(crate) const PC: usize = 16;
        pub(crate) const SP: usize = 15;
        pub(crate) const RESULT: usize = 13;
        // x86 pt_regs orders AX differently from the signal frame.
        pub(crate) const RETVAL: usize = 10;
        pub(crate) const ARGS: &[usize] = &[14, 13, 12, 11, 9, 8];

        pub(crate) fn snapshot(r: Gprs) -> Regs {
            let [r8, r9, r10, r11, r12, r13, r14, r15, di, si, bp, bx, dx, ax, cx, sp, ip, flags, cs, ..] =
                r;
            let (ss, cs) = (cs >> 48, cs & 0xffff);
            [
                r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, cs, flags,
                sp, ss,
            ]
        }

        // Only relocate complete, position-independent entry instructions.
        pub(crate) fn decode(word: u32) -> Option<(usize, bool)> {
            let b = word.to_le_bytes();
            let p = usize::from(matches!(b[0], 0x40..=0x4f));
            let len = match b[p] {
                0x50..=0x57 | 0x90 => p + 1,
                op @ (0x31 | 0x33 | 0x83 | 0x85 | 0x89 | 0x8b | 0x8d | 0xc1) => {
                    // RIP-relative, no base and disp32 forms cannot fit in four bytes.
                    // LEA without a memory operand is invalid even when it fits.
                    crate::return_if!(op == 0x8d && b[p + 1] >= 0xc0, None);
                    bpftime_attach_common::modrm_end(&b, p + 1)?
                        + usize::from(matches!(op, 0x83 | 0xc1))
                }
                _ if b == [0xf3, 0x0f, 0x1e, 0xfa] => 4,
                _ => return None,
            };
            Some((len, false))
        }

        #[test]
        fn compiler_prologues() {
            let decode_bytes = |bytes: &[u8]| crate::patch::instruction(bytes.len(), |i| bytes[i]);
            for bytes in [
                &[0x48, 0x8d, 0x04, 0x7e][..], // simple_add: lea rax, [rsi+rdi*2]
                &[0x48, 0x8d, 0x47, 1],        // late target: lea rax, [rdi+1]
                &[0x8d, 0x44, 0x24, 8],
                &[0x48, 0x8b, 0x04, 0x24],
                &[0x48, 0x83, 0xec, 8],
                &[0x48, 0xc1, 0xe7, 0x20],
            ] {
                let insn = decode_bytes(bytes).unwrap();
                assert_eq!(insn.len, bytes.len());
                assert_eq!(&insn.orig.to_le_bytes()[..insn.len], bytes);
            }
            assert!(decode_bytes(&[0x8d, 0xc0]).is_none());
            assert!(decode_bytes(&[0x48, 0x8d, 0x05, 0, 0, 0, 0]).is_none());
            assert!(decode_bytes(&[0x48, 0x8d, 0x44, 0x24, 8]).is_none());
            assert!(decode_bytes(&[0x8d, 0x04, 0x25, 0, 0, 0, 0]).is_none());
        }
    }

    // AArch64 and RISC-V already have the register order expected by the callbacks.
    // Their naturally aligned full-width patches both use a single word store.
    #[cfg(target_arch = "aarch64")]
    mod isa {
        pub(crate) type Regs = [u64; 34];
        pub(crate) const ALIGN: usize = 4;
        pub(crate) const BREAK: u32 = 0xd4200000;
        pub(crate) const PC: usize = 32;
        pub(crate) const SP: usize = 31;
        pub(crate) const RA: usize = 30;
        pub(crate) const RESULT: usize = 0;
        pub(crate) const ARGS: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];

        pub(crate) fn decode(word: u32) -> Option<(usize, bool)> {
            // Exclude branches, system instructions, ADR/ADRP and literal loads.
            let rel = word & 0x1c000000 == 0x14000000
                || word & 0x1f000000 == 0x10000000
                || word & 0x3b000000 == 0x18000000;
            (!rel).then_some((4, false))
        }
    }

    #[cfg(target_arch = "riscv64")]
    mod isa {
        pub(crate) type Regs = [u64; 32];
        pub(crate) const ALIGN: usize = 2;
        pub(crate) const BREAK: u32 = 0x00100073;
        pub(crate) const COMPRESSED: u32 = 0x9002;
        pub(crate) const PC: usize = 0;
        pub(crate) const SP: usize = 2;
        pub(crate) const RA: usize = 1;
        pub(crate) const RESULT: usize = 10;
        pub(crate) const ARGS: &[usize] = &[10, 11, 12, 13, 14, 15, 16, 17];

        pub(crate) fn decode(word: u32) -> Option<(usize, bool)> {
            if word & 3 == 3 {
                let rel = matches!(word & 127, 0x17 | 0x6f | 0x67 | 0x63);
                return (word != BREAK).then_some((4, rel));
            }
            let branch = matches!(word & 0xe003, 0xa001 | 0xc001 | 0xe001);
            let jump = word & 0xe07f == 0x8002 && word & 0xf80 != 0;
            (word & 0xffff != COMPRESSED).then_some((2, branch || jump))
        }

        pub(crate) fn emulate(r: &mut Regs, insn: crate::patch::Instruction, pc: usize) {
            let (w, pc) = (insn.orig, pc as u64);
            let next = pc + insn.len as u64;
            // Slot zero holds PC in ucontext. Reads of x0 must still return zero.
            r[0] = 0;
            // Immediate bits in descending order, sign extended from the first bit.
            // All branch and jump displacements are multiples of two.
            let rel = |bits: &[u32]| {
                let off = bits.iter().fold(0, |v, i| (v << 1) | ((w >> i) & 1));
                let sh = 32 - bits.len();
                pc.wrapping_add(((off << sh) as i32 >> (sh - 1)) as u64)
            };
            let (rd, a, b) = (
                (w as usize >> 7) & 31,
                r[(w as usize >> 15) & 31],
                r[(w as usize >> 20) & 31],
            );
            let (dest, value, target) = match (insn.len, w & 127) {
                // C.J, C.BEQZ / C.BNEZ and C.JR / C.JALR
                (2, _) => match w >> 13 {
                    5 => (0, 0, rel(&[12, 8, 10, 9, 6, 7, 2, 11, 5, 4, 3])),
                    op @ (6 | 7) if (r[8 + (rd & 7)] == 0) == (op == 6) => {
                        (0, 0, rel(&[12, 6, 5, 2, 11, 10, 4, 3]))
                    }
                    6 | 7 => (0, 0, next),
                    _ => ((w >> 12 & 1) as usize, next, r[rd] & !1),
                },
                (_, 0x17) => (rd, pc.wrapping_add((w & !4095) as i32 as u64), next), // AUIPC
                (_, 0x6f) => {
                    // JAL
                    let bits = [
                        31, 19, 18, 17, 16, 15, 14, 13, 12, 20, 30, 29, 28, 27, 26, 25, 24, 23, 22,
                        21,
                    ];
                    (rd, next, rel(&bits))
                }
                (_, 0x67) => (rd, next, a.wrapping_add((w as i32 >> 20) as u64) & !1), // JALR
                _ => {
                    // BEQ/BNE, signed BLT/BGE, then unsigned BLTU/BGEU.
                    let lt = (a as i64) < (b as i64);
                    let take = [a == b, a != b, false, false, lt, !lt, a < b, a >= b]
                        [(w >> 12 & 7) as usize];
                    let bits = [31, 7, 30, 29, 28, 27, 26, 25, 11, 10, 9, 8];
                    (0, 0, if take { rel(&bits) } else { next })
                }
            };
            // A write to x0 is discarded by the PC update.
            r[dest] = value;
            r[PC] = target;
        }
    }

    pub(crate) fn arg(r: &Regs, n: usize) -> Option<u64> {
        Some(r[*ARGS.get(n)?])
    }

    pub(crate) fn retval(r: &Regs) -> u64 {
        r[RETVAL]
    }
}

const ENTRY: i32 = UPROBE_TYPES[0];
const RETURN: i32 = UPROBE_TYPES[1];
const OVERRIDE: i32 = UPROBE_TYPES[2];
#[cfg(test)]
const REPLACE: i32 = UPROBE_TYPES[3];

#[cfg(all(test, target_arch = "riscv64"))]
static SPLITS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static EXHAUSTED: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static FAILURES: AtomicU64 = AtomicU64::new(0);

// Signal dispositions and continuation records outlive detach.
fn retain<T: 'static>(value: T) -> Result<&'static T, i32> {
    Ok(unsafe { bpftime_runtime::local(value)?.as_ref() })
}

static POINTS: Points<Option<&'static Code>> = Points::new();

#[cfg(test)]
#[path = "../tests/unit/api_test.rs"]
mod api;
#[cfg(trap_fixture)]
#[path = "../tests/common/audit.rs"]
mod audit;

#[cfg(any(test, trap_fixture))]
#[cfg_attr(trap_fixture, no_mangle)]
extern "C" fn set_result(value: u64) -> u64 {
    unsafe {
        let state = some_or_return!(
            bpftime_runtime::bpftime_callback_state().as_ref(),
            -EINVAL as u64
        );
        let cb = &state.override_cb;
        some_or_return!(cb.set, -EINVAL as u64)(cb.data, 0, value);
    }
    0
}

/// # Safety
/// Register once with a live, exclusive attachment context.
pub unsafe fn register(ctx: Ptr) -> i32 {
    let ops = Ops {
        attach: Some(bpftime_trap_arm),
        detach: Some(bpftime_trap_remove),
        parse: Some(bpftime_attach_common::uprobe::bpftime_uprobe_parse),
        signal: true,
        helpers: Some(signal::helpers),
        ..Ops::default()
    };
    unsafe { ops.install(ctx, &UPROBE_TYPES, ctx, Some(|| {})) }
}

#[cfg_attr(trap_fixture, no_mangle)]
unsafe extern "C" fn bpftime_trap_arm(_: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
    return_if!(
        addr.is_null() || data.is_null() || !UPROBE_TYPES.contains(&ty),
        -EINVAL
    );
    if let Err(e) = signal::install() {
        return e;
    }
    // A failed permission restore can leave only a retryable removal.
    // Check before Points can share the site, even for the same probe type.
    let old = code_for(addr as usize);
    return_if!(
        old.is_some_and(|c| !c.armed.get() && !c.calls.load(Relaxed).is_null()),
        -EIO
    );
    let install = |slot: &mut Option<&'static Code>, calls: &Dispatch, previous: Option<i32>| {
        if let Some(kind) = previous {
            return (if ty.max(kind) >= OVERRIDE { -EEXIST } else { 0 }, false);
        }
        let rc = unsafe {
            Code::prepare(addr as usize, old)
                .and_then(|c| slot.insert(c).write(from_ref(calls).cast_mut()))
        };
        (rc.err().unwrap_or(0), false)
    };
    unsafe { POINTS.attach((addr, 0), ty, (run, data), install) }.unwrap_or_else(|e| e)
}

#[cfg_attr(trap_fixture, no_mangle)]
extern "C" fn bpftime_trap_remove(_: Ptr, id: i32) -> i32 {
    unsafe {
        POINTS.detach(id, |slot, _, last| {
            return_if!(!last, 0);
            some_or_return!(*slot, -ENOENT)
                .write(null_mut())
                .err()
                .unwrap_or(0)
        })
    }
}

// The contention checks deliberately hold the process-wide writer.
#[cfg(test)]
extern crate std;
#[cfg(test)]
#[path = "../tests/unit/probes_test.rs"]
mod probes;
#[cfg(test)]
static REGISTRY: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn busy_detach_keeps_probe_active() {
    let _registry = REGISTRY.lock().unwrap();
    use probes::{add_one, arm, count, detach, HITS};
    let addr = add_one as Ptr as usize;
    HITS.store(0, Relaxed);
    let id = arm(addr, ENTRY, count);
    let code = code_for(addr).unwrap();
    assert_eq!(tests::calls(addr).with_lease(|| probes::remove(id)), -EBUSY);
    assert!(code.armed.get() && add_one(7) == 8);
    detach(id);
    assert_eq!(HITS.load(Relaxed), 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use probes::{detach, remove};
    unsafe extern "C" {
        pub(super) fn fork() -> i32;
        safe fn alarm(seconds: u32) -> u32;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        pub(super) fn _exit(status: i32) -> !;
    }

    pub(super) fn wait_for_child(pid: i32) {
        let mut status = 0;
        assert!(pid > 0 && unsafe { waitpid(pid, &mut status, 0) } == pid && status == 0);
    }

    pub(super) fn in_forked_child(check: impl FnOnce() -> bool + Send) {
        std::thread::scope(|s| {
            s.spawn(move || unsafe {
                let pid = fork();
                if pid == 0 {
                    alarm(2);
                    _exit(i32::from(!check()));
                }
                wait_for_child(pid);
            })
            .join()
            .unwrap();
        });
    }

    static RELEASE: AtomicBool = AtomicBool::new(false);
    static IN_CALLBACK: AtomicBool = AtomicBool::new(false);
    use probes::HITS;

    fn wait_for_detach(_: &arch::Regs) -> i32 {
        IN_CALLBACK.store(true, SeqCst);
        while !RELEASE.load(Acquire) {
            core::hint::spin_loop();
        }
        IN_CALLBACK.store(false, SeqCst);
        0
    }

    fn entered(r: &arch::Regs) -> i32 {
        if arch::arg(r, 0) == Some(41) && add_one(1) == 2 {
            HITS.fetch_add(1, Relaxed);
        }
        0
    }

    fn returned(r: &arch::Regs) -> i32 {
        if arch::retval(r) == 42 {
            HITS.fetch_add(1, Relaxed);
        }
        0
    }

    #[unsafe(naked)]
    extern "C" fn add_one(_: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        core::arch::naked_asm!("mov rax, rdi", "inc rax", "ret");
        #[cfg(target_arch = "riscv64")]
        core::arch::naked_asm!(
            ".option push; .option rvc; .balign 4; c.nop",
            ".option norvc; addi a0,a0,1; ret; .option pop"
        );
        #[cfg(target_arch = "aarch64")]
        core::arch::naked_asm!("add x0,x0,1", "ret");
    }

    #[inline(never)]
    extern "C" fn add_two(x: u64) -> u64 {
        probes::common::probe_point();
        x + 2
    }

    pub(super) fn calls(addr: usize) -> &'static Dispatch {
        unsafe { code_for(addr).unwrap().calls.load(Acquire).as_ref() }.unwrap()
    }

    #[test]
    fn retire_after_fork_discards_inherited_readers_and_writer() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as Ptr as usize;
        let id = probes::arm(addr, ENTRY, probes::count);
        calls(addr).with_lease(|| {
            with_attach_writer(|| {
                in_forked_child(|| {
                    let b = HITS.load(Relaxed);
                    add_two(40) == 42
                        && HITS.load(Relaxed) == b
                        && with_attach_writer(|| ()).is_none()
                });
                assert!(with_attach_writer(|| ()).is_none());
            })
            .unwrap();
            assert_eq!(remove(id), -EBUSY);
        });
        let b = HITS.load(Relaxed);
        assert_eq!(
            (add_two(40), HITS.load(Relaxed), remove(id)),
            (42, b + 1, 0)
        );
    }

    #[test]
    fn fork_preserves_only_calling_thread_frames_until_unwind() {
        let _registry = REGISTRY.lock().unwrap();
        static FORK_PID: AtomicI32 = AtomicI32::new(-1);
        static ID: AtomicI32 = AtomicI32::new(0);
        let addr = add_two as Ptr as usize;
        let id = probes::arm(addr, ENTRY, |_: &arch::Regs| unsafe {
            let pid = calls(add_two as Ptr as usize).with_lease(|| fork());
            if pid == 0 {
                alarm(2);
                // The nested lease has unwound, but dispatch still owns one.
                if remove(ID.load(Relaxed)) != -EBUSY {
                    _exit(1);
                }
            }
            FORK_PID.store(pid, Relaxed);
            0
        });
        ID.store(id, Relaxed);
        // Fork with a second thread holding a lease on this exact point.
        let (done, ready) = (AtomicBool::new(false), std::sync::Barrier::new(2));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                calls(addr).with_lease(|| {
                    ready.wait();
                    while !done.load(Acquire) {
                        std::thread::yield_now();
                    }
                })
            });
            ready.wait();
            let (result, pid) = (add_two(40), FORK_PID.load(Relaxed));
            if pid == 0 {
                unsafe { _exit(i32::from(result != 42 || remove(id) != 0)) };
            }
            done.store(true, Release);
            wait_for_child(pid);
            assert_eq!(result, 42);
        });
        assert_eq!(remove(id), 0);
    }

    #[test]
    fn retained_records_have_independent_aligned_storage() {
        let _registry = REGISTRY.lock().unwrap();
        let (first, second) = (retain(42_u64).unwrap(), retain([1u64; 8192]).unwrap());
        assert!(from_ref(first).is_aligned() && from_ref(second).is_aligned());
        assert_eq!((*first, second[8191]), (42, 1));
    }

    #[test]
    fn detach_drains_active_callback_and_preserves_other_owner() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as Ptr as usize;
        let first = probes::arm(addr, ENTRY, wait_for_detach);
        let second = probes::arm(addr, ENTRY, wait_for_detach);
        let other = probes::arm(addr, ENTRY, entered);
        let code = code_for(addr).unwrap();
        let caller = std::thread::spawn(|| add_two(40));
        while !IN_CALLBACK.load(SeqCst) && !caller.is_finished() {
            std::thread::yield_now();
        }
        let busy = remove(first);
        RELEASE.store(true, Release);
        assert_eq!(
            (caller.join().unwrap(), busy, IN_CALLBACK.load(SeqCst)),
            (42, -EBUSY, false)
        );
        detach(first);
        detach(second);
        assert!(code.armed.get());
        assert_eq!((remove(first), remove(second)), (-ENOENT, -ENOENT));
        let hits = HITS.load(Relaxed);
        assert_eq!((add_two(41), HITS.swap(hits, Relaxed)), (43, hits + 1));
        detach(other);
        assert!(!code.armed.get() && remove(other) == -ENOENT);
    }

    #[test]
    fn entry_return_override_and_restore() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_one as Ptr as usize;
        #[cfg(target_arch = "riscv64")]
        let (addr, before) = (probes::riscv::split(addr), SPLITS.load(Relaxed));
        let attach = |k| probes::try_attach(addr, k, if k == RETURN { returned } else { entered });
        let hits = HITS.load(Relaxed);
        let entry = attach(ENTRY);
        assert!(entry > 0);
        with_attach_writer(|| assert_eq!((attach(RETURN), remove(entry)), (-EBUSY, -EBUSY)))
            .unwrap();
        let leave = attach(RETURN);
        assert!(leave > 0 && leave != entry && attach(OVERRIDE) == -EEXIST);
        probes::workers(4, |_| {
            for _ in 0..100 {
                assert_eq!(add_one(41), 42);
            }
        });
        assert_eq!(HITS.load(Relaxed) - hits, 800);
        detach(entry);
        detach(leave);
        let filter = attach(OVERRIDE);
        assert!(filter > 0 && add_one(41) == 123);
        detach(filter);
        assert_eq!(add_one(41), 42);
        #[cfg(target_arch = "riscv64")]
        assert_eq!(SPLITS.load(Relaxed), before + 4);
    }
}
