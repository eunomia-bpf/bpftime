//! Linux live text publication. The writer already masks signals. Only static
//! storage, lock-free atomics and raw syscalls are reachable from the handler.
use super::{abi, syscall, with_proc, Call::Thread, Result, ThreadCall::*, ARM};
use crate::lifecycle;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};

static QUIESCE_LOCK: AtomicBool = AtomicBool::new(false);
static RELEASE_GEN: AtomicU32 = AtomicU32::new(0);
static PARKED: AtomicUsize = AtomicUsize::new(0);
static EXITED: AtomicUsize = AtomicUsize::new(0);

struct Slot {
    // High half: generation. Low half: positive Linux TID and a claim bit.
    ticket: AtomicUsize,
    pc: AtomicUsize,
}
const CLAIMED: usize = 1 << 31;
static SLOTS: [Slot; 1024] = [const {
    Slot {
        ticket: AtomicUsize::new(0),
        pc: AtomicUsize::new(0),
    }
}; 1024];

fn futex(op: usize, value: usize) {
    // A short relative wait also covers a denied/lost wake. Always recheck
    // the generation on return (including EINTR, EAGAIN and timeout).
    let timeout = [0usize, 5_000_000];
    let addr = RELEASE_GEN.as_ptr() as usize;
    let args = [addr, op, value, timeout.as_ptr() as usize, 0, 0];
    unsafe { syscall(Thread(Futex, args)) };
}

unsafe extern "C" fn park(_: i32, _: usize, context: *const u8) {
    let generation = RELEASE_GEN.load(Acquire);
    let tid = unsafe { syscall(Thread(Tid, [0; 6])) };
    if tid <= 0 {
        return;
    }
    let key = ((generation as usize) << 32) | tid as usize;
    for slot in &SLOTS {
        if slot.ticket.load(Relaxed) != key {
            continue;
        }
        if slot
            .ticket
            .compare_exchange(key, key | CLAIMED, AcqRel, Relaxed)
            .is_err()
        {
            return;
        }
        // SAFETY: the third SA_SIGINFO argument points to the kernel's
        // ucontext_t. Both saved PC fields are naturally aligned.
        let pc = unsafe {
            context
                .add(abi::SIGNAL_PC[ARM as usize])
                .cast::<usize>()
                .read()
        };
        slot.pc.store(pc, Relaxed);
        PARKED.fetch_add(1, AcqRel);
        while RELEASE_GEN.load(Acquire) == generation {
            futex(abi::FUTEX_WAIT_PRIVATE, generation as usize);
        }
        if EXITED.fetch_add(1, AcqRel) == usize::MAX {
            finish();
        }
        return;
    }
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "C" fn restore_rt() -> ! {
    core::arch::naked_asm!("mov eax, 15", "syscall");
}

// Kernel sigaction (both LP64 ABIs): handler, flags, restorer, mask.
type SigAction = [usize; 4];
fn action(sig: usize, new: Option<&SigAction>) -> Result<SigAction> {
    let mut old = [0; 4];
    let set = new.map_or(0, |a| a.as_ptr() as usize);
    let args = [sig, set, old.as_mut_ptr() as usize, abi::SIGSET_SIZE, 0, 0];
    ensure!(
        unsafe { syscall(Thread(Action, args)) } == 0,
        abi::EOPNOTSUPP
    );
    Ok(old)
}

// Written under QUIESCE_LOCK before publishing tickets. A delayed last
// handler can complete teardown without accessing the patcher's stack.
static mut SAVED: (usize, SigAction) = (0, [0; 4]);

fn install() -> Result<usize> {
    #[cfg(target_arch = "x86_64")]
    let (flag, restorer) = (abi::SA_RESTORER, restore_rt as *const () as usize);
    // Without SA_RESTORER Linux arm64 supplies the vDSO sigtramp (syscall 139).
    #[cfg(target_arch = "aarch64")]
    let (flag, restorer) = (0, 0);
    let handler = [
        park as *const () as usize,
        abi::SA_SIGINFO | abi::SA_RESTART | flag,
        restorer,
        usize::MAX,
    ];
    for sig in (37..=64).rev() {
        if action(sig, None)?[0] != 0 {
            continue;
        }
        let old = action(sig, Some(&handler))?;
        if old[0] != 0 {
            action(sig, Some(&old))?;
            return Err(abi::EBUSY);
        }
        unsafe { SAVED = (sig, old) };
        return Ok(sig);
    }
    Err(abi::EOPNOTSUPP)
}

fn finish() {
    // SAFETY: only the writer or the last admitted handler owns the lock.
    let (sig, old) = unsafe { SAVED };
    // Linux do_sigaction(SIG_IGN) flushes even blocked per-thread pending
    // signals under siglock. Restoring SIG_DFL directly could kill the host
    // after a timeout. Never restore the default if cancellation failed.
    if let Ok(current) = action(sig, None) {
        if current[0] == park as *const () as usize && action(sig, Some(&[1, 0, 0, 0])).is_ok() {
            let _ = action(sig, Some(&old));
        }
    }
    QUIESCE_LOCK.store(false, Release);
}

fn now() -> Result<usize> {
    let mut ts = [0usize; 2];
    let args = [1, ts.as_mut_ptr() as usize, 0, 0, 0, 0]; // CLOCK_MONOTONIC
    ensure!(
        unsafe { syscall(Thread(Clock, args)) } == 0,
        abi::EOPNOTSUPP
    );
    Ok(ts[0].wrapping_mul(1_000_000_000).wrapping_add(ts[1]))
}

fn pause(deadline: usize) -> Result<()> {
    ensure!(now()? < deadline, abi::EBUSY);
    unsafe { syscall(Thread(Yield, [0; 6])) };
    Ok(())
}

// Linux dirent64: d_reclen at 16, d_type at 18, then a NUL-terminated d_name.
fn dirent(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let len = u16::from_ne_bytes(data.get(16..18)?.try_into().ok()?) as usize;
    let name = data.get(19..len)?;
    let end = name.iter().position(|&b| b == 0)?;
    Some((name.get(..end)?, data.get(len..)?))
}

struct Round {
    pid: usize,
    me: usize,
    sig: usize,
    deadline: usize,
    used: usize,
    expected: usize,
}

impl Round {
    fn signal(&self, tid: usize, sig: usize) -> isize {
        unsafe { syscall(Thread(Signal, [self.pid, tid, sig, 0, 0, 0])) }
    }

    fn invite(&mut self, tid: usize) -> Result<()> {
        let key = ((RELEASE_GEN.load(Relaxed) as usize) << 32) | tid;
        let used = SLOTS.get(..self.used).ok_or(abi::EBUSY)?;
        if used
            .iter()
            .any(|s| s.ticket.load(Relaxed) & !CLAIMED == key)
        {
            return Ok(());
        }
        let slot = SLOTS.get(self.used).ok_or(abi::EOPNOTSUPP)?;
        slot.ticket.store(key, Release);
        self.used += 1;
        self.expected += 1;
        match self.signal(tid, self.sig) {
            0 => Ok(()),
            abi::ESRCH => {
                self.retire(slot, key);
                Ok(())
            }
            _ => Err(abi::EBUSY),
        }
    }

    fn retire(&mut self, slot: &Slot, key: usize) {
        if slot
            .ticket
            .compare_exchange(key, 0, AcqRel, Relaxed)
            .is_ok()
        {
            self.expected -= 1;
        }
    }

    fn scan(&mut self, fd: usize) -> Result<()> {
        let mut found_self = false;
        let mut buf = [0u8; 2048];
        loop {
            ensure!(now()? < self.deadline, abi::EBUSY);
            let args = [fd, buf.as_mut_ptr() as usize, buf.len(), 0, 0, 0];
            let n = unsafe { syscall(Thread(Tasks, args)) };
            if n == 0 {
                ensure!(found_self, abi::EOPNOTSUPP);
                return Ok(());
            }
            let mut data = buf.get(..n as usize).ok_or(abi::EOPNOTSUPP)?;
            while !data.is_empty() {
                let (name, tail) = dirent(data).ok_or(abi::EBUSY)?;
                data = tail;
                if name == b"." || name == b".." {
                    continue;
                }
                let tid = name.iter().try_fold(0usize, |v, b| {
                    ensure!(b.is_ascii_digit() && v < CLAIMED, abi::EBUSY);
                    Ok(v * 10 + (b - b'0') as usize)
                })?;
                ensure!(tid != 0 && tid < CLAIMED, abi::EBUSY);
                if tid == self.me {
                    found_self = true;
                } else {
                    self.invite(tid)?;
                }
            }
        }
    }

    fn park_all(&mut self, start: usize, end: usize) -> Result<bool> {
        for pass in 0..8 {
            let before = self.used;
            with_proc(c"/proc/self/task", |fd| self.scan(fd))?;
            let slots = SLOTS.get(..self.used).ok_or(abi::EBUSY)?;
            while PARKED.load(Acquire) != self.expected {
                pause(self.deadline)?;
                // A successful send can race with exit before delivery.
                for slot in slots {
                    let key = slot.ticket.load(Acquire);
                    if key != 0
                        && key & CLAIMED == 0
                        && self.signal(key as u32 as usize, 0) == abi::ESRCH
                    {
                        self.retire(slot, key);
                    }
                }
            }
            if pass != 0 && before == self.used {
                ensure!(now()? < self.deadline, abi::EBUSY);
                return Ok(slots.iter().all(|s| {
                    s.ticket.load(Relaxed) == 0
                        || lifecycle::pc_disjoint(s.pc.load(Relaxed), start, end)
                }));
            }
        }
        Err(abi::EBUSY)
    }

    fn release(&mut self) -> bool {
        // Close admission first. A racing CAS either fails or is included in
        // the drain count, even if the handler has not yet incremented PARKED.
        let admitted = SLOTS
            .iter()
            .take(self.used)
            .filter(|s| s.ticket.swap(0, AcqRel) & CLAIMED != 0)
            .count();
        RELEASE_GEN.fetch_add(1, Release);
        futex(abi::FUTEX_WAKE_PRIVATE, i32::MAX as usize);
        self.used = 0;
        self.expected = 0;
        while EXITED.load(Acquire) != admitted {
            if pause(self.deadline.saturating_add(10_000_000)).is_err() {
                // A descheduled sibling must not stall the writer indefinitely.
                // Convert EXITED to a negative remaining count. Whichever side
                // reaches zero owns final restoration and unlock.
                return EXITED.fetch_sub(admitted, AcqRel) == admitted;
            }
        }
        true
    }
}

pub fn with_quiesced_threads(
    start: usize,
    end: usize,
    commit: impl FnOnce() -> Result<i32>,
) -> Result<i32> {
    let deadline = now()?.saturating_add(90_000_000);
    let (pid, me) = unsafe { (syscall(Thread(Pid, [0; 6])), syscall(Thread(Tid, [0; 6]))) };
    ensure!(pid > 0 && me > 0, abi::EOPNOTSUPP);
    ensure!(!QUIESCE_LOCK.swap(true, Acquire), abi::EBUSY);
    let sig = install().inspect_err(|_| QUIESCE_LOCK.store(false, Release))?;
    let mut round = Round {
        pid: pid as usize,
        me: me as usize,
        sig,
        deadline,
        used: 0,
        expected: 0,
    };
    for _ in 0..16 {
        PARKED.store(0, Relaxed);
        EXITED.store(0, Relaxed);
        match round.park_all(start, end) {
            Ok(false) => {
                if !round.release() {
                    return Err(abi::EBUSY);
                }
                if pause(deadline).is_err() {
                    break;
                }
            }
            ready => {
                let result = ready.and_then(|_| commit());
                if round.release() {
                    finish();
                }
                return result;
            }
        }
    }
    finish();
    Err(abi::EBUSY)
}
