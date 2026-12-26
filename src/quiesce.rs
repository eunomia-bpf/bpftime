//! Linux live text publication. The writer already masks signals. Only static
//! storage, lock-free atomics and raw syscalls are reachable from the handler.
use super::{abi, sys, with_proc, Result, Sys::*, ARM};
use crate::engine::{lifecycle, maps};
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};

static QUIESCE_LOCK: AtomicBool = AtomicBool::new(false);
static WAKE: AtomicU32 = AtomicU32::new(0);
const LEAVING: usize = 1 << 31;
struct Slot(AtomicUsize, AtomicUsize);
static SLOTS: [Slot; 1024] = [const { Slot(AtomicUsize::new(0), AtomicUsize::new(0)) }; 1024];

fn futex(op: usize, value: usize) {
    // A short relative wait also covers a denied/lost wake. Always recheck
    // the release flag on return (including EINTR, EAGAIN and timeout).
    let (ts, addr) = ([0usize, 5_000_000], WAKE.as_ptr() as usize);
    unsafe { sys(Futex, [addr, op, value, ts.as_ptr() as usize, 0, 0]) };
}

unsafe extern "C" fn park(_: i32, _: usize, context: *const u8) {
    let tid = unsafe { sys(Tid, [0; 6]) } as usize;
    if let Some(slot) = SLOTS.iter().find(|s| s.0.load(Acquire) == tid) {
        // SAFETY: SA_SIGINFO supplies the aligned kernel ucontext_t.
        let pc = unsafe {
            context
                .add(abi::SIGNAL_PC[ARM as usize])
                .cast::<usize>()
                .read()
        };
        slot.1.store(pc, Release);
        while WAKE.load(Acquire) == 0 {
            futex(abi::FUTEX_WAIT_PRIVATE, 0);
        }
        slot.0.store(tid | LEAVING, Release);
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
    let (mut old, set) = ([0; 4], new.map_or(0, |a| a.as_ptr() as usize));
    let args = [sig, set, old.as_mut_ptr() as usize, abi::SIGSET_SIZE, 0, 0];
    (0..3)
        .any(|_| unsafe { sys(Action, args) } == 0)
        .then_some(old)
        .ok_or(abi::EOPNOTSUPP)
}

fn install(top: usize) -> Result<(usize, SigAction)> {
    #[cfg(target_arch = "x86_64")]
    let (flag, restorer) = (abi::SA_RESTORER, restore_rt as *const () as usize);
    // Without SA_RESTORER Linux arm64 supplies the vDSO sigtramp (syscall 139).
    #[cfg(target_arch = "aarch64")]
    let (flag, restorer) = (0, 0);
    let flags = abi::SA_SIGINFO | abi::SA_RESTART | flag;
    let handler = [park as *const () as usize, flags, restorer, usize::MAX];
    for sig in (37..=top).rev() {
        if action(sig, None)?[0] != 0 {
            continue;
        }
        let old = action(sig, Some(&handler))?;
        if old[0] != 0 {
            action(sig, Some(&old)).map_err(|_| abi::EIO)?;
            return Err(abi::EBUSY);
        }
        return Ok((sig, old));
    }
    Err(abi::EOPNOTSUPP)
}

fn now() -> Result<usize> {
    let mut ts = [0usize; 2];
    ensure!(
        unsafe { sys(Clock, [1, ts.as_mut_ptr() as usize, 0, 0, 0, 0]) } == 0,
        abi::EOPNOTSUPP
    );
    Ok(ts[0].wrapping_mul(1_000_000_000).wrapping_add(ts[1]))
}

fn pause(deadline: usize) -> Result<()> {
    ensure!(now()? < deadline, abi::EBUSY);
    unsafe { sys(Yield, [0; 6]) };
    Ok(())
}

// Linux dirent64: d_reclen at 16, d_type at 18, then a NUL-terminated d_name.
fn dirent(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let len = u16::from_ne_bytes(data.get(16..18)?.try_into().ok()?) as usize;
    let name = data.get(19..len)?;
    let end = name.iter().position(|&b| b == 0)?;
    Some((name.get(..end)?, data.get(len..)?))
}

fn number(bytes: &[u8], radix: u32) -> Result<usize> {
    let digits = core::str::from_utf8(bytes).map_err(|_| abi::EBUSY)?;
    usize::from_str_radix(digits, radix).map_err(|_| abi::EBUSY)
}

fn status(path: &CStr, field: &[u8], radix: u32) -> Result<usize> {
    let (mut raw, mut len, mut dup) = ([0u8; 64], None, false);
    let scan = |line: &[u8], trunc: bool| {
        if let Some(v) = line.strip_prefix(field).map(<[u8]>::trim_ascii) {
            ensure!(!trunc, abi::EBUSY);
            dup |= len.is_some();
            if !dup {
                raw.get_mut(..v.len()).ok_or(abi::EBUSY)?.copy_from_slice(v);
                len = Some(v.len());
            }
        }
        Ok(dup)
    };
    super::each_line(path, scan).map_err(|_| abi::EBUSY)?;
    let slice = maps::unique_field(len.and_then(|n| raw.get(..n)), dup)?;
    number(slice, radix)
}

// /proc/<tid>/status reports the individual task's signal mask.
fn blocked(mut tid: usize, sig: usize) -> Result<bool> {
    let (mut path, mut at) = (*b"/proc/0000000000/status\0", 16);
    while tid != 0 && at > 6 {
        at -= 1;
        (path[at], tid) = (b'0' + (tid % 10) as u8, tid / 10);
    }
    path[at - 6..at].copy_from_slice(b"/proc/");
    let name = CStr::from_bytes_with_nul(&path[at - 6..]).map_err(|_| abi::EBUSY)?;
    Ok(status(name, b"SigBlk:", 16)? & (1 << (sig - 1)) != 0)
}

#[derive(Default)]
struct Round {
    pid: usize,
    me: usize,
    sig: usize,
    deadline: usize,
    used: usize,
    masked: bool,
}

impl Round {
    fn signal(&self, tid: usize, sig: usize) -> isize {
        unsafe { sys(Signal, [self.pid, tid, sig, 0, 0, 0]) }
    }

    fn invite(&mut self, tid: usize) -> Result<()> {
        if SLOTS
            .get(..self.used)
            .ok_or(abi::EOPNOTSUPP)?
            .iter()
            .any(|s| s.0.load(Relaxed) == tid)
        {
            return Ok(());
        }
        let slot = SLOTS.get(self.used).ok_or(abi::EOPNOTSUPP)?;
        // Never queue a signal already known to be blocked. A racing mask
        // change after this check is covered by the same drain as late entry.
        ensure!(!blocked(tid, self.sig).map_err(|_| abi::EBUSY)?, {
            self.masked = true;
            abi::EBUSY
        });
        slot.1.store(0, Relaxed);
        slot.0.store(tid, Release);
        ensure!(self.signal(tid, self.sig) == 0, {
            slot.0.store(0, Relaxed);
            abi::EBUSY
        });
        self.used += 1;
        Ok(())
    }

    fn scan(&mut self, fd: usize) -> Result<usize> {
        let (mut seen, mut found_self, mut buf) = (0, false, [0u8; 2048]);
        loop {
            ensure!(now()? < self.deadline, abi::EBUSY);
            let n = unsafe { sys(Tasks, [fd, buf.as_mut_ptr() as usize, buf.len(), 0, 0, 0]) };
            if n == 0 {
                ensure!(found_self, abi::EOPNOTSUPP);
                return Ok(seen);
            }
            let mut data = buf.get(..n as usize).ok_or(abi::EOPNOTSUPP)?;
            while !data.is_empty() {
                let (name, tail) = dirent(data).ok_or(abi::EBUSY)?;
                data = tail;
                if name == b"." || name == b".." {
                    continue;
                }
                let tid = number(name, 10)?;
                ensure!(tid != 0 && tid < LEAVING, abi::EBUSY);
                if tid == self.me {
                    found_self = true;
                } else {
                    self.invite(tid)?;
                    seen += 1;
                }
            }
        }
    }

    fn park_all(&mut self, start: usize, end: usize) -> Result<bool> {
        let count = || status(c"/proc/self/status", b"Threads:", 10);
        for pass in 0..8 {
            let parked = self.used;
            let before = count()?;
            let seen = with_proc(c"/proc/self/task", |fd| self.scan(fd))?;
            let slots = SLOTS.get(..self.used).ok_or(abi::EBUSY)?;
            // A directory cursor can skip a survivor during thread exit.
            // Only a fresh scan bracketed by matching kernel counts suffices.
            if pass != 0 && lifecycle::snapshot(parked, self.used, seen, before, count()?) {
                ensure!(now()? < self.deadline, abi::EBUSY);
                let ok = |s: &Slot| lifecycle::pc_disjoint(s.1.load(Acquire), start, end);
                return Ok(slots.iter().all(ok));
            }
            for slot in slots {
                while slot.1.load(Acquire) == 0 {
                    pause(self.deadline)?;
                    let tid = slot.0.load(Relaxed);
                    ensure!(self.signal(tid, 0) != abi::ESRCH, abi::EBUSY);
                }
            }
        }
        Err(abi::EBUSY)
    }

    fn release(&mut self) -> Result<()> {
        WAKE.store(1, Release);
        futex(abi::FUTEX_WAKE_PRIVATE, i32::MAX as usize);
        // Start a separate grace period even when publication timed out.
        let drain_by = now()?.saturating_add(100_000_000);
        // Every successful send owns its slot until thread death or kernel
        // signal return. LEAVING alone still permits execution in our DSO.
        for slot in SLOTS.iter().take(self.used) {
            let mut tid = slot.0.load(Acquire) & !LEAVING;
            while tid != 0 {
                let (dead, lv) = (
                    self.signal(tid, 0) == abi::ESRCH,
                    slot.0.load(Acquire) & LEAVING != 0,
                );
                if lifecycle::drained(dead, lv, !dead && lv && blocked(tid, self.sig) == Ok(false))
                {
                    tid = 0;
                    continue;
                }
                pause(drain_by)?;
            }
            slot.0.store(0, Relaxed);
        }
        self.used = 0;
        Ok(())
    }

    fn settle(
        &mut self,
        lo: usize,
        hi: usize,
        f: &mut Option<impl FnOnce() -> Result<i32>>,
    ) -> Result<i32> {
        for _ in 0..16 {
            (self.masked, _) = (false, WAKE.store(0, Release));
            let ready = self.park_all(lo, hi);
            ensure!(
                !(self.masked
                    && (37..self.sig)
                        .rev()
                        .any(|s| action(s, None).is_ok_and(|a| a[0] == 0))),
                abi::EBUSY
            );
            if !matches!(ready, Ok(false) | Err(abi::EBUSY)) {
                return ready.and_then(|_| (f.take().ok_or(abi::EBUSY)?)());
            }
            // A just-joined task can remain visible with a blocked mask until
            // kernel exit completes. Retry only after draining every accepted send.
            if self.release().is_err() || pause(self.deadline).is_err() {
                break;
            }
        }
        self.masked = false;
        Err(abi::EBUSY)
    }

    fn finish(&mut self, old: SigAction, result: Result<i32>, keep_lock: bool) -> Result<i32> {
        // Serialized disposition changes let us restore directly. Keep the lock
        // poisoned unless both drain and disposition restore succeed.
        let clean = self.release().is_ok() && action(self.sig, Some(&old)).is_ok();
        let (poison, status) = lifecycle::finish(clean, result);
        QUIESCE_LOCK.store(poison || keep_lock, Release);
        status
    }
}

pub fn with_quiesced_threads(
    start: usize,
    end: usize,
    commit: impl FnOnce() -> Result<i32>,
) -> Result<i32> {
    let deadline = now()?.saturating_add(90_000_000);
    let (pid, me) = unsafe { (sys(Pid, [0; 6]), sys(Tid, [0; 6])) };
    ensure!(pid > 0 && me > 0, abi::EOPNOTSUPP);
    ensure!(!QUIESCE_LOCK.swap(true, Acquire), abi::EBUSY);
    let (mut top, mut commit) = (64usize, Some(commit));
    let mut round = Round {
        pid: pid as usize,
        me: me as usize,
        deadline,
        ..Default::default()
    };
    loop {
        let (sig, old) = install(top)
            .inspect_err(|&e| QUIESCE_LOCK.store(e == abi::EIO, Release))
            .map_err(|e| {
                if top < 64 && e != abi::EIO {
                    abi::EBUSY
                } else {
                    e
                }
            })?;
        (round.sig, round.masked) = (sig, false);
        let res = round.settle(start, end, &mut commit);
        let retry = round.masked && res.is_err() && sig > 37 && now().is_ok_and(|t| t < deadline);
        let status = round.finish(old, res, retry);
        if !retry || status == Err(abi::EIO) {
            return status;
        }
        top = sig - 1;
    }
}

#[cfg(test)]
#[path = "../tests/linux/quiesce.rs"]
mod tests;
