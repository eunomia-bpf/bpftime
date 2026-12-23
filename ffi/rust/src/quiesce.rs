//! Linux live text publication. The writer already masks signals. Only static
//! storage, lock-free atomics and raw syscalls are reachable from the handler.
use super::{abi, syscall, with_proc, Call::Thread, Result, ThreadCall::*, ARM};
use crate::lifecycle;
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};

static QUIESCE_LOCK: AtomicBool = AtomicBool::new(false);
static WAKE: AtomicU32 = AtomicU32::new(0);
const LEAVING: usize = 1 << 31;
struct Slot {
    tid: AtomicUsize,
    pc: AtomicUsize,
}
static SLOTS: [Slot; 1024] = [const {
    Slot {
        tid: AtomicUsize::new(0),
        pc: AtomicUsize::new(0),
    }
}; 1024];

fn futex(op: usize, value: usize) {
    // A short relative wait also covers a denied/lost wake. Always recheck
    // the release flag on return (including EINTR, EAGAIN and timeout).
    let timeout = [0usize, 5_000_000];
    let addr = WAKE.as_ptr() as usize;
    let args = [addr, op, value, timeout.as_ptr() as usize, 0, 0];
    unsafe { syscall(Thread(Futex, args)) };
}

unsafe extern "C" fn park(_: i32, _: usize, context: *const u8) {
    let tid = unsafe { syscall(Thread(Tid, [0; 6])) } as usize;
    if let Some(slot) = SLOTS.iter().find(|s| s.tid.load(Acquire) == tid) {
        // SAFETY: SA_SIGINFO supplies the aligned kernel ucontext_t.
        let offset = abi::SIGNAL_PC[ARM as usize];
        let pc = unsafe { context.add(offset).cast::<usize>().read() };
        slot.pc.store(pc, Release);
        while WAKE.load(Acquire) == 0 {
            futex(abi::FUTEX_WAIT_PRIVATE, 0);
        }
        slot.tid.store(tid | LEAVING, Release);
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
    for _ in 0..3 {
        if unsafe { syscall(Thread(Action, args)) } == 0 {
            return Ok(old);
        }
    }
    Err(abi::EOPNOTSUPP)
}

fn install() -> Result<(usize, SigAction)> {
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
            action(sig, Some(&old)).map_err(|_| abi::EIO)?;
            return Err(abi::EBUSY);
        }
        return Ok((sig, old));
    }
    Err(abi::EOPNOTSUPP)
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

fn number(bytes: &[u8], radix: u32) -> Result<usize> {
    let digits = core::str::from_utf8(bytes).map_err(|_| abi::EBUSY)?;
    usize::from_str_radix(digits, radix).map_err(|_| abi::EBUSY)
}

fn status(path: &CStr, field: &[u8], radix: u32) -> Result<usize> {
    let mut buf = [0u8; 8192];
    let n = unsafe { super::read_proc(path, buf.as_mut_ptr(), buf.len(), true)? };
    let mut fields = buf
        .get(..n)
        .ok_or(abi::EBUSY)?
        .split(|&c| c == b'\n')
        .filter_map(|line| line.strip_prefix(field));
    let value = fields.next().ok_or(abi::EBUSY)?;
    ensure!(fields.next().is_none(), abi::EBUSY);
    number(value.trim_ascii(), radix)
}

// /proc/<tid>/status reports the individual task's signal mask.
fn blocked(mut tid: usize, sig: usize) -> Result<bool> {
    let mut path = *b"/proc/0000000000/status\0";
    let mut at = 16;
    while tid != 0 && at > 6 {
        at -= 1;
        path[at] = b'0' + (tid % 10) as u8;
        tid /= 10;
    }
    path[at - 6..at].copy_from_slice(b"/proc/");
    let name = CStr::from_bytes_with_nul(&path[at - 6..]).map_err(|_| abi::EBUSY)?;
    Ok(status(name, b"SigBlk:", 16)? & (1 << (sig - 1)) != 0)
}

struct Round {
    pid: usize,
    me: usize,
    sig: usize,
    deadline: usize,
    used: usize,
}

impl Round {
    fn signal(&self, tid: usize, sig: usize) -> isize {
        unsafe { syscall(Thread(Signal, [self.pid, tid, sig, 0, 0, 0])) }
    }

    fn invite(&mut self, tid: usize) -> Result<()> {
        let mut slots = SLOTS.iter().take(self.used);
        if slots.any(|s| s.tid.load(Relaxed) == tid) {
            return Ok(());
        }
        let slot = SLOTS.get(self.used).ok_or(abi::EOPNOTSUPP)?;
        // Never queue a signal already known to be blocked. A racing mask
        // change after this check is covered by the same drain as late entry.
        ensure!(blocked(tid, self.sig) == Ok(false), abi::EBUSY);
        slot.pc.store(0, Relaxed);
        slot.tid.store(tid, Release);
        if self.signal(tid, self.sig) != 0 {
            slot.tid.store(0, Relaxed);
            return Err(abi::EBUSY);
        }
        self.used += 1;
        Ok(())
    }

    fn scan(&mut self, fd: usize) -> Result<usize> {
        let (mut seen, mut found_self) = (0, false);
        let mut buf = [0u8; 2048];
        loop {
            ensure!(now()? < self.deadline, abi::EBUSY);
            let args = [fd, buf.as_mut_ptr() as usize, buf.len(), 0, 0, 0];
            let n = unsafe { syscall(Thread(Tasks, args)) };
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
            let stable = pass != 0 && parked == self.used && seen == parked;
            if stable && before == parked + 1 && count()? == before {
                ensure!(now()? < self.deadline, abi::EBUSY);
                return Ok(slots
                    .iter()
                    .all(|s| lifecycle::pc_disjoint(s.pc.load(Acquire), start, end)));
            }
            for slot in slots {
                while slot.pc.load(Acquire) == 0 {
                    pause(self.deadline)?;
                    let tid = slot.tid.load(Relaxed);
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
            let tid = slot.tid.load(Acquire) & !LEAVING;
            while self.signal(tid, 0) != abi::ESRCH {
                if slot.tid.load(Acquire) & LEAVING != 0 && blocked(tid, self.sig) == Ok(false) {
                    break;
                }
                pause(drain_by)?;
            }
            slot.tid.store(0, Relaxed);
        }
        self.used = 0;
        Ok(())
    }

    fn finish(&mut self, old: SigAction, result: Result<i32>) -> Result<i32> {
        // Serialized disposition changes let us restore directly. On failure
        // poison the lock and preserve ownership of any already-published site.
        if self.release().is_err() || action(self.sig, Some(&old)).is_err() {
            // A failed RX restore takes precedence over cleanup.
            return result.map_or(Err(abi::EIO), |rx| Ok(if rx == 0 { abi::EIO } else { rx }));
        }
        QUIESCE_LOCK.store(false, Release);
        result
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
    let (sig, old) = install().inspect_err(|&e| QUIESCE_LOCK.store(e == abi::EIO, Release))?;
    let mut round = Round {
        pid: pid as usize,
        me: me as usize,
        sig,
        deadline,
        used: 0,
    };
    let mut result = Err(abi::EBUSY);
    for _ in 0..16 {
        WAKE.store(0, Release);
        let ready = round.park_all(start, end);
        // A just-joined task can remain visible with a blocked mask until
        // kernel exit completes. Retry only after draining every accepted send.
        if matches!(ready, Ok(false) | Err(abi::EBUSY)) {
            round.release().map_err(|_| abi::EIO)?;
            if pause(deadline).is_err() {
                break;
            }
            continue;
        }
        result = ready.and_then(|_| commit());
        break;
    }
    round.finish(old, result)
}

#[cfg(test)]
#[path = "../tests/linux/quiesce.rs"]
mod tests;
