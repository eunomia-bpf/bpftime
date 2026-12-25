//! Linux raw-syscall OS backend.
//!
//! Every kernel call bypasses libc wrappers so host `errno`, heap allocators,
//! and potentially hooked libc functions (`mmap`, `mprotect`, `openat`, `read`)
//! are never disturbed.
use super::{errno, layout, Result, ARM};
use crate::engine::{abi, maps};
use core::{arch::asm, ffi::CStr};

#[path = "quiesce.rs"]
mod quiesce;
pub use quiesce::with_quiesced_threads;

const NR: [usize; 6] = if ARM { abi::ARM_NR } else { abi::INTEL_NR };
type Args = [usize; 6];
#[repr(usize)]
enum Sys {
    Map = NR[abi::SYS_MMAP],
    Unmap = NR[abi::SYS_MUNMAP],
    Open = NR[abi::SYS_OPENAT],
    Read = NR[abi::SYS_READ],
    Close = NR[abi::SYS_CLOSE],
    Mask = abi::sigprocmask(ARM),
    #[cfg(target_arch = "x86_64")]
    Shadow = abi::ARCH_PRCTL,
    Action = abi::RT_SIGACTION[ARM as usize],
    Pid = abi::GETPID[ARM as usize],
    Tid = abi::GETTID[ARM as usize],
    Tasks = abi::GETDENTS64[ARM as usize],
    Signal = abi::TGKILL[ARM as usize],
    Futex = abi::FUTEX[ARM as usize],
    Clock = abi::CLOCK_GETTIME[ARM as usize],
    Yield = abi::SCHED_YIELD[ARM as usize],
}

enum Call {
    Sys(Sys, Args),
    Protect(abi::VerifiedProtect, bool),
}

// No caller supplies a raw syscall number. Only Protect carries permissions.
#[inline(always)]
unsafe fn syscall(call: Call) -> isize {
    let (nr, args) = match call {
        Call::Sys(sys, a) => (sys as usize, a),
        Call::Protect(p, guarded) => {
            let flags = abi::linux_flags(p.flags(), guarded);
            (NR[abi::SYS_MPROTECT], [p.addr(), p.size(), flags, 0, 0, 0])
        }
    };
    let ret: isize;
    unsafe {
        #[cfg(target_arch = "x86_64")]
        asm!("syscall", inlateout("rax") nr => ret,
             in("rdi") args[0], in("rsi") args[1], in("rdx") args[2],
             in("r10") args[3], in("r8") args[4], in("r9") args[5],
             lateout("rcx") _, lateout("r11") _, options(nostack));
        #[cfg(target_arch = "aarch64")]
        asm!("svc 0", in("x8") nr, inlateout("x0") args[0] => ret,
             in("x1") args[1], in("x2") args[2], in("x3") args[3],
             in("x4") args[4], in("x5") args[5], options(nostack));
    }
    ret
}

#[inline(always)]
unsafe fn sys(s: Sys, a: Args) -> isize {
    unsafe { syscall(Call::Sys(s, a)) }
}

#[cfg(target_arch = "x86_64")]
pub fn check_leave() -> Result<()> {
    let mut status = 0usize;
    let args = [abi::SHSTK_STATUS, &raw mut status as usize, 0, 0, 0, 0];
    abi::check_leave(unsafe { sys(Sys::Shadow, args) }, status)
}

/// Allocate a private anonymous RW mapping; roll back immediately if the kernel
/// ignores `MAP_FIXED_NOREPLACE` and returns an unexpected address.
pub unsafe fn map(hint: usize, size: usize, fixed: bool) -> Result<usize> {
    let args = [hint, size, abi::RW, abi::map_flags(fixed), usize::MAX, 0];
    let ret = unsafe { sys(Sys::Map, args) };
    ensure!(ret >= 0, ret as i32);
    // Older kernels may ignore MAP_FIXED_NOREPLACE and honor only the hint.
    if !abi::accepted_address(ret as usize, hint, fixed) {
        unsafe { unmap(ret as usize, size) };
        return Err(abi::ENOMEM);
    }
    Ok(ret as usize)
}

pub unsafe fn unmap(addr: usize, size: usize) {
    unsafe { sys(Sys::Unmap, [addr, size, 0, 0, 0, 0]) };
}

pub struct Vm(pub bool);
pub fn vm() -> Result<Vm> {
    Ok(Vm(false))
}

impl Vm {
    #[inline(always)]
    pub unsafe fn protect(&self, p: abi::VerifiedProtect) -> i32 {
        unsafe { syscall(Call::Protect(p, self.0)) as i32 }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub unsafe fn flush(&self, _start: usize, _end: usize) {
        // Serialize the writer. Other CPUs still need a synchronized restart.
        unsafe {
            asm!("mfence", "mov rsi, rbx", "cpuid", "mov rbx, rsi",
                 inout("eax") 0 => _, out("ecx") _, out("edx") _, out("rsi") _, options(nostack));
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    pub unsafe fn flush(&self, start: usize, end: usize) {
        let ctr: usize;
        unsafe {
            asm!("mrs {}, ctr_el0", out(reg) ctr, options(nostack));
            let (data, inst) = abi::cache_lines(ctr);
            for addr in (start & !(data - 1)..end).step_by(data) {
                asm!("dc cvau, {}", in(reg) addr, options(nostack));
            }
            asm!("dsb ish", options(nostack));
            for addr in (start & !(inst - 1)..end).step_by(inst) {
                asm!("ic ivau, {}", in(reg) addr, options(nostack));
            }
            asm!("dsb ish", "isb", options(nostack));
        }
    }
}

/// Open a `/proc/*` pseudo-file with `O_CLOEXEC`, refusing stdio descriptors
/// (`fd < 3`) and closing the descriptor unconditionally on every exit path.
fn with_proc<T>(path: &CStr, read: impl FnOnce(usize) -> Result<T>) -> Result<T> {
    let fd = unsafe { sys(Sys::Open, abi::open_args(path.as_ptr() as usize)) };
    ensure!(fd >= 0, fd as i32);
    let res = if fd < abi::STDIO_FD_END {
        Err(abi::EBADF)
    } else {
        read(fd as usize)
    };
    unsafe { sys(Sys::Close, [fd as usize, 0, 0, 0, 0, 0]) };
    res
}

/// Stream `/proc/*` lines through bounded 512B+512B stack buffers,
/// retrying `EINTR` and skipping overlong path tails past the prefix buffer.
fn each_line(path: &CStr, visit: impl FnMut(&[u8], bool) -> Result<bool>) -> Result<()> {
    with_proc(path, |fd| {
        let step = |b: &mut [u8; 512]| unsafe {
            sys(Sys::Read, [fd, b.as_mut_ptr() as usize, 512, 0, 0, 0])
        };
        each_line_read(step, visit)
    })
}

fn each_line_read(
    mut read: impl FnMut(&mut [u8; 512]) -> isize,
    mut visit: impl FnMut(&[u8], bool) -> Result<bool>,
) -> Result<()> {
    let (mut chunk, mut line, mut used, mut trunc) = ([0u8; 512], [0u8; 512], 0, false);
    loop {
        let n = read(&mut chunk);
        if n == abi::EINTR {
            continue;
        }
        ensure!(n >= 0, n as i32);
        if n == 0 {
            if used != 0 || trunc {
                visit(line.get(..used).ok_or(abi::ENOSPC)?, trunc)?;
            }
            return Ok(());
        }
        let mut rest = chunk.get(..n as usize).ok_or(abi::ENOSPC)?;
        while !rest.is_empty() {
            let nl = rest.iter().position(|&c| c == b'\n');
            let at = nl.map_or(rest.len(), |i| i + 1);
            let (part, tail) = rest.split_at_checked(at).ok_or(abi::ENOSPC)?;
            rest = tail;
            if maps::push_line(&mut line, &mut used, &mut trunc, part) {
                let done = visit(line.get(..used).ok_or(abi::ENOSPC)?, trunc)?;
                (used, trunc) = (0, false);
                if done {
                    return Ok(());
                }
            }
        }
    }
}

// VmFlags belongs to the preceding VMA, including when two adjacent RX
// mappings differ only in BTI. Missing or truncated metadata fails closed.
#[cfg(any(target_arch = "aarch64", test))]
fn guarded(line: &[u8], at: usize, target: &mut bool, trunc: bool) -> Result<Option<bool>> {
    if let Some(flags) = line.strip_prefix(b"VmFlags:") {
        if *target {
            ensure!(!trunc, abi::ENOSPC);
            return Ok(Some(
                flags.split(u8::is_ascii_whitespace).any(maps::bti_token),
            ));
        }
    } else if maps::parse_line(line).is_some() {
        *target = maps::next_vma(*target, maps::lookup(line, at, 1).is_ok())?;
    }
    Ok(None)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn bti(at: usize) -> Result<bool> {
    if unsafe { aux_value(abi::AT_HWCAP2)? } & abi::HWCAP2_BTI == 0 {
        return Ok(false);
    }
    let (mut target, mut found) = (false, None);
    each_line(c"/proc/self/smaps", |l, t| {
        found = guarded(l, at, &mut target, t)?;
        Ok(found.is_some())
    })?;
    found.ok_or(abi::EOPNOTSUPP)
}

pub unsafe fn perms(addr: usize, len: usize) -> Result<usize> {
    let mut found = None;
    each_line(c"/proc/self/maps", |l, _| {
        found = maps::lookup(l, addr, len).ok();
        Ok(found.is_some())
    })?;
    found.ok_or(abi::EOPNOTSUPP)
}

pub unsafe fn candidates(target: usize, len: usize, page: usize) -> Result<([usize; 64], usize)> {
    let (mut out, mut n, mut low, mut cov) = ([0; 64], 0, 0, target);
    let end = target.checked_add(len).ok_or(abi::EOPNOTSUPP)?;
    each_line(c"/proc/self/maps", |line, _| {
        if let Some((a, z, p)) = maps::parse_line(line) {
            cov = maps::cover(cov, end, a, z, p, abi::RX);
            n = layout::candidate(&mut out, n, target, page, ARM, low, a);
            low = layout::larger(low, z);
        }
        Ok(false)
    })?;
    ensure!(target < end && cov == end, abi::EOPNOTSUPP);
    Ok((out, n))
}

unsafe fn aux_value(key: usize) -> Result<usize> {
    let mut data = [0usize; 128];
    let bytes = core::mem::size_of_val(&data);
    let n = with_proc(c"/proc/self/auxv", |fd| loop {
        let rc = unsafe { sys(Sys::Read, [fd, data.as_mut_ptr() as usize, bytes, 0, 0, 0]) };
        if rc != abi::EINTR {
            return match abi::read_step(0, bytes, rc, false) {
                abi::Read::Done(end) => Ok(end),
                abi::Read::Failed(err) => Err(err),
                abi::Read::More => Err(abi::ENOSPC),
            };
        }
    })?;
    layout::aux(data.get(..n / size_of::<usize>()).ok_or(abi::ENOSPC)?, key).map_err(errno)
}

pub unsafe fn page_size() -> Result<usize> {
    unsafe { aux_value(abi::AT_PAGESZ) }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool> {
    Ok(unsafe { aux_value(abi::AT_HWCAP)? } & abi::HWCAP_PACA != 0)
}

pub unsafe fn single_threaded() -> bool {
    let (mut found, mut ok) = (false, true);
    let res = each_line(c"/proc/self/status", |line, trunc| {
        if line.starts_with(b"Threads:") {
            ok &= !found && !trunc && maps::single_threaded(line);
            found = true;
        }
        Ok(!ok)
    });
    res.is_ok() && found && ok
}

pub unsafe fn mask_signals(old_mask: &mut u64) -> Result<()> {
    let all = &abi::ALL_SIGNALS as *const u64 as usize;
    let args = abi::signal_args(abi::SIG_BLOCK, all, old_mask as *mut u64 as usize);
    super::checked(unsafe { sys(Sys::Mask, args) } as i32)
}

pub unsafe fn restore_signals(old_mask: u64) {
    let args = abi::signal_args(abi::SIG_SETMASK, &old_mask as *const u64 as usize, 0);
    unsafe { sys(Sys::Mask, args) };
}

#[cfg(test)]
#[path = "../tests/linux/bti.rs"]
mod bti_tests;
