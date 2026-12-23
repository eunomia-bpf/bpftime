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
enum ThreadCall {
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
    Map(Args),
    Unmap(Args),
    Protect(abi::VerifiedProtect, bool),
    Open(Args),
    Read(Args),
    Close(usize),
    Mask(Args),
    Thread(ThreadCall, Args),
    #[cfg(target_arch = "x86_64")]
    Shadow(usize),
}

// No caller supplies a raw syscall number. Only Protect carries permissions.
#[inline(always)]
unsafe fn syscall(call: Call) -> isize {
    let (nr, args) = match call {
        Call::Map(a) => (NR[abi::SYS_MMAP], a),
        Call::Unmap(a) => (NR[abi::SYS_MUNMAP], a),
        Call::Protect(p, guarded) => {
            let bti = guarded && matches!(p.flags(), abi::RX | abi::RWX);
            let flags = p.flags() | (bti as usize * abi::PROT_BTI);
            (NR[abi::SYS_MPROTECT], [p.addr(), p.size(), flags, 0, 0, 0])
        }
        Call::Open(a) => (NR[abi::SYS_OPENAT], a),
        Call::Read(a) => (NR[abi::SYS_READ], a),
        Call::Close(fd) => (NR[abi::SYS_CLOSE], [fd, 0, 0, 0, 0, 0]),
        Call::Mask(a) => (abi::sigprocmask(ARM), a),
        Call::Thread(call, a) => (call as usize, a),
        #[cfg(target_arch = "x86_64")]
        Call::Shadow(ptr) => (abi::ARCH_PRCTL, [abi::SHSTK_STATUS, ptr, 0, 0, 0, 0]),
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

#[cfg(target_arch = "x86_64")]
pub fn check_leave() -> Result<()> {
    let mut status = 0usize;
    let rc = unsafe { syscall(Call::Shadow(&raw mut status as usize)) };
    abi::check_leave(rc, status)
}

/// Allocate a private anonymous RW mapping; roll back immediately if the kernel
/// ignores `MAP_FIXED_NOREPLACE` and returns an unexpected address.
pub unsafe fn map(hint: usize, size: usize, fixed: bool) -> Result<usize> {
    let flags = abi::map_flags(fixed);
    let args = [hint, size, abi::RW, flags, usize::MAX, 0];
    let ret = unsafe { syscall(Call::Map(args)) };
    ensure!(ret >= 0, ret as i32);
    // Older kernels may ignore MAP_FIXED_NOREPLACE and honor only the hint.
    if !abi::accepted_address(ret as usize, hint, fixed) {
        unsafe {
            unmap(ret as usize, size);
        }
        return Err(abi::ENOMEM);
    }
    Ok(ret as usize)
}

pub unsafe fn unmap(addr: usize, size: usize) {
    unsafe {
        syscall(Call::Unmap([addr, size, 0, 0, 0, 0]));
    }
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
}

/// Read a `/proc/self/*` pseudo-file with `O_CLOEXEC`, refusing stdio descriptors
/// (`fd < 3`) and closing the descriptor unconditionally on every exit path.
unsafe fn read_proc(path: &CStr, buf: *mut u8, len: usize, read_all: bool) -> Result<usize> {
    with_proc(path, |fd| unsafe { read_fd(fd, buf, len, read_all) })
}

fn with_proc<T>(path: &CStr, read: impl FnOnce(usize) -> Result<T>) -> Result<T> {
    let name = path.as_ptr() as usize;
    let fd = unsafe { syscall(Call::Open(abi::open_args(name))) };
    ensure!(fd >= 0, fd as i32);
    let result = if fd < abi::STDIO_FD_END {
        Err(abi::EBADF)
    } else {
        read(fd as usize)
    };
    unsafe {
        syscall(Call::Close(fd as usize));
    }
    result
}

unsafe fn read_fd(fd: usize, buf: *mut u8, len: usize, read_all: bool) -> Result<usize> {
    let mut offset = 0;
    loop {
        let addr = unsafe { buf.add(offset) } as usize;
        let count = unsafe { syscall(Call::Read([fd, addr, len - offset, 0, 0, 0])) };
        match abi::read_step(offset, len, count, read_all) {
            abi::Read::Done(end) => return Ok(end),
            abi::Read::Failed(err) => return Err(err),
            abi::Read::More => offset += count as usize,
        }
    }
}

/// Read a complete mapping list without using the host heap.
unsafe fn with_maps<T>(
    path: &CStr,
    capacity: usize,
    parse: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    let buf = unsafe { map(0, capacity, false)? } as *mut u8;
    let result = unsafe { read_proc(path, buf, capacity, true) }
        .and_then(|n| parse(unsafe { core::slice::from_raw_parts(buf, n) }));
    unsafe { unmap(buf as usize, capacity) };
    result
}

// VmFlags belongs to the preceding VMA, including when two adjacent RX
// mappings differ only in BTI. Missing metadata must fail before the write.
#[cfg(any(target_arch = "aarch64", test))]
fn guarded(lines: &[u8], at: usize) -> Result<bool> {
    let mut target = false;
    for line in lines.split(|&c| c == b'\n') {
        if let Some(flags) = line.strip_prefix(b"VmFlags:") {
            if target {
                return Ok(flags.split(u8::is_ascii_whitespace).any(|f| f == b"bt"));
            }
        } else if line.first().is_some_and(u8::is_ascii_hexdigit) && line.contains(&b'-') {
            ensure!(!target, abi::EOPNOTSUPP);
            target = maps::lookup(line, at, 1).is_ok();
        }
    }
    Err(abi::EOPNOTSUPP)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn bti(at: usize) -> Result<bool> {
    if unsafe { aux_value(abi::AT_HWCAP2)? } & abi::HWCAP2_BTI == 0 {
        return Ok(false);
    }
    unsafe { with_maps(c"/proc/self/smaps", 1 << 25, |lines| guarded(lines, at)) }
}

pub unsafe fn perms(addr: usize, len: usize) -> Result<usize> {
    unsafe {
        with_maps(c"/proc/self/maps", 1 << 20, |lines| {
            maps::lookup(lines, addr, len).map_err(|_| abi::EOPNOTSUPP)
        })
    }
}

pub unsafe fn candidates(target: usize, len: usize, page: usize) -> Result<([usize; 64], usize)> {
    unsafe {
        with_maps(c"/proc/self/maps", 1 << 20, |lines| {
            ensure!(
                maps::lookup(lines, target, len) == Ok(abi::RX),
                abi::EOPNOTSUPP
            );
            Ok(maps::candidates(lines, target, page, ARM))
        })
    }
}

impl Vm {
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

unsafe fn aux_value(key: usize) -> Result<usize> {
    let mut data = [0usize; 128];
    let bytes = core::mem::size_of_val(&data);
    let n = unsafe { read_proc(c"/proc/self/auxv", data.as_mut_ptr().cast(), bytes, false)? };
    let words = data.get(..n / size_of::<usize>()).ok_or(abi::ENOSPC)?;
    layout::aux(words, key).map_err(errno)
}

pub unsafe fn page_size() -> Result<usize> {
    unsafe { aux_value(abi::AT_PAGESZ) }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool> {
    Ok(unsafe { aux_value(abi::AT_HWCAP)? } & abi::HWCAP_PACA != 0)
}

pub unsafe fn single_threaded() -> bool {
    let mut buf = [0u8; 8192];
    unsafe { read_proc(c"/proc/self/status", buf.as_mut_ptr(), buf.len(), true) }
        .is_ok_and(|bytes_read| buf.get(..bytes_read).is_some_and(maps::single_threaded))
}

pub unsafe fn mask_signals(old_mask: &mut u64) -> Result<()> {
    let all = &abi::ALL_SIGNALS as *const u64 as usize;
    let args = abi::signal_args(abi::SIG_BLOCK, all, old_mask as *mut u64 as usize);
    super::checked(unsafe { syscall(Call::Mask(args)) } as i32)
}

pub unsafe fn restore_signals(old_mask: u64) {
    let args = abi::signal_args(abi::SIG_SETMASK, &old_mask as *const u64 as usize, 0);
    unsafe {
        syscall(Call::Mask(args));
    }
}

#[cfg(test)]
#[path = "../tests/linux/bti.rs"]
mod bti_tests;
