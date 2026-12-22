use super::{errno, layout, Result, ARM};
use crate::engine::{abi, maps};
use core::{arch::asm, ffi::CStr};

pub unsafe fn syscall(n: usize, a: [usize; 6]) -> isize {
    let r: isize;
    #[cfg(target_arch = "x86_64")]
    asm!(
        "syscall",
        inlateout("rax") n => r,
        in("rdi") a[0],
        in("rsi") a[1],
        in("rdx") a[2],
        in("r10") a[3],
        in("r8") a[4],
        in("r9") a[5],
        lateout("rcx") _,
        lateout("r11") _,
        options(nostack),
    );
    #[cfg(target_arch = "aarch64")]
    asm!(
        "svc 0",
        in("x8") n,
        inlateout("x0") a[0] => r,
        in("x1") a[1],
        in("x2") a[2],
        in("x3") a[3],
        in("x4") a[4],
        in("x5") a[5],
        options(nostack),
    );
    r
}

const NR: [usize; 6] = if ARM { abi::ARM_NR } else { abi::INTEL_NR };
const SIGPROCMASK: usize = abi::sigprocmask(ARM);

pub unsafe fn map(addr: usize, size: usize, fixed: bool) -> Result<usize> {
    let flags = abi::map_flags(fixed);
    let r = syscall(NR[0], [addr, size, abi::RW, flags, usize::MAX, 0]);
    ensure!(r >= 0, r as i32);
    // Older kernels may ignore MAP_FIXED_NOREPLACE and honor only the hint.
    if !abi::accepted_address(r as usize, addr, fixed) {
        unmap(r as usize, size);
        return Err(-12);
    }
    Ok(r as usize)
}

pub unsafe fn unmap(addr: usize, size: usize) {
    syscall(NR[2], [addr, size, 0, 0, 0, 0]);
}

pub unsafe fn protect(addr: usize, size: usize, flags: usize) -> i32 {
    syscall(NR[1], [addr, size, flags, 0, 0, 0]) as i32
}

unsafe fn read_proc(path: &CStr, buf: *mut u8, len: usize, all: bool) -> Result<usize> {
    let name = path.as_ptr() as usize;
    let fd = syscall(NR[3], abi::open_args(name));
    ensure!(fd >= 0, fd as i32);
    if fd < 3 {
        syscall(NR[5], [fd as usize, 0, 0, 0, 0, 0]);
        return Err(-9);
    }
    let fd = fd as usize;
    let mut n = 0;
    let result = loop {
        let r = syscall(NR[4], [fd, buf.add(n) as usize, len - n, 0, 0, 0]);
        match abi::read_step(n, len, r, all) {
            abi::Read::Done(end) => break Ok(end),
            abi::Read::Failed(e) => break Err(e),
            abi::Read::More => n += r as usize,
        }
    };
    syscall(NR[5], [fd, 0, 0, 0, 0, 0]);
    result
}

unsafe fn with_maps<T>(read: impl FnOnce(&[u8]) -> Result<T>) -> Result<T> {
    const SIZE: usize = 1024 * 1024;
    let at = map(0, SIZE, false)?;
    let result = read_proc(c"/proc/self/maps", at as *mut u8, SIZE, true)
        .and_then(|n| read(core::slice::from_raw_parts(at as *const u8, n)));
    unmap(at, SIZE);
    result
}

pub unsafe fn perms(addr: usize, len: usize) -> Result<usize> {
    with_maps(|lines| maps::lookup(lines, addr, len).map_err(|_| -95))
}

pub unsafe fn candidates(target: usize, len: usize, page: usize) -> Result<([usize; 64], usize)> {
    with_maps(|lines| {
        ensure!(maps::lookup(lines, target, len) == Ok(5), -95);
        Ok(maps::candidates(lines, target, page, ARM))
    })
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn flush(_start: usize, _end: usize) {
    // Serialize the writer. Other CPUs still need a synchronized restart.
    asm!("mfence", "mov rsi, rbx", "cpuid", "mov rbx, rsi",
        inout("eax") 0 => _, out("ecx") _, out("edx") _, out("rsi") _, options(nostack));
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn flush(start: usize, end: usize) {
    let ctr: usize;
    asm!("mrs {}, ctr_el0", out(reg) ctr, options(nostack));
    let (dline, iline) = abi::cache_lines(ctr);
    for p in (start & !(dline - 1)..end).step_by(dline) {
        asm!("dc cvau, {}", in(reg) p, options(nostack));
    }
    asm!("dsb ish", options(nostack));
    for p in (start & !(iline - 1)..end).step_by(iline) {
        asm!("ic ivau, {}", in(reg) p, options(nostack));
    }
    asm!("dsb ish", "isb", options(nostack));
}

unsafe fn aux_value(key: usize) -> Result<usize> {
    let mut data = [0usize; 128];
    let r = read_proc(c"/proc/self/auxv", data.as_mut_ptr().cast(), 1024, false)?;
    layout::aux(data.get(..r / 8).ok_or(-28)?, key).map_err(errno)
}

pub unsafe fn page_size() -> Result<usize> {
    aux_value(6)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool> {
    Ok(aux_value(16)? & (1 << 30) != 0)
}

pub unsafe fn single_threaded() -> bool {
    let mut buf = [0u8; 8192];
    read_proc(c"/proc/self/status", buf.as_mut_ptr(), buf.len(), true)
        .is_ok_and(|n| buf.get(..n).is_some_and(maps::single_threaded))
}

pub unsafe fn mask_signals(old: &mut u64) -> Result<()> {
    let all = &abi::ALL_SIGNALS as *const u64 as usize;
    let args = abi::signal_args(abi::SIG_BLOCK, all, old as *mut u64 as usize);
    super::checked(syscall(SIGPROCMASK, args) as i32)
}

pub unsafe fn restore_signals(old: u64) {
    let args = abi::signal_args(abi::SIG_SETMASK, &old as *const u64 as usize, 0);
    syscall(SIGPROCMASK, args);
}
