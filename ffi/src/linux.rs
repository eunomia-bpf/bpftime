use super::{errno, layout};
use crate::engine::maps;
use core::arch::asm;
#[cfg(target_arch = "x86_64")]
pub unsafe fn syscall(n: usize, a: [usize; 6]) -> isize {
    let r: isize;
    asm!("syscall",inlateout("rax") n=>r,in("rdi") a[0],in("rsi") a[1],in("rdx") a[2],in("r10") a[3],in("r8") a[4],in("r9") a[5],lateout("rcx") _,lateout("r11") _,options(nostack));
    r
}
#[cfg(target_arch = "aarch64")]
pub unsafe fn syscall(n: usize, a: [usize; 6]) -> isize {
    let r: isize;
    asm!("svc 0",in("x8") n,inlateout("x0") a[0]=>r,in("x1") a[1],in("x2") a[2],in("x3") a[3],in("x4") a[4],in("x5") a[5],options(nostack));
    r
}
#[cfg(target_arch = "x86_64")]
pub const NR: [usize; 6] = [9, 10, 11, 257, 0, 3];
#[cfg(target_arch = "aarch64")]
pub const NR: [usize; 6] = [222, 226, 215, 56, 63, 57];
pub unsafe fn map(addr: usize, size: usize, fixed: bool) -> Result<usize, i32> {
    let flags = 0x22 | if fixed { 0x100000 } else { 0 };
    let r = syscall(NR[0], [addr, size, 3, flags, usize::MAX, 0]);
    if r < 0 {
        Err(r as i32)
    } else if fixed && r as usize != addr {
        unmap(r as usize, size);
        Err(-12)
    } else {
        Ok(r as usize)
    }
}
pub unsafe fn unmap(addr: usize, size: usize) {
    syscall(NR[2], [addr, size, 0, 0, 0, 0]);
}
pub unsafe fn protect(addr: usize, size: usize, flags: usize) -> i32 {
    syscall(NR[1], [addr, size, flags, 0, 0, 0]) as i32
}
pub unsafe fn read_proc(path: &super::CStr, buf: *mut u8, len: usize, all: bool) -> Result<usize, i32> {
    let name = path.as_ptr() as usize;
    let fd = syscall(NR[3], [(-100isize) as usize, name, 0x80000, 0, 0, 0]);
    ensure!(fd >= 0, fd as i32);
    if fd < 3 {
        syscall(NR[5], [fd as usize, 0, 0, 0, 0, 0]);
        return Err(-9);
    }
    let fd = fd as usize;
    let mut n = 0;
    let result = loop {
        if n >= len {
            break Err(-28);
        }
        let r = syscall(NR[4], [fd, buf.add(n) as usize, len - n, 0, 0, 0]);
        if r < 0 {
            break Err(r as i32);
        }
        n += r as usize;
        if r == 0 || !all {
            break Ok(n);
        }
    };
    syscall(NR[5], [fd, 0, 0, 0, 0, 0]);
    result
}
pub unsafe fn maps(buf: &mut [u8]) -> Result<&[u8], i32> {
    let n = read_proc(c"/proc/self/maps", buf.as_mut_ptr(), buf.len(), true)?;
    buf.get(..n).ok_or(-28)
}
pub unsafe fn pointer_perms(addr: usize) -> Result<usize, i32> {
    let mut buf = [0u8; 65536];
    match maps::lookup(maps(&mut buf)?, addr, 8) {
        Ok(p @ (1 | 3)) => Ok(p),
        _ => Err(-95),
    }
}
pub unsafe fn near(target: usize, len: usize, page: usize) -> Result<usize, i32> {
    let mut buf = [0u8; 65536];
    let lines = maps(&mut buf)?;
    ensure!(maps::lookup(lines, target, len) == Ok(5), -95);
    let (candidates, n) = maps::candidates(lines, target, page, cfg!(target_arch = "aarch64"));
    candidates.get(..n).ok_or(-28)?.iter().find_map(|&p| map(p, page, true).ok()).ok_or(-12)
}
#[cfg(target_arch = "x86_64")]
pub unsafe fn flush(_start: usize, _end: usize) {
    asm!("mfence", options(nostack));
}
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn flush(start: usize, end: usize) {
    let ctr: usize;
    asm!("mrs {}, ctr_el0",out(reg) ctr,options(nostack));
    let dline = 4 << ((ctr >> 16) & 15);
    let iline = 4 << (ctr & 15);
    let mut p = start & !(dline - 1);
    while p < end {
        asm!("dc cvau, {}",in(reg)p,options(nostack));
        p += dline;
    }
    asm!("dsb ish", options(nostack));
    p = start & !(iline - 1);
    while p < end {
        asm!("ic ivau, {}",in(reg)p,options(nostack));
        p += iline;
    }
    asm!("dsb ish", "isb", options(nostack));
}
unsafe fn aux_value(key: usize) -> Result<usize, i32> {
    let mut data = [0usize; 128];
    let r = read_proc(c"/proc/self/auxv", data.as_mut_ptr().cast(), 1024, false)?;
    layout::aux(data.get(..r / 8).ok_or(-28)?, key).map_err(errno)
}
pub unsafe fn page_size() -> Result<usize, i32> {
    let p = aux_value(6)?;
    layout::valid_page(p).then_some(p).ok_or(-95)
}
#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool, i32> {
    Ok(aux_value(16)? & (1 << 30) != 0)
}
