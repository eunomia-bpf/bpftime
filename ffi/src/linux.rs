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
    let r = syscall(
        NR[0],
        [
            addr,
            size,
            3,
            0x22 | if fixed { 0x100000 } else { 0 },
            usize::MAX,
            0,
        ],
    );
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
pub unsafe fn proc_fd(fd: isize) -> Result<isize, i32> {
    if fd < 0 {
        return Err(fd as i32);
    }
    if fd < 3 {
        syscall(NR[5], [fd as usize, 0, 0, 0, 0, 0]);
        return Err(-9);
    }
    Ok(fd)
}
pub unsafe fn maps(buf: &mut [u8]) -> Result<usize, i32> {
    let fd = syscall(
        NR[3],
        [
            (-100isize) as usize,
            c"/proc/self/maps".as_ptr() as usize,
            0x80000,
            0,
            0,
            0,
        ],
    );
    let fd = proc_fd(fd)?;
    let mut n = 0;
    let result = loop {
        if n == buf.len() {
            break Err(-28);
        }
        let r = syscall(
            NR[4],
            [
                fd as usize,
                buf.get_mut(n..).ok_or(-28)?.as_mut_ptr() as usize,
                buf.len() - n,
                0,
                0,
                0,
            ],
        );
        if r < 0 {
            break Err(r as i32);
        }
        if r == 0 {
            break Ok(n);
        }
        n += r as usize;
    };
    syscall(NR[5], [fd as usize, 0, 0, 0, 0, 0]);
    result
}
pub unsafe fn pointer_perms(addr: usize) -> Result<usize, i32> {
    let mut buf = [0u8; 65536];
    let n = maps(&mut buf)?;
    match super::maps::lookup(buf.get(..n).ok_or(-28)?, addr, 8) {
        Ok(p @ (1 | 3)) => Ok(p),
        _ => Err(-95),
    }
}
pub unsafe fn near(lines: &[u8], target: usize, page: usize) -> Result<usize, i32> {
    let (candidates, n) =
        super::maps::candidates(lines, target, page, cfg!(target_arch = "aarch64"));
    for p in candidates.get(..n).ok_or(-28)? {
        if let Ok(code) = map(*p, page, true) {
            return Ok(code);
        }
    }
    Err(-12)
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
