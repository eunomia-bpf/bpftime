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
fn hex(b: &[u8]) -> Option<usize> {
    let mut n = 0usize;
    for c in b {
        let d = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => return None,
        };
        n = n.checked_mul(16)?.checked_add(d as usize)?;
    }
    Some(n)
}
pub fn region(line: &[u8]) -> Option<(usize, usize, usize)> {
    let dash = line.iter().position(|x| *x == b'-')?;
    let end = line.iter().position(|x| *x == b' ')?;
    let a = hex(line.get(..dash)?)?;
    let b = hex(line.get(dash + 1..end)?)?;
    let p = line.get(end + 1..end + 4)?;
    Some((
        a,
        b,
        usize::from(p[0] == b'r')
            | (usize::from(p[1] == b'w') * 2)
            | (usize::from(p[2] == b'x') * 4),
    ))
}
pub unsafe fn near(lines: &[u8], target: usize, page: usize) -> Result<usize, i32> {
    let reach = if cfg!(target_arch = "x86_64") {
        0x7fff0000
    } else {
        0x07ff0000
    };
    let low = target.saturating_sub(reach).max(page);
    let high = target.saturating_add(reach);
    // Keep bounded candidates ordered by distance, trying the closest holes first.
    let mut candidates = [0usize; 64];
    let mut count = 0;
    let mut previous = low;
    for line in lines.split(|x| *x == b'\n') {
        if let Some((a, b, _)) = region(line) {
            let end = a.min(high);
            let begin = (previous + page - 1) & !(page - 1);
            if begin.checked_add(page).is_some_and(|x| x <= end) {
                let upper = (end - page) & !(page - 1);
                if begin > upper {
                    return Err(-22);
                }
                let candidate = (target & !(page - 1)).max(begin).min(upper);
                let distance = candidate.abs_diff(target);
                let index = candidates
                    .iter()
                    .take(count)
                    .position(|v| v.abs_diff(target) > distance)
                    .unwrap_or(count);
                if index < 64 {
                    let last = count.min(63);
                    for i in (index..last).rev() {
                        let v = *candidates.get(i).ok_or(-28)?;
                        *candidates.get_mut(i + 1).ok_or(-28)? = v;
                    }
                    *candidates.get_mut(index).ok_or(-28)? = candidate;
                    count = (count + 1).min(64);
                }
            }
            previous = previous.max(b);
            if previous >= high {
                break;
            }
        }
    }
    for candidate in candidates.get(..count).ok_or(-28)? {
        if let Ok(p) = map(*candidate, page, true) {
            return Ok(p);
        }
    }
    Err(-12)
}
#[cfg(target_arch = "x86_64")]
pub unsafe fn flush(_start: usize, _end: usize) {
    asm!("mfence", options(nostack));
}
#[cfg(target_arch = "aarch64")]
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
