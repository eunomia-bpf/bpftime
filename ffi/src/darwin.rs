use super::*;
unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_protect(task: u32, addr: usize, size: usize, maximum: i32, prot: i32) -> i32;
    fn mach_vm_region_recurse(
        task: u32,
        addr: *mut usize,
        size: *mut usize,
        depth: *mut u32,
        info: *mut u32,
        count: *mut u32,
    ) -> i32;
    fn mmap(addr: usize, size: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> usize;
    fn munmap(addr: usize, size: usize) -> i32;
    fn getpagesize() -> i32;
    fn sys_icache_invalidate(addr: usize, len: usize);
}

pub unsafe fn page_size() -> Result<usize> {
    Ok(getpagesize() as usize)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool> {
    Ok(true)
}

pub unsafe fn flush(start: usize, end: usize) {
    sys_icache_invalidate(start, end - start);
}

pub unsafe fn unmap(addr: usize, size: usize) {
    munmap(addr, size);
}

pub unsafe fn map(addr: usize, size: usize, exact: bool) -> Result<usize> {
    // MAP_PRIVATE | MAP_ANON, never replace a racing allocation.
    let p = mmap(addr, size, 3, 0x1002, -1, 0);
    ensure!(p != usize::MAX, -12);
    if p == 0 || exact && addr != p {
        unmap(p, size);
        return Err(-12);
    }
    Ok(p)
}

// The first natural_t of vm_region_submap_info_64 is current protection.
unsafe fn region(mut at: usize) -> Result<(usize, usize, usize)> {
    let (mut size, mut depth, mut info, mut count) = (0, u32::MAX, [0u32; 32], 32);
    let rc = mach_vm_region_recurse(
        mach_task_self_,
        &mut at,
        &mut size,
        &mut depth,
        info.as_mut_ptr(),
        &mut count,
    );
    ensure!(rc == 0 && count > 0 && size != 0, -95);
    Ok((at, at.checked_add(size).ok_or(-34)?, info[0] as usize))
}

pub unsafe fn perms(addr: usize, len: usize) -> Result<usize> {
    let (lo, hi, p) = region(addr)?;
    ensure!(lo <= addr && addr.checked_add(len).ok_or(-34)? <= hi, -95);
    Ok(p)
}

pub unsafe fn candidates(pc: usize, len: usize, page: usize) -> Result<([usize; 64], usize)> {
    ensure!(perms(pc, len)? == 5, -95);
    let range = if ARM { 1 << 27 } else { 1 << 31 };
    let (mut out, mut n) = ([0; 64], 0);
    let mut low = pc.saturating_sub(range);
    while low < pc.saturating_add(range) {
        let (high, next, _) = region(low)?;
        if let Some(at) = layout::hole(low, high, pc, page, ARM) {
            n = engine::maps::rank(&mut out, n, pc, at);
        }
        ensure!(next > low, -95);
        low = next;
    }
    Ok((out, n))
}

pub unsafe fn protect(addr: usize, size: usize, flags: usize) -> i32 {
    const VM_PROT_COPY: i32 = 16;
    let prot = flags as i32 | if flags & 2 != 0 { VM_PROT_COPY } else { 0 };
    if mach_vm_protect(mach_task_self_, addr, size, 0, prot) != 0 {
        return -13;
    }
    // A live store requires execute permission throughout.
    if flags == 7 && perms(addr, size) != Ok(7) {
        mach_vm_protect(mach_task_self_, addr, size, 0, 5);
        return -13;
    }
    0
}
