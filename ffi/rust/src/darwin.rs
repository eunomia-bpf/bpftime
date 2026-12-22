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
    if !abi::accepted_address(p, addr, exact) {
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
    let (mut low, end) = layout::search(pc, ARM);
    let (mut out, mut n) = ([0; 64], 0);
    while low < end {
        let (high, next, _) = region(low)?;
        n = layout::candidate(&mut out, n, pc, page, ARM, low, high);
        ensure!(next > low, -95);
        low = next;
    }
    Ok((out, n))
}

pub unsafe fn protect(addr: usize, size: usize, flags: usize) -> i32 {
    let apply = |mask: usize| mach_vm_protect(mach_task_self_, addr, size, 0, mask as i32);
    let fallback = abi::mach_protection(flags, true);
    if apply(flags) != 0 && (fallback == flags || apply(fallback) != 0) {
        return -13;
    }
    abi::revert(flags, perms(addr, size).unwrap_or(0)).map_or(0, |mask| {
        apply(mask);
        -13
    })
}

pub unsafe fn single_threaded() -> bool {
    false
}
pub unsafe fn mask_signals(_: &mut u64) -> Result<()> {
    Err(-95)
}
pub unsafe fn restore_signals(_: u64) {}
