use super::*;
use core::ffi::c_char;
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
pub unsafe fn page_size() -> Result<usize, i32> {
    let p = getpagesize() as usize;
    layout::valid_page(p).then_some(p).ok_or(-95)
}
#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool, i32> {
    Ok(true)
}
pub unsafe fn flush(start: usize, end: usize) {
    sys_icache_invalidate(start, end - start);
}
pub unsafe fn unmap(addr: usize, size: usize) {
    munmap(addr, size);
}
pub unsafe fn map(addr: usize, size: usize, exact: bool) -> Result<usize, i32> {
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
unsafe fn region(mut at: usize) -> Result<(usize, usize, usize), i32> {
    let (mut size, mut depth, mut info, mut count) = (0, u32::MAX, [0u32; 32], 32);
    let rc = mach_vm_region_recurse(mach_task_self_, &mut at, &mut size, &mut depth, info.as_mut_ptr(), &mut count);
    ensure!(rc == 0 && count > 0 && size != 0, -95);
    Ok((at, at.checked_add(size).ok_or(-34)?, info[0] as usize))
}
unsafe fn perms(addr: usize, len: usize) -> Result<usize, i32> {
    let (lo, hi, p) = region(addr)?;
    ensure!(lo <= addr && addr.checked_add(len).ok_or(-34)? <= hi, -95);
    Ok(p)
}
pub unsafe fn pointer_perms(addr: usize) -> Result<usize, i32> {
    match perms(addr, 8)? {
        p @ (1 | 3) => Ok(p),
        _ => Err(-95),
    }
}
pub unsafe fn near(pc: usize, len: usize, page: usize) -> Result<usize, i32> {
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
    out.get(..n).ok_or(-28)?.iter().find_map(|&at| map(at, page, true).ok()).ok_or(-12)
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
#[no_mangle]
pub unsafe extern "C" fn ih_got_find(module: *const c_char, symbol: *const c_char, out: *mut *mut Pointer) -> i32 {
    if module.is_null() || symbol.is_null() || out.is_null() {
        return -22;
    }
    *out = null_mut();
    -95
}
