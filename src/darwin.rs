//! macOS (Darwin) Mach VM / libSystem backend.
//!
//! Uses only `libSystem.B.dylib` symbols, validates exact mapping placement,
//! retries `mach_vm_protect` with `VM_PROT_COPY` when required, and rolls back
//! via verified `abi::revert` whenever observed protections do not match.
use super::*;

unsafe extern "C" {
    static mach_task_self_: u32;
    fn dlsym(handle: isize, name: *const c_char) -> *mut ();
    fn mmap(addr: usize, size: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> usize;
    fn munmap(addr: usize, size: usize) -> i32;
    fn getpagesize() -> i32;
}

type Protect = unsafe extern "C" fn(u32, usize, usize, i32, i32) -> i32;
type Reg = unsafe extern "C" fn(u32, *mut usize, *mut usize, *mut u32, *mut u32, *mut u32) -> i32;
type Invalidate = unsafe extern "C" fn(usize, usize);

pub struct Vm(Protect, Reg, Invalidate, usize);

// Resolve before changing permissions. No dyld lookup or lazy symbol stub
// may be needed between the writable transition and its matching restore.
pub fn vm() -> Result<Vm> {
    let sym = |name: &CStr| {
        let p = unsafe { dlsym(-2, name.as_ptr()) };
        (!p.is_null()).then_some(p).ok_or(abi::ENOSYS)
    };
    unsafe {
        Ok(Vm(
            function_ptr!(sym(c"mach_vm_protect")?, Protect),
            function_ptr!(sym(c"mach_vm_region_recurse")?, Reg),
            function_ptr!(sym(c"sys_icache_invalidate")?, Invalidate),
            page_size()?,
        ))
    }
}

pub unsafe fn page_size() -> Result<usize> {
    Ok(unsafe { getpagesize() } as usize)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool> {
    Ok(true)
}

pub unsafe fn unmap(addr: usize, size: usize) {
    unsafe { munmap(addr, size) };
}

pub unsafe fn map(hint: usize, size: usize, exact: bool) -> Result<usize> {
    // MAP_PRIVATE | MAP_ANON; never replace a racing allocation.
    let f = abi::DARWIN_MAP_PRIVATE_ANON;
    let addr = unsafe { mmap(hint, size, abi::RW as i32, f, -1, 0) };
    ensure!(addr != usize::MAX, abi::ENOMEM);
    if abi::accepted_address(addr, hint, exact) {
        return Ok(addr);
    }
    unsafe { unmap(addr, size) };
    Err(abi::ENOMEM)
}

impl Vm {
    pub unsafe fn flush(&self, start: usize, end: usize) {
        unsafe { (self.2)(start, end - start) }
    }

    fn region(&self, mut a: usize) -> Result<(usize, usize, usize)> {
        let (mut sz, mut d, mut n) = (0, u32::MAX, 32);
        let mut info = [MaybeUninit::<u32>::uninit(); 32];
        let p = info.as_mut_ptr().cast();
        let rc = unsafe { (self.1)(mach_task_self_, &mut a, &mut sz, &mut d, p, &mut n) };
        ensure!(rc == 0 && n > 0 && sz != 0, abi::EOPNOTSUPP);
        // The first returned natural_t is the current protection mask.
        let end = a.checked_add(sz).ok_or(abi::ERANGE)?;
        Ok((a, end, unsafe { info[0].assume_init() } as usize))
    }

    fn perms(&self, addr: usize, len: usize) -> Result<usize> {
        let (end, mut at, mut want) = (addr.checked_add(len).ok_or(abi::ERANGE)?, addr, None);
        while at < end {
            let (lo, hi, f) = self.region(at)?;
            let next = engine::maps::cover(at, end, lo, hi, f, *want.get_or_insert(f));
            ensure!(next > at, abi::EOPNOTSUPP);
            at = next;
        }
        want.ok_or(abi::EOPNOTSUPP)
    }

    fn apply(&self, p: &abi::VerifiedProtect, copy: bool) -> i32 {
        let mask = abi::mach_protection(p.flags(), copy);
        unsafe { (self.0)(mach_task_self_, p.addr(), p.size(), 0, mask as i32) }
    }

    // A target in the shared cache must also spare the complete VM regions
    // containing the resolved callees, even under symbol interposition.
    fn spares_callees(&self, p: &abi::VerifiedProtect) -> bool {
        let fns: [*const (); 3] = [self.0 as _, self.1 as _, self.2 as _];
        fns.into_iter().all(|f| {
            let pc = f as usize;
            self.region(pc).is_ok_and(|(lo, hi, _)| {
                lo <= pc && abi::page_disjoint(p.addr(), p.size(), lo, hi, self.3)
            })
        })
    }

    pub unsafe fn protect(&self, p: abi::VerifiedProtect) -> i32 {
        let (addr, size, flags) = (p.addr(), p.size(), p.flags());
        if flags & 4 == 0 && !self.spares_callees(&p) {
            return abi::EACCES;
        }
        if self.apply(&p, false) != 0 && (flags & 2 == 0 || self.apply(&p, true) != 0) {
            return abi::EACCES;
        }
        let observed = self.perms(addr, size).unwrap_or(0);
        if let Some(mask) = abi::revert(flags, observed) {
            if let Ok(back) = protection(addr, size, mask, self.3) {
                self.apply(&back, false);
            }
            return abi::EACCES;
        }
        0
    }
}

pub unsafe fn perms(addr: usize, len: usize) -> Result<usize> {
    vm()?.perms(addr, len)
}

pub unsafe fn candidates(pc: usize, len: usize, page: usize) -> Result<super::Cands> {
    let vm = vm()?;
    ensure!(vm.perms(pc, len)? == abi::RX, abi::EOPNOTSUPP);
    let rx = vm.region(pc).map_or((pc, pc + len), |(lo, hi, _)| (lo, hi));
    let (mut low, end) = layout::search(pc, ARM);
    let (mut out, mut count) = ([0; 64], 0);
    while low < end {
        let (high, next, _) = vm.region(low)?;
        count = layout::candidate(&mut out, count, pc, page, ARM, low, high);
        ensure!(next > low, abi::EOPNOTSUPP);
        low = next;
    }
    Ok((out, count, rx))
}

pub unsafe fn single_threaded() -> bool {
    false
}

pub unsafe fn mask_signals(_: &mut u64) -> Result<()> {
    Err(abi::EOPNOTSUPP)
}

pub unsafe fn restore_signals(_: u64) {}
