//! Numeric contracts at the system and dispatcher boundaries.
//!
//! All syscall numbers, POSIX error codes, ELF constants, and dispatcher frame
//! offsets live here so the safe verified core and the thin OS adapter share
//! one single, proof-checked source of truth with zero magic literals.
use super::{Error, Result};

// ---------------------------------------------------------------------------
// POSIX negated errno codes returned across the C ABI boundary
// ---------------------------------------------------------------------------
pub const EBADF: i32 = -9;
pub const ENOMEM: i32 = -12;
pub const EACCES: i32 = -13;
pub const EBUSY: i32 = -16;
pub const EEXIST: i32 = -17;
pub const EINVAL: i32 = -22;
pub const ENOSPC: i32 = -28;
pub const ERANGE: i32 = -34;
pub const ENOSYS: i32 = -38;
pub const EOPNOTSUPP: i32 = -95;

// ---------------------------------------------------------------------------
// Linux raw syscall tables (indexed by SYS_*) and kernel ABI constants
// ---------------------------------------------------------------------------
pub const SYS_MMAP: usize = 0;
pub const SYS_MPROTECT: usize = 1;
pub const SYS_MUNMAP: usize = 2;
pub const SYS_OPENAT: usize = 3;
pub const SYS_READ: usize = 4;
pub const SYS_CLOSE: usize = 5;

/// `[mmap, mprotect, munmap, openat, read, close]` on Linux x86-64.
pub const INTEL_NR: [usize; 6] = [9, 10, 11, 257, 0, 3];
/// `[mmap, mprotect, munmap, openat, read, close]` on Linux AArch64.
pub const ARM_NR: [usize; 6] = [222, 226, 215, 56, 63, 57];

pub const INTEL_SIGPROCMASK: usize = 14;
pub const ARM_SIGPROCMASK: usize = 135;
pub const SIG_BLOCK: usize = 0;
pub const SIG_SETMASK: usize = 2;
pub const SIGSET_SIZE: usize = 8;
pub const ALL_SIGNALS: u64 = u64::MAX;

pub const ARCH_PRCTL: usize = 158;
pub const SHSTK_STATUS: usize = 0x5005;
pub const CLOEXEC: usize = 0x80000;
pub const AT_FDCWD: usize = (-100isize) as usize;
/// Never reuse stdio file descriptors (0, 1, 2) if closed by the host process.
pub const STDIO_FD_END: isize = 3;

/// Linux auxiliary vector keys and AArch64 PAC feature bit.
pub const AT_PAGESZ: usize = 6;
pub const AT_HWCAP: usize = 16;
pub const HWCAP_PACA: usize = 1 << 30;

// ---------------------------------------------------------------------------
// ELF and Darwin VM/mmap constants
// ---------------------------------------------------------------------------
pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;
pub const PT_LOAD: u32 = 1;
pub const PT_DYNAMIC: u32 = 2;
pub const PT_GNU_RELRO: u32 = 0x6474e552;

pub const READ: usize = 1;
pub const RW: usize = 3;
pub const RX: usize = 5;
pub const RWX: usize = 7;
pub const VM_PROT_COPY: usize = 16;

/// Linux `MAP_PRIVATE | MAP_ANONYMOUS` (0x22) and `+ MAP_FIXED_NOREPLACE` (0x100022).
pub const MAP_PRIVATE_ANON: usize = 0x22;
pub const MAP_PRIVATE_ANON_FIXED_NOREPLACE: usize = 0x100022;
/// Darwin `MAP_PRIVATE | MAP_ANON` (0x0002 | 0x1000).
pub const DARWIN_MAP_PRIVATE_ANON: i32 = 0x1002;

/// Byte offset of `Site.original` read by `x86_64.S` on the nested-save bypass path.
pub const SITE_ORIGINAL_OFFSET: usize = 40;

/// CPUID.01H:ECX bit 27 (`OSXSAVE`) and XCR0 mask for x87|SSE|AVX|AVX-512.
pub const CPUID_OSXSAVE_BIT: u32 = 0x08000000;
pub const XCR0_VECTOR_MASK: u32 = 0xe7;

pub fn map_flags(fixed: bool) -> usize {
    if fixed {
        0x100022
    } else {
        0x22
    }
}

pub fn accepted_address(result: usize, hint: usize, exact: bool) -> bool {
    result != 0 && (!exact || result == hint)
}

/// Live text stays executable through write and restore; quiescent text
/// changes use non-executable RW.
pub fn text_write(live: bool, restore: bool) -> usize {
    let _ = restore;
    if live {
        RWX
    } else {
        RW
    }
}

pub fn slot_write(permissions: usize) -> Result<bool> {
    match permissions {
        READ => Ok(true),
        RW => Ok(false),
        _ => Err(Error::Unsupported),
    }
}

pub fn mach_protection(flags: usize, copy: bool) -> usize {
    if copy && flags & 2 != 0 {
        flags | VM_PROT_COPY
    } else {
        flags
    }
}

pub fn revert(flags: usize, observed: usize) -> Option<usize> {
    if flags == observed {
        None
    } else if flags == RWX || flags == RX {
        Some(RX)
    } else {
        Some(READ)
    }
}

pub fn check_leave(rc: isize, status: usize) -> core::result::Result<(), i32> {
    if rc == 0 && status & 1 != 0 {
        Err(-95)
    } else if rc < 0 && rc != -22 && rc != -38 {
        Err(rc as i32)
    } else {
        Ok(())
    }
}

pub fn osxsave(ecx: u32) -> bool {
    ecx & 0x08000000 != 0
}

pub fn xsave_mask(ecx: u32, xcr0: u32) -> u32 {
    if osxsave(ecx) {
        xcr0 & 0xe7
    } else {
        0
    }
}

/// Portable callback view. Only `override_value` and `overridden` are writable.
#[repr(C)]
pub struct Context {
    pub args: [u64; 8],
    pub retval: u64,
    pub sp: u64,
    pub ip: u64,
    pub flags: u64,
    pub override_value: u64,
    pub overridden: u64,
    pub gpr: [u64; 32],
}

pub const FRAME_X86: usize = 256;
pub const FRAME_ARM: usize = 800;
pub const RETURN_PC: usize = 4;
pub const STACK_RETURN: usize = 1;
pub const STACK_FRAME_BYTES: usize = 16;

#[inline(always)]
pub fn is_return(site: usize) -> bool {
    site <= STACK_RETURN
}

#[inline(always)]
pub fn is_stack_return(site: usize) -> bool {
    site == STACK_RETURN
}

#[inline(always)]
pub fn fast_sp_offset(arm: bool, entry: bool, vector: bool, stack_return: bool) -> usize {
    if stack_return {
        if arm {
            80
        } else {
            24
        }
    } else {
        fast_frame(arm, entry, vector).2
    }
}
pub const FAST_LINK: usize = 9;
pub const ARM_LINK: usize = 30;
pub const ARM_CARRIER: usize = 28;
pub const X86_CARRIER: usize = 0;
pub const X86_RESULT: usize = 13;

#[inline(always)]
pub fn fast_frame(arm: bool, entry: bool, vector: bool) -> (usize, usize, usize) {
    let args = if !entry {
        0
    } else if arm {
        8
    } else {
        6
    };
    let result = if arm || !entry { 0 } else { 6 };
    let sp = if arm {
        if entry {
            if vector {
                208
            } else {
                80
            }
        } else {
            64
        }
    } else if entry {
        72
    } else {
        16
    };
    (args, result, sp)
}

#[inline(always)]
pub fn intel_context(c: &mut Context, r: [u64; 16], sp: u64, returning: bool) {
    let [r15, r14, r13, r12, r10, r9, r8, di, si, bp, bx, dx, cx, ax, flags, r11] = r;
    c.args = [di, si, dx, cx, r8, r9, 0, 0];
    c.retval = ax;
    c.sp = if returning { sp.wrapping_sub(8) } else { sp };
    c.flags = flags;
    c.gpr[..16].copy_from_slice(&[
        ax, bx, cx, dx, si, di, bp, sp, r8, r9, r10, r11, r12, r13, r14, r15,
    ]);
}

/// Select from the three ABI-compatible entry points.
#[inline(always)]
pub fn select(mode: u64, full: usize, fast: usize, integer: usize) -> usize {
    match mode {
        super::lifecycle::IH_FAST_ABI => fast,
        super::lifecycle::IH_INT_ONLY => integer,
        _ => full,
    }
}

/// The syscall boundary uses DWARF register numbers, in argument order.
pub const INTEL_ARGS: [usize; 6] = [5, 4, 1, 10, 8, 9];
pub const ARM_ARGS: [usize; 6] = [0, 1, 2, 3, 4, 5];

pub fn open_args(name: usize) -> [usize; 6] {
    [AT_FDCWD, name, CLOEXEC, 0, 0, 0]
}

pub fn cache_lines(ctr: usize) -> (usize, usize) {
    let data = (ctr >> 16) & 15;
    let instruction = ctr & 15;
    (4 << data, 4 << instruction)
}

#[repr(C)]
pub struct Transfer {
    pub dest: usize,
    pub carrier: u64,
}

#[repr(C)]
pub struct Registers {
    pub x: [u64; 31],
    pub flags: u64,
}

/// An interrupted or rejected mapping operation must never publish a stale
/// address. A full read buffer does not establish end of file.
pub enum Read {
    More,
    Done(usize),
    Failed(i32),
}

pub fn read_step(at: usize, capacity: usize, result: isize, all: bool) -> Read {
    if result < 0 {
        return Read::Failed(result as i32);
    }
    let Some(end) = at.checked_add(result as usize) else {
        return Read::Failed(-28);
    };
    if end > capacity || all && end == capacity && result != 0 {
        Read::Failed(-28)
    } else if result == 0 || !all {
        Read::Done(end)
    } else {
        Read::More
    }
}

/// Linux `rt_sigprocmask` uses an eight-byte kernel signal set on both machines.
pub fn signal_args(how: usize, set: usize, old: usize) -> [usize; 6] {
    [how, set, old, SIGSET_SIZE, 0, 0]
}

/// Observational register indices shared by both fast ABI modes.
pub fn fast_gpr(arm: bool) -> (usize, usize) {
    if arm {
        (29, 31)
    } else {
        (6, 7)
    }
}

pub const fn sigprocmask(arm: bool) -> usize {
    if arm {
        ARM_SIGPROCMASK
    } else {
        INTEL_SIGPROCMASK
    }
}

/// A nonempty, page-rounded OS request. Only the constructor can mint one.
/// The adapter supplies the actual page size and half-open critical text range.
pub struct VerifiedProtect {
    addr: usize,
    size: usize,
    flags: usize,
}

impl VerifiedProtect {
    pub fn new(
        at: usize,
        len: usize,
        flags: usize,
        lo: usize,
        hi: usize,
        page: usize,
    ) -> Option<Self> {
        let Ok((addr, size)) = super::layout::pages(at, len, page) else {
            return None;
        };
        if lo >= hi || !matches!(flags, READ | RW | RX | RWX) {
            return None;
        }
        if flags & 4 == 0 && addr < hi && lo < addr + size {
            return None;
        }
        Some(Self { addr, size, flags })
    }

    pub const fn addr(&self) -> usize {
        self.addr
    }
    pub const fn size(&self) -> usize {
        self.size
    }
    pub const fn flags(&self) -> usize {
        self.flags
    }
}

/// Preflight a non-executable transition before reading or decoding target text.
pub fn page_disjoint(at: usize, len: usize, lo: usize, hi: usize, page: usize) -> bool {
    VerifiedProtect::new(at, len, RW, lo, hi, page).is_some()
}

// Linux x86-64 and arm64 syscall numbers, respectively.
pub const RT_SIGACTION: [usize; 2] = [13, 134];
pub const GETPID: [usize; 2] = [39, 172];
pub const GETTID: [usize; 2] = [186, 178];
pub const GETDENTS64: [usize; 2] = [217, 61];
pub const TGKILL: [usize; 2] = [234, 131];
pub const FUTEX: [usize; 2] = [202, 98];
pub const CLOCK_GETTIME: [usize; 2] = [228, 113];
pub const SCHED_YIELD: [usize; 2] = [24, 124];
/// ucontext_t: x86 mcontext at 40 + REG_RIP * 8, arm64 at 176 + 33 * 8.
pub const SIGNAL_PC: [usize; 2] = [168, 440];
pub const SA_SIGINFO: usize = 4;
pub const SA_RESTART: usize = 0x10000000;
pub const SA_RESTORER: usize = 0x04000000;
pub const FUTEX_WAIT_PRIVATE: usize = 128;
pub const FUTEX_WAKE_PRIVATE: usize = 129;
pub const ESRCH: isize = -3;
pub const AT_HWCAP2: usize = 26;
pub const HWCAP2_BTI: usize = 1 << 17;
pub const PROT_BTI: usize = 0x10;
pub const EIO: i32 = -5;

/// The BTI modifier is meaningful only on executable mappings.
#[inline(always)]
pub fn linux_flags(flags: usize, guarded: bool) -> usize {
    if guarded && matches!(flags, RX | RWX) {
        flags | PROT_BTI
    } else {
        flags
    }
}
