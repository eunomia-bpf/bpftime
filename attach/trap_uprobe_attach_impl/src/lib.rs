// SPDX-License-Identifier: MIT
#![no_std]

use core::ffi::c_void;
use core::ptr::{null, null_mut};
use core::sync::atomic::{Ordering::*, *};
use patch::{Code, Instruction};

#[cfg_attr(target_arch = "riscv64", path = "riscv64.rs")]
#[cfg_attr(target_arch = "x86_64", path = "x86_64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "aarch64.rs")]
mod arch;
mod patch;
mod signal;

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    extern "C" {
        fn __bpftime_nostd_panic_forbidden() -> !;
    }
    unsafe { __bpftime_nostd_panic_forbidden() }
}

const ENTRY: i32 = 6;
const RETURN: i32 = 7;
const OVERRIDE: i32 = 1008;
static SPLITS: AtomicU64 = AtomicU64::new(0);
static EXHAUSTED: AtomicU64 = AtomicU64::new(0);
static FAILURES: AtomicU64 = AtomicU64::new(0);

#[no_mangle]
extern "C" fn bpftime_trap_count(which: i32) -> u64 {
    match which {
        0 => &SPLITS,
        1 => &EXHAUSTED,
        _ => &FAILURES,
    }
    .load(Relaxed)
}

#[no_mangle]
unsafe extern "C" fn bpftime_trap_valid(addr: usize) -> bool {
    addr != 0 && arch::decode(addr).is_some()
}

// Only control operations serialize. Handlers never touch the writer lock.
// Published nodes live for the process lifetime, including after unlink:
// another thread may already be in a slot or about to enter a callback.
static WRITER: AtomicBool = AtomicBool::new(false);
struct Writer;
impl Writer {
    fn lock() -> Self {
        while WRITER.swap(true, Acquire) {
            unsafe {
                libc::sched_yield();
            }
        }
        Self
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        WRITER.store(false, Release);
    }
}

// Bump storage for permanent nodes. All callers hold Writer.
unsafe fn retain<T>(value: T) -> Result<&'static T, i32> {
    static mut NEXT: usize = 0;
    static mut END: usize = 0;
    let layout = core::alloc::Layout::new::<T>();
    let mut addr = NEXT.next_multiple_of(layout.align());
    if addr + layout.size() > END {
        let size = layout.size().max(65536);
        let p = libc::mmap(
            null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_ANONYMOUS | libc::MAP_PRIVATE,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return Err(-libc::ENOMEM);
        }
        addr = p as usize;
        END = addr + size;
    }
    NEXT = addr + layout.size();
    let p = addr as *mut T;
    p.write(value);
    Ok(&*p)
}

struct Entry {
    owner: usize,
    id: i32,
    kind: i32,
    callback: *mut c_void,
    enabled: AtomicBool,
    active: AtomicU32,
    next: AtomicPtr<Entry>,
}

struct Site {
    code: Code,
    first: AtomicPtr<Entry>,
    older: *const Site,
}
static SITES: AtomicPtr<Site> = AtomicPtr::new(null_mut());

fn sites() -> impl Iterator<Item = &'static Site> {
    let mut p = SITES.load(Acquire).cast_const();
    core::iter::from_fn(move || unsafe {
        let site = p.as_ref()?;
        p = site.older;
        Some(site)
    })
}
fn entries(site: &Site) -> impl Iterator<Item = &'static Entry> {
    let mut p = site.first.load(Acquire);
    core::iter::from_fn(move || unsafe {
        let entry = p.as_ref()?;
        p = entry.next.load(Acquire);
        Some(entry)
    })
}

unsafe fn site_for(addr: usize) -> Result<&'static Site, i32> {
    let head = SITES.load(Relaxed);
    if let Some(site) = sites().find(|s| s.code.addr == addr) {
        let code = &site.code;
        code.repair()?;
        if code.armed.load(Relaxed)
            || arch::decode(addr)
                .is_some_and(|i| i.orig == code.insn.orig && i.len == code.insn.len)
        {
            return Ok(site);
        }
    }
    let site = retain(Site {
        code: Code::new(addr)?,
        first: AtomicPtr::new(null_mut()),
        older: head,
    })?;
    SITES.store(core::ptr::from_ref(site).cast_mut(), Release);
    Ok(site)
}

#[no_mangle]
unsafe extern "C" fn bpftime_trap_attach(
    owner: usize,
    id: i32,
    addr: usize,
    kind: i32,
    callback: *mut c_void,
) -> i32 {
    if addr == 0 || callback.is_null() || !matches!(kind, ENTRY | RETURN | OVERRIDE) {
        return -libc::EINVAL;
    }
    let _guard = Writer::lock();
    let result = (|| {
        signal::install()?;
        let site = site_for(addr)?;
        let mut tail = &site.first;
        for e in entries(site) {
            if kind == OVERRIDE || e.kind == OVERRIDE {
                return Err(-libc::EEXIST);
            }
            tail = &e.next;
        }
        let entry = retain(Entry {
            owner,
            id,
            kind,
            callback,
            enabled: AtomicBool::new(true),
            active: AtomicU32::new(0),
            next: AtomicPtr::new(null_mut()),
        })?;
        tail.store(core::ptr::from_ref(entry).cast_mut(), Release);
        let code = &site.code;
        if !code.armed.load(Relaxed) && code.write(true).is_err() {
            // If rollback is denied, keep a callback-free executable site.
            if code.armed.load(Relaxed) {
                let _ = code.write(false);
            }
            tail.store(null_mut(), Release);
            entry.disable();
            return Err(-libc::EIO);
        }
        Ok(id)
    })();
    result.unwrap_or_else(|e| e)
}

impl Entry {
    fn disable(&self) {
        // Pairs with increment-before-test in the signal path. A delayed
        // reader cannot use the callback once its owner has reclaimed it.
        self.enabled.store(false, SeqCst);
        while self.active.load(SeqCst) != 0 {
            unsafe {
                libc::sched_yield();
            }
        }
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_trap_detach(
    owner: usize,
    addr: usize,
    id: i32,
    removed: *mut bool,
) -> i32 {
    let _guard = Writer::lock();
    let Some(s) = sites().find(|s| s.code.addr == addr) else {
        return -libc::ENOENT;
    };
    let matches = |e: &Entry| e.owner == owner && (id == 0 || e.id == id);
    if !entries(s).any(matches) {
        return -libc::ENOENT;
    }
    let mut rc = 0;
    if entries(s).all(matches) && s.code.write(false).is_err() {
        // Detach by id remains retryable. Owner teardown must instead
        // disarm callbacks even if the OS refused to restore the code.
        if id != 0 && s.code.armed.load(Relaxed) {
            return -libc::EIO;
        }
        rc = -libc::EIO;
    }
    let mut link = &s.first;
    for e in entries(s) {
        if matches(e) {
            link.store(e.next.load(Relaxed), Release);
            e.disable();
        } else {
            link = &e.next;
        }
    }
    removed.write(true);
    rc
}

extern "C" {
    fn bpftime_trap_invoke(
        callback: *mut c_void,
        regs: *const arch::Regs,
        ip: usize,
        override_fn: Option<unsafe extern "C" fn(u64, u64)>,
    ) -> i32;
    fn bpftime_trap_tls(depth_delta: i32) -> *mut *mut c_void;
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use core::cell::Cell;
    static HITS: AtomicUsize = AtomicUsize::new(0);
    std::thread_local! {
        static SLOT: Cell<*mut c_void> = const {Cell::new(null_mut())};
    }
    #[no_mangle]
    extern "C" fn bpftime_trap_tls(_: i32) -> *mut *mut c_void {
        SLOT.with(Cell::as_ptr)
    }
    #[no_mangle]
    unsafe extern "C" fn bpftime_trap_invoke(
        tag: *mut c_void,
        regs: *const arch::Regs,
        _: usize,
        replace: Option<unsafe extern "C" fn(u64, u64)>,
    ) -> i32 {
        if let Some(set) = replace {
            set(0, 123)
        }
        let valid = if tag as usize == RETURN as usize {
            arch::retval(&*regs) == 42
        } else {
            arch::arg(&*regs, 0) == Some(41) && add_one(1) == 2
        };
        if valid {
            HITS.fetch_add(1, Relaxed);
        }
        0
    }

    #[unsafe(naked)]
    unsafe extern "C" fn add_one(_: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        core::arch::naked_asm!("mov rax, rdi", "inc rax", "ret");
        #[cfg(target_arch = "riscv64")]
        core::arch::naked_asm!(".balign 4", "c.nop", ".option norvc", "addi a0,a0,1", "ret");
        #[cfg(target_arch = "aarch64")]
        core::arch::naked_asm!("add x0,x0,1", "ret");
    }

    #[test]
    fn entry_return_override_and_restore() {
        let addr = add_one as *const () as usize;
        #[cfg(target_arch = "riscv64")]
        let addr = {
            let probe = addr + 2;
            assert_eq!(probe % 4, 2);
            assert_eq!(unsafe { *(probe as *const u8) } & 3, 3);
            probe
        };
        let attach =
            |kind| unsafe { bpftime_trap_attach(1, kind, addr, kind, kind as usize as *mut _) };
        let detach = || unsafe { bpftime_trap_detach(1, addr, 0, &mut false) };
        assert_eq!(attach(ENTRY), ENTRY);
        assert_eq!(attach(RETURN), RETURN);
        assert_eq!(attach(OVERRIDE), -libc::EEXIST);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..100 {
                        assert_eq!(unsafe { add_one(41) }, 42)
                    }
                });
            }
        });
        assert_eq!(HITS.load(Relaxed), 800);
        assert_eq!(detach(), 0);
        assert_eq!(attach(OVERRIDE), OVERRIDE);
        assert_eq!(unsafe { add_one(41) }, 123);
        assert_eq!(detach(), 0);
        assert_eq!(unsafe { add_one(41) }, 42);
        assert_eq!(HITS.load(Relaxed), 801);
        #[cfg(target_arch = "riscv64")]
        assert_eq!(SPLITS.load(Relaxed), 4);
    }
}
