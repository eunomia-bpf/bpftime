// SPDX-License-Identifier: MIT
#![no_std]

use core::ffi::c_void;
use core::ptr::{null, null_mut};
use core::sync::atomic::{Ordering::*, *};
use patch::{Code, Instruction};
use state::Writer;

#[cfg_attr(target_arch = "riscv64", path = "riscv64.rs")]
#[cfg_attr(target_arch = "x86_64", path = "x86_64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "aarch64.rs")]
mod arch;
mod os;
mod patch;
mod signal;
mod state;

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
const REPLACE: i32 = 1009;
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
    addr != 0 && patch::decode(addr).is_some()
}

// Bump storage for permanent nodes. All callers hold Writer.
unsafe fn retain<T>(value: T) -> Result<&'static T, i32> {
    static mut NEXT: usize = 0;
    static mut END: usize = 0;
    let layout = core::alloc::Layout::new::<T>();
    let mut addr = NEXT.next_multiple_of(layout.align());
    if addr + layout.size() > END {
        let size = layout.size().max(65536);
        let p = os::mmap(
            null_mut(),
            size,
            os::PROT_READ | os::PROT_WRITE,
            os::MAP_ANONYMOUS | os::MAP_PRIVATE,
            -1,
            0,
        );
        if p == os::MAP_FAILED {
            return Err(-os::ENOMEM);
        }
        addr = p as usize;
        END = addr + size;
    }
    NEXT = addr + layout.size();
    let p = addr as *mut T;
    p.write(value);
    Ok(&*p)
}

// Published nodes live for the process lifetime, including after unlink:
// another thread may already be in a slot or about to enter a callback.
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
            || patch::decode(addr)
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
    attach(owner, id, addr, kind, callback, None)
}

type Ptr = *mut c_void;
type Addr = Ptr;
type Str = *const core::ffi::c_char;
include!("../../src/ops.rs");
#[no_mangle]
unsafe extern "C" fn bpftime_trap_uprobe_register(ctx: Ptr) -> i32 {
    extern "C" {
        fn bpftime_uprobe_parse(p: Ptr, name: Str, out: *mut Ptr) -> i32;
    }
    Ops {
        attach: bpftime_trap_arm,
        detach: bpftime_trap_remove,
        parse: bpftime_uprobe_parse,
        free: release,
        mapped: None,
        destroy: bpftime_trap_destroy,
        signal: true,
        helpers: Some(signal::helpers),
        stack: None,
    }
    .register(ctx, &[ENTRY, RETURN, OVERRIDE, REPLACE], ctx)
}
#[repr(C)]
struct Call(Run, Ptr, usize);

unsafe extern "C" fn bpftime_trap_arm(owner: Ptr, run: Run, data: Ptr, addr: Ptr, ty: i32) -> i32 {
    static NEXT: AtomicI32 = AtomicI32::new(1);
    let id = NEXT.fetch_add(1, Relaxed);
    if id <= 0 {
        return -os::ENOMEM;
    }
    attach(owner as usize, id, addr as usize, ty, data, Some(run))
}
unsafe extern "C" fn bpftime_trap_remove(p: Ptr, id: i32) -> i32 {
    let owner = p as usize;
    for s in sites().filter(|s| entries(s).any(|e| e.owner == owner && (id == 0 || e.id == id))) {
        let addr = s.code.addr;
        let mut removed = false;
        let rc = bpftime_trap_detach(owner, addr, id, &mut removed);
        if id != 0 {
            return rc;
        }
        if !removed {
            bpftime_trap_retire(owner, addr, null())
        }
    }
    -os::ENOENT
}
unsafe extern "C" fn bpftime_trap_destroy(p: Ptr) {
    bpftime_trap_remove(p, 0);
}
unsafe fn attach(
    owner: usize,
    id: i32,
    addr: usize,
    kind: i32,
    callback: Ptr,
    run: Option<Run>,
) -> i32 {
    if addr == 0 || callback.is_null() || !matches!(kind, ENTRY | RETURN | OVERRIDE | REPLACE) {
        return -os::EINVAL;
    }
    let result = (|| {
        let _guard = Writer::try_lock().ok_or(-os::EBUSY)?;
        signal::install()?;
        let site = site_for(addr)?;
        let mut tail = &site.first;
        for e in entries(site) {
            if e.enabled.load(Relaxed) && (kind >= OVERRIDE || e.kind >= OVERRIDE) {
                return Err(-os::EEXIST);
            }
            tail = &e.next;
        }
        let callback = match run {
            Some(f) => core::ptr::from_ref(retain(Call(f, callback, size_of::<arch::Regs>()))?)
                .cast_mut()
                .cast(),
            None => callback,
        };
        let entry = retain(Entry {
            owner,
            id,
            kind,
            callback,
            enabled: AtomicBool::new(false),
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
            return Err(-os::EIO);
        }
        entry.enabled.store(true, SeqCst);
        Ok(id)
    })();
    result.unwrap_or_else(|e| e)
}

// A reader can hold the callback before the runtime counts it in Link.active.
// Drain outside the writer lock before destroy lets the runtime unmap the link.
#[no_mangle]
extern "C" fn bpftime_trap_retire(owner: usize, addr: usize, self_cb: *const c_void) {
    for e in sites()
        .filter(|s| s.code.addr == addr)
        .flat_map(entries)
        .filter(|e| e.owner == owner)
    {
        e.enabled.store(false, SeqCst);
        // The invoking callback cannot leave until its destructor returns.
        let floor = if !self_cb.is_null() && core::ptr::eq(e.callback, self_cb) {
            1
        } else {
            0
        };
        while e.active.load(SeqCst) > floor {
            os::yield_now();
        }
    }
}

// The contention checks deliberately hold the process-wide writer.
#[cfg(test)]
extern crate std;
#[cfg(test)]
static REGISTRY: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn busy_detach_keeps_probe_active() {
    let _registry = REGISTRY.lock().unwrap();
    #[inline(never)]
    extern "C" fn target(value: usize) -> usize {
        let identity =
            core::hint::black_box(core::convert::identity::<usize> as fn(usize) -> usize);
        identity(value) + 1
    }

    static HITS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
    extern "C" fn callback() {
        HITS.fetch_add(1, Relaxed);
    }

    // Count dispatches for this probe while preserving the normal test callback.
    #[export_name = "busy_detach_test_invoke"]
    unsafe extern "C" fn invoke(
        cb: *mut c_void,
        regs: *const arch::Regs,
        ip: usize,
        set_ret: Option<unsafe extern "C" fn(u64, u64)>,
        _use_result: bool,
    ) -> i32 {
        extern "C" {
            fn bpftime_trap_invoke(
                cb: *mut c_void,
                regs: *const arch::Regs,
                ip: usize,
                set_ret: Option<unsafe extern "C" fn(u64, u64)>,
            ) -> i32;
        }
        if cb == callback as *mut c_void {
            callback();
            return 0;
        }
        bpftime_trap_invoke(cb, regs, ip, set_ret)
    }

    unsafe {
        let addr = target as *const () as usize;
        let owner = addr;
        let id = 42;
        const UPROBE: i32 = 6;
        assert_eq!(
            bpftime_trap_attach(owner, id, addr, UPROBE, callback as *mut c_void),
            id
        );
        let s = sites().find(|s| s.code.addr == addr).unwrap();
        let entry = entries(s).find(|e| e.owner == owner && e.id == id).unwrap();
        // Keep one invocation in flight until the detach exhausts its wait budget.
        entry.active.fetch_add(1, SeqCst);
        let mut removed = false;
        let rc = bpftime_trap_detach(owner, addr, id, &mut removed);
        entry.active.fetch_sub(1, SeqCst);
        assert_eq!(rc, -os::EBUSY);
        assert!(!removed);
        assert!(entry.enabled.load(SeqCst));
        assert!(s.code.armed.load(SeqCst));
        assert_eq!(target(7), 8);
        assert_eq!(bpftime_trap_detach(owner, addr, id, &mut removed), 0);
        assert!(removed);
        assert_eq!(HITS.load(Relaxed), 1);
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_trap_detach(
    owner: usize,
    addr: usize,
    id: i32,
    removed: *mut bool,
) -> i32 {
    let Some(mut guard) = Writer::try_lock() else {
        return -os::EBUSY;
    };
    let Some(s) = sites().find(|s| s.code.addr == addr) else {
        return -os::ENOENT;
    };
    let matches = |e: &Entry| e.owner == owner && (id == 0 || e.id == id);
    let mut targets = entries(s).filter(|e| matches(e));
    let Some(first) = targets.next() else {
        return -os::ENOENT;
    };
    let was_enabled = first.enabled.load(Relaxed);
    first.disable();
    for e in targets {
        e.disable();
    }
    let mut rc = 0;
    if !entries(s).any(|e| e.enabled.load(Relaxed)) && s.code.write(false).is_err() {
        // Keep a failed single-id detach retryable while the probe is armed.
        if id != 0 && s.code.armed.load(Relaxed) {
            first.enabled.store(was_enabled, SeqCst);
            return -os::EIO;
        }
        rc = -os::EIO;
    }

    // Bound stack space and share one wait budget across all batches.
    let mut pending = [first; 32];
    let mut yields = 1_000_000;
    loop {
        let disabled = entries(s).filter(|e| matches(e) && !e.enabled.load(Relaxed));
        let mut count = 0;
        for (slot, e) in pending.iter_mut().zip(disabled) {
            *slot = e;
            count += 1;
        }
        let batch = pending.iter().take(count);
        // A callback may itself need the writer lock.
        drop(guard);
        for e in batch.clone() {
            if !e.quiesce(&mut yields) {
                if id != 0 && was_enabled {
                    let Some(_guard) = Writer::try_lock() else {
                        return -os::EBUSY;
                    };
                    // Another detach may have unlinked this entry while we waited.
                    if entries(s).any(|entry| core::ptr::eq(entry, first)) {
                        if !s.code.armed.load(Relaxed) && s.code.write(true).is_err() {
                            first.enabled.store(s.code.armed.load(Relaxed), SeqCst);
                            return -os::EIO;
                        }
                        first.enabled.store(true, SeqCst);
                    }
                }
                return -os::EBUSY;
            }
        }
        // On contention the disabled nodes stay linked for a later retry.
        let Some(next) = Writer::try_lock() else {
            return -os::EBUSY;
        };
        guard = next;
        // Concurrent attaches may have reused the owner or id.
        let mut link = &s.first;
        for e in entries(s) {
            if batch.clone().any(|old| core::ptr::eq(*old, e)) {
                link.store(e.next.load(Relaxed), Release);
            } else {
                link = &e.next;
            }
        }
        if count < pending.len() {
            break;
        }
    }
    removed.write(true);
    rc
}

extern "C" {
    #[cfg_attr(test, link_name = "busy_detach_test_invoke")]
    fn bpftime_trap_invoke(
        callback: *mut c_void,
        regs: *const arch::Regs,
        ip: usize,
        override_fn: Option<unsafe extern "C" fn(u64, u64)>,
        use_result: bool,
    ) -> i32;
    fn bpftime_trap_tls(depth_delta: i32) -> *mut *mut c_void;
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;
    static IN_CALLBACK: AtomicBool = AtomicBool::new(false);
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
        if core::ptr::eq(tag, core::ptr::from_ref(&IN_CALLBACK).cast()) {
            IN_CALLBACK.store(true, SeqCst);
            // Stay in the handler until detach has disabled both callbacks.
            for _ in 0..1_000_000 {
                if sites()
                    .filter(|s| s.code.addr == add_two as *const () as usize)
                    .flat_map(entries)
                    .filter(|e| e.owner == 2)
                    .all(|e| !e.enabled.load(SeqCst))
                {
                    break;
                }
                os::yield_now();
            }
            for _ in 0..64 {
                os::yield_now();
            }
            IN_CALLBACK.store(false, SeqCst);
            return 0;
        }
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

    #[unsafe(naked)]
    unsafe extern "C" fn add_two(_: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        core::arch::naked_asm!("mov rax, rdi", "add rax, 2", "ret");
        #[cfg(target_arch = "riscv64")]
        core::arch::naked_asm!(".balign 4", ".option norvc", "addi a0,a0,2", "ret");
        #[cfg(target_arch = "aarch64")]
        core::arch::naked_asm!("add x0,x0,2", "ret");
    }

    #[test]
    fn detach_drains_active_callback_and_preserves_other_owner() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as *const () as usize;
        let tag = core::ptr::from_ref(&IN_CALLBACK).cast_mut().cast();
        let attach = |owner, id, cb| unsafe { bpftime_trap_attach(owner, id, addr, ENTRY, cb) };
        assert_eq!(attach(2, 1, tag), 1);
        assert_eq!(attach(2, 2, tag), 2);
        assert_eq!(attach(3, 1, ENTRY as usize as *mut _), 1);
        let site = sites().find(|s| s.code.addr == addr).unwrap();
        let caller = std::thread::spawn(|| unsafe { add_two(40) });
        while !IN_CALLBACK.load(SeqCst) && !caller.is_finished() {
            std::thread::yield_now();
        }
        assert!(IN_CALLBACK.load(SeqCst));
        let mut removed = false;
        let rc = unsafe { bpftime_trap_detach(2, addr, 0, &mut removed) };
        let drained = !IN_CALLBACK.load(SeqCst);
        assert_eq!(caller.join().unwrap(), 42);
        assert_eq!(rc, 0);
        assert!(removed && drained);
        assert!(site.code.armed.load(Relaxed));
        assert_eq!(entries(site).count(), 1);
        let remaining = entries(site).next().unwrap();
        assert_eq!(remaining.owner, 3);
        assert!(remaining.enabled.load(SeqCst));
        assert_eq!(unsafe { bpftime_trap_detach(3, addr, 1, &mut false) }, 0);
        assert!(!site.code.armed.load(Relaxed));
        assert!(entries(site).next().is_none());
    }

    #[test]
    fn entry_return_override_and_restore() {
        let _registry = REGISTRY.lock().unwrap();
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
        let writer = Writer::try_lock().unwrap();
        assert_eq!(attach(RETURN), -os::EBUSY);
        let mut removed = false;
        assert_eq!(
            unsafe { bpftime_trap_detach(1, addr, ENTRY, &mut removed) },
            -os::EBUSY
        );
        assert!(!removed);
        drop(writer);
        assert_eq!(attach(RETURN), RETURN);
        assert_eq!(attach(OVERRIDE), -os::EEXIST);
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
