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

include!("../../common/panic.rs");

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

static NEXT: AtomicUsize = AtomicUsize::new(0);
static END: AtomicUsize = AtomicUsize::new(0);

// Bump storage for permanent nodes. All callers hold Writer.
unsafe fn retain<T>(value: T) -> Result<&'static T, i32> {
    let layout = core::alloc::Layout::new::<T>();
    let mut end = END.load(Acquire);
    let next = NEXT.load(Acquire);
    let mut addr = next.checked_next_multiple_of(layout.align()).unwrap_or(0);
    if addr == 0 || addr > end || layout.size() > end - addr {
        // Invalidate the old limit first. Mappings need not grow upwards,
        // so even a new cursor below the old limit must never use that limit.
        END.store(0, Release);
        NEXT.store(0, Release);
        let size = layout.size().max(65536);
        let p = os::mmap(
            null_mut(),
            size,
            os::PROT_READ | os::PROT_WRITE,
            os::MAP_ANONYMOUS | os::MAP_PRIVATE,
            -1,
            0,
        );
        if p == os::MAP_FAILED || p.is_null() {
            return Err(-os::ENOMEM);
        }
        addr = p as usize;
        end = addr + size;
    }
    NEXT.store(addr + layout.size(), Release);
    END.store(end, Release);
    // The caller publishes the link with Release only after this write.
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
    // Low 32 bits count readers. The high bits distinguish child resets.
    active: AtomicU64,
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
    let head = SITES.load(Acquire);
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
include!("../../common/ops.rs");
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
// Register before the first writer can publish a probe. The child must reset
// before it can start new readers, including when the backend is used directly.
unsafe fn ensure_fork_reset() -> Result<(), i32> {
    extern "C" {
        fn pthread_once(once: *mut i32, init: unsafe extern "C" fn()) -> i32;
        fn pthread_atfork(prepare: usize, parent: usize, child: extern "C" fn()) -> i32;
    }
    static mut ONCE: i32 = 0;
    static mut ERROR: i32 = 0;
    unsafe extern "C" fn register() {
        ERROR = pthread_atfork(0, 0, state::after_fork);
    }
    pthread_once(&raw mut ONCE, register);
    if ERROR != 0 {
        return Err(-ERROR);
    }
    Ok(())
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
        ensure_fork_reset()?;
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
            active: AtomicU64::new(0),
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
        while e.readers() > floor {
            os::yield_now();
        }
    }
}

// The contention checks deliberately hold the process-wide writer.
#[cfg(test)]
extern crate std;
#[cfg(test)]
mod probes;
#[cfg(test)]
static REGISTRY: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn busy_detach_keeps_probe_active() {
    let _registry = REGISTRY.lock().unwrap();
    use probes::{add_one, arm, count, detach, HITS};
    let addr = add_one as *const () as usize;
    HITS.store(0, Relaxed);
    arm(addr, ENTRY, count);
    let s = sites().find(|s| s.code.addr == addr).unwrap();
    let entry = entries(s).next().unwrap();
    unsafe {
        // Keep one invocation in flight until the detach exhausts its wait budget.
        entry.active.fetch_add(1, SeqCst);
        let mut removed = false;
        let rc = bpftime_trap_detach(addr, addr, ENTRY, &mut removed);
        entry.active.fetch_sub(1, SeqCst);
        assert_eq!(rc, -os::EBUSY);
        assert!(!removed);
        assert!(entry.enabled.load(SeqCst));
        assert!(s.code.armed.load(SeqCst));
        assert_eq!(add_one(7), 8);
        detach(addr, ENTRY);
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
                link.store(e.next.load(Acquire), Release);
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
    static FORK_PID: AtomicI32 = AtomicI32::new(-1);
    extern "C" {
        pub(super) fn fork() -> i32;
        fn alarm(seconds: u32) -> u32;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        pub(super) fn _exit(status: i32) -> !;
    }

    pub(super) unsafe fn wait_for_child(pid: i32) {
        assert!(pid > 0);
        let mut status = 0;
        assert_eq!(waitpid(pid, &mut status, 0), pid);
        assert_eq!(status, 0);
    }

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
        _: bool,
    ) -> i32 {
        if core::ptr::eq(tag, core::ptr::from_ref(&FORK_PID).cast()) {
            let entry = sites()
                .flat_map(entries)
                .find(|e| e.callback == tag)
                .unwrap();
            // Exercise repeated frames as well as the real dispatch frame.
            let stack = signal::active_stack().unwrap();
            assert!(stack.enter(entry));
            let pid = fork();
            if pid == 0 {
                alarm(2);
                if entry.readers() != 2 {
                    _exit(1);
                }
            }
            stack.leave(entry);
            FORK_PID.store(pid, Relaxed);
            return 0;
        }
        if let Some(set) = replace {
            set(0, 123);
        }
        let callback: probes::Callback = core::mem::transmute(tag);
        callback(&*regs)
    }

    fn wait_for_detach(_: &arch::Regs) -> i32 {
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
        0
    }

    fn entered(regs: &arch::Regs) -> i32 {
        if arch::arg(regs, 0) == Some(41) && unsafe { add_one(1) } == 2 {
            HITS.fetch_add(1, Relaxed);
        }
        0
    }

    fn returned(regs: &arch::Regs) -> i32 {
        if arch::retval(regs) == 42 {
            HITS.fetch_add(1, Relaxed);
        }
        0
    }

    #[unsafe(naked)]
    unsafe extern "C" fn add_one(_: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        core::arch::naked_asm!("mov rax, rdi", "inc rax", "ret");
        #[cfg(target_arch = "riscv64")]
        core::arch::naked_asm!(
            ".option push; .option rvc; .balign 4; c.nop",
            ".option norvc; addi a0,a0,1; ret; .option pop"
        );
        #[cfg(target_arch = "aarch64")]
        core::arch::naked_asm!("add x0,x0,1", "ret");
    }

    #[inline(never)]
    extern "C" fn add_two(x: u64) -> u64 {
        probes::common::probe_point();
        x + 2
    }

    #[test]
    fn retire_after_fork_discards_inherited_readers_and_writer() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as *const () as usize;
        let tag = ENTRY as usize as *mut c_void;
        assert_eq!(unsafe { bpftime_trap_attach(1, 1, addr, ENTRY, tag) }, 1);
        let site = sites().find(|s| s.code.addr == addr).unwrap();
        let entry = entries(site).next().unwrap();
        entry.active.store(1, SeqCst);
        let writer = Writer::try_lock().unwrap();
        std::thread::spawn(move || unsafe {
            let pid = fork();
            if pid == 0 {
                alarm(2);
                bpftime_trap_retire(1, addr, null());
                _exit(i32::from(Writer::try_lock().is_none()));
            }
            wait_for_child(pid);
        })
        .join()
        .unwrap();
        assert!(entry.enabled.load(SeqCst));
        assert_eq!(entry.active.swap(0, SeqCst), 1);
        assert!(Writer::try_lock().is_none());
        drop(writer);
        assert_eq!(unsafe { bpftime_trap_detach(1, addr, 1, &mut false) }, 0);
    }

    #[test]
    fn fork_preserves_only_calling_thread_frames_until_unwind() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as *const () as usize;
        let tag = core::ptr::from_ref(&FORK_PID).cast_mut().cast();
        unsafe {
            assert_eq!(bpftime_trap_attach(1, 1, addr, ENTRY, tag), 1);
            let entry = sites()
                .flat_map(entries)
                .find(|e| e.callback == tag)
                .unwrap();
            entry.active.store(1, SeqCst); // A reader on another thread.
            let result = add_two(40);
            let pid = FORK_PID.load(Relaxed);
            if pid == 0 {
                bpftime_trap_retire(1, addr, null());
                _exit(i32::from(result != 42 || entry.readers() != 0));
            }
            wait_for_child(pid);
            assert_eq!(entry.active.swap(0, SeqCst), 1);
            assert_eq!(bpftime_trap_detach(1, addr, 1, &mut false), 0);
        }
    }

    #[test]
    fn retain_recovers_from_missing_arena_cursor() {
        let _registry = REGISTRY.lock().unwrap();
        let _writer = Writer::try_lock().unwrap();
        NEXT.store(0, Release);
        END.store(65536, Release);
        let value = unsafe { retain(42_u64) }.unwrap();
        assert_eq!(*value, 42);
        let end = END.load(Acquire);
        let next = NEXT.load(Acquire);
        assert_eq!(next, core::ptr::from_ref(value) as usize + size_of::<u64>());
        assert!(next != 0 && next <= end);
    }

    #[test]
    fn detach_drains_active_callback_and_preserves_other_owner() {
        let _registry = REGISTRY.lock().unwrap();
        let addr = add_two as *const () as usize;
        let tag = wait_for_detach as Ptr;
        let attach = |owner, id, cb| unsafe { bpftime_trap_attach(owner, id, addr, ENTRY, cb) };
        assert_eq!(attach(2, 1, tag), 1);
        assert_eq!(attach(2, 2, tag), 2);
        assert_eq!(attach(3, 1, entered as Ptr), 1);
        let site = sites().find(|s| s.code.addr == addr).unwrap();
        let caller = std::thread::spawn(|| add_two(40));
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
        #[cfg(target_arch = "riscv64")]
        let before = SPLITS.load(Relaxed);
        let attach = |kind| {
            let cb = if kind == RETURN {
                returned as Ptr
            } else {
                entered as Ptr
            };
            unsafe { bpftime_trap_attach(1, kind, addr, kind, cb) }
        };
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
        probes::workers(4, |_| {
            for _ in 0..100 {
                assert_eq!(unsafe { add_one(41) }, 42);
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
        assert_eq!(SPLITS.load(Relaxed), before + 4);
    }
}
