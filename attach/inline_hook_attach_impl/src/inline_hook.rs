// SPDX-License-Identifier: MIT
//! Linux userspace probes. The runtime borrows the callback until detach succeeds.
use super::{
    bpftime_callback_state, cstr, process_attach_callbacks_suppressed, Addr, Override, Str,
};
use core::cell::UnsafeCell;
use core::iter::successors;
use core::mem::{replace, size_of_val};
use core::ptr::{self, null_mut, NonNull};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicUsize, Ordering::*};

const ENTRY: i32 = 6;
const LEAVE: i32 = 7;
const FILTER: i32 = 1008;
const REPLACE: i32 = 1009;
const TYPES: [i32; 4] = [ENTRY, LEAVE, FILTER, REPLACE];

#[cfg(all(test, not(feature = "native-tests")))]
use tests::{ih_detach, ih_set_leave};
use verihook::{
    ih_attach, ih_enable, ih_reclaim_quiescent, Callback, Context, Options, IH_LIVE, IH_QUIESCENT,
};
#[cfg(any(not(test), feature = "native-tests"))]
use verihook::{ih_detach, ih_set_leave};

include!("../../common/ops.rs");
type ForkCallback = unsafe extern "C" fn();
extern "C" {
    fn getenv(name: Str) -> Str;
    fn pthread_atfork(prepare: ForkCallback, parent: ForkCallback, child: ForkCallback) -> i32;
}

#[forbid(unsafe_code)]
fn bpftime_inline_hook_ops() -> &'static Ops {
    &Ops {
        attach: Some(attach),
        detach: Some(detach),
        parse: Some(super::bpftime_uprobe_parse),
        free: Some(release),
        mapped: Some(super::bpftime_uprobe_mapped),
        destroy: Some(destroy),
        signal: false,
        helpers: Some(helpers),
        stack: Some(stack),
    }
}

/// # Safety
/// Register once with a live, exclusive attachment context.
pub unsafe fn register(ctx: Addr) -> i32 {
    bpftime_inline_hook_ops().register(ctx, &TYPES, ctx)
}

// The engine owns 1024 process-wide sites. Keep each user pointer stable even
// after logical detach. Only the cold path edits lists and calls the engine.
struct Link {
    slot: &'static Slot,
    id: i32,
    kind: i32,
    run: Run,
    ctx: Addr,
    next: AtomicPtr<Link>,
}
struct State {
    pc: Addr,
    handle: *mut verihook::Site,
    head: *mut Link,
    fault: i32,
}
const EMPTY: State = State {
    pc: null_mut(),
    handle: null_mut(),
    head: null_mut(),
    fault: 0,
};

impl State {
    #[forbid(unsafe_code)]
    fn active(&self, kind: i32) -> impl Iterator<Item = &Link> {
        self.links().filter(move |link| {
            (link.kind == kind || (kind == FILTER && link.kind == REPLACE))
                && !link.slot.owner.load(Acquire).is_null()
        })
    }

    // CONTROL or a reader pin keeps every link alive. Snapshot next before
    // yielding, so a callback appending at the tail cannot extend its own turn.
    fn links(&self) -> impl Iterator<Item = &Link> {
        unsafe { successors(self.head.as_ref(), |link| link.next.load(Acquire).as_ref()) }
    }
}

struct Site {
    gate: AtomicUsize,
    destroyers: AtomicUsize,
    retired: AtomicBool,
    state: UnsafeCell<State>,
}
// CONTROL serializes writers. Append publishes one atomic next pointer;
// removal and changes to State require exclusive access through the gate.
unsafe impl Sync for Site {}
static SITES: [Site; CAPACITY] = [const {
    Site {
        gate: AtomicUsize::new(0),
        destroyers: AtomicUsize::new(0),
        retired: AtomicBool::new(false),
        state: UnsafeCell::new(EMPTY),
    }
}; CAPACITY];
// 0 is free, 1 is held, 2 is held with a pending sweep.
static CONTROL: AtomicUsize = AtomicUsize::new(0);
const SWEEP: usize = 2;
static FROZEN: AtomicBool = AtomicBool::new(false);
const CAPACITY: usize = 1024;
struct Slot {
    // Published before owner so teardown can find the reader gate even
    // when another writer is stopped in the middle of a list edit.
    site: AtomicPtr<Site>,
    owner: AtomicPtr<core::ffi::c_void>,
    link: UnsafeCell<Option<Link>>,
}
// Only CONTROL edits link storage. A null owner marks a retired slot.
unsafe impl Sync for Slot {}
static LINKS: [Slot; CAPACITY] = [const {
    Slot {
        site: AtomicPtr::new(null_mut()),
        owner: AtomicPtr::new(null_mut()),
        link: UnsafeCell::new(None),
    }
}; CAPACITY];

#[forbid(unsafe_code)]
fn owner_key(owner: Addr) -> Addr {
    NonNull::new(owner).map_or(LINKS.as_ptr().cast_mut().cast(), NonNull::as_ptr)
}
static mut NEXT_ID: i32 = 0;
const WRITER: usize = 1 << (usize::BITS - 1);

const RETRIES: usize = 128;

#[forbid(unsafe_code)]
fn retry(mut f: impl FnMut() -> i32) -> i32 {
    for _ in 0..RETRIES {
        let rc = f();
        if rc != -16 {
            return rc;
        }
        core::hint::spin_loop();
    }
    -16
}

#[forbid(unsafe_code)]
fn try_control() -> i32 {
    CONTROL
        .compare_exchange(0, 1, Acquire, Relaxed)
        .map_or(-16, |_| 0)
}

#[forbid(unsafe_code)]
fn request_sweep() {
    if CONTROL.swap(SWEEP, AcqRel) == 0 {
        release_control();
    }
}

fn release_control() {
    // SWEEP -> held consumes the request without releasing the writer.
    // Only held -> free lets another writer enter.
    for _ in 0..RETRIES {
        if CONTROL.fetch_sub(1, AcqRel) != SWEEP {
            return;
        }
        unsafe { remove(null_mut(), None, None) };
    }
    // A late request still has its site's retired bit set for reclamation.
    CONTROL.store(0, Release);
}
fn control(f: impl FnOnce() -> i32) -> i32 {
    // Linux pthread_once_t is a zero-initialized int. The static cell is
    // shared for the life of the process and only pthread_once mutates it.
    unsafe extern "C" {
        safe fn pthread_once(once: &'static AtomicI32, init: extern "C" fn()) -> i32;
    }
    static ONCE: AtomicI32 = AtomicI32::new(0);
    static ERROR: AtomicI32 = AtomicI32::new(0);
    extern "C" fn register_fork() {
        let rc = unsafe { pthread_atfork(prepare_fork, parent_fork, after_fork) };
        ERROR.store(rc, Relaxed);
    }
    pthread_once(&ONCE, register_fork);
    let error = ERROR.load(Relaxed);
    if error != 0 {
        return -error;
    }
    if try_control() != 0 {
        return -16;
    }
    let rc = f();
    release_control();
    rc
}
impl Site {
    #[forbid(unsafe_code)]
    fn pin(&self) -> bool {
        let mut attempts = 0;
        self.gate
            .try_update(Acquire, Relaxed, |n| {
                attempts += 1;
                (attempts <= RETRIES && n < WRITER - 1).then_some(n.wrapping_add(1))
            })
            .is_ok()
    }

    // The low bit identifies the current group, the upper bits count waiters.
    // Release the whole group together: the first callback to return from
    // destroy may still be pinned while it waits for another callback.
    #[forbid(unsafe_code)]
    fn drain_readers(&self, pinned: bool) {
        // An external destructor cannot count itself as a reader. Its caller
        // may free the borrowed callback as soon as this void function returns.
        let group = pinned.then(|| self.destroyers.fetch_add(2, AcqRel) & 1);
        loop {
            let waiting = self.destroyers.load(Acquire);
            if group.is_some_and(|g| waiting & 1 != g) {
                return;
            }
            // Publish retirement to readers entering after this count. Every
            // earlier reader still holding a pin is included in the count.
            let readers = self.gate.fetch_or(0, AcqRel) & !WRITER;
            if let Some(group) = group {
                if readers <= waiting >> 1
                    && self
                        .destroyers
                        .compare_exchange(waiting, group ^ 1, AcqRel, Acquire)
                        .is_ok()
                {
                    return;
                }
            } else if readers == 0 {
                return;
            }
            core::hint::spin_loop();
        }
    }

    #[forbid(unsafe_code)]
    fn unpin(&self) {
        // The last reader may differ from the destroyer. Hand off to the
        // current writer, or perform the sweep ourselves if CONTROL was free.
        if self.gate.fetch_sub(1, AcqRel) == 1 && self.retired.load(Acquire) {
            request_sweep();
        }
    }

    fn edit(&self, f: impl FnOnce(&mut State) -> i32) -> i32 {
        let Ok(_) = self.gate.compare_exchange(0, WRITER, Acquire, Relaxed) else {
            return -16;
        };
        let rc = f(unsafe { &mut *self.state.get() });
        self.gate.store(0, Release);
        rc
    }
}

unsafe extern "C" fn attach(owner: Addr, run: Run, ctx: Addr, pc: Addr, kind: i32) -> i32 {
    if pc.is_null() || !TYPES.contains(&kind) {
        return -22;
    }
    control(|| {
        let by_pc = |addr| SITES.iter().find(|s| (*s.state.get()).pc == addr);
        let site = by_pc(pc).or_else(|| by_pc(null_mut()));
        let slot = LINKS.iter().find(|s| (*s.link.get()).is_none());
        let (Some(site), Some(slot), Some(id)) = (site, slot, NEXT_ID.checked_add(1)) else {
            return -28;
        };
        let publish = || {
            NEXT_ID = id;
            slot.site.store(ptr::from_ref(site).cast_mut(), Relaxed);
            slot.owner.store(owner_key(owner), Release);
            (*slot.link.get()).insert(Link {
                slot,
                id,
                kind,
                run,
                ctx,
                next: AtomicPtr::new(null_mut()),
            }) as *mut Link
        };
        // Existing callbacks may still be executing, including our caller.
        // Never take an exclusive reference to a published link here.
        let state = &*site.state.get();
        let leave = (kind == LEAVE).then_some(dispatch::<LEAVE> as Callback);
        if let Some(tail) = state.links().last() {
            let rc = leave.map_or(0, |_| ih_set_leave(state.handle, leave));
            if rc < 0 {
                return rc;
            }
            tail.next.store(publish(), Release);
            return id;
        }
        site.edit(|state| {
            if state.fault != 0 {
                return state.fault;
            }
            let rc = if state.handle.is_null() {
                let mut options = Options {
                    entry: Some(dispatch::<ENTRY>),
                    leave,
                    replace: Some(dispatch::<FILTER>),
                    user: ptr::from_ref(site).cast_mut().cast(),
                    flags: IH_LIVE,
                };
                let mut rc = ih_attach(pc, &options, &mut state.handle);
                // Only explicit opt-in permits retrying a failed live patch.
                if rc == -95
                    && state.handle.is_null()
                    && cstr(getenv(c"BPFTIME_INLINE_HOOK_QUIESCENT".as_ptr())) == c"1"
                {
                    options.flags = IH_QUIESCENT;
                    rc = ih_attach(pc, &options, &mut state.handle);
                }
                if !state.handle.is_null() {
                    state.pc = pc;
                    state.fault = rc; // Retain failed RX restoration for explicit recovery.
                }
                rc
            } else {
                let rc = ih_set_leave(state.handle, leave);
                if rc < 0 {
                    rc
                } else {
                    ih_enable(state.handle)
                }
            };
            if rc < 0 {
                return rc;
            }
            state.head = publish();
            id
        })
    })
}

// Only final context destruction drains a busy site. Normal detach is
// retryable and never waits for a running callback (including its caller).
unsafe fn remove(owner: Addr, id: Option<i32>, reader: Option<&Site>) -> i32 {
    let matches = |l: &Link| l.slot.owner.load(Acquire) == owner && id.is_none_or(|v| v == l.id);
    let mut error = 0;
    for site in &SITES {
        if owner.is_null() && !site.retired.load(Relaxed) {
            continue;
        }
        let state = &*site.state.get();
        let (mut found, mut keep, mut keep_leave) = (false, false, false);
        for link in state.links() {
            if matches(link) {
                found = true;
            } else if !link.slot.owner.load(Acquire).is_null() {
                keep = true;
                keep_leave |= link.kind == LEAVE;
            }
        }
        if !found {
            continue;
        }
        // Destruction is final even if a reader pins the list. Stop reserving
        // returns now. A retryable single detach changes nothing on EBUSY.
        if id.is_none() && !keep_leave {
            let rc = ih_set_leave(state.handle, None);
            if rc < 0 && error == 0 {
                error = rc;
            }
        }
        if reader.is_some_and(|r| ptr::eq(r, site)) {
            // Retire only after accounting for the last LEAVE probe. Our
            // dispatch pins the list, so unlinking must wait for reclamation.
            for link in state.links().filter(|l| matches(l)) {
                link.slot.owner.store(null_mut(), Release);
            }
            site.retired.store(true, Release);
            continue;
        }
        let rc = site.edit(|state| {
            let rc = if !keep {
                ih_detach(state.handle)
            } else if id.is_some() && !keep_leave {
                ih_set_leave(state.handle, None)
            } else {
                0
            };
            if rc < 0 && id.is_some() {
                return rc;
            }
            site.retired.store(rc < 0, Release);
            let mut at = &mut state.head;
            while let Some(l) = at.as_mut() {
                let slot = l.slot;
                if matches(l) || slot.owner.load(Acquire).is_null() {
                    // Retain the revoked slot for reclamation on engine failure.
                    slot.owner.store(null_mut(), Release);
                    if rc >= 0 {
                        *at = *l.next.get_mut();
                        slot.link.get().write(None);
                        continue;
                    }
                }
                at = l.next.get_mut();
            }
            rc
        });
        if id.is_some() {
            return rc;
        }
        // A previous engine error must not hide a site with live readers.
        if rc == -16 || (rc < 0 && error == 0) {
            error = rc;
        }
    }
    id.map_or(error, |_| -2)
}

unsafe extern "C" fn detach(owner: Addr, id: i32) -> i32 {
    retry(|| control(|| remove(owner_key(owner), Some(id), None)))
}
/// # Safety
/// Caller excludes all executions of affected pages, including pending returns.
/// Context destruction alone cannot prove this, so never reclaim implicitly.
pub unsafe fn bpftime_inline_hook_reclaim_quiescent() -> i32 {
    control(|| {
        // Collect callbacks retired after an engine error first.
        let mut error = remove(null_mut(), None, None);
        for site in &SITES {
            let rc = site.edit(|state| {
                if state.handle.is_null() {
                    return 0;
                }
                if !state.head.is_null() {
                    return -16;
                }
                let rc = ih_reclaim_quiescent(state.handle);
                if rc == 0 {
                    *state = EMPTY;
                }
                rc
            });
            if rc < 0 && error == 0 {
                error = rc;
            }
        }
        error
    })
}

core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    ".globl inline_current",
    ".hidden inline_current",
    ".type inline_current,%tls_object",
    "inline_current: .zero 8",
    ".globl inline_reader",
    ".hidden inline_reader",
    ".type inline_reader,%tls_object",
    "inline_reader: .zero 8",
    ".globl inline_fork_locked",
    ".hidden inline_fork_locked",
    ".type inline_fork_locked,%tls_object",
    "inline_fork_locked: .zero 1",
    ".popsection"
);

// A timed-out fork must neither unlock another writer in the parent nor
// dispatch through a possibly incomplete snapshot in the child.
fn swap_fork_lock(locked: bool) -> bool {
    unsafe { tls!("inline_fork_locked", bool).replace(locked) }
}
extern "C" fn prepare_fork() {
    swap_fork_lock(retry(try_control) == 0);
}
extern "C" fn parent_fork() {
    if swap_fork_lock(false) {
        release_control();
    }
}
unsafe extern "C" fn after_fork() {
    if !swap_fork_lock(false) {
        CONTROL.store(1, Release);
        for site in &SITES {
            site.gate.fetch_or(WRITER, Release);
        }
        FROZEN.store(true, Release);
        return;
    }
    let reader = *tls!("inline_reader", *const Site);
    for site in &SITES {
        site.destroyers.store(0, Release);
        site.gate.store(usize::from(ptr::eq(reader, site)), Release);
    }
    // Other readers vanished without unpinning in the child.
    CONTROL.store(SWEEP, Release);
    release_control();
}

unsafe extern "C" fn set_result(data: Addr, _: u64, value: u64) {
    let c = data.cast::<Context>();
    (*c).override_value = value;
    (*c).overridden = 1;
}

// bpftime_pt_regs.h. Synthesize Linux user selectors and EL0t mode.
#[cfg(target_arch = "x86_64")]
#[forbid(unsafe_code)]
fn registers(c: &Context, _: bool) -> [u64; 21] {
    let (g, a) = (&c.gpr, &c.args);
    [
        g[15], g[14], g[13], g[12], g[6], g[1], g[11], g[10], a[5], a[4], c.retval, a[3], a[2],
        a[1], a[0], 0, c.ip, 0x33, c.flags, c.sp, 0x2b,
    ]
}
#[cfg(target_arch = "aarch64")]
#[forbid(unsafe_code)]
fn registers(c: &Context, leave: bool) -> [u64; 34] {
    let mut r = [0; 34];
    r[..31].copy_from_slice(&c.gpr[..31]);
    r[..8].copy_from_slice(&c.args);
    if leave {
        r[0] = c.retval;
    }
    r[31..].copy_from_slice(&[c.sp, c.ip, c.flags & !0xf]);
    r
}

unsafe extern "C" fn dispatch<const KIND: i32>(c: *mut Context, site: Addr) {
    let site = &*site.cast::<Site>();
    if process_attach_callbacks_suppressed.load(Acquire) {
        return;
    }
    let state = bpftime_callback_state();
    if (*state).suppressed || (*state).depth != 0 || !site.pin() {
        return;
    }
    let reader = tls!("inline_reader", *const Site);
    *reader = site;
    for (index, link) in (*site.state.get()).active(KIND).enumerate() {
        (*state).depth = 1;
        if index == 0 {
            (*state).generation = (*state).generation.wrapping_add(1);
        }
        let old_ip = replace(&mut (*state).ip, (*c).ip as usize);
        let current = tls!("inline_current", *mut Context);
        *current = c;
        let callback = Override {
            set: (KIND == FILTER).then_some(set_result),
            data: c.cast(),
        };
        let old = replace(&mut (*state).override_cb, callback);
        let mut regs = registers(&*c, KIND == LEAVE);
        let mut result = 0;
        let rc = (link.run)(
            link.ctx,
            regs.as_mut_ptr().cast(),
            size_of_val(&regs),
            &mut result,
        );
        if link.kind == REPLACE && rc >= 0 {
            set_result(c.cast(), 0, result);
        }
        (*state).override_cb = old;
        *current = null_mut();
        (*state).ip = old_ip;
        (*state).depth = 0;
    }
    *reader = ptr::null();
    site.unpin();
}

unsafe extern "C" fn destroy(owner: Addr) {
    let owner = owner_key(owner);
    let frozen = FROZEN.load(Acquire);
    let reader = (*tls!("inline_reader", *const Site)).as_ref();
    if frozen || retry(|| control(|| remove(owner, None, reader))) == -16 {
        // Never traverse a list without CONTROL. Revoke only our callbacks,
        // and hand off unlinking to the writer or the last departing reader.
        for slot in &LINKS {
            if slot.owner.load(Acquire) != owner {
                continue;
            }
            let site = slot.site.load(Relaxed);
            let revoked = slot
                .owner
                .compare_exchange(owner, null_mut(), AcqRel, Acquire);
            if revoked.is_err() || frozen {
                continue;
            }
            let site = &*site;
            site.retired.store(true, Release);
            if !reader.is_some_and(|r| ptr::eq(r, site)) {
                site.drain_readers(false);
            }
        }
        if frozen {
            return;
        }
        request_sweep();
    }
    if let Some(site) = reader {
        site.drain_readers(true);
    }
}

// At entry and after the callee's epilogue, rbp/x29 is the caller's FP.
unsafe extern "C" fn stack(_: Addr, frames: *mut u64, cap: usize) -> i32 {
    let Some(c) = (*tls!("inline_current", *mut Context)).as_ref() else {
        return 0;
    };
    let cap = cap.min(127);
    if cap == 0 || frames.is_null() || c.ip == 0 {
        return 0;
    }
    frames.write(c.ip);
    if cap == 1 || c.sp == 0 {
        return 1;
    }

    // In unchecked benchmark builds probe() can be a plain memcpy. Never
    // feed it a host address derived from a potentially omitted frame pointer.
    let read = |addr: u64, words: &mut [u64]| {
        !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
            && bpftime_runtime::probe(
                words.as_mut_ptr() as usize,
                size_of_val(words),
                addr as usize,
            ) == 0
    };
    // On leave the callee has already consumed its return address.
    let saved = verihook::saved_return_pc() as u64;
    #[cfg(target_arch = "x86_64")]
    let (mut fp, caller) = {
        let mut ret = [saved];
        if saved == 0 && (!c.sp.is_multiple_of(8) || !read(c.sp, &mut ret)) {
            return 1;
        }
        (c.gpr[6], ret[0])
    };
    #[cfg(target_arch = "aarch64")]
    let (mut fp, caller) = (c.gpr[29], if saved == 0 { c.gpr[30] } else { saved });
    // A tail call can leave another pending return stub even in the saved PC.
    let mut cursor = usize::MAX;
    let mut resolve = |pc: u64, min_sp| {
        let pc = verihook::resolve_return_pc(pc as usize, min_sp, &mut cursor) as u64;
        #[cfg(target_arch = "aarch64")]
        // XPACLRI is a no-op on machines without pointer authentication.
        let pc = {
            let mut pc = pc;
            core::arch::asm!("hint #7", inout("x30") pc, options(nomem, nostack, preserves_flags));
            pc
        };
        pc
    };
    let caller = resolve(caller, c.sp as usize);
    if caller == 0 {
        return 1;
    }
    frames.add(1).write(caller);
    let mut n = 2;
    while n < cap && fp >= c.sp && fp.is_multiple_of(16) {
        let mut record = [0; 2];
        if !read(fp, &mut record) || record[1] == 0 {
            break;
        }
        // The return slot belongs to a frame above this record's FP.
        let min_sp = (fp as usize).saturating_add(1);
        frames.add(n).write(resolve(record[1], min_sp));
        n += 1;
        if record[0] <= fp {
            break;
        }
        fp = record[0];
    }
    n as i32
}

unsafe extern "C" fn helper<const ID: u32>(_: u64, a: u64, b: u64, _: u64, _: u64) -> u64 {
    let Some(c) = (*tls!("inline_current", *mut Context)).as_ref() else {
        return -22i64 as u64;
    };
    const ARGS: u64 = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
    let (out, value) = match ID {
        186 => return c.retval,
        183 if a < ARGS && b != 0 => (b, c.args[a as usize]),
        184 if a != 0 => (a, c.retval),
        _ => return -22i64 as u64,
    };
    (out as *mut u64).write_unaligned(value);
    0
}

unsafe extern "C" fn helpers(_: Addr, reg: Register, ctx: Addr) -> i32 {
    register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>])
}

#[cfg(all(test, feature = "native-tests"))]
#[path = "../tests/live_test.rs"]
mod live;

#[cfg(all(test, not(feature = "native-tests")))]
mod tests {
    extern crate std;
    use super::*;
    use std::sync::{Mutex, MutexGuard};
    use std::thread;
    use std::time::{Duration, Instant};

    // These tests simulate dispatch and fork using the process-wide registry.
    static REGISTRY: Mutex<()> = Mutex::new(());

    static ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn ih_set_leave(_: *mut verihook::Site, leave: Option<Callback>) -> i32 {
        if leave.is_none() {
            ATTEMPTS.fetch_add(1, Release);
        }
        0
    }

    pub(super) fn ih_detach(_: *mut verihook::Site) -> i32 {
        0
    }

    const OWNERS: [Addr; 2] = [null_mut(), ptr::dangling_mut()];

    // Hold the registry exclusively from installation through the last join.
    fn install(kind: i32, count: usize) -> MutexGuard<'static, ()> {
        extern "C" fn run(_: Addr, _: Addr, _: usize, _: *mut u64) -> i32 {
            0
        }
        let guard = REGISTRY.lock().unwrap();
        let site = &SITES[0];
        for (i, slot) in LINKS[..count].iter().enumerate() {
            unsafe {
                let state = &mut *site.state.get();
                slot.site.store(ptr::from_ref(site).cast_mut(), Relaxed);
                slot.owner.store(owner_key(OWNERS[i]), Release);
                state.head = (*slot.link.get()).insert(Link {
                    slot,
                    id: 1,
                    kind,
                    run,
                    ctx: null_mut(),
                    next: AtomicPtr::new(state.head),
                });
            }
        }
        guard
    }

    fn destroy_async(reader: bool, index: usize) -> thread::JoinHandle<()> {
        thread::spawn(move || unsafe {
            let current = tls!("inline_reader", *const Site);
            if reader {
                *current = &SITES[0];
            }
            destroy(OWNERS[index]);
            *current = ptr::null();
        })
    }

    // All destroyers have joined. Check both the list and the backing slots.
    fn assert_links(count: usize) {
        unsafe {
            assert_eq!((*SITES[0].state.get()).links().count(), count);
            for (i, slot) in LINKS[..2].iter().enumerate() {
                assert_eq!((*slot.link.get()).is_some(), i < count);
            }
        }
    }

    fn wait_for(done: impl Fn() -> bool) {
        let start = Instant::now();
        while !done() {
            assert!(start.elapsed() < Duration::from_secs(5));
            thread::yield_now();
        }
    }

    #[test]
    fn destroy_after_fork_timeout() {
        let _guard = REGISTRY.lock().unwrap();
        let other = OWNERS[1];
        LINKS[0].owner.store(owner_key(null_mut()), Release);
        LINKS[1].owner.store(other, Release);
        CONTROL.store(1, Release);
        prepare_fork();
        unsafe { after_fork() };
        let worker = destroy_async(true, 0);
        wait_for(|| worker.is_finished());
        worker.join().unwrap();
        assert!(LINKS[0].owner.load(Acquire).is_null());
        assert_eq!(LINKS[1].owner.swap(null_mut(), AcqRel), other);
        assert_eq!(CONTROL.load(Acquire), 1);
        for site in &SITES {
            assert_eq!(site.gate.swap(0, AcqRel), WRITER);
        }
        FROZEN.store(false, Release);
        release_control();
    }

    #[test]
    fn concurrent_reentrant_destroy_drains_other_readers() {
        let _guard = install(LEAVE, 2);
        let site = &SITES[0];
        let start = ATTEMPTS.load(Acquire);
        // Two callbacks destroy their respective owners. Keep both pins
        // until both calls return, plus an ordinary reader that must drain.
        site.gate.store(WRITER | 3, Release);
        let workers = [0, 1].map(|i| destroy_async(true, i));
        wait_for(|| site.destroyers.load(Acquire) >> 1 == 2);
        assert!(workers.iter().all(|w| !w.is_finished()));
        assert_eq!(ATTEMPTS.load(Acquire) - start, 1);
        site.gate.fetch_sub(1, Release);
        wait_for(|| workers.iter().all(|w| w.is_finished()));
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(site.destroyers.load(Acquire) >> 1, 0);
        assert_eq!(site.gate.fetch_and(!WRITER, AcqRel), WRITER | 2);
        site.unpin();
        assert_links(2);
        assert_eq!(try_control(), 0);
        site.unpin();
        assert_links(2);
        release_control();
        assert_links(0);
        assert!(LINKS[..2].iter().all(|s| s.owner.load(Acquire).is_null()));
    }

    #[test]
    fn stalled_writer_does_not_block_detach_or_destroy() {
        let _guard = install(ENTRY, 1);
        let slot = &LINKS[0];
        assert_eq!(try_control(), 0);
        assert_eq!(unsafe { detach(null_mut(), 1) }, -16);
        assert!(!slot.owner.load(Acquire).is_null());
        let worker = destroy_async(false, 0);
        wait_for(|| worker.is_finished());
        worker.join().unwrap();
        assert!(slot.owner.load(Acquire).is_null());
        assert_eq!(CONTROL.load(Acquire), SWEEP);
        assert_links(1);
        release_control();
        assert_links(0);
    }

    #[test]
    fn destroy_waits_for_all_readers() {
        let _guard = install(ENTRY, 1);
        let site = &SITES[0];
        let slot = &LINKS[0];
        site.gate.store(2, Release);
        let worker = destroy_async(false, 0);
        wait_for(|| slot.owner.load(Acquire).is_null());
        for readers in [2, 1] {
            assert!(!worker.is_finished());
            assert_eq!(site.gate.fetch_sub(1, Release), readers);
        }
        worker.join().unwrap();
        assert_links(0);
    }
}
