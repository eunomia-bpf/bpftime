// SPDX-License-Identifier: MIT
//! Linux userspace probes. The runtime borrows the callback until detach succeeds.
use bpftime_attach_base::{enter, register_helpers, release};
use bpftime_attach_common::{tls, uprobe, Addr, Str};
use bpftime_runtime::{Ops, Override, Register, Run};
use core::cell::Cell;
use core::iter::successors;
use core::mem::{replace, size_of_val};
use core::ptr::{self, null_mut, NonNull};
use core::sync::atomic::{AtomicI32, AtomicPtr, AtomicUsize, Ordering::*};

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

type ForkCallback = extern "C" fn();
extern "C" {
    fn getenv(name: Str) -> Str;
    fn pthread_atfork(prepare: ForkCallback, parent: ForkCallback, child: ForkCallback) -> i32;
}

#[forbid(unsafe_code)]
fn bpftime_inline_hook_ops() -> &'static Ops {
    &Ops {
        attach: Some(attach),
        detach: Some(detach),
        parse: Some(uprobe::bpftime_uprobe_parse),
        free: Some(release),
        mapped: Some(uprobe::bpftime_uprobe_mapped),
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

const CAPACITY: usize = 1024;
#[derive(Clone, Copy)]
struct Link {
    id: i32,
    kind: i32,
    run: Run,
    ctx: Addr,
}
struct Slot {
    owner: AtomicPtr<core::ffi::c_void>,
    // Published before owner. CAPACITY marks an already retired link.
    site: AtomicUsize,
    next: AtomicUsize,
    link: Cell<Option<Link>>,
}

#[derive(Clone, Copy)]
struct State {
    pc: Addr,
    handle: *mut verihook::Site,
    head: usize,
    fault: i32,
}
const EMPTY: State = State {
    pc: null_mut(),
    handle: null_mut(),
    head: CAPACITY,
    fault: 0,
};
struct Site {
    gate: AtomicUsize,
    destroyers: AtomicUsize,
    state: Cell<State>,
}
struct Registry {
    sites: [Site; CAPACITY],
    slots: [Slot; CAPACITY],
    next_id: Cell<i32>,
    fork_error: Cell<i32>,
}

// CONTROL serializes writers and protects next_id. Readers pin the site's
// gate before copying state or links. Only a fresh slot can be appended
// under a pin (publish next last). Reuse requires an exclusive gate.
// pthread_once publishes fork_error before any control operation.
unsafe impl Sync for Registry {}
static REG: Registry = Registry {
    sites: [const {
        Site {
            gate: AtomicUsize::new(0),
            destroyers: AtomicUsize::new(0),
            state: Cell::new(EMPTY),
        }
    }; CAPACITY],
    slots: [const {
        Slot {
            owner: AtomicPtr::new(null_mut()),
            site: AtomicUsize::new(0),
            next: AtomicUsize::new(CAPACITY),
            link: Cell::new(None),
        }
    }; CAPACITY],
    next_id: Cell::new(0),
    fork_error: Cell::new(0),
};

#[forbid(unsafe_code)]
impl State {
    // Snapshot next before yielding, so appending at the tail from a
    // callback cannot extend its own turn.
    fn links(self) -> impl Iterator<Item = (&'static Slot, Link)> {
        successors(REG.slots.get(self.head), |s| {
            REG.slots.get(s.next.load(Acquire))
        })
        .map_while(|slot| Some((slot, slot.link.get()?)))
    }
}

#[forbid(unsafe_code)]
fn owner_key(owner: Addr) -> Addr {
    NonNull::new(owner).map_or(REG.slots.as_ptr().cast_mut().cast(), NonNull::as_ptr)
}

// Free, held, held with a pending sweep, or permanently frozen in a child.
static CONTROL: AtomicUsize = AtomicUsize::new(0);
const SWEEP: usize = 2;
const FROZEN: usize = 3;
// Keep retirement in the pin count so the last reader cannot miss it.
const WRITER: usize = 1 << (usize::BITS - 1);
const RETIRED: usize = WRITER >> 1;
const READERS: usize = RETIRED - 1;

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

#[cold]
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
        sweep();
    }
    // A late request still has its site's retired bit set for reclamation.
    CONTROL.store(0, Release);
}
fn control(f: impl FnOnce() -> i32) -> i32 {
    // Linux pthread_once_t is a zero-initialized int. Only pthread_once writes it.
    unsafe extern "C" {
        safe fn pthread_once(once: &'static AtomicI32, init: extern "C" fn()) -> i32;
    }
    static ONCE: AtomicI32 = AtomicI32::new(0);
    extern "C" fn register_fork() {
        let rc = unsafe { pthread_atfork(prepare_fork, parent_fork, after_fork) };
        REG.fork_error.set(rc);
    }
    pthread_once(&ONCE, register_fork);
    let error = REG.fork_error.get();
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

#[forbid(unsafe_code)]
impl Site {
    fn pin(&self) -> bool {
        let mut attempts = 0;
        self.gate
            .try_update(Acquire, Relaxed, |n| {
                attempts += 1;
                (attempts <= RETRIES && n & WRITER == 0 && n & READERS != READERS)
                    .then_some(n.wrapping_add(1))
            })
            .is_ok()
    }

    // The low bit identifies the current group, the upper bits count waiters.
    // Release the whole group together: the first callback to return from
    // destroy may still be pinned while it waits for another callback.
    fn drain_readers(&self, pinned: bool) {
        let destroyers = &self.destroyers;
        let group = pinned.then(|| destroyers.fetch_add(2, AcqRel) & 1);
        loop {
            let waiting = destroyers.load(Acquire);
            // Revocation was published by setting RETIRED before draining.
            let readers = self.gate.load(Acquire) & READERS;
            match group {
                None if readers == 0 => return,
                Some(g) if waiting & 1 != g => return,
                Some(g) if readers <= waiting >> 1 => {
                    let released = destroyers.compare_exchange(waiting, g ^ 1, AcqRel, Acquire);
                    if released.is_ok() {
                        return;
                    }
                }
                _ => core::hint::spin_loop(),
            }
        }
    }

    fn unpin(&self) {
        // The last reader may differ from the destroyer. Hand off to the
        // current writer, or perform the sweep ourselves if CONTROL was free.
        if self.gate.fetch_sub(1, AcqRel) == RETIRED + 1 {
            request_sweep();
        }
    }

    fn edit(&self, f: impl FnOnce(&mut State) -> i32) -> i32 {
        let gate = &self.gate;
        let pending = gate.load(Relaxed) & RETIRED;
        let Ok(_) = gate.compare_exchange(pending, WRITER, Acquire, Relaxed) else {
            return -16;
        };
        let mut state = self.state.get();
        let rc = f(&mut state);
        self.state.set(state);
        // A concurrent destroy can still set RETIRED while we hold WRITER.
        if rc < 0 && pending != 0 {
            gate.fetch_or(RETIRED, Relaxed);
        }
        gate.fetch_and(!WRITER, Release);
        rc
    }
}

unsafe extern "C" fn attach(owner: Addr, run: Run, ctx: Addr, pc: Addr, kind: i32) -> i32 {
    if pc.is_null() || !TYPES.contains(&kind) {
        return -22;
    }
    control(|| {
        let sites = REG.sites.iter().enumerate();
        let by_pc = |addr| sites.clone().find(|(_, s)| s.state.get().pc == addr);
        let site = by_pc(pc).or_else(|| by_pc(null_mut()));
        let mut slots = REG.slots.iter().enumerate();
        let slot = slots.find(|(_, s)| s.link.get().is_none());
        let id = REG.next_id.get().checked_add(1);
        let (Some((index, site)), Some((i, slot)), Some(id)) = (site, slot, id) else {
            return -28;
        };
        let publish = || {
            REG.next_id.set(id);
            slot.link.set(Some(Link { id, kind, run, ctx }));
            slot.next.store(CAPACITY, Relaxed);
            slot.site.store(index, Relaxed);
            slot.owner.store(owner_key(owner), Release);
            i
        };
        let state = site.state.get();
        let leave = (kind == LEAVE).then_some(dispatch::<LEAVE> as Callback);
        if state.fault != 0 {
            return state.fault;
        }
        let tail = state.links().last();
        if !state.handle.is_null() && (leave.is_some() || tail.is_none()) {
            let rc = ih_set_leave(state.handle, leave);
            if rc < 0 {
                return rc;
            }
        }
        if let Some((tail, _)) = tail {
            tail.next.store(publish(), Release);
            return id;
        }
        site.edit(|state| {
            let rc = if state.handle.is_null() {
                let mut options = Options {
                    entry: Some(dispatch::<ENTRY>),
                    leave,
                    replace: Some(dispatch::<FILTER>),
                    user: ptr::from_ref(site).cast_mut().cast(),
                    flags: IH_LIVE,
                };
                let mut rc = ih_attach(pc, &options, &mut state.handle);
                if rc == -95 && state.handle.is_null() && {
                    let mode = getenv(c"BPFTIME_INLINE_HOOK_QUIESCENT".as_ptr());
                    !mode.is_null() && core::ffi::CStr::from_ptr(mode) == c"1"
                } {
                    options.flags = IH_QUIESCENT;
                    rc = ih_attach(pc, &options, &mut state.handle);
                }
                if !state.handle.is_null() {
                    state.pc = pc;
                    state.fault = rc; // Retain failed RX restoration for explicit recovery.
                }
                rc
            } else {
                ih_enable(state.handle)
            };
            if rc < 0 {
                return rc;
            }
            state.head = publish();
            id
        })
    })
}

// A retryable detach leaves the owner live until the engine succeeds.
// Destruction has already revoked it, even when a reader still pins the list.
fn remove(site: &Site, id: Option<i32>) -> i32 {
    let update = |state: &mut State, pinned: bool| {
        // Snapshot revocations once under CONTROL. A later destroy sets
        // RETIRED again. A pinned list keeps its next indices until unpin.
        let mut empty = true;
        let mut leave = false;
        let mut lost_leave = false;
        for (slot, link) in state.links() {
            if slot.site.load(Relaxed) == CAPACITY {
                continue;
            }
            let revoked = slot.owner.load(Acquire).is_null();
            if revoked {
                slot.site.store(CAPACITY, Relaxed);
            }
            if revoked || Some(link.id) == id {
                lost_leave |= link.kind == LEAVE;
            } else {
                empty = false;
                leave |= link.kind == LEAVE;
            }
        }
        if lost_leave && !leave && (!empty || id.is_none()) {
            let rc = unsafe { ih_set_leave(state.handle, None) };
            if rc < 0 {
                return rc;
            }
        }
        if pinned {
            return -16;
        }
        if empty {
            let rc = unsafe { ih_detach(state.handle) };
            if rc < 0 {
                return rc;
            }
        }
        let mut tail: Option<&Slot> = None;
        for (slot, link) in state.links() {
            if slot.site.load(Relaxed) != CAPACITY && Some(link.id) != id {
                tail = Some(slot);
            } else {
                let next = slot.next.load(Relaxed);
                match tail {
                    None => state.head = next,
                    Some(t) => t.next.store(next, Relaxed),
                }
                slot.owner.store(null_mut(), Release);
                slot.link.set(None);
            }
        }
        0
    };
    if id.is_none() && site.gate.load(Acquire) & READERS != 0 {
        return update(&mut site.state.get(), true);
    }
    site.edit(|state| update(state, false))
}

extern "C" fn detach(owner: Addr, id: i32) -> i32 {
    let owner = owner_key(owner);
    let matches =
        |s: &&Slot| s.owner.load(Acquire) == owner && s.link.get().is_some_and(|l| l.id == id);
    retry(|| {
        control(|| {
            let Some(slot) = REG.slots.iter().find(matches) else {
                return -2;
            };
            let site = REG.sites.get(slot.site.load(Relaxed));
            site.map_or(-2, |s| remove(s, Some(id)))
        })
    })
}

fn sweep() -> i32 {
    REG.sites
        .iter()
        .filter(|s| s.gate.load(Acquire) & RETIRED != 0)
        .map(|site| remove(site, None))
        .fold(0, i32::min)
}

/// # Safety
/// Caller excludes all executions of affected pages, including pending returns.
pub unsafe fn bpftime_inline_hook_reclaim_quiescent() -> i32 {
    control(|| {
        let reclaim = |site: &Site| {
            site.edit(|state| {
                if state.head != CAPACITY {
                    return -16;
                }
                let rc = ih_reclaim_quiescent(state.handle);
                if rc == 0 {
                    *state = EMPTY;
                }
                rc
            })
        };
        let error = sweep();
        REG.sites
            .iter()
            .filter(|s| !s.state.get().handle.is_null())
            .map(reclaim)
            .fold(error, i32::min)
    })
}

// Initial-exec TLS. The callback owns both the reader pin and register view.
struct Local {
    reader: Cell<Option<&'static Site>>,
    current: Cell<*mut Context>,
    fork_locked: Cell<bool>,
}
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    ".globl inline_local",
    ".hidden inline_local",
    ".type inline_local,%tls_object",
    "inline_local: .zero {}",
    ".popsection",
    const size_of::<Local>()
);
fn local() -> &'static Local {
    // Zero initializes every field. Local is neither Send nor Sync.
    unsafe { &*tls!("inline_local", Local) }
}

extern "C" fn prepare_fork() {
    local().fork_locked.set(retry(try_control) == 0);
}
extern "C" fn parent_fork() {
    if local().fork_locked.replace(false) {
        release_control();
    }
}
extern "C" fn after_fork() {
    if !local().fork_locked.replace(false) {
        CONTROL.store(FROZEN, Release);
        for site in &REG.sites {
            site.gate.fetch_or(WRITER, Release);
        }
        return;
    }
    let reader = local().reader.get();
    for site in &REG.sites {
        site.destroyers.store(0, Release);
        let pinned = reader.is_some_and(|r| ptr::eq(r, site));
        let pending = site.gate.load(Relaxed) & RETIRED;
        site.gate.store(pending | usize::from(pinned), Release);
    }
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
    if !site.pin() {
        return;
    }
    let active = |(slot, link): &(&Slot, Link)| {
        (link.kind == KIND || (KIND == FILTER && link.kind == REPLACE))
            && !slot.owner.load(Acquire).is_null()
    };
    let mut links = site.state.get().links().filter(active).peekable();
    if let Some(state) = links.peek().and_then(|_| enter()) {
        let tls = local();
        tls.reader.set(Some(site));
        tls.current.set(c);
        let old_ip = replace(&mut (*state).ip, (*c).ip as usize);
        let set = (KIND == FILTER).then_some(set_result as _);
        let data = c.cast();
        let callback = Override { set, data };
        let old = replace(&mut (*state).override_cb, callback);
        for (_, link) in links {
            let mut regs = registers(&*c, KIND == LEAVE);
            let mut result = 0;
            let ptr = regs.as_mut_ptr().cast();
            let rc = (link.run)(link.ctx, ptr, size_of_val(&regs), &mut result);
            if link.kind == REPLACE && rc >= 0 {
                set_result(c.cast(), 0, result);
            }
        }
        (*state).override_cb = old;
        (*state).ip = old_ip;
        tls.current.set(null_mut());
        tls.reader.set(None);
        (*state).depth = 0;
    }
    site.unpin();
}

#[forbid(unsafe_code)]
extern "C" fn destroy(owner: Addr) {
    let owner = owner_key(owner);
    let reader = local().reader.get();
    let frozen = CONTROL.load(Acquire) == FROZEN;
    let mut pending = false;
    for slot in &REG.slots {
        if slot.owner.load(Acquire) != owner {
            continue;
        }
        let index = slot.site.load(Relaxed);
        let revoked = slot
            .owner
            .compare_exchange(owner, null_mut(), AcqRel, Acquire);
        if revoked.is_err() || frozen {
            continue;
        }
        let Some(site) = REG.sites.get(index) else {
            continue;
        };
        let readers = site.gate.fetch_or(RETIRED, AcqRel) & READERS;
        pending = true;
        if readers != 0 && !reader.is_some_and(|r| ptr::eq(r, site)) {
            request_sweep();
            site.drain_readers(false);
        }
    }
    if pending {
        request_sweep();
    }
    if let Some(site) = reader.filter(|_| !frozen) {
        site.drain_readers(true);
    }
}

// At entry and after the callee's epilogue, rbp/x29 is the caller's FP.
unsafe extern "C" fn stack(_: Addr, frames: *mut u64, cap: usize) -> i32 {
    let Some(c) = local().current.get().as_ref() else {
        return 0;
    };
    if frames.is_null() || c.ip == 0 {
        return 0;
    }
    let cap = cap.min(127);
    let frames = core::slice::from_raw_parts_mut(frames, cap);
    let [ip, rest @ ..] = frames else { return 0 };
    *ip = c.ip;
    if rest.is_empty() || c.sp == 0 {
        return 1;
    }

    // In unchecked benchmark builds probe() can be a plain memcpy. Never
    // feed it a host address derived from a potentially omitted frame pointer.
    let read = |addr: u64, words: &mut [u64]| {
        let dst = words.as_mut_ptr() as usize;
        !matches!(option_env!("BPFTIME_CHECK_READ"), Some("0"))
            && bpftime_runtime::probe(dst, size_of_val(words), addr as usize) == 0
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
    let mut n = 1;
    let (mut pc, mut min_sp) = (caller, c.sp as usize);
    for frame in rest {
        pc = verihook::resolve_return_pc(pc as usize, min_sp, &mut cursor) as u64;
        #[cfg(target_arch = "aarch64")]
        // XPACLRI is a no-op on machines without pointer authentication.
        core::arch::asm!("hint #7", inout("x30") pc, options(nomem, nostack, preserves_flags));
        if pc == 0 {
            break;
        }
        *frame = pc;
        n += 1;
        let mut record = [0; 2];
        if n == cap || fp < c.sp || !fp.is_multiple_of(16) || !read(fp, &mut record) {
            break;
        }
        min_sp = (fp as usize).saturating_add(1);
        pc = record[1];
        fp = if record[0] > fp { record[0] } else { 0 };
    }
    n as i32
}

unsafe extern "C" fn helper<const ID: u32>(_: u64, a: u64, b: u64, _: u64, _: u64) -> u64 {
    let Some(c) = local().current.get().as_ref() else {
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

    static SERIAL: Mutex<()> = Mutex::new(());

    static ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

    pub(super) unsafe fn ih_set_leave(_: *mut verihook::Site, leave: Option<Callback>) -> i32 {
        if leave.is_none() {
            ATTEMPTS.fetch_add(1, Release);
        }
        0
    }

    pub(super) unsafe fn ih_detach(_: *mut verihook::Site) -> i32 {
        0
    }

    const OWNERS: [Addr; 2] = [null_mut(), ptr::dangling_mut()];

    // Hold the registry exclusively from installation through the last join.
    fn install(kind: i32, count: usize) -> MutexGuard<'static, ()> {
        extern "C" fn run(_: Addr, _: Addr, _: usize, _: *mut u64) -> i32 {
            0
        }
        let guard = SERIAL.lock().unwrap();
        let site = &REG.sites[0];
        for (i, slot) in REG.slots[..count].iter().enumerate() {
            slot.site.store(0, Relaxed);
            slot.owner.store(owner_key(OWNERS[i]), Release);
            let mut state = site.state.get();
            slot.next.store(state.head, Relaxed);
            let id = 1;
            let ctx = null_mut();
            slot.link.set(Some(Link { id, kind, run, ctx }));
            state.head = i;
            site.state.set(state);
        }
        guard
    }

    fn destroy_async(reader: bool, index: usize) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            local().reader.set(reader.then_some(&REG.sites[0]));
            destroy(OWNERS[index]);
        })
    }

    fn assert_links(count: usize) {
        assert_eq!(REG.sites[0].state.get().links().count(), count);
        for (i, slot) in REG.slots[..2].iter().enumerate() {
            assert_eq!(slot.link.get().is_some(), i < count);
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
        let _guard = SERIAL.lock().unwrap();
        let other = OWNERS[1];
        REG.slots[0].owner.store(owner_key(null_mut()), Release);
        REG.slots[1].owner.store(other, Release);
        CONTROL.store(1, Release);
        prepare_fork();
        after_fork();
        let worker = destroy_async(true, 0);
        wait_for(|| worker.is_finished());
        worker.join().unwrap();
        assert!(REG.slots[0].owner.load(Acquire).is_null());
        assert_eq!(REG.slots[1].owner.swap(null_mut(), AcqRel), other);
        assert_eq!(CONTROL.load(Acquire), FROZEN);
        for site in &REG.sites {
            assert_eq!(site.gate.swap(0, AcqRel), WRITER);
        }
        CONTROL.store(0, Release);
    }

    #[test]
    fn concurrent_reentrant_destroy_drains_other_readers() {
        let _guard = install(LEAVE, 2);
        let site = &REG.sites[0];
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
        assert_eq!(site.gate.fetch_and(!WRITER, AcqRel), WRITER | RETIRED | 2);
        site.unpin();
        assert_links(2);
        assert_eq!(try_control(), 0);
        site.unpin();
        assert_links(2);
        release_control();
        assert_links(0);
        assert!(REG.slots[..2]
            .iter()
            .all(|s| s.owner.load(Acquire).is_null()));
    }

    #[test]
    fn stalled_writer_does_not_block_detach_or_destroy() {
        let _guard = install(ENTRY, 1);
        let slot = &REG.slots[0];
        assert_eq!(try_control(), 0);
        assert_eq!(detach(null_mut(), 1), -16);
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
        let site = &REG.sites[0];
        let slot = &REG.slots[0];
        site.gate.store(2, Release);
        let worker = destroy_async(false, 0);
        wait_for(|| slot.owner.load(Acquire).is_null());
        for readers in [2, 1] {
            assert!(!worker.is_finished());
            assert_eq!(site.gate.fetch_sub(1, Release) & READERS, readers);
        }
        worker.join().unwrap();
        assert_links(0);
    }
}
