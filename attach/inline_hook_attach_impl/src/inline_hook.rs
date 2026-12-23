// SPDX-License-Identifier: MIT
//! Linux userspace probes. The runtime borrows the callback until detach succeeds.
use bpftime_attach_base::{enter, register_helpers, release};
use bpftime_attach_common::{tls, uprobe, Addr, Str};
use bpftime_runtime::{return_if, Ops, Override, Register, Run};
use core::mem::{replace, size_of_val};
use core::ptr::{self, null_mut, NonNull};
use core::sync::atomic::{AtomicI32, AtomicPtr, AtomicUsize, Ordering::*};
use core::{cell::Cell, iter::successors};

const ENTRY: i32 = 6;
const LEAVE: i32 = 7;
const FILTER: i32 = 1008;
const REPLACE: i32 = 1009;
const TYPES: [i32; 4] = [ENTRY, LEAVE, FILTER, REPLACE];

#[cfg(all(test, not(feature = "native-tests")))]
use tests::{ih_detach, ih_set_leave};
use verihook::{
    ih_attach, ih_enable, ih_reclaim_quiescent, Callback, Context, Options, IH_LIVE, IH_QUIESCENT,
    IH_STACK_FRAME,
};
#[cfg(any(not(test), feature = "native-tests"))]
use verihook::{ih_detach, ih_set_leave};

type ForkFn = extern "C" fn();
#[allow(unsafe_code)]
unsafe extern "C" {
    fn getenv(name: Str) -> Str;
    safe fn pthread_atfork(prepare: ForkFn, parent: ForkFn, child: ForkFn) -> i32;
    // Linux pthread_once_t is a zero-initialized int. Only pthread_once writes it.
    safe fn pthread_once(once: &'static AtomicI32, init: ForkFn) -> i32;
}

const OPS: Ops = Ops {
    attach: Some(attach),
    detach: Some(detach),
    parse: Some(uprobe::bpftime_uprobe_parse),
    free: Some(release),
    mapped: Some(uprobe::bpftime_uprobe_mapped),
    destroy: Some(destroy),
    signal: false,
    helpers: Some(helpers),
    stack: Some(stack),
};

/// # Safety
/// Register once with a live, exclusive attachment context.
#[allow(unsafe_code)]
pub unsafe fn register(ctx: Addr) -> i32 {
    let env = |name: Str| {
        let p = unsafe { getenv(name) };
        !p.is_null() && unsafe { core::ffi::CStr::from_ptr(p) } == c"1"
    };
    let mut flags = 0;
    if env(c"BPFTIME_INLINE_HOOK_STACK_FRAME".as_ptr()) {
        flags |= FRAME_FLAG;
    }
    if env(c"BPFTIME_INLINE_HOOK_QUIESCENT".as_ptr()) {
        flags |= QUIESCENT_FLAG;
    }
    FLAGS.store(flags, Release);
    OPS.register(ctx, &TYPES, ctx)
}

const CAPACITY: usize = 1024;
#[derive(Clone, Copy)]
struct Link {
    id: i32,
    kind: i32,
    run: Run,
    ctx: Addr,
}
// Keep each registry field with its initial value. All storage is static.
macro_rules! storage {
    ($(#[$attr:meta])* $name:ident { $($field:ident: $ty:ty = $init:expr),* $(,)? }) => {
        $(#[$attr])*
        struct $name { $($field: $ty),* }
        impl $name {
            const fn empty() -> Self { Self { $($field: $init),* } }
        }
    };
}
storage!(Slot {
    owner: AtomicPtr<core::ffi::c_void> = AtomicPtr::new(null_mut()),
    // Published before owner. CAPACITY marks an already retired link.
    site: AtomicUsize = AtomicUsize::new(0),
    next: AtomicUsize = AtomicUsize::new(CAPACITY),
    link: Cell<Option<Link>> = Cell::new(None),
});
storage!(#[derive(Clone, Copy)] State {
    pc: Addr = null_mut(),
    handle: *mut verihook::Site = null_mut(),
    head: usize = CAPACITY,
    fault: i32 = 0,
    stack_frame: bool = false,
});
// Options read once at registration; getenv may race host setenv.
static FLAGS: AtomicUsize = AtomicUsize::new(0);
const FRAME_FLAG: usize = 1;
const QUIESCENT_FLAG: usize = 2;
storage!(Site {
    gate: AtomicUsize = AtomicUsize::new(0),
    destroyers: AtomicUsize = AtomicUsize::new(0),
    state: Cell<State> = Cell::new(State::empty()),
});
storage!(Registry {
    sites: [Site; CAPACITY] = [const { Site::empty() }; CAPACITY],
    slots: [Slot; CAPACITY] = [const { Slot::empty() }; CAPACITY],
    next_id: Cell<i32> = Cell::new(0),
    fork_error: Cell<i32> = Cell::new(0),
});
// CONTROL serializes writers and protects next_id. Readers pin the site's
// gate before copying state or links. Only a fresh slot can be appended
// under a pin (publish next last). Reuse requires an exclusive gate.
// pthread_once publishes fork_error before any control operation.
#[allow(unsafe_code)]
unsafe impl Sync for Registry {}
static REG: Registry = Registry::empty();

impl Slot {
    fn publish(&self, owner: Addr, site: usize, next: usize, link: Link) {
        self.link.set(Some(link));
        self.next.store(next, Relaxed);
        self.site.store(site, Relaxed);
        self.owner.store(owner_key(owner), Release);
    }
}

impl State {
    // Snapshot next before yielding, so appending at the tail from a
    // callback cannot extend its own turn.
    fn links(self) -> impl Iterator<Item = (&'static Slot, Link)> {
        let slots = &REG.slots;
        let list = successors(slots.get(self.head), |s| slots.get(s.next.load(Acquire)));
        list.map_while(|slot| Some((slot, slot.link.get()?)))
    }
}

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

fn retry(mut f: impl FnMut() -> i32) -> i32 {
    for _ in 0..RETRIES {
        let rc = f();
        return_if!(rc != -16, rc);
        core::hint::spin_loop();
    }
    -16
}

fn try_control() -> i32 {
    let acquired = CONTROL.compare_exchange(0, 1, Acquire, Relaxed);
    acquired.map_or(-16, |_| 0)
}

#[cold]
fn request_sweep() {
    if CONTROL.swap(SWEEP, AcqRel) == 0 {
        release_control();
    }
}

fn release_control() {
    // SWEEP -> held consumes the request without releasing the writer.
    // Only held -> free lets another writer enter.
    for _ in 0..RETRIES {
        return_if!(CONTROL.fetch_sub(1, AcqRel) != SWEEP);
        sweep();
    }
    // A late request still has its site's retired bit set for reclamation.
    CONTROL.store(0, Release);
}
fn control(f: impl FnOnce() -> i32) -> i32 {
    static ONCE: AtomicI32 = AtomicI32::new(0);
    extern "C" fn register_fork() {
        let rc = pthread_atfork(prepare_fork, parent_fork, after_fork);
        REG.fork_error.set(rc);
    }
    pthread_once(&ONCE, register_fork);
    let error = REG.fork_error.get();
    return_if!(error != 0, -error);
    return_if!(try_control() != 0, -16);
    let rc = f();
    release_control();
    rc
}

impl Site {
    fn pin(&self) -> bool {
        let mut attempts = 0;
        let pin = |n: usize| {
            attempts += 1;
            let open = n & WRITER == 0 && n & READERS != READERS;
            (open && attempts <= RETRIES).then_some(n.wrapping_add(1))
        };
        self.gate.try_update(Acquire, Relaxed, pin).is_ok()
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
                    return_if!(released.is_ok());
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
        let acquired = gate.compare_exchange(pending, WRITER, Acquire, Relaxed);
        return_if!(acquired.is_err(), -16);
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

#[allow(unsafe_code)]
unsafe extern "C" fn attach(owner: Addr, run: Run, ctx: Addr, pc: Addr, kind: i32) -> i32 {
    return_if!(pc.is_null() || !TYPES.contains(&kind), -22);
    control(|| {
        let by_pc = |addr| REG.sites.iter().position(|s| s.state.get().pc == addr);
        let site = by_pc(pc).or_else(|| by_pc(null_mut()));
        let slot = REG.slots.iter().position(|s| s.link.get().is_none());
        let id = REG.next_id.get().checked_add(1);
        let (Some(index), Some(i), Some(id)) = (site, slot, id) else {
            return -28;
        };
        let site = &REG.sites[index];
        let publish = || {
            REG.next_id.set(id);
            REG.slots[i].publish(owner, index, CAPACITY, Link { id, kind, run, ctx });
            i
        };
        let state = site.state.get();
        return_if!(state.fault != 0, state.fault);
        let leave = (kind == LEAVE).then_some(dispatch::<LEAVE> as Callback);
        let tail = state.links().last();
        if !state.handle.is_null() && (leave.is_some() || tail.is_none()) {
            let rc = ih_set_leave(state.handle, leave);
            return_if!(rc < 0, rc);
        }
        if let Some((tail, _)) = tail {
            tail.next.store(publish(), Release);
            return id;
        }
        site.edit(|state| {
            let handle = &mut state.handle;
            let rc = if handle.is_null() {
                let flags = FLAGS.load(Acquire);
                let stack_frame = if flags & FRAME_FLAG != 0 {
                    IH_STACK_FRAME
                } else {
                    0
                };
                let mut options = Options {
                    entry: Some(dispatch::<ENTRY>),
                    leave,
                    replace: Some(dispatch::<FILTER>),
                    user: ptr::from_ref(site).cast_mut().cast(),
                    flags: IH_LIVE | stack_frame,
                };
                let mut rc = ih_attach(pc, &options, handle);
                if rc == -95 && handle.is_null() && flags & QUIESCENT_FLAG != 0 {
                    options.flags = IH_QUIESCENT | stack_frame;
                    rc = ih_attach(pc, &options, handle);
                }
                if !handle.is_null() {
                    state.pc = pc;
                    state.stack_frame = stack_frame != 0;
                    state.fault = rc; // Retain failed RX restoration for explicit recovery.
                }
                rc
            } else {
                ih_enable(*handle)
            };
            return_if!(rc < 0, rc);
            state.head = publish();
            id
        })
    })
}

// A retryable detach leaves the owner live until the engine succeeds.
// Destruction has already revoked it, even when a reader still pins the list.
#[allow(unsafe_code)]
fn remove(site: &Site, id: Option<i32>) -> i32 {
    let update = |state: &mut State, pinned: bool| {
        // Snapshot revocations once under CONTROL. A later destroy sets
        // RETIRED again. A pinned list keeps its next indices until unpin.
        let (mut empty, mut leave, mut lost_leave) = (true, false, false);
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
            return_if!(rc < 0, rc);
        }
        return_if!(pinned, -16);
        if empty {
            let rc = unsafe { ih_detach(state.handle) };
            return_if!(rc < 0, rc);
        }
        // Treat the head like any other next index while splicing out retired slots.
        let head = AtomicUsize::new(state.head);
        let mut prev = &head;
        for (slot, link) in state.links() {
            if slot.site.load(Relaxed) == CAPACITY || Some(link.id) == id {
                prev.store(slot.next.load(Relaxed), Relaxed);
                slot.owner.store(null_mut(), Release);
                slot.link.set(None);
            } else {
                prev = &slot.next;
            }
        }
        state.head = head.into_inner();
        0
    };
    if id.is_none() && site.gate.load(Acquire) & READERS != 0 {
        return update(&mut site.state.get(), true);
    }
    site.edit(|state| update(state, false))
}

extern "C" fn detach(owner: Addr, id: i32) -> i32 {
    let owner = owner_key(owner);
    let lookup = |s: &Slot| {
        return_if!(s.owner.load(Acquire) != owner, None);
        return_if!(s.link.get()?.id != id, None);
        REG.sites.get(s.site.load(Relaxed))
    };
    let unlink = || {
        let site = REG.slots.iter().find_map(lookup);
        site.map_or(-2, |s| remove(s, Some(id)))
    };
    retry(|| control(unlink))
}

fn sweep() -> i32 {
    let retired = |s: &&Site| s.gate.load(Acquire) & RETIRED != 0;
    let sites = REG.sites.iter().filter(retired);
    sites.map(|s| remove(s, None)).fold(0, i32::min)
}

/// # Safety
/// Caller excludes all executions of affected pages, including pending returns.
#[allow(unsafe_code)]
pub unsafe fn reclaim_quiescent() -> i32 {
    control(|| {
        let reclaim = |state: &mut State| {
            return_if!(state.head != CAPACITY, -16);
            let rc = ih_reclaim_quiescent(state.handle);
            if rc == 0 {
                *state = State::empty();
            }
            rc
        };
        let error = sweep();
        let live = |s: &&Site| !s.state.get().handle.is_null();
        let sites = REG.sites.iter().filter(live);
        sites.map(|s| s.edit(reclaim)).fold(error, i32::min)
    })
}

// Initial-exec TLS. The callback owns both the reader pin and register view.
struct Local {
    active: Cell<(Option<&'static Site>, *mut Context)>,
    fork_locked: Cell<bool>,
}
#[allow(unsafe_code)]
mod tls_storage {
    use super::Local;
    core::arch::global_asm!(
        ".pushsection .tbss,\"awT\",%nobits",
        ".balign 8",
        ".globl inline_local; .hidden inline_local",
        ".type inline_local,%tls_object",
        "inline_local: .zero {}",
        ".popsection",
        const size_of::<Local>()
    );
}
#[allow(unsafe_code)]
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
    let (reader, _) = local().active.get();
    for site in &REG.sites {
        site.destroyers.store(0, Release);
        let pinned = reader.is_some_and(|r| ptr::eq(r, site));
        let pending = site.gate.load(Relaxed) & RETIRED;
        site.gate.store(pending | usize::from(pinned), Release);
    }
    CONTROL.store(SWEEP, Release);
    release_control();
}

#[allow(unsafe_code)]
unsafe extern "C" fn set_result(data: Addr, _: u64, value: u64) {
    let c = &mut *data.cast::<Context>();
    c.override_value = value;
    c.overridden = 1;
}

// bpftime_pt_regs.h. Synthesize Linux user selectors and EL0t mode.
#[cfg(target_arch = "x86_64")]
fn registers(c: &Context, _: bool) -> [u64; 21] {
    let (g, a) = (&c.gpr, &c.args);
    [
        g[15], g[14], g[13], g[12], g[6], g[1], g[11], g[10], a[5], a[4], c.retval, a[3], a[2],
        a[1], a[0], 0, c.ip, 0x33, c.flags, c.sp, 0x2b,
    ]
}
#[cfg(target_arch = "aarch64")]
fn registers(c: &Context, leave: bool) -> [u64; 34] {
    let mut r = [0; 34];
    r[0] = if leave { c.retval } else { c.args[0] };
    r[1..8].copy_from_slice(&c.args[1..]);
    r[8..31].copy_from_slice(&c.gpr[8..31]);
    r[31..].copy_from_slice(&[c.sp, c.ip, c.flags & !0xf]);
    r
}

#[allow(unsafe_code)]
unsafe extern "C" fn dispatch<const KIND: i32>(c: *mut Context, site: Addr) {
    let site = &*site.cast::<Site>();
    return_if!(!site.pin());
    let active = |(slot, link): (&Slot, Link)| {
        let matches = link.kind == KIND || (KIND == FILTER && link.kind == REPLACE);
        (matches && !slot.owner.load(Acquire).is_null()).then_some(link)
    };
    let mut links = site.state.get().links().filter_map(active).peekable();
    // enter handles slot exhaustion. No state or context borrow may span run.
    if let Some(state) = links.peek().and_then(|_| enter()) {
        let tls = local();
        tls.active.set((Some(site), c));
        let ip = replace(&mut (*state).ip, (*c).ip as usize);
        let set = (KIND == FILTER).then_some(set_result as _);
        let data = c.cast();
        let old = replace(&mut (*state).override_cb, Override { set, data });
        for link in links {
            let mut regs = registers(&*c, KIND == LEAVE);
            let mut result = 0;
            let ptr = regs.as_mut_ptr().cast();
            let rc = (link.run)(link.ctx, ptr, size_of_val(&regs), &mut result);
            if link.kind == REPLACE && rc >= 0 {
                set_result(data, 0, result);
            }
        }
        (*state).override_cb = old;
        (*state).ip = ip;
        tls.active.set((None, null_mut()));
        (*state).depth = 0;
    }
    site.unpin();
}

extern "C" fn destroy(owner: Addr) {
    let owner = owner_key(owner);
    let (reader, _) = local().active.get();
    let frozen = CONTROL.load(Acquire) == FROZEN;
    let revoke = |slot: &Slot| {
        return_if!(slot.owner.load(Acquire) != owner, None);
        let index = slot.site.load(Relaxed);
        let owner_ptr = &slot.owner;
        let revoked = owner_ptr.compare_exchange(owner, null_mut(), AcqRel, Acquire);
        revoked.ok()?;
        REG.sites.get(index).filter(|_| !frozen)
    };
    let mut pending = false;
    for site in REG.slots.iter().filter_map(revoke) {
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
#[allow(unsafe_code)]
unsafe extern "C" fn stack(_: Addr, frames: *mut u64, cap: usize) -> i32 {
    let (site, ctx) = local().active.get();
    let Some(c) = ctx.as_ref() else { return 0 };
    let stack_frame = site.is_some_and(|s| s.state.get().stack_frame);
    return_if!(frames.is_null() || c.ip == 0, 0);
    let cap = cap.min(127);
    let frames = core::slice::from_raw_parts_mut(frames, cap);
    let [ip, rest @ ..] = frames else { return 0 };
    *ip = c.ip;
    return_if!(rest.is_empty() || c.sp == 0, 1);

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
    let (mut fp, mut pc) = {
        let (sp, mut ret) = (c.sp, [saved]);
        let aligned = sp.is_multiple_of(8);
        return_if!(saved == 0 && (!aligned || !read(sp, &mut ret)), 1);
        (c.gpr[6], ret[0])
    };
    #[cfg(target_arch = "aarch64")]
    let (mut fp, mut pc) = (c.gpr[29], if saved == 0 { c.gpr[30] } else { saved });
    // A tail call can leave another pending return stub even in the saved PC.
    let (mut cursor, mut min_sp, mut n) = (usize::MAX, c.sp as usize, 1);
    for frame in rest {
        let raw = pc;
        pc = verihook::resolve_return_pc(pc as usize, min_sp, &mut cursor) as u64;
        let resolved_stub = pc != raw;
        #[cfg(target_arch = "aarch64")]
        // XPACLRI is a no-op on machines without pointer authentication.
        core::arch::asm!("hint #7", inout("x30") pc, options(nomem, nostack, preserves_flags));
        return_if!(pc == 0, n as i32);
        *frame = pc;
        n += 1;
        let mut record = [0; 2];
        let valid = fp >= c.sp && fp.is_multiple_of(16);
        return_if!(n == cap || !valid || !read(fp, &mut record), n as i32);
        // Under IH_STACK_FRAME, resolving the stub already recovers the caller PC;
        // step past the trampoline's 16-byte FP record so the caller is not emitted twice.
        if stack_frame && resolved_stub && record[1] == pc {
            fp = if record[0] > fp { record[0] } else { 0 };
            let valid = fp >= c.sp && fp.is_multiple_of(16);
            return_if!(!valid || !read(fp, &mut record), n as i32);
        }
        min_sp = (fp as usize).saturating_add(1);
        pc = record[1];
        fp = if record[0] > fp { record[0] } else { 0 };
    }
    n as i32
}

#[allow(unsafe_code)]
unsafe extern "C" fn helper<const ID: u32>(_: u64, a: u64, b: u64, _: u64, _: u64) -> u64 {
    const INVALID: u64 = -22i64 as u64;
    let (_, ctx) = local().active.get();
    let Some(c) = ctx.as_ref() else {
        return INVALID;
    };
    const ARGS: u64 = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
    let (out, value) = match ID {
        186 => return c.retval,
        183 if a < ARGS && b != 0 => (b, c.args[a as usize]),
        184 if a != 0 => (a, c.retval),
        _ => return INVALID,
    };
    (out as *mut u64).write_unaligned(value);
    0
}

#[allow(unsafe_code)]
unsafe extern "C" fn helpers(_: Addr, reg: Register, ctx: Addr) -> i32 {
    register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>])
}

#[cfg(all(test, feature = "native-tests"))]
#[path = "../tests/live_test.rs"]
#[allow(unsafe_code)]
mod live;

#[cfg(all(test, not(feature = "native-tests")))]
#[allow(unsafe_code)]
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
        let (id, ctx) = (1, null_mut());
        let mut state = REG.sites[0].state.get();
        for (i, &owner) in OWNERS[..count].iter().enumerate() {
            REG.slots[i].publish(owner, 0, state.head, Link { id, kind, run, ctx });
            state.head = i;
        }
        REG.sites[0].state.set(state);
        guard
    }

    fn destroy_async(reader: bool, index: usize) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let site = reader.then_some(&REG.sites[0]);
            local().active.set((site, null_mut()));
            destroy(OWNERS[index]);
        })
    }

    fn join<const N: usize>(workers: [thread::JoinHandle<()>; N]) {
        wait_for(|| workers.iter().all(thread::JoinHandle::is_finished));
        for worker in workers {
            worker.join().unwrap();
        }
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
        join([destroy_async(true, 0)]);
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
        join(workers);
        assert_eq!(site.destroyers.load(Acquire) >> 1, 0);
        assert_eq!(site.gate.fetch_and(!WRITER, AcqRel), WRITER | RETIRED | 2);
        site.unpin();
        assert_links(2);
        assert_eq!(try_control(), 0);
        site.unpin();
        assert_links(2);
        release_control();
        assert_links(0);
        let slots = &REG.slots[..2];
        assert!(slots.iter().all(|s| s.owner.load(Acquire).is_null()));
    }

    #[test]
    fn stalled_writer_does_not_block_detach_or_destroy() {
        let _guard = install(ENTRY, 1);
        let slot = &REG.slots[0];
        assert_eq!(try_control(), 0);
        assert_eq!(detach(null_mut(), 1), -16);
        assert!(!slot.owner.load(Acquire).is_null());
        join([destroy_async(false, 0)]);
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
