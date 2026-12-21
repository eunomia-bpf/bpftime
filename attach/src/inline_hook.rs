// SPDX-License-Identifier: MIT
//! Linux userspace probes. The runtime borrows the callback until detach succeeds.
use super::{cstr, linux::symbol, maps, Addr, Str};
use core::cell::UnsafeCell;
use core::ffi::CStr;
use core::mem::size_of_val;
use core::ptr::{addr_of_mut, null_mut};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering::*};

const ENTRY: i32 = 6;
const LEAVE: i32 = 7;
const FILTER: i32 = 1008;
const REPLACE: i32 = 1009;
const TYPES: [i32; 4] = [ENTRY, LEAVE, FILTER, REPLACE];
const LIVE: u64 = 2;
const QUIESCENT: u64 = 1;

// include/inline_hook.h
#[repr(C)]
struct Context {
    args: [u64; 8],
    retval: u64,
    sp: u64,
    ip: u64,
    flags: u64,
    override_value: u64,
    overridden: u64,
    gpr: [u64; 32],
}

type Callback = unsafe extern "C" fn(*mut Context, *const Site);
#[repr(C)]
struct Options {
    entry: Callback,
    leave: Option<Callback>,
    replace: Callback,
    user: *const Site,
    flags: u64,
}

type Run = unsafe extern "C" fn(Addr, Addr, usize, *mut u64) -> i32;
type Helper = unsafe extern "C" fn(u64, u64, u64, u64, u64) -> u64;
type Register = unsafe extern "C" fn(Addr, u32, Str, Helper) -> i32;

// runtime/include/bpftime_attach_ops.h
#[repr(C)]
struct Ops {
    attach: unsafe extern "C" fn(Addr, Run, Addr, Addr, i32) -> i32,
    detach: unsafe extern "C" fn(Addr, i32) -> i32,
    parse: unsafe extern "C" fn(Addr, Str, *mut Addr) -> i32,
    free: extern "C" fn(Addr),
    mapped: unsafe extern "C" fn(Addr, Str) -> bool,
    destroy: unsafe extern "C" fn(Addr),
    signal: bool,
    helpers: unsafe extern "C" fn(Addr, Register, Addr) -> i32,
    stack: Option<extern "C" fn(Addr, *mut u64, usize) -> i32>,
}

extern "C" {
    fn bpftime_attach_ctx_register_ops(
        ctx: Addr,
        types: *const i32,
        n: usize,
        ops: &Ops,
        owner: Addr,
    ) -> i32;
    fn ih_attach(target: Addr, options: &Options, handle: *mut Addr) -> i32;
    fn ih_detach(handle: Addr) -> i32;
    fn ih_enable(handle: Addr) -> i32;
    fn ih_reclaim_quiescent(handle: Addr) -> i32;
    fn ih_set_leave(handle: Addr, leave: Option<Callback>) -> i32;
    fn getenv(name: Str) -> Str;
    fn pthread_once(once: *mut i32, init: unsafe extern "C" fn()) -> i32;
    fn pthread_atfork(
        prepare: extern "C" fn(),
        parent: extern "C" fn(),
        child: unsafe extern "C" fn(),
    ) -> i32;
    fn getpid() -> i32;
    static process_attach_callbacks_suppressed: AtomicBool;
}

#[no_mangle]
extern "C" fn bpftime_inline_hook_ops() -> &'static Ops {
    extern "C" fn release(_: Addr) {} // The resolved PC itself is the event data.
    &Ops {
        attach,
        detach,
        parse,
        free: release,
        mapped,
        destroy,
        signal: false,
        helpers,
        stack: None,
    }
}

#[no_mangle]
unsafe extern "C" fn bpftime_inline_hook_register(ctx: Addr) -> i32 {
    bpftime_attach_ctx_register_ops(
        ctx,
        TYPES.as_ptr(),
        TYPES.len(),
        bpftime_inline_hook_ops(),
        ctx,
    )
}

fn find(module: &CStr, sym: Option<&CStr>) -> usize {
    let mut pc = 0;
    maps::image(module, |path, base| {
        pc = match sym {
            Some(name) => symbol(path, base, name).unwrap_or(0),
            None => base,
        };
        pc != 0
    });
    pc
}

pub(super) fn lookup(name: &CStr, sym: bool) -> usize {
    if sym {
        find(c"", Some(name))
    } else if name.is_empty() {
        find(c"/proc/self/exe", None)
    } else {
        find(name, None)
    }
}

fn module_path<'a>(name: &'a CStr, buf: &'a mut super::Path) -> Option<&'a CStr> {
    let Some(rest) = name.to_bytes().strip_prefix(b"/proc/") else {
        return Some(name);
    };
    let text = core::str::from_utf8(rest).ok()?;
    let Some((pid, range)) = text
        .split_once('/')
        .and_then(|(pid, tail)| tail.strip_prefix("map_files/").map(|r| (pid, r)))
    else {
        return Some(name);
    };
    if pid != "self" && pid.parse::<i32>().ok()? != unsafe { getpid() } {
        return None;
    }
    let (lo, hi) = range.split_once('-')?;
    maps::resolve(
        u64::from_str_radix(lo, 16).ok()?,
        u64::from_str_radix(hi, 16).ok()?,
        buf,
    )
    .then(|| CStr::from_bytes_until_nul(buf).ok())
    .flatten()
}

unsafe extern "C" fn mapped(_: Addr, name: Str) -> bool {
    module_path(cstr(name), &mut [0; 4096]).is_some_and(|m| m.is_empty() || find(m, None) != 0)
}

fn decimal(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    core::str::from_utf8(bytes).ok()?.parse().ok()
}

unsafe extern "C" fn parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    let Some(out) = out.as_mut() else { return -22 };
    *out = null_mut();
    let bytes = cstr(arg).to_bytes();
    let addr = if let Some(i) = bytes.iter().rposition(|&b| b == b':') {
        let mut path = [0; 4096];
        let Some(dst) = path.get_mut(..i) else {
            return -22;
        };
        if i == 4096 {
            return -22;
        }
        dst.copy_from_slice(bytes.get(..i).unwrap_or_default());
        let mut resolved = [0; 4096];
        let Some(module) = module_path(
            CStr::from_bytes_until_nul(&path).unwrap_or(c""),
            &mut resolved,
        ) else {
            return -2;
        };
        let key = CStr::from_ptr(arg.add(i + 1));
        if key.is_empty() {
            return -22;
        }
        if let Some(offset) = decimal(key.to_bytes()) {
            maps::offset(module, offset).unwrap_or(0)
        } else if key.to_bytes().first().is_some_and(u8::is_ascii_digit) {
            return -22;
        } else {
            find(
                if module.is_empty() {
                    c"/proc/self/exe"
                } else {
                    module
                },
                Some(key),
            )
        }
    } else {
        let Some(pc) = decimal(bytes) else { return -22 };
        pc
    };
    if addr == 0 {
        return -2;
    }
    *out = addr as Addr;
    0
}

// The engine owns 64 process-wide sites. Keep each user pointer stable even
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
    handle: Addr,
    head: *mut Link,
    fault: i32,
}
const EMPTY: State = State {
    pc: null_mut(),
    handle: null_mut(),
    head: null_mut(),
    fault: 0,
};

struct Site {
    gate: AtomicUsize,
    destroyers: AtomicUsize,
    retired: AtomicBool,
    state: UnsafeCell<State>,
}
// CONTROL serializes writers. Append publishes one atomic next pointer;
// removal and changes to State require exclusive access through the gate.
unsafe impl Sync for Site {}
static SITES: [Site; 64] = [const {
    Site {
        gate: AtomicUsize::new(0),
        destroyers: AtomicUsize::new(0),
        retired: AtomicBool::new(false),
        state: UnsafeCell::new(EMPTY),
    }
}; 64];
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

fn owner_key(owner: Addr) -> Addr {
    if owner.is_null() {
        core::ptr::addr_of!(LINKS).cast_mut().cast()
    } else {
        owner
    }
}
static mut NEXT_ID: i32 = 0;
const WRITER: usize = 1 << (usize::BITS - 1);

const RETRIES: usize = 128;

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

fn try_control() -> i32 {
    if CONTROL.compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
        0
    } else {
        -16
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
unsafe extern "C" fn register_fork() {
    FORK_ERROR = pthread_atfork(prepare_fork, parent_fork, after_fork);
}
static mut FORK_ONCE: i32 = 0;
static mut FORK_ERROR: i32 = 0;

fn control(f: impl FnOnce() -> i32) -> i32 {
    unsafe {
        pthread_once(addr_of_mut!(FORK_ONCE), register_fork);
        if FORK_ERROR != 0 {
            return -FORK_ERROR;
        }
    }
    if try_control() != 0 {
        return -16;
    }
    let rc = f();
    release_control();
    rc
}
impl Site {
    // The low bit identifies the current group, the upper bits count waiters.
    // Release the whole group together: the first callback to return from
    // destroy may still be pinned while it waits for another callback.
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

    fn unpin(&self) {
        // The last reader may differ from the destroyer. Hand off to the
        // current writer, or perform the sweep ourselves if CONTROL was free.
        if self.gate.fetch_sub(1, AcqRel) == 1
            && self.retired.load(Acquire)
            && CONTROL.swap(SWEEP, AcqRel) == 0
        {
            release_control();
        }
    }

    fn edit(&self, f: impl FnOnce(&mut State) -> i32) -> i32 {
        if self
            .gate
            .compare_exchange(0, WRITER, Acquire, Relaxed)
            .is_err()
        {
            return -16;
        }
        let rc = f(unsafe { &mut *self.state.get() });
        self.gate.store(0, Release);
        rc
    }
}

unsafe fn arm(site: &Site, state: &mut State, pc: Addr, kind: i32) -> i32 {
    if state.fault != 0 {
        return state.fault;
    }
    let leave = (kind == LEAVE).then_some(dispatch::<LEAVE> as Callback);
    if !state.handle.is_null() {
        let rc = ih_set_leave(state.handle, leave);
        return if rc < 0 { rc } else { ih_enable(state.handle) };
    }
    let mut options = Options {
        entry: dispatch::<ENTRY>,
        leave,
        replace: dispatch::<FILTER>,
        user: site,
        flags: LIVE,
    };
    let mut rc = ih_attach(pc, &options, &mut state.handle);
    // A failed live patch never implies permission to stop executing a page.
    if rc == -95
        && state.handle.is_null()
        && cstr(getenv(c"BPFTIME_INLINE_HOOK_QUIESCENT".as_ptr())) == c"1"
    {
        options.flags = QUIESCENT;
        rc = ih_attach(pc, &options, &mut state.handle);
    }
    if !state.handle.is_null() {
        state.pc = pc;
        state.fault = rc; // Retain failed RX restoration for explicit recovery.
    }
    rc
}

unsafe extern "C" fn attach(owner: Addr, run: Run, ctx: Addr, pc: Addr, kind: i32) -> i32 {
    if pc.is_null() || !TYPES.contains(&kind) {
        return -22;
    }
    control(|| {
        let by_pc = |addr| SITES.iter().find(|s| (*s.state.get()).pc == addr);
        let Some(site) = by_pc(pc).or_else(|| by_pc(null_mut())) else {
            return -28;
        };
        let Some(slot) = LINKS.iter().find(|s| (*s.link.get()).is_none()) else {
            return -28;
        };
        let Some(id) = NEXT_ID.checked_add(1) else {
            return -28;
        };
        let publish = || {
            NEXT_ID = id;
            slot.site
                .store(core::ptr::from_ref(site).cast_mut(), Relaxed);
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
        let mut p = (*site.state.get()).head;
        while let Some(link) = p.as_ref() {
            p = link.next.load(Relaxed);
            if p.is_null() {
                if kind == LEAVE {
                    let rc = ih_set_leave((*site.state.get()).handle, Some(dispatch::<LEAVE>));
                    if rc < 0 {
                        return rc;
                    }
                }
                link.next.store(publish(), Release);
                return id;
            }
        }
        site.edit(|state| {
            let rc = arm(site, state, pc, kind);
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
        let mut p = (*site.state.get()).head;
        let mut found = false;
        let mut keep = false;
        let mut keep_leave = false;
        while let Some(l) = p.as_ref() {
            if matches(l) {
                found = true;
            } else if !l.slot.owner.load(Acquire).is_null() {
                keep = true;
                keep_leave |= l.kind == LEAVE;
            }
            p = l.next.load(Relaxed);
        }
        if !found {
            continue;
        }
        // Destruction is final even if a reader pins the list. Stop reserving
        // returns now. A retryable single detach changes nothing on EBUSY.
        if id.is_none() && !keep_leave {
            let rc = ih_set_leave((*site.state.get()).handle, None);
            if rc < 0 && error == 0 {
                error = rc;
            }
        }
        if reader.is_some_and(|r| core::ptr::eq(r, site)) {
            // Retire only after accounting for the last LEAVE probe. Our
            // dispatch pins the list, so unlinking must wait for reclamation.
            let mut p = (*site.state.get()).head;
            while let Some(link) = p.as_ref() {
                if matches(link) {
                    link.slot.owner.store(null_mut(), Release);
                }
                p = link.next.load(Relaxed);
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
                if !matches(l) && !l.slot.owner.load(Acquire).is_null() {
                    at = l.next.get_mut();
                    continue;
                }
                let slot = l.slot;
                // Revoke only under the exclusive gate. If the engine failed,
                // leave the retired slot linked for explicit reclamation.
                slot.owner.store(null_mut(), Release);
                if rc < 0 {
                    at = l.next.get_mut();
                } else {
                    *at = *l.next.get_mut();
                    slot.link.get().write(None);
                }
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
    if id.is_some() {
        -2
    } else {
        error
    }
}

unsafe extern "C" fn detach(owner: Addr, id: i32) -> i32 {
    retry(|| control(|| remove(owner_key(owner), Some(id), None)))
}
// Caller excludes all executions of affected pages, including pending returns.
// Context destruction alone cannot prove this, so never reclaim implicitly.
#[no_mangle]
unsafe extern "C" fn bpftime_inline_hook_reclaim_quiescent() -> i32 {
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

include!("callback.rs");
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    ".balign 8",
    ".type inline_current,%tls_object",
    "inline_current: .zero 8",
    ".type inline_reader,%tls_object",
    "inline_reader: .zero 8",
    ".type inline_fork_locked,%tls_object",
    "inline_fork_locked: .zero 1",
    ".popsection"
);

// A timed-out fork must neither unlock another writer in the parent nor
// dispatch through a possibly incomplete snapshot in the child.
extern "C" fn prepare_fork() {
    let locked = retry(try_control) == 0;
    unsafe { *tls!("inline_fork_locked", bool) = locked };
}
extern "C" fn parent_fork() {
    if unsafe { *tls!("inline_fork_locked", bool) } {
        release_control();
    }
}
unsafe extern "C" fn after_fork() {
    if !*tls!("inline_fork_locked", bool) {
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
        site.gate
            .store(usize::from(core::ptr::eq(reader, site)), Release);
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
fn registers(c: &Context, _: bool) -> [u64; 21] {
    let g = &c.gpr;
    let a = &c.args;
    [
        g[15], g[14], g[13], g[12], g[6], g[1], g[11], g[10], a[5], a[4], c.retval, a[3], a[2],
        a[1], a[0], 0, c.ip, 0x33, c.flags, c.sp, 0x2b,
    ]
}
#[cfg(target_arch = "aarch64")]
fn registers(c: &Context, leave: bool) -> [u64; 34] {
    let mut r = [0; 34];
    r[..31].copy_from_slice(&c.gpr[..31]);
    r[..8].copy_from_slice(&c.args);
    if leave {
        r[0] = c.retval;
    }
    r[31] = c.sp;
    r[32] = c.ip;
    r[33] = c.flags & !0xf;
    r
}

unsafe extern "C" fn dispatch<const KIND: i32>(c: *mut Context, site: *const Site) {
    let site = &*site;
    let mut attempts = 0;
    if process_attach_callbacks_suppressed.load(Acquire)
        || *tls!("current_thread_attach_callbacks_suppressed", bool)
        || *tls!("current_thread_attach_callback_depth", u32) != 0
        || site
            .gate
            .try_update(Acquire, Relaxed, |n| {
                attempts += 1;
                (attempts <= RETRIES && n < WRITER - 1).then_some(n.wrapping_add(1))
            })
            .is_err()
    {
        return;
    }
    let reader = tls!("inline_reader", *const Site);
    *reader = site;
    let mut first = true;
    let mut p = (*site.state.get()).head;
    while let Some(link) = p.as_ref() {
        p = link.next.load(Acquire);
        if (link.kind != KIND && !(KIND == FILTER && link.kind == REPLACE))
            || link.slot.owner.load(Acquire).is_null()
        {
            continue;
        }
        let depth = tls!("current_thread_attach_callback_depth", u32);
        *depth = 1;
        if first {
            let generation = tls!("current_thread_attach_event_generation", u64);
            *generation = (*generation).wrapping_add(1);
            first = false;
        }
        let ip = tls!("current_thread_attach_func_ip", u64);
        let old_ip = ip.replace((*c).ip);
        let current = tls!("inline_current", *mut Context);
        *current = c;
        let setter = tls!("curr_thread_override_return_callback", Override);
        let old = setter.replace(Override {
            set: if KIND == FILTER {
                Some(set_result)
            } else {
                None
            },
            data: c.cast(),
        });
        let mut regs = registers(&*c, KIND == LEAVE);
        let mut result = 0;
        let replace = link.kind == REPLACE;
        let rc = (link.run)(
            link.ctx,
            regs.as_mut_ptr().cast(),
            size_of_val(&regs),
            &mut result,
        );
        if replace && rc >= 0 {
            set_result(c.cast(), 0, result);
        }
        *setter = old;
        *current = null_mut();
        *ip = old_ip;
        *depth = 0;
    }
    *reader = core::ptr::null();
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
            if slot
                .owner
                .compare_exchange(owner, null_mut(), AcqRel, Acquire)
                .is_err()
                || frozen
            {
                continue;
            }
            let site = &*site;
            site.retired.store(true, Release);
            if !reader.is_some_and(|r| core::ptr::eq(r, site)) {
                site.drain_readers(false);
            }
        }
        if frozen {
            return;
        }
        if CONTROL.swap(SWEEP, AcqRel) == 0 {
            release_control();
        }
    }
    if let Some(site) = reader {
        site.drain_readers(true);
    }
}

unsafe extern "C" fn helper<const ID: u32>(_: u64, a: u64, b: u64, _: u64, _: u64) -> u64 {
    let Some(c) = (*tls!("inline_current", *mut Context)).as_ref() else {
        return -22i64 as u64;
    };
    if ID == 186 {
        return c.retval;
    }
    let (out, value) = if ID == 183 {
        let count = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
        let Some(&value) = c.args[..count].get(a as usize) else {
            return -22i64 as u64;
        };
        (b, value)
    } else {
        (a, c.retval)
    };
    if out == 0 {
        return -22i64 as u64;
    }
    (out as *mut u64).write_unaligned(value);
    0
}

unsafe extern "C" fn helpers(_: Addr, reg: Register, ctx: Addr) -> i32 {
    for (id, name, f) in [
        (183, c"bpf_get_func_arg", helper::<183> as Helper),
        (184, c"bpf_get_func_ret_id", helper::<184> as Helper),
        (186, c"bpf_get_retval", helper::<186> as Helper),
    ] {
        let rc = reg(ctx, id, name.as_ptr(), f);
        if rc < 0 {
            return rc;
        }
    }
    0
}

#[cfg(test)]
unsafe fn destroy_from_reader(owner: Addr) {
    let reader = tls!("inline_reader", *const Site);
    *reader = &SITES[0];
    destroy(owner);
    *reader = core::ptr::null();
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::sync::Mutex;
    use std::thread;
    use std::time::{Duration, Instant};

    // These tests simulate dispatch and fork using the process-wide registry.
    static REGISTRY: Mutex<()> = Mutex::new(());

    static ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

    #[no_mangle]
    extern "C" fn ih_set_leave(_: Addr, leave: Option<Callback>) -> i32 {
        if leave.is_none() {
            ATTEMPTS.fetch_add(1, Release);
        }
        0
    }

    #[no_mangle]
    extern "C" fn ih_detach(_: Addr) -> i32 {
        0
    }

    unsafe fn install(slot: &'static Slot, owner: Addr, kind: i32) {
        unsafe extern "C" fn run(_: Addr, _: Addr, _: usize, _: *mut u64) -> i32 {
            0
        }
        let state = &mut *SITES[0].state.get();
        slot.site
            .store(core::ptr::from_ref(&SITES[0]).cast_mut(), Relaxed);
        slot.owner.store(owner_key(owner), Release);
        state.head = (*slot.link.get()).insert(Link {
            slot,
            id: 1,
            kind,
            run,
            ctx: null_mut(),
            next: AtomicPtr::new(state.head),
        });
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
        let other = core::ptr::dangling_mut();
        LINKS[0].owner.store(owner_key(null_mut()), Release);
        LINKS[1].owner.store(other, Release);
        CONTROL.store(1, Release);
        prepare_fork();
        unsafe { after_fork() };
        let worker = thread::spawn(|| unsafe {
            destroy_from_reader(null_mut());
        });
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
        let _guard = REGISTRY.lock().unwrap();
        let site = &SITES[0];
        let start = ATTEMPTS.load(Acquire);
        unsafe {
            install(&LINKS[0], null_mut(), LEAVE);
            install(&LINKS[1], core::ptr::dangling_mut(), LEAVE);
        }
        // Two callbacks destroy their respective owners. Keep both pins
        // until both calls return, plus an ordinary reader that must drain.
        site.gate.store(WRITER | 3, Release);
        let workers = [false, true].map(|second| {
            thread::spawn(move || unsafe {
                destroy_from_reader(if second {
                    core::ptr::dangling_mut()
                } else {
                    null_mut()
                });
            })
        });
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
        unsafe {
            site.unpin();
            assert!(!(*site.state.get()).head.is_null());
            assert_eq!(try_control(), 0);
            site.unpin();
            assert!(!(*site.state.get()).head.is_null());
            release_control();
            assert!((*site.state.get()).head.is_null());
            for slot in &LINKS[..2] {
                assert!(slot.owner.load(Acquire).is_null());
                assert!((*slot.link.get()).is_none());
            }
        }
    }

    #[test]
    fn stalled_writer_does_not_block_detach_or_destroy() {
        let _guard = REGISTRY.lock().unwrap();
        let slot = &LINKS[0];
        unsafe { install(slot, null_mut(), ENTRY) };
        assert_eq!(try_control(), 0);
        assert_eq!(unsafe { detach(null_mut(), 1) }, -16);
        assert!(!slot.owner.load(Acquire).is_null());
        let worker = thread::spawn(|| unsafe { destroy(null_mut()) });
        wait_for(|| worker.is_finished());
        worker.join().unwrap();
        assert!(slot.owner.load(Acquire).is_null());
        assert_eq!(CONTROL.load(Acquire), SWEEP);
        assert!(unsafe { (*slot.link.get()).is_some() });
        release_control();
        assert!(unsafe { (*slot.link.get()).is_none() });
    }

    #[test]
    fn destroy_waits_for_all_readers() {
        let _guard = REGISTRY.lock().unwrap();
        let site = &SITES[0];
        let slot = &LINKS[0];
        unsafe { install(slot, null_mut(), ENTRY) };
        site.gate.store(2, Release);
        let worker = thread::spawn(|| unsafe { destroy(null_mut()) });
        wait_for(|| slot.owner.load(Acquire).is_null());
        for readers in [2, 1] {
            assert!(!worker.is_finished());
            assert_eq!(site.gate.fetch_sub(1, Release), readers);
        }
        worker.join().unwrap();
        assert!(unsafe { (*site.state.get()).head.is_null() });
        assert!(unsafe { (*slot.link.get()).is_none() });
    }
}
