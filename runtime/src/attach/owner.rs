// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Backend objects and private data remain live through the last detach.
pub(crate) use super::{after_fork, before_fork, parent_fork};
use super::{discard, ExecutionCount, BUSY, NOMEM};
pub use super::{signal_fork_reset, Dispatch, Points, UPROBE_TYPES};
use crate::*;
use core::cell::{Cell, UnsafeCell};
use core::sync::atomic::{Ordering::*, *};
use core::{fmt::Write, mem::MaybeUninit, ptr::NonNull, slice};
use handler::storage;
use shm::segment;
use sys::{platform, EFAULT, EINVAL, ENOTSUP};
#[path = "ops.rs"]
mod ops;
pub(crate) use ops::{signal_helper, walk_stack};
pub use ops::{with_backend_ops, Ops, Register, Run};
use ops::{Backend, Message};
const EXIST: i32 = -sys::EEXIST as i32;

// All process-wide attach state lives in one zero-initialized .bss context.
#[repr(C)]
pub(super) struct Context {
    pub(super) len: AtomicUsize,
    types: [AtomicI32; 64],
    backends: [UnsafeCell<MaybeUninit<Backend>>; 64],
    pub(super) users: AtomicUsize,
    device: Cell<Ptr>,
    epoch: Cell<u64>,
    slots: AtomicPtr<Slot>,
    pub(super) count: AtomicUsize,
    pub(super) writer: ExecutionCount,
    readers: ExecutionCount,
    pub(super) reset_stacks: AtomicPtr<()>,
    pub(super) frozen: AtomicBool,
}
// WRITER owns the cells. Readers acquire the published lengths before
// using the immutable registry or a slot's published program.
unsafe impl Sync for Context {}
// SAFETY: every non-MaybeUninit field is an atomic or Cell scalar valid when zeroed.
pub(super) static CTX: Context = unsafe { MaybeUninit::zeroed().assume_init() };
// Published after arming, withdrawn before detach or exit. The fork handler
// and the loader share this PID so neither can revive a detached session.
pub static ACTIVE_PRELOAD_PID: AtomicI32 = AtomicI32::new(0);

struct Slot {
    published: AtomicPtr<ProgState>,
    ticket: Cell<u64>,
    owner: Cell<Owner>,
}
#[repr(u8)]
#[derive(Clone, Copy)]
enum Owner {
    Empty(i32) = 0,
    Program(Program),
    Event(&'static Backend, Ptr),
    Link(NonNull<Link>, i32),
}
struct Link {
    bindings: [(i32, u64); 3],
    program: Program,
    backend: &'static Backend,
    cookie: Option<u64>,
    device: bool,
}
fn valid(bindings: &[(i32, u64); 3]) -> bool {
    bindings.iter().all(|&(fd, ticket)| ticket == fd_ticket(fd))
}
/// # Safety
/// Must be called during a live callback whose `Override` frame owns `data`.
pub(crate) unsafe extern "C" fn override_value(ctx: u64, val: u64) -> u64 {
    // The active callback owns both the override and its data.
    let state = some_or_return!(unsafe { bpftime_callback_state().as_ref() }, -EINVAL as u64);
    let set = some_or_return!(state.override_cb.set, -EINVAL as u64);
    unsafe { set(state.override_cb.data, ctx, val) };
    0
}
fn link<T>(read: impl FnOnce(&Link) -> T) -> Option<T> {
    // run pins the link for the TLS entry's lifetime. Never return a borrowed link.
    unsafe { execution_tls()?.entry.get().2.cast::<Link>().as_ref() }.map(read)
}
pub(crate) fn callback(want_ip: bool) -> Option<u64> {
    let (cb, ev) = unsafe { (bpftime_callback_state().as_ref()?, sample()) };
    if let Some(ev) = ev.filter(|_| cb.signal_depth == 0 || cb.depth == 0) {
        return_if!(want_ip, Some(ev.func_ip));
        return ev.has_cookie.then_some(ev.attach_cookie);
    }
    return_if!(!want_ip, link(|item| item.cookie)?);
    Some(cb.ip as u64)
}
// Fresh private mapping, including optional trailing program data.
pub fn local<T>(value: T) -> Result<NonNull<T>, i32> {
    // All supported targets map at least 4 KiB pages.
    return_if!(align_of::<T>() > 4096, Err(INVALID));
    let ptr = local_bytes::<T>(size_of::<T>())?;
    unsafe { ptr.write(value) };
    Ok(ptr)
}
fn local_bytes<T>(bytes: usize) -> Result<NonNull<T>, i32> {
    extern "C" {
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    const FLAGS: i32 = if cfg!(target_os = "linux") {
        0x22
    } else {
        0x1002
    };
    let ptr = unsafe { mmap(null_mut(), bytes, 3, FLAGS, -1, 0) };
    return_if!(ptr as isize == -1, Err(NOMEM));
    NonNull::new(ptr.cast()).ok_or(NOMEM)
}
pub(super) fn context() -> Ptr {
    return_if!(CTX.users.load(SeqCst) == 0, null_mut());
    (&raw const CTX).cast_mut().cast()
}
pub fn with_attach_writer<T>(f: impl FnOnce() -> T) -> Option<T> {
    CTX.writer.acquire(true).then(|| CTX.writer.scope(f))
}
fn live(ctx: Ptr) -> bool {
    !ctx.is_null() && ctx == context()
}
fn backend(ty: i32) -> Option<&'static Backend> {
    CTX.backends()
        .find(|b| b.types.clone().any(|i| CTX.types[i].load(Relaxed) == ty))
}
pub(crate) fn create_context() -> Ptr {
    with_attach_writer(|| (CTX.users.fetch_add(1, Release), context()).1).unwrap_or(null_mut())
}
pub fn bpftime_backend(ctx: Ptr, ty: i32) -> Ptr {
    CTX.readers.with_lease(|| {
        return_if!(!live(ctx), null_mut());
        backend(ty).map_or(null_mut(), |b| b.object)
    })
}
pub fn bpftime_program(ctx: Ptr, fd: i32) -> Program {
    return_if!(!live(ctx), null_mut());
    attached_program(fd, |prog| core::ptr::from_ref(prog).cast_mut()).unwrap_or(null_mut())
}

fn prepare(fd: i32, desc @ (ticket, h): &(u64, Handler), late: bool) -> Result<Owner, i32> {
    let slot = CTX.slots().get(fd as usize).ok_or(MISSING)?;
    let (old, owner) = (slot.ticket.get(), slot.owner.get());
    return_if!(old != 0 && old != *ticket, Err(MISSING));
    slot.ticket.set(*ticket);
    return_if!(!matches!(owner, Owner::Empty(_)), Ok(owner));
    let result = match h.kind {
        3 => load_handler(fd, desc).map(|prog| {
            slot.published.store(prog, Release);
            Owner::Program(prog)
        }),
        4 if h.ty != 1 => backend(h.ty)
            .ok_or(MISSING)
            .and_then(|b| b.parse(h, late).map(|p| Owner::Event(b, p))),
        2 => CTX.attach(fd, *ticket, h, late),
        _ => Ok(Owner::Empty(0)),
    };
    slot.owner.set(result.unwrap_or_else(Owner::Empty));
    result
}

impl Context {
    fn slots(&self) -> &[Slot] {
        let count = self.count.load(SeqCst);
        return_if!(count == 0, &[]);
        // Either the writer or a reader lease pins this mapping.
        unsafe { slice::from_raw_parts(self.slots.load(Acquire), count) }
    }
    fn backends(&'static self) -> impl ExactSizeIterator<Item = &'static Backend> {
        let len = self.len.load(SeqCst);
        self.backends[..len]
            .iter()
            .map(|b| unsafe { (*b.get()).assume_init_ref() })
    }
    fn attach(&self, fd: i32, ticket: u64, h: &Handler, late: bool) -> Result<Owner, i32> {
        let (prog, ev) = (handler(h.ty, 3)?, handler(h.id, 4)?);
        let pair = (prepare(h.ty, &prog, late)?, prepare(h.id, &ev, late)?);
        let (Owner::Program(program), Owner::Event(backend, data)) = pair else {
            return Err(MISSING);
        };
        return_if!(prog.0 != fd_ticket(h.ty), Err(MISSING));
        let (ty, obj) = (ev.1.ty, backend.object);
        let dev = storage::device().filter(|d| d.types.contains(&ty) && (d.owns)(obj));
        // Finish signal compilation before handing the link to the backend.
        let prog_ref = unsafe { &*program };
        return_if!(dev.is_some() != prog_ref.is_device(), Err(INVALID));
        if backend.ops.signal {
            let rc = unsafe { rs_load(program, true, null_mut()) };
            return_if!(rc < 0, Err(rc));
        }
        let link = local(Link {
            bindings: [(fd, ticket), (h.ty, prog.0), (h.id, ev.0)],
            cookie: h.has_cookie.then_some(h.value),
            device: dev.is_some(),
            program,
            backend,
        })?;
        // Failed attach retains no callback. Success transfers ownership to the slot.
        let id = match dev {
            Some(d) => unsafe { (d.attach)(&self.device, data, obj, prog_ref, ty) },
            None => backend.attach(data, ty, link.as_ptr().cast()),
        };
        return_if!(id >= 0, Ok(Owner::Link(link, id)));
        unsafe { discard(link.as_ptr()) };
        Err(id)
    }
}

/// # Safety
/// `sample` and `data` must remain valid for the duration of the program invocation.
pub unsafe fn exec_sample<T>(fd: i32, ticket: u64, sample: &PerfSample, data: &mut [T]) {
    let tls_ptr = tls();
    return_if!(tls_ptr.is_null());
    // Keep only the sample field's address across nested callbacks.
    let old = unsafe { (&raw mut (*tls_ptr).sample).replace(sample) };
    let mut exec = |prog: &ProgState| {
        return_if!(ticket != 0 && prog.ticket != ticket);
        let (ctx, len) = (data.as_mut_ptr().cast(), size_of_val(data));
        unsafe { rs_exec(prog, ctx, len, &mut 0, false, null_mut()) };
    };
    if attached_program(fd, &mut exec).is_none() {
        refresh_samples();
        attached_program(fd, exec);
    }
    unsafe { (*tls_ptr).sample = old };
}
pub(crate) fn attached_program<T>(fd: i32, f: impl FnOnce(&ProgState) -> T) -> Option<T> {
    CTX.readers.with_lease(|| {
        let slot = CTX.slots().get(fd as usize)?;
        let prog = unsafe { slot.published.load(SeqCst).as_ref()? };
        (prog.ticket == fd_ticket(fd)).then(|| f(prog))
    })
}
/// # Safety
/// `owner` must be null or a uniquely owned allocation returned by `load`.
pub(crate) unsafe fn destroy_program(owner: map::Key) {
    return_if!(owner.is_null());
    let ptr = owner.cast_mut();
    let prog = unsafe { &mut *ptr.cast::<ProgState>() };
    let len = size_of::<ProgState>() + 40 + prog.count * 8;
    unsafe { rs_prog_unload(prog, true) };
    unsafe { sys::shm::munmap(ptr, len) };
}
/// # Safety
/// `prog` must point to a live `ProgState` and `name` must be a valid C string.
unsafe extern "C" fn register(prog: Ptr, id: u32, name: Name, func: Ptr) -> i32 {
    return_if!(prog.is_null() || name.is_null() || func.is_null(), INVALID);
    unsafe { register_helper(&mut *prog.cast(), id, name, func) }
}
// Snapshot the handler before callbacks can release or reuse its descriptor.
fn handler(fd: i32, kind: i32) -> Result<(u64, Handler), i32> {
    let ticket = fd_ticket(fd);
    let h = handler_fields(fd, kind, |h| h.snapshot()).ok_or(MISSING)?;
    let stale = !matches!(h.kind, 2..=4) || ticket == 0 || ticket != fd_ticket(fd);
    return_if!(stale, Err(MISSING));
    Ok((ticket, h))
}
fn load_handler(fd: i32, (ticket, h): &(u64, Handler)) -> Result<Program, i32> {
    return_if!(h.aux == 0 || h.len / 8 != h.aux, Err(INVALID));
    let bytes = prog::instruction_bytes(h.data(), h.aux).ok_or(INVALID)?;
    let code = unsafe { slice::from_raw_parts(h.data(), bytes) };
    let name: [u8; 40] = core::array::from_fn(|i| h.name[i] as u8);
    load(fd, Some(*ticket), &name, code)
}
/// Compile the iterator's validated private copy before publishing the descriptor.
/// # Safety
/// `code` must contain valid 8-byte aligned eBPF instructions.
#[cfg(target_os = "linux")]
pub unsafe fn iter_prepare(fd: i32, name: &CStr, code: &[u8]) -> Result<Program, i32> {
    return_if!(!code.len().is_multiple_of(8), Err(INVALID));
    let name = name.to_bytes();
    load(fd, None, &name[..name.len().min(39)], code)
}
fn load(fd: i32, ticket: Option<u64>, name: &[u8], code: &[u8]) -> Result<Program, i32> {
    let bytes = code.len();
    return_if!(bytes == 0 || bytes > u32::MAX as usize, Err(INVALID));
    let ptr = local_bytes::<ProgState>(size_of::<ProgState>() + 40 + bytes)?.as_ptr();
    let label = ptr.wrapping_add(1).cast::<u8>();
    // Both sources cover the copy. Only this fresh private mapping is writable.
    let (prog, tail) = unsafe { (&mut *ptr, slice::from_raw_parts_mut(label, 40 + bytes)) };
    let (name_buf, code_buf) = tail.split_at_mut(40);
    name_buf[..name.len()].copy_from_slice(name);
    code_buf.copy_from_slice(code);
    (prog.name, prog.owner, prog.count) = (label.cast(), ptr.cast(), bytes / 8);
    prog.data = code_buf.as_mut_ptr();
    let dev = |d: &DeviceHooks| {
        d.types
            .iter()
            .any(|&t| backend(t).is_some_and(|b| (d.owns)(b.object)))
    };
    prog.cuda = ticket.is_some() && storage::device().is_some_and(dev);
    unsafe { rs_prog_init(prog, (*config_ptr()).vm_name.as_ptr()) };
    prog.fd = fd;
    // Helpers borrow the unpublished VM synchronously.
    let helper = |b: &Backend| unsafe { b.ops.helpers.map(|f| f(b.object, register, ptr.cast())) };
    let error = ticket.and_then(|_| CTX.backends().filter_map(helper).find(|&rc| rc < 0));
    let rc = error.unwrap_or_else(|| unsafe { load_program(prog) });
    let fresh = ticket.is_none_or(|v| v == fd_ticket(fd));
    return_if!(rc >= 0 && fresh, Ok(ptr));
    unsafe { destroy_program(ptr.cast()) };
    Err(if rc < 0 { rc } else { MISSING })
}
pub(crate) fn create_program(fd: i32) -> Program {
    CTX.readers.with_lease(|| {
        handler(fd, 3)
            .and_then(|d| load_handler(fd, &d))
            .unwrap_or(null_mut())
    })
}
/// # Safety
/// `data` must point to a pinned `Link` and `out` must be writable for this call.
unsafe extern "C" fn run(data: Ptr, mem: Ptr, len: usize, out: *mut u64) -> i32 {
    // The backend pins the link and output for this invocation.
    return_if!(CTX.frozen.load(Relaxed), MISSING);
    let link = some_or_return!(unsafe { data.cast::<Link>().as_ref() }, INVALID);
    let tls_ref = some_or_return!(platform::tls(), -sys::ENOSPC as i32);
    return_if!(!valid(&link.bindings), MISSING);
    let signal = link.backend.ops.signal;
    let miss = if signal { -ENOTSUP as i32 } else { INVALID };
    let out = some_or_return!(unsafe { out.as_mut() }, miss);
    let prev = tls_ref.entry.replace((mem as u64, len, data));
    let rc = with_window(|| unsafe { rs_exec(&*link.program, mem, len, out, signal, data) });
    tls_ref.entry.set(prev);
    rc
}
impl Slot {
    fn detach(&self, action: i32) -> i32 {
        let Owner::Link(ptr, id) = self.owner.get() else {
            return if action == 3 { MISSING } else { 0 };
        };
        // Only a successful detach or final backend destruction drains the link.
        let link = unsafe { ptr.as_ref() };
        let slots = CTX.slots();
        let ok =
            |&(fd, t): &(i32, u64)| slots.get(fd as usize).is_some_and(|s| s.ticket.get() == t);
        return_if!(action == 0 && link.bindings.iter().all(ok), 0);
        let rc = link.backend.detach(id, link.device);
        if rc >= 0 {
            self.clear();
        }
        rc
    }
    fn clear(&self) {
        self.ticket.set(0);
        // Detach or backend destruction has quiesced links. Programs
        // are unpublished and all readers have drained before reclamation.
        match self.owner.replace(Owner::Empty(0)) {
            Owner::Link(ptr, _) => unsafe { discard(ptr.as_ptr()) },
            Owner::Event(b, data) => b.ops.free.map_or((), |free| unsafe { free(data) }),
            Owner::Program(prog) => unsafe { destroy_program(prog.cast()) },
            Owner::Empty(_) => {}
        }
    }
}

// Unifies stale pruning (0), full detach (4), teardown (5) and close (6).
fn reset(action: i32, resize: bool) -> i32 {
    let (slots, stale, close) = (CTX.slots(), action == 0, action == 6);
    let retire = || {
        for (idx, slot) in slots.iter().enumerate() {
            let ticket = slot.ticket.get();
            if ticket != 0 && (!stale || ticket != fd_ticket(idx as i32)) {
                slot.ticket.set(0);
                slot.published.store(null_mut(), SeqCst);
            }
        }
    };
    // Snapshot once when pruning; full reset detaches before clearing tickets.
    if stale {
        retire();
    }
    if let Some(rc) = slots.iter().map(|s| s.detach(action)).find(|&rc| rc < 0) {
        return rc;
    }
    return_if!(action == 4, 0);
    if !stale {
        retire();
    }
    let dead = |s: &&Slot| s.ticket.get() == 0 && !matches!(s.owner.get(), Owner::Empty(0));
    return_if!(stale && !slots.iter().any(|s| dead(&s)), 0);
    // Withdraw first. A racing reader pins the old publication or sees null.
    let (backends, unmap) = (CTX.backends(), (close || resize) && !slots.is_empty());
    if close {
        CTX.len.store(0, SeqCst);
    }
    if unmap {
        CTX.count.store(0, SeqCst);
    }
    if CTX.readers.busy() {
        CTX.len.store(backends.len(), Release);
        CTX.count.store(slots.len(), Release);
        return BUSY;
    }
    // Detach drains patched kernels before releasing their mailbox.
    if close {
        CTX.users.store(0, Release);
    }
    if !stale {
        for b in backends {
            let _ = b.points.as_ref().map(|p| unsafe { p.reclaim(|_| 0) });
            if let Some(destroy) = b.ops.destroy.filter(|_| close) {
                unsafe { destroy(b.object) };
            }
        }
        let state = CTX.device.replace(null_mut());
        if let Some(dev) = storage::device().filter(|_| !state.is_null()) {
            unsafe { (dev.release)(state) };
        }
    }
    slots.iter().filter(dead).for_each(Slot::clear);
    if unmap {
        unsafe { sys::shm::munmap(CTX.slots.load(Relaxed).cast(), size_of_val(slots)) };
    }
    0
}
pub fn ctx_run(ctx: Ptr, action: i32, fd: i32) -> i32 {
    return_if!(ctx.is_null() || action >= 6, INVALID);
    update(ctx, action, fd)
}
fn update(ctx: Ptr, action: i32, fd: i32) -> i32 {
    with_attach_writer(|| {
        return_if!(!live(ctx), INVALID);
        if action == 6 && CTX.users.load(Relaxed) > 1 {
            CTX.users.fetch_sub(1, Release);
            return 0;
        }
        return_if!(action >= 4, reset(action, false));
        return_if!(action != 3, initialize(action));
        let slot = some_or_return!(CTX.slots().get(fd as usize), MISSING);
        return_if!(slot.ticket.get() != fd_ticket(fd), MISSING);
        slot.detach(action)
    })
    .unwrap_or(if action == 1 { 0 } else { BUSY })
}
fn initialize(action: i32) -> i32 {
    let (late, kind) = (action == 1, [0, 2, 3][action.clamp(0, 2) as usize]);
    let (n, epoch) = segment::mapped().map_or((0, 0), |h| (h.table.len(), h.epoch.load(Acquire)));
    return_if!(n == 0, MISSING);
    let changed = epoch != CTX.epoch.get();
    return_if!(late && changed, 0);
    let grow = CTX.count.load(Relaxed) < n;
    let rc = reset(if grow || changed { 5 } else { 0 }, grow);
    return_if!(rc < 0, rc);
    if grow {
        let ptr = status!(local_bytes(n * size_of::<Slot>())).as_ptr();
        CTX.slots.store(ptr, Release);
        CTX.count.store(n, Release);
    }
    CTX.epoch.set(epoch);
    return_if!(late && read_agent_epoch() != Some(epoch), 0);
    for fd in live_fds() {
        let _ = handler(fd, kind).and_then(|desc| prepare(fd, &desc, late));
    }
    return_if!(late || kind != 0, 0);
    let err = |(i, s): (usize, &Slot)| match s.owner.get() {
        Owner::Empty(rc @ ..0) => Some((i, rc)),
        _ => None,
    };
    let errors = CTX.slots()[..n].iter().enumerate().filter_map(err);
    let failures = errors.clone().count() as i32;
    return_if!(failures == 0, 0);
    let mut bytes = [0u8; logger::MAX];
    let mut msg = Message(&mut bytes, 0);
    let _ = write!(
        msg,
        "bpftime: {failures} handler(s) could not be instantiated: "
    );
    for (idx, (i, rc)) in errors.enumerate() {
        let _ = write!(msg, "{}{i} ({rc})", if idx == 0 { "" } else { ", " });
    }
    let len = msg.1;
    unsafe { log_emit(3, &bytes[..len]) };
    failures
}
pub fn refresh_samples() {
    with_attach_writer(|| initialize(2));
}
pub fn release_samples() {
    // The sampler only owns the table while no context handles exist.
    with_attach_writer(|| {
        if context().is_null() {
            reset(6, false);
        }
    });
}
pub(crate) fn close_context(ctx: Ptr) -> i32 {
    return_if!(ctx.is_null(), 0);
    update(ctx, 6, -1)
}

#[cfg(test)]
#[path = "../tests/helpers/mod.rs"]
mod tests;
