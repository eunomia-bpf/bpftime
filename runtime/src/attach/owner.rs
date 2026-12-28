// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Backend objects and private data remain live through the last detach.
pub(crate) use super::{after_fork, before_fork, parent_fork};
use super::{discard, ExecutionCount, BUSY, NOMEM};
pub use super::{signal_fork_reset, AttachGuard, Callback, Dispatch, Plain, Points, UPROBE_TYPES};
use crate::*;
use core::cell::{Cell, UnsafeCell};
use core::sync::atomic::{Ordering::*, *};
use core::{mem::MaybeUninit, ptr::NonNull, slice};
use shm::segment;
use sys::{platform, EFAULT, ENOTSUP};
#[path = "ops.rs"]
mod ops;
pub use ops::*;
pub(crate) use ops::{allow_helper, walk_stack};
use ops::{register_helpers, Backend};
const EXIST: i32 = -sys::EEXIST as i32;

// All process-wide attach state lives in one zero-initialized .bss context.
#[repr(C)]
pub(super) struct Context {
    pub(super) len: AtomicUsize,
    types: [AtomicI32; 64],
    backends: [UnsafeCell<MaybeUninit<Backend>>; 64],
    pub(super) users: AtomicUsize,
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
    link: AtomicPtr<Link>,
    ticket: AtomicU64,
    owner: Cell<Owner>,
}
#[repr(u8)]
#[derive(Clone, Copy)]
enum Owner {
    Empty(i32) = 0,
    Program(Program),
    Event(&'static Backend, usize),
    Link(NonNull<Link>, i32),
}
struct Link {
    bindings: [(i32, u64); 3],
    program: Program,
    backend: &'static Backend,
    cookie: Option<u64>,
    target_pid: i32,
}
fn uprobe_pid(ev: &Handler) -> i32 {
    return_if!(!UPROBE_TYPES.contains(&ev.ty) || ev.id <= 0, 0);
    ev.id
}
pub(crate) extern "C" fn override_value(_: u64, val: u64) -> u64 {
    set_override(val) as i64 as u64
}
fn link<T>(read: impl FnOnce(&Link) -> T) -> Option<T> {
    // run_link pins the link for the TLS entry's lifetime. Never return a borrowed link.
    unsafe { execution_tls()?.entry.get().2.cast::<Link>().as_ref() }.map(read)
}
pub(crate) fn callback(want_ip: bool) -> Option<u64> {
    let cb = unsafe { bpftime_callback_state().as_ref()? };
    let allow = cb.signal_depth == 0 || cb.depth == 0;
    let pick = |ev: &PerfSample| (ev.func_ip, ev.has_cookie.then_some(ev.attach_cookie));
    if let Some((ip, cookie)) = allow.then(|| helper::adapters::with_sample(pick)).flatten() {
        return if want_ip { Some(ip) } else { cookie };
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
    #[cfg(target_os = "linux")]
    let ptr = crate::linux::MappedRegion::writable(bytes)?.leak() as *mut T;
    #[cfg(target_os = "macos")]
    let (p, f) = (
        sys::abi::PROT_READ | sys::abi::PROT_WRITE,
        sys::abi::MAP_PRIVATE | sys::abi::MAP_ANONYMOUS,
    );
    #[cfg(target_os = "macos")]
    let ptr = unsafe { sys::shm::mmap(null_mut(), bytes, p, f, -1, 0) }.cast::<T>();
    NonNull::new(ptr)
        .filter(|nn| nn.as_ptr() as isize != -1)
        .ok_or(NOMEM)
}
pub(super) fn context() -> Ptr {
    return_if!(CTX.users.load(SeqCst) == 0, null_mut());
    (&raw const CTX).cast_mut().cast()
}
pub fn with_attach_writer<T>(f: impl FnOnce(&mut AttachGuard) -> T) -> Option<T> {
    let run = || f(&mut AttachGuard(core::marker::PhantomData));
    CTX.writer.acquire(true).then(|| CTX.writer.scope(run))
}
fn live(ctx: Ptr) -> bool {
    !ctx.is_null() && ctx == context()
}
fn backend(ty: i32) -> Option<&'static Backend> {
    let has = |entry: &&Backend| {
        let ids = CTX.types.get(entry.types.clone());
        ids.is_some_and(|list| list.iter().any(|id| id.load(Relaxed) == ty))
    };
    CTX.backends().find(has)
}
pub(crate) fn create_context() -> Ptr {
    with_attach_writer(|_| (CTX.users.fetch_add(1, Release), context()).1).unwrap_or(null_mut())
}
pub fn bpftime_program(ctx: Ptr, fd: i32) -> Program {
    return_if!(!live(ctx), null_mut());
    attached_program(fd, |prog| core::ptr::from_ref(prog).cast_mut()).unwrap_or(null_mut())
}

fn prepare(g: &mut AttachGuard, fd: i32, desc: &(u64, Handler), late: bool) -> Result<Owner, i32> {
    let (ticket, h) = desc;
    let slot = CTX.slots().get(fd as usize).ok_or(MISSING)?;
    let (old, owner) = (slot.ticket.load(Relaxed), slot.owner.get());
    return_if!(old != 0 && old != *ticket, Err(MISSING));
    slot.ticket.store(*ticket, Release);
    return_if!(!matches!(owner, Owner::Empty(_)), Ok(owner));
    let result = match h.kind {
        3 => load_handler(fd, desc)
            .map(|prog| (slot.published.store(prog, Release), Owner::Program(prog)).1),
        4 if uprobe_pid(h) > 0 && uprobe_pid(h) != local_pid() => Ok(Owner::Empty(0)),
        4 if h.ty != 1 => backend(h.ty)
            .ok_or(MISSING)
            .and_then(|b| b.parse(h, late).map(|p| Owner::Event(b, p))),
        2 => CTX.attach(g, fd, desc, late),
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
        let len = self.len.load(SeqCst).min(self.backends.len());
        self.backends[..len]
            .iter()
            .map(|slot| unsafe { (*slot.get()).assume_init_ref() })
    }
    fn attach(
        &self,
        g: &mut AttachGuard,
        fd: i32,
        (ticket, h): &(u64, Handler),
        late: bool,
    ) -> Result<Owner, i32> {
        let (prog, ev) = (handler(h.ty, 3)?, handler(h.id, 4)?);
        let target_pid = uprobe_pid(&ev.1);
        let skip = target_pid > 0 && target_pid != local_pid();
        return_if!(skip, Ok(Owner::Empty(0)));
        let pair = (prepare(g, h.ty, &prog, late)?, prepare(g, h.id, &ev, late)?);
        let (Owner::Program(program), Owner::Event(backend, data)) = pair else {
            return Err(MISSING);
        };
        return_if!(prog.0 != fd_ticket(h.ty), Err(MISSING));
        let (ty, imp, prog_ref) = (ev.1.ty, backend.impl_, unsafe { &*program });
        let is_dev = imp.flags() & ATTACH_DEVICE != 0;
        // Finish signal compilation before handing the link to the backend.
        return_if!(is_dev != prog_ref.is_device(), Err(INVALID));
        if imp.flags() & ATTACH_SIGNAL != 0 {
            let rc = prog::vm::load_prog(Err(prog_ref), false);
            return_if!(rc < 0, Err(rc));
        }
        let link = local(Link {
            bindings: [(fd, *ticket), (h.ty, prog.0), (h.id, ev.0)],
            cookie: h.has_cookie.then_some(h.value),
            program,
            backend,
            target_pid,
        })?;
        let slot = self.slots().get(fd as usize).ok_or(MISSING)?;
        slot.link.store(link.as_ptr(), Release);
        // Failed attach retains no callback. Success transfers ownership to the slot.
        let rc = if is_dev {
            let name = unsafe { CStr::from_ptr(prog_ref.name) };
            let code = unsafe { slice::from_raw_parts(prog_ref.data.cast(), prog_ref.count) };
            imp.attach_device(g, data, name, code, ty)
        } else {
            imp.attach(g, Callback::Link(fd, *ticket), data, ty)
        }
        .unwrap_or_else(|err| err);
        return_if!(rc >= 0, Ok(Owner::Link(link, rc)));
        slot.link.store(null_mut(), SeqCst);
        if !CTX.readers.busy() {
            unsafe { discard(link.as_ptr()) };
        }
        Err(rc)
    }
}

fn exec_sample_bytes(fd: i32, ticket: u64, sample: &PerfSample, bytes: &mut [u8]) {
    let live = some_or_return!(unsafe { tls().as_mut() });
    // Keep only the sample field's address across nested callbacks.
    let old = core::mem::replace(&mut live.sample, core::ptr::from_ref(sample));
    let mut exec = |prog: &ProgState| {
        let matched = ticket == 0 || prog.ticket == ticket;
        matched.then(|| unsafe { rs_exec(prog, bytes, &mut 0, false) });
    };
    if attached_program(fd, &mut exec).is_none() {
        refresh_samples();
        attached_program(fd, exec);
    }
    if let Some(state) = unsafe { tls().as_mut() } {
        state.sample = old;
    }
}
/// # Safety
/// `sample` and `data` must remain valid for the duration of the program invocation.
pub unsafe fn exec_sample<T>(fd: i32, ticket: u64, sample: &PerfSample, data: &mut [T]) {
    let bytes = unsafe { slice::from_raw_parts_mut(data.as_mut_ptr().cast(), size_of_val(data)) };
    exec_sample_bytes(fd, ticket, sample, bytes);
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
    rs_prog_unload(prog, true);
    unsafe { sys::shm::munmap(ptr, len) };
}
// Snapshot the handler before callbacks can release or reuse its descriptor.
fn handler(fd: i32, kind: i32) -> Result<(u64, Handler), i32> {
    let ticket = fd_ticket(fd);
    let h = handler_fields(fd, kind, |h| h.snapshot()).ok_or(MISSING)?;
    let stale = !matches!(h.kind, 2..=4) || ticket == 0 || ticket != fd_ticket(fd);
    return_if!(stale, Err(MISSING));
    Ok((ticket, h))
}
fn load_handler(fd: i32, (ticket, hdr): &(u64, Handler)) -> Result<Program, i32> {
    let code = hdr.insns().ok_or(INVALID)?;
    load(fd, Ok(*ticket), hdr.label_cstr().to_bytes(), code)
}
/// Standalone compiled program registered with one backend's `Attach::helpers()`.
pub struct StandaloneProg(pub(crate) Program);
impl Drop for StandaloneProg {
    fn drop(&mut self) {
        unsafe { destroy_program(self.0.cast()) };
    }
}
impl StandaloneProg {
    /// Compile a private bytecode copy with `attach`'s helpers before publishing.
    pub fn prepare(fd: i32, name: &CStr, code: &[u8], attach: &dyn Attach) -> Result<Self, i32> {
        load(fd, Err(attach), name.to_bytes(), code).map(Self)
    }
    /// # Safety
    /// `ctx` must be valid for `size_of::<T>()` and match the program's expected context.
    pub unsafe fn exec<T>(&self, ctx: &mut T) -> i32 {
        let prog = some_or_return!(unsafe { self.0.as_ref() }, INVALID);
        let ptr = core::ptr::from_mut(ctx).cast();
        let mem = unsafe { slice::from_raw_parts_mut(ptr, size_of::<T>()) };
        unsafe { rs_exec(prog, mem, &mut 0, false) }
    }
    pub(crate) fn alloc(fd: i32, name: &[u8], code: &[u8], dev: u8) -> Result<Self, i32> {
        let bytes = code.len();
        let bad = bytes == 0 || !bytes.is_multiple_of(8) || bytes > u32::MAX as usize;
        return_if!(bad, Err(INVALID));
        // The VM may relocate instructions. Never modify the shared handler.
        let ptr = local_bytes::<ProgState>(size_of::<ProgState>() + 40 + bytes)?.as_ptr();
        let label = ptr.wrapping_add(1).cast::<u8>();
        // Both sources cover the copy. Only this fresh private mapping is writable.
        let (prog, tail) = unsafe { (&mut *ptr, slice::from_raw_parts_mut(label, 40 + bytes)) };
        let (name_buf, code_buf) = tail.split_at_mut_checked(40).ok_or(INVALID)?;
        let name_len = name.len().min(39);
        name_buf[..name_len].copy_from_slice(&name[..name_len]);
        code_buf.copy_from_slice(code);
        (prog.name, prog.owner, prog.count) = (label.cast(), ptr.cast(), bytes / 8);
        (prog.data, prog.cuda, prog.rocm) = (code_buf.as_mut_ptr(), dev & 4 != 0, dev & 8 != 0);
        let vm = unsafe { config_ptr().as_ref() }
            .map(|conf| unsafe { CStr::from_ptr(conf.vm_name.as_ptr()) });
        let insns = unsafe { slice::from_raw_parts_mut(prog.data.cast(), prog.count) };
        prog.init_vm(&name[..name_len], insns, vm);
        prog.fd = fd;
        Ok(Self(ptr))
    }
}
fn load(fd: i32, mode: Result<u64, &dyn Attach>, name: &[u8], code: &[u8]) -> Result<Program, i32> {
    let has_dev = |entry: &Backend| entry.impl_.flags() & ATTACH_DEVICE != 0;
    let dev = u8::from(mode.is_ok() && CTX.backends().any(has_dev)) * 4;
    let prog = StandaloneProg::alloc(fd, name, code, dev)?;
    // Helpers borrow the unpublished VM synchronously.
    let state = unsafe { &mut *prog.0 };
    let mut rc = register_helpers(state, mode.err());
    (rc == 0).then(|| rc = load_program(state));
    let fresh = mode.ok().is_none_or(|ticket| ticket == fd_ticket(fd));
    return_if!(rc >= 0 && fresh, Ok(core::mem::ManuallyDrop::new(prog).0));
    Err(if rc < 0 { rc } else { MISSING })
}
pub(crate) fn create_program(fd: i32) -> Program {
    let make = || handler(fd, 3).and_then(|desc| load_handler(fd, &desc));
    CTX.readers.with_lease(|| make().unwrap_or_default())
}
pub(crate) fn run_link(fd: i32, ticket: u64, mem: &mut [u8]) -> Result<u64, i32> {
    return_if!(CTX.frozen.load(Relaxed), Err(MISSING));
    CTX.readers.with_lease(|| {
        let slot = CTX.slots().get(fd as usize).ok_or(MISSING)?;
        return_if!(slot.ticket.load(Acquire) != ticket, Err(MISSING));
        let raw = slot.link.load(Acquire);
        let link = unsafe { raw.as_ref() }.ok_or(MISSING)?;
        let wrong_pid = link.target_pid > 0 && link.target_pid != local_pid();
        let stale = !link.bindings.iter().all(|&(id, tk)| tk == fd_ticket(id));
        return_if!(wrong_pid || stale, Err(MISSING));
        let (signal, mut out) = (link.backend.impl_.flags() & ATTACH_SIGNAL != 0, 0u64);
        let tls_cpu = platform::tls().ok_or(-sys::ENOSPC as i32)?;
        let raw_base = mem.as_ptr() as u64;
        let base = if mem.is_empty() { 0 } else { raw_base };
        let prev = tls_cpu.entry.replace((base, mem.len(), raw.cast()));
        let rc = with_window(|| unsafe { rs_exec(&*link.program, mem, &mut out, signal) });
        tls_cpu.entry.set(prev);
        (rc >= 0).then_some(out).ok_or(rc)
    })
}
impl Slot {
    fn detach(&self, g: &mut AttachGuard, action: i32) -> i32 {
        let Owner::Link(ptr, id) = self.owner.get() else {
            return if action == 3 { MISSING } else { 0 };
        };
        // Only a successful detach or final backend destruction drains the link.
        let link = unsafe { ptr.as_ref() };
        let ok = |&(fd, tk): &(i32, u64)| {
            let slot = CTX.slots().get(fd as usize);
            slot.is_some_and(|item| item.ticket.load(Relaxed) == tk)
        };
        return_if!(action == 0 && link.bindings.iter().all(ok), 0);
        return_if!(action == 3 && CTX.readers.busy(), BUSY);
        let rc = link.backend.impl_.detach(g, id);
        if rc >= 0 {
            self.clear();
        }
        rc
    }
    fn clear(&self) {
        self.link.store(null_mut(), SeqCst);
        self.ticket.store(0, Release);
        // Detach or backend destruction has quiesced links. Programs
        // are unpublished and all readers have drained before reclamation.
        match self.owner.replace(Owner::Empty(0)) {
            Owner::Link(ptr, _) => unsafe { discard(ptr.as_ptr()) },
            Owner::Event(b, data) => b.impl_.free_event(data),
            Owner::Program(prog) => unsafe { destroy_program(prog.cast()) },
            Owner::Empty(_) => {}
        }
    }
}

// Unifies stale pruning (0), full detach (4), teardown (5) and close (6).
fn reset(g: &mut AttachGuard, action: i32, resize: bool) -> i32 {
    let (slots, stale, close) = (CTX.slots(), action == 0, action == 6);
    let retire = || {
        for (idx, slot) in slots.iter().enumerate() {
            let ticket = slot.ticket.load(Relaxed);
            if ticket != 0 && (!stale || ticket != fd_ticket(idx as i32)) {
                slot.ticket.store(0, Release);
                slot.published.store(null_mut(), SeqCst);
                slot.link.store(null_mut(), SeqCst);
            }
        }
    };
    // Snapshot once when pruning; full reset detaches before clearing tickets.
    stale.then(retire);
    if let Some(rc) = slots.iter().map(|s| s.detach(g, action)).find(|&rc| rc < 0) {
        return rc;
    }
    return_if!(action == 4, 0);
    (!stale).then(retire);
    let dead = |s: &&Slot| s.ticket.load(Relaxed) == 0 && !matches!(s.owner.get(), Owner::Empty(0));
    return_if!(stale && !slots.iter().any(|s| dead(&s)), 0);
    // Withdraw first. A racing reader pins the old publication or sees null.
    let (backends, unmap) = (CTX.backends(), (close || resize) && !slots.is_empty());
    close.then(|| CTX.len.store(0, SeqCst));
    unmap.then(|| CTX.count.store(0, SeqCst));
    if CTX.readers.busy() {
        CTX.len.store(backends.len(), Release);
        CTX.count.store(slots.len(), Release);
        return BUSY;
    }
    // Detach drains patched kernels before releasing their mailbox.
    close.then(|| CTX.users.store(0, Release));
    if !stale {
        backends.for_each(|b| b.impl_.destroy(g, close));
    }
    slots.iter().filter(dead).for_each(Slot::clear);
    unmap.then(|| unsafe { sys::shm::munmap(CTX.slots.load(Relaxed).cast(), size_of_val(slots)) });
    0
}
pub fn ctx_run(ctx: Ptr, action: i32, fd: i32) -> i32 {
    return_if!(ctx.is_null() || action >= 6, INVALID);
    update(ctx, action, fd)
}
pub fn close_context(ctx: Ptr) -> i32 {
    return_if!(ctx.is_null(), 0);
    update(ctx, 6, -1)
}
fn update(ctx: Ptr, action: i32, fd: i32) -> i32 {
    with_attach_writer(|g| {
        return_if!(!live(ctx), INVALID);
        if action == 6 && CTX.users.load(Relaxed) > 1 {
            CTX.users.fetch_sub(1, Release);
            return 0;
        }
        return_if!(action >= 4, reset(g, action, false));
        return_if!(action != 3, initialize(g, action));
        let slot = some_or_return!(CTX.slots().get(fd as usize), MISSING);
        return_if!(slot.ticket.load(Relaxed) != fd_ticket(fd), MISSING);
        slot.detach(g, action)
    })
    .unwrap_or(if action == 1 { 0 } else { BUSY })
}
fn initialize(g: &mut AttachGuard, action: i32) -> i32 {
    let (late, kind) = (action == 1, [0, 2, 3][action.clamp(0, 2) as usize]);
    let (n, epoch) = segment::mapped().map_or((0, 0), |h| (h.table.len(), h.epoch.load(Acquire)));
    return_if!(n == 0, MISSING);
    let (changed, grow) = (epoch != CTX.epoch.get(), CTX.count.load(Relaxed) < n);
    return_if!(late && changed, 0);
    let rc = reset(g, if grow || changed { 5 } else { 0 }, grow);
    return_if!(rc < 0, rc);
    if grow {
        let ptr = status!(local_bytes(n * size_of::<Slot>())).as_ptr();
        CTX.slots.store(ptr, Release);
        CTX.count.store(n, Release);
    }
    CTX.epoch.set(epoch);
    return_if!(late && read_agent_epoch() != Some(epoch), 0);
    live_fds().for_each(|fd| _ = handler(fd, kind).and_then(|desc| prepare(g, fd, &desc, late)));
    return_if!(late || kind != 0, 0);
    let err = |(i, s): (usize, &Slot)| match s.owner.get() {
        Owner::Empty(rc @ ..0) => Some((i, rc)),
        _ => None,
    };
    let errors = CTX.slots().iter().take(n).enumerate().filter_map(err);
    let failures = errors.clone().count() as i32;
    return_if!(failures == 0, 0);
    let mut buf = [0u8; logger::MAX + 1];
    let (mut slot_num, mut err_num) = (core::fmt::NumBuffer::new(), core::fmt::NumBuffer::new());
    let total = failures.format_into(&mut slot_num).as_bytes();
    let msg = b" handler(s) could not be instantiated: ";
    let mut len = maps::join(&mut buf, &[b"bpftime: ", total, msg]).unwrap_or(0);
    for (idx, (slot_id, err_code)) in errors.enumerate() {
        let sep: &[u8] = if idx == 0 { b"" } else { b", " };
        let slot_text = (slot_id as i32).format_into(&mut slot_num).as_bytes();
        let err_text = err_code.format_into(&mut err_num).as_bytes();
        match maps::join(&mut buf[len..], &[sep, slot_text, b" (", err_text, b")"]) {
            Some(written) => len += written,
            None => break,
        }
    }
    log_emit(3, &buf[..len]);
    failures
}
pub fn refresh_samples() {
    with_attach_writer(|g| initialize(g, 2));
}
// The sampler only owns the table while no context handles exist.
pub fn release_samples() {
    with_attach_writer(|guard| context().is_null().then(|| reset(guard, 6, false)));
}

#[cfg(test)]
#[path = "../tests/helpers/mod.rs"]
mod tests;
