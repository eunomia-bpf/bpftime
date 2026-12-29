// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Backend objects and private data remain live through the last detach.
pub use super::*;
pub(crate) use super::{after_fork, allow_helper, before_fork, parent_fork, walk_stack};
use super::{ExecutionCount, BUSY, NOMEM};
use crate::*;
use core::mem::{DropGuard, ManuallyDrop, MaybeUninit};
use core::ptr::{from_mut, from_ref, without_provenance, without_provenance_mut, NonNull};
use core::sync::atomic::{Ordering::*, *};
use core::{cell::Cell, fmt::NumBuffer, marker::PhantomData, slice};
use shm::segment;
use sys::platform;
pub use sys::task::{with_active_iter, with_iter_buf, IterSlot};
#[cfg(test)]
use sys::{EFAULT, ENOTSUP};
type Entry = (u64, Handler);

// Private program allocation: `ProgState` at offset 0 followed by its NUL-terminated label.
#[repr(C)]
struct ProgAlloc(ProgState, [u8; 40]);
const _: () = assert!(size_of::<ProgAlloc>() == size_of::<ProgState>() + 40);

// Process-wide attach coordination and zero-initialized .bss tables.
pub(super) struct Context {
    pub(super) writer: ExecutionCount,
    pub(super) readers: ExecutionCount,
    pub(super) frozen: AtomicBool,
}
// WRITER owns the backend cells and slot table. Readers acquire published lengths first.
pub(super) static CTX: Context = Context {
    writer: ExecutionCount(AtomicU64::new(0)),
    readers: ExecutionCount(AtomicU64::new(0)),
    frozen: AtomicBool::new(false),
};
pub(super) static BACKEND_LEN: AtomicUsize = AtomicUsize::new(0);
pub(super) static TYPE_LEN: AtomicUsize = AtomicUsize::new(0);
pub(super) static BACKEND_TYPES: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
pub(super) static BACKENDS: [Bss<MaybeUninit<&'static dyn Attach>>; 64] =
    [const { Bss::new(MaybeUninit::zeroed()) }; 64];
pub(super) static USERS: AtomicUsize = AtomicUsize::new(0);
static EPOCH: AtomicU64 = AtomicU64::new(0);
static SLOTS: AtomicPtr<Slot> = AtomicPtr::new(without_provenance_mut(0));
pub(super) static SLOT_COUNT: AtomicUsize = AtomicUsize::new(0);
// Published after arming, withdrawn before detach or exit. The fork handler
// and the loader share this PID so neither can revive a detached session.
pub static ACTIVE_PRELOAD_PID: AtomicI32 = AtomicI32::new(0);

// `link`: [prog_fd|(ev_fd<<32), prog_tk, ev_tk, cookie, (pid<<32)|(idx+1)|(has_cookie<<7)|0x100].
struct Slot {
    published: AtomicPtr<ProgAlloc>,
    ticket: AtomicU64,
    link: [AtomicU64; 5],
    owner: Cell<Owner>,
    reported: Cell<i32>,
}
#[repr(u8)]
#[derive(Clone, Copy)]
enum Owner {
    Empty(i32) = 0,
    Program(Program),
    Event(&'static dyn Attach, u8, usize),
    Link(&'static dyn Attach, i32),
}
use Owner::{Empty, Event};
fn uprobe_pid(ev: &Handler) -> i32 {
    return_if!(!UPROBE_TYPES.contains(&ev.ty) || ev.id <= 0, 0);
    ev.id
}
fn wrong_pid(pid: i32) -> bool {
    pid > 0 && pid != local_pid()
}
pub(crate) extern "C" fn override_value(_: u64, val: u64) -> u64 {
    set_override(val) as i64 as u64
}
fn active_slot() -> Option<&'static Slot> {
    CTX.slots()
        .get(execution_tls()?.entry.get().2.addr().checked_sub(1)?)
}
fn backend_by(meta: u64) -> Option<&'static dyn Attach> {
    CTX.backends().nth((meta & 0x7f).checked_sub(1)? as usize)
}
pub(super) fn active_backend() -> Option<&'static dyn Attach> {
    backend_by(active_slot()?.link[4].load(Acquire))
}
pub(crate) fn callback(want_ip: bool) -> Option<u64> {
    let cb = &sys::task::local()?.callbacks;
    let allow = cb.signal_depth.get() == 0 || cb.depth.get() == 0;
    let pick = |ev: &PerfSample| (ev.func_ip, ev.has_cookie.then_some(ev.attach_cookie));
    let sample = allow.then(|| sys::task::thread_state()?.with_sample(pick));
    if let Some(Some((ip, cookie))) = sample {
        return if want_ip { Some(ip) } else { cookie };
    }
    return_if!(want_ip, Some(cb.ip.get() as u64));
    let slot = active_slot()?;
    (slot.link[4].load(Acquire) & 0x80 != 0).then(|| slot.link[3].load(Relaxed))
}
pub(super) fn local_bytes<T>(bytes: usize) -> Result<NonNull<T>, i32> {
    #[cfg(target_os = "linux")]
    let ptr = core::ptr::with_exposed_provenance_mut(linux::MappedRegion::writable(bytes)?.leak());
    #[cfg(target_os = "macos")]
    let ptr = {
        use sys::abi::*;
        let (prot, flags) = (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS);
        unsafe { sys::shm::mmap(Ptr::default().cast(), bytes, prot, flags, -1, 0) }.cast::<T>()
    };
    return_if!(ptr as isize == -1, Err(NOMEM));
    NonNull::new(ptr).ok_or(NOMEM)
}
pub(super) fn context() -> Ptr {
    return_if!(USERS.load(SeqCst) == 0, Ptr::default());
    from_ref(&CTX).cast_mut().cast()
}
pub fn with_attach_writer<T>(run: impl FnOnce(&mut AttachGuard) -> T) -> Option<T> {
    let call = || run(&mut AttachGuard(PhantomData));
    CTX.writer.acquire(true).then(|| CTX.writer.scope(call))
}
pub(super) fn live(ctx: Ptr) -> bool {
    !ctx.is_null() && ctx == context()
}
pub(super) fn backend(ty: i32) -> Option<(usize, &'static dyn Attach)> {
    // Acquire `BACKEND_LEN` before reading `TYPE_LEN`/`BACKEND_TYPES` (Release-Acquire edge).
    let (_, tlen) = (BACKEND_LEN.load(Acquire), TYPE_LEN.load(Relaxed).min(64));
    let idx = BACKEND_TYPES[..tlen].iter().find_map(|slot| {
        let word = slot.load(Relaxed);
        (word as i32 == ty).then(|| (word >> 32).checked_sub(1))?
    })? as usize;
    Some((idx, CTX.backends().nth(idx)?))
}
pub fn create_context() -> Ptr {
    with_attach_writer(|_| (USERS.fetch_add(1, Release), context()).1).unwrap_or_default()
}
pub fn with_program<T>(ctx: Ptr, fd: i32, run: impl FnOnce(&ProgState) -> T) -> Option<T> {
    return_if!(!live(ctx), None);
    attached_program(fd, run)
}
fn parse_event(imp: &dyn Attach, handler: &Handler, late: bool) -> Result<usize, i32> {
    let name = handler.label_cstr();
    let direct = handler.custom || matches!(handler.ty, 8 | 9);
    return_if!(direct, imp.parse(name));
    let (mut buf, mut num) = ([0u8; 2070], NumBuffer::new());
    let mut parts: [&[u8]; 3] = [&[], &[], handler.value.format_into(&mut num).as_bytes()];
    if handler.ty != 2 {
        let skip = name.to_bytes().len() >= 2048 || (late && !imp.is_mapped(name));
        return_if!(skip, Err(MISSING));
        (parts[0], parts[1]) = (name.to_bytes(), b":");
    }
    maps::join(&mut buf, &parts).ok_or(INVALID)?;
    imp.parse(CStr::from_bytes_until_nul(&buf).map_err(|_| INVALID)?)
}

fn prepare(guard: &mut AttachGuard, fd: i32, ent: &Entry, late: bool) -> Result<Owner, i32> {
    let (ticket, hdr) = ent;
    let slot = CTX.slots().get(fd as usize).ok_or(MISSING)?;
    let (old, owner) = (slot.ticket.load(Relaxed), slot.owner.get());
    return_if!(old != 0 && old != *ticket, Err(MISSING));
    slot.ticket.store(*ticket, Release);
    if hdr.kind == 3 {
        if let Empty(rc) = owner {
            return_if!(rc < 0, Err(rc));
        }
    }
    return_if!(!matches!(owner, Empty(_)), Ok(owner));
    let result = match hdr.kind {
        3 => load_handler(fd, ent)
            .inspect(|&prog| slot.published.store(prog.cast(), Release))
            .map(Owner::Program),
        4 if wrong_pid(uprobe_pid(hdr)) => Ok(Empty(0)),
        4 if hdr.ty != 1 => backend(hdr.ty).ok_or(MISSING).and_then(|(idx, imp)| {
            parse_event(imp, hdr, late).map(|data| Event(imp, idx as u8, data))
        }),
        2 => bind_link(guard, fd, ent, late),
        _ => Ok(Empty(0)),
    };
    if !matches!(&result, Err(rc) if *rc == slot.reported.get()) {
        slot.reported.set(0);
    }
    slot.owner.set(result.unwrap_or_else(Empty));
    result
}

impl Context {
    fn slots(&self) -> &[Slot] {
        let count = SLOT_COUNT.load(SeqCst);
        return_if!(count == 0, &[]);
        // Either the writer or a reader lease pins this mapping.
        unsafe { slice::from_raw_parts(SLOTS.load(Acquire), count) }
    }
    fn program(&self, fd: i32) -> Option<&ProgAlloc> {
        let ptr = self.slots().get(fd as usize)?.published.load(SeqCst);
        unsafe { ptr.as_ref() }
    }
    pub(super) fn backends(&'static self) -> impl ExactSizeIterator<Item = &'static dyn Attach> {
        let len = BACKEND_LEN.load(SeqCst).min(BACKENDS.len());
        BACKENDS[..len]
            .iter()
            .map(|slot| unsafe { *(*slot.0.get()).assume_init_ref() })
    }
}

fn bind_link(guard: &mut AttachGuard, fd: i32, ent: &Entry, late: bool) -> Result<Owner, i32> {
    let (ticket, info) = ent;
    let (prog, ev) = (handler(info.ty, 3)?, handler(info.id, 4)?);
    let target_pid = uprobe_pid(&ev.1);
    return_if!(wrong_pid(target_pid), Ok(Empty(0)));
    let prog_own = prepare(guard, info.ty, &prog, late)?;
    let ev_own = prepare(guard, info.id, &ev, late)?;
    let (Owner::Program(_), Event(imp, backend_idx, data)) = (prog_own, ev_own) else {
        return Err(MISSING);
    };
    return_if!(prog.0 != fd_ticket(info.ty), Err(MISSING));
    let prog_alloc = CTX.program(info.ty).ok_or(MISSING)?;
    let (ty, prog_ref, flags) = (ev.1.ty, &prog_alloc.0, imp.flags());
    let is_dev = flags & ATTACH_DEVICE != 0;
    // Finish signal compilation before handing the link to the backend.
    return_if!(is_dev != prog_ref.is_device(), Err(INVALID));
    if flags & ATTACH_SIGNAL != 0 {
        let rc = prog::vm::load_prog(Err(prog_ref), false);
        return_if!(rc < 0, Err(rc));
    }
    let slot = CTX.slots().get(fd as usize).ok_or(MISSING)?;
    let fds = (info.ty as u32 as u64) | ((info.id as u32 as u64) << 32);
    let tag = (u64::from(backend_idx) + 1) | (u64::from(info.has_cookie) << 7) | 0x100;
    let meta = ((target_pid as u32 as u64) << 32) | tag;
    // Store fields before publishing `meta` with Release so readers acquire consistent metadata.
    for (dst, val) in slot.link.iter().zip([fds, prog.0, ev.0, info.value, meta]) {
        dst.store(val, Release);
    }
    // Failed attach retains no callback. Success transfers ownership to the slot.
    let rc = if is_dev {
        let name = CStr::from_bytes_until_nul(&prog_alloc.1).unwrap_or(c"");
        let (data_raw, count) = prog_ref.data.map_or((core::ptr::dangling(), 0), |ptr| {
            (ptr.as_ptr(), prog_ref.count)
        });
        let code = unsafe { slice::from_raw_parts(data_raw.cast(), count) };
        imp.attach_device(guard, data, name, code, ty)
    } else {
        imp.attach(guard, Callback::Link(fd, *ticket), data, ty)
    }
    .unwrap_or_else(|err| err);
    return_if!(rc >= 0, Ok(Owner::Link(imp, rc)));
    slot.link[4].store(0, SeqCst);
    Err(rc)
}

fn exec_sample_bytes(fd: i32, ticket: u64, sample: &PerfSample, bytes: &mut [u8]) {
    let st = some_or_return!(sys::task::thread_state());
    let prev = st.sample.replace(from_ref(sample));
    let _guard = DropGuard::new(prev, |old| st.sample.set(old));
    let mut exec = |prog: &ProgState| {
        return_if!(ticket != 0 && prog.ticket != ticket);
        unsafe { rs_exec(prog, bytes, &mut 0, false) };
    };
    if attached_program(fd, &mut exec).is_none() {
        refresh_samples();
        attached_program(fd, exec);
    }
}
/// # Safety
/// `sample` and `data` must remain valid for the duration of the program invocation.
pub unsafe fn exec_sample<T>(fd: i32, ticket: u64, sample: &PerfSample, data: &mut [T]) {
    let bytes = unsafe { slice::from_raw_parts_mut(data.as_mut_ptr().cast(), size_of_val(data)) };
    exec_sample_bytes(fd, ticket, sample, bytes);
}
pub(crate) fn attached_program<T>(fd: i32, run: impl FnOnce(&ProgState) -> T) -> Option<T> {
    CTX.readers.with_lease(|| {
        let prog = &CTX.program(fd)?.0;
        (prog.ticket == fd_ticket(fd)).then(|| run(prog))
    })
}
/// # Safety
/// `prog` must be null or a uniquely owned allocation returned by `load`.
pub(crate) unsafe fn destroy_program(prog: Program) {
    let _ = (!prog.is_null()).then(|| StandaloneProg(prog));
}
// Snapshot the handler before callbacks can release or reuse its descriptor.
fn handler(fd: i32, kind: i32) -> Result<Entry, i32> {
    let ticket = fd_ticket(fd);
    let snap = handler_fields(fd, kind, Handler::snapshot).ok_or(MISSING)?;
    let ok = matches!(snap.kind, 2..=4) && ticket != 0 && ticket == fd_ticket(fd);
    ok.then_some((ticket, snap)).ok_or(MISSING)
}
fn load_handler(fd: i32, (ticket, hdr): &Entry) -> Result<Program, i32> {
    let code = hdr.insns().ok_or(INVALID)?;
    let prog = StandaloneProg::load(fd, hdr.label_cstr().to_bytes(), code, None)?;
    return_if!(*ticket != fd_ticket(fd), Err(MISSING));
    Ok(ManuallyDrop::new(prog).0)
}
/// Standalone compiled program registered with one backend's `Attach::helpers()`.
pub struct StandaloneProg(pub(crate) Program);
impl Drop for StandaloneProg {
    fn drop(&mut self) {
        let prog = some_or_return!(self.state_mut());
        let len = size_of::<ProgAlloc>() + prog.count * 8;
        rs_prog_unload(prog, true);
        unsafe { sys::shm::munmap(self.0.cast(), len) };
    }
}
impl StandaloneProg {
    fn state_mut(&mut self) -> Option<&mut ProgState> {
        // SAFETY: `StandaloneProg` holds unique ownership of its private `ProgAlloc` mapping.
        unsafe { self.0.as_mut() }
    }
    /// Compile a private bytecode copy with `attach`'s helpers before publishing.
    pub fn prepare(fd: i32, name: &CStr, code: &[u8], attach: &dyn Attach) -> Result<Self, i32> {
        Self::load(fd, name.to_bytes(), code, Some(attach))
    }
    /// # Safety
    /// `ctx` must be valid for `size_of::<T>()` and match the program's expected context.
    pub unsafe fn exec<T>(&self, ctx: &mut T) -> i32 {
        let buf = unsafe { slice::from_raw_parts_mut(from_mut(ctx).cast(), size_of::<T>()) };
        unsafe { self.0.as_ref() }.map_or(INVALID, |st| unsafe { rs_exec(st, buf, &mut 0, false) })
    }
    pub(crate) fn alloc(fd: i32, name: &[u8], code: &[u8], dev: u8) -> Result<Self, i32> {
        let (bytes, count) = (code.len(), code.len() / 8);
        let bad = bytes == 0 || !bytes.is_multiple_of(8) || bytes > u32::MAX as usize;
        return_if!(bad, Err(INVALID));
        // The VM may relocate instructions. Never modify the shared handler.
        let raw = local_bytes::<ProgAlloc>(size_of::<ProgAlloc>() + bytes)?.as_ptr();
        let (owned, tail) = (Self(raw.cast()), raw.wrapping_add(1).cast::<u8>());
        // Both sources cover the copy. Only this fresh private mapping is writable.
        unsafe { slice::from_raw_parts_mut(tail, bytes) }.copy_from_slice(code);
        let (alloc, insns) = unsafe { (&mut *raw, slice::from_raw_parts_mut(tail.cast(), count)) };
        let name_len = name.len().min(39);
        alloc.1[..name_len].copy_from_slice(&name[..name_len]);
        let prog = &mut alloc.0;
        (prog.name, prog.count) = (NonNull::new(alloc.1.as_mut_ptr().cast()), count);
        (prog.data, prog.cuda, prog.rocm) = (NonNull::new(tail), dev & 4 != 0, dev & 8 != 0);
        let vm_buf = with_config(|cfg| cfg.vm_name.map(|ch| ch as u8));
        let vm = CStr::from_bytes_until_nul(&vm_buf).ok();
        prog.init_vm(&name[..name_len], insns, vm);
        prog.fd = fd;
        Ok(owned)
    }
    fn load(fd: i32, name: &[u8], code: &[u8], extra: Option<&dyn Attach>) -> Result<Self, i32> {
        let is_dev = extra.is_none() && CTX.backends().any(|imp| imp.flags() & ATTACH_DEVICE != 0);
        let mut prog = Self::alloc(fd, name, code, u8::from(is_dev) * 4)?;
        // Helpers borrow the unpublished VM synchronously.
        let state = some_or_return!(prog.state_mut(), Err(INVALID));
        let one = extra.map_or(&[][..], Attach::helpers);
        let rest = CTX.backends().filter(|_| extra.is_none());
        for &(id, hname, func) in one.iter().chain(rest.flat_map(Attach::helpers)) {
            let rc = register_helper(state, id, hname, func);
            return_if!(rc != 0, Err(rc));
        }
        let rc = load_program(state);
        return_if!(rc < 0, Err(rc));
        Ok(prog)
    }
}
pub(crate) fn create_program(fd: i32) -> Program {
    let make = || handler(fd, 3).and_then(|ent| load_handler(fd, &ent));
    CTX.readers.with_lease(|| make().unwrap_or_default())
}
pub(crate) fn run_link(fd: i32, ticket: u64, mem: &mut [u8]) -> Result<u64, i32> {
    return_if!(CTX.frozen.load(Relaxed), Err(MISSING));
    CTX.readers.with_lease(|| {
        let slot = CTX.slots().get(fd as usize).ok_or(MISSING)?;
        let meta = slot.link[4].load(Acquire);
        let ready = slot.ticket.load(Acquire) == ticket && meta & 0x100 != 0;
        return_if!(!ready, Err(MISSING));
        let imp = backend_by(meta).ok_or(MISSING)?;
        let [fds, prog_tk, ev_tk] = [0, 1, 2].map(|idx| slot.link[idx].load(Relaxed));
        let (prog_fd, ev_fd) = (fds as i32, (fds >> 32) as i32);
        let ok = !wrong_pid((meta >> 32) as i32) && ticket == fd_ticket(fd);
        let live = ok && prog_tk == fd_ticket(prog_fd) && ev_tk == fd_ticket(ev_fd);
        return_if!(!live, Err(MISSING));
        let prog = &CTX.program(prog_fd).ok_or(MISSING)?.0;
        return_if!(prog.ticket != prog_tk, Err(MISSING));
        let (signal, mut out) = (imp.flags() & ATTACH_SIGNAL != 0, 0u64);
        let tls_cpu = platform::tls().ok_or(-sys::ENOSPC as i32)?;
        let base = mem.first().map_or(0, |byte| from_ref(byte).addr() as u64);
        let tag = without_provenance(fd as usize + 1);
        let prev = tls_cpu.entry.replace((base, mem.len(), tag));
        let rc = with_window(|| unsafe { rs_exec(prog, mem, &mut out, signal) });
        tls_cpu.entry.set(prev);
        (rc >= 0).then_some(out).ok_or(rc)
    })
}
impl Slot {
    fn detach(&self, guard: &mut AttachGuard, action: i32) -> i32 {
        let Owner::Link(imp, id) = self.owner.get() else {
            return if action == 3 { MISSING } else { 0 };
        };
        let (slots, fds) = (CTX.slots(), self.link[0].load(Relaxed));
        let tick = |fd: i32| slots.get(fd as usize).map(|st| st.ticket.load(Relaxed));
        let alive = tick(fds as i32) == Some(self.link[1].load(Relaxed))
            && tick((fds >> 32) as i32) == Some(self.link[2].load(Relaxed));
        return_if!(action == 0 && self.ticket.load(Relaxed) != 0 && alive, 0);
        return_if!(action == 3 && CTX.readers.busy(), BUSY);
        let rc = imp.detach(guard, id);
        (rc >= 0).then(|| self.clear());
        rc
    }
    fn clear(&self) {
        self.link[4].store(0, SeqCst);
        self.ticket.store(0, Release);
        // Detach or backend destruction has quiesced links. Programs
        // are unpublished and all readers have drained before reclamation.
        self.reported.set(0);
        match self.owner.replace(Empty(0)) {
            Event(imp, _, data) => imp.free_event(data),
            Owner::Program(prog) => drop(StandaloneProg(prog)),
            Owner::Link(..) | Empty(_) => {}
        }
    }
}

// Unifies stale pruning (0), full detach (4), teardown (5) and close (6).
fn reset(guard: &mut AttachGuard, action: i32, resize: bool) -> i32 {
    let (slots, stale, close) = (CTX.slots(), action == 0, action == 6);
    let retire = || {
        for (idx, slot) in slots.iter().enumerate() {
            let ticket = slot.ticket.load(Relaxed);
            if ticket != 0 && (!stale || ticket != fd_ticket(idx as i32)) {
                slot.ticket.store(0, Release);
                slot.published.store(without_provenance_mut(0), SeqCst);
                slot.link[4].fetch_and(!0x100, SeqCst);
            }
        }
    };
    // Snapshot once when pruning; full reset detaches before clearing tickets.
    stale.then(retire);
    for slot in slots {
        let rc = slot.detach(guard, action);
        return_if!(rc < 0, rc);
    }
    return_if!(action == 4, 0);
    (!stale).then(retire);
    let dead = |st: &&Slot| st.ticket.load(Relaxed) == 0 && !matches!(st.owner.get(), Empty(0));
    return_if!(stale && !slots.iter().any(|slot| dead(&slot)), 0);
    // Withdraw first. A racing reader pins the old publication or sees null.
    let (backends, unmap) = (CTX.backends(), (close || resize) && !slots.is_empty());
    close.then(|| BACKEND_LEN.store(0, SeqCst));
    unmap.then(|| SLOT_COUNT.store(0, SeqCst));
    if CTX.readers.busy() {
        BACKEND_LEN.store(backends.len(), Release);
        SLOT_COUNT.store(slots.len(), Release);
        return BUSY;
    }
    // Detach drains patched kernels before releasing their mailbox.
    close.then(|| TYPE_LEN.store(0, Relaxed));
    close.then(|| USERS.store(0, Release));
    (!stale).then(|| backends.for_each(|imp| imp.destroy(guard, close)));
    slots.iter().filter(dead).for_each(Slot::clear);
    unmap.then(|| unsafe { sys::shm::munmap(SLOTS.load(Relaxed).cast(), size_of_val(slots)) });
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
    with_attach_writer(|guard| {
        return_if!(!live(ctx), INVALID);
        if action == 6 && USERS.load(Relaxed) > 1 {
            USERS.fetch_sub(1, Release);
            return 0;
        }
        return_if!(action >= 4, reset(guard, action, false));
        return_if!(action != 3, initialize(guard, action));
        let slot = some_or_return!(CTX.slots().get(fd as usize), MISSING);
        return_if!(slot.ticket.load(Relaxed) != fd_ticket(fd), MISSING);
        slot.detach(guard, action)
    })
    .unwrap_or(if action == 1 { 0 } else { BUSY })
}
fn initialize(guard: &mut AttachGuard, action: i32) -> i32 {
    let (late, kind) = (action == 1, [0, 2, 3][action.clamp(0, 2) as usize]);
    let map = segment::mapped();
    let (len, epoch) = map.map_or((0, 0), |hdr| (hdr.table.len(), hdr.epoch.load(Acquire)));
    return_if!(len == 0, MISSING);
    let (changed, grow) = (epoch != EPOCH.load(Relaxed), SLOT_COUNT.load(Relaxed) < len);
    return_if!(late && changed, 0);
    let rc = reset(guard, if grow || changed { 5 } else { 0 }, grow);
    return_if!(rc < 0, rc);
    if grow {
        let ptr = status!(local_bytes(len * size_of::<Slot>())).as_ptr();
        SLOTS.store(ptr, Release);
        SLOT_COUNT.store(len, Release);
    }
    EPOCH.store(epoch, Relaxed);
    return_if!(late && read_agent_epoch() != Some(epoch), 0);
    live_fds().for_each(|fd| _ = handler(fd, kind).and_then(|ent| prepare(guard, fd, &ent, late)));
    return_if!(late || kind != 0, 0);
    let err = |(idx, st): (usize, &Slot)| match st.owner.get() {
        Empty(rc @ ..0) => Some((idx as i32, rc)),
        _ => None,
    };
    let errors = CTX.slots().iter().take(len).enumerate().filter_map(err);
    let failures = errors.clone().count() as i32;
    return_if!(failures == 0, 0);
    let slots = CTX.slots();
    let errors = errors.filter(|(idx, rc)| slots[*idx as usize].reported.get() != *rc);
    let unreported = errors.clone().count() as i32;
    return_if!(unreported == 0, failures);
    let (mut buf, mut sep) = ([0u8; logger::MAX + 1], &b""[..]);
    let (mut num_a, mut num_b) = (NumBuffer::new(), NumBuffer::new());
    let total = unreported.format_into(&mut num_a).as_bytes();
    let msg = b" handler(s) could not be instantiated: ";
    let mut pos = maps::join(&mut buf, &[b"bpftime: ", total, msg]).unwrap_or(0);
    let _ = errors.clone().try_for_each(|(slot_id, err_code)| {
        let id_str = slot_id.format_into(&mut num_a).as_bytes();
        let err_str = err_code.format_into(&mut num_b).as_bytes();
        pos += maps::join(&mut buf[pos..], &[sep, id_str, b" (", err_str, b")"])?;
        sep = b", ";
        Some(())
    });
    errors.for_each(|(idx, rc)| slots[idx as usize].reported.set(rc));
    log_emit(3, &buf[..pos]);
    failures
}
pub fn refresh_samples() {
    with_attach_writer(|guard| initialize(guard, 2));
}
// The sampler only owns the table while no context handles exist.
pub fn release_samples() {
    with_attach_writer(|guard| context().is_null().then(|| reset(guard, 6, false)));
}

#[test]
fn uprobe_parser_receives_module_and_offset() {
    struct TestAttach;
    impl Attach for TestAttach {
        fn parse(&self, arg: &CStr) -> Result<usize, i32> {
            return_if!(arg.to_bytes() != b"/proc/self/exe:123", Err(INVALID));
            Ok(1)
        }
    }
    let mut handler: Handler = unsafe { core::mem::zeroed() };
    (handler.ty, handler.spill, handler.value) = (6, -1, 123);
    for (dst, &byte) in handler.name.iter_mut().zip(b"/proc/self/exe") {
        *dst = byte as c_char;
    }
    assert_eq!(parse_event(&TestAttach, &handler, false), Ok(1));
}

#[cfg(test)]
#[path = "../tests/helpers/mod.rs"]
mod tests;
