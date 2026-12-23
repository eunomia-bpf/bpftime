// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Backend objects and private data remain live through the last detach.
use super::AttachRegistry;
use crate::prog::helpers::algorithms::EFAULT;
use crate::{
    handler::storage,
    map::{Data, Key},
    prog::instruction_bytes,
    shm::segment,
    sys::{self, platform, EINVAL},
    *,
};
use core::{
    cell::Cell,
    fmt::Write,
    ptr::{copy_nonoverlapping, NonNull},
    sync::atomic::{Ordering::*, *},
};
use sys::{EBUSY, ENOMEM, ENOTSUP};
#[path = "ops.rs"]
mod ops;
pub use ops::{Ops, Register, Run};
struct Backend {
    ops: Ops,
    object: Ptr,
}
struct Context {
    registry: AttachRegistry,
    backends: [Backend; 64],
    len: usize,
    busy: ExecutionCount,
    readers: ExecutionCount,
    epoch: Cell<u64>,
    device: Cell<Ptr>,
    slots: AtomicPtr<u8>,
    slot_len: AtomicUsize,
}
// Only the busy writer touches the cells. Readers see just published.
// The mapping starts zeroed, including the Empty discriminant.
struct Slot<'a> {
    published: AtomicPtr<ProgState>,
    ticket: Cell<u64>,
    owner: Cell<Owner<'a>>,
}
#[repr(u8)]
#[derive(Clone, Copy)]
enum Owner<'a> {
    Empty(i32) = 0,
    Program(Program),
    Event(&'a Backend, Ptr),
    Link(NonNull<Link<'a>>, i32),
}
struct Link<'a> {
    bindings: [(i32, u64); 3],
    program: Program,
    backend: &'a Backend,
    cookie: Option<u64>,
    ctx: &'a Context,
    active: ExecutionCount,
}
fn valid(bindings: &[(i32, u64); 3]) -> bool {
    bindings.iter().all(|&(fd, ticket)| ticket == fd_ticket(fd))
}
pub(crate) unsafe extern "C" fn override_value(ctx: u64, v: u64) -> u64 {
    // The active callback owns both the override and its data.
    unsafe {
        let state = some_or_return!(bpftime_callback_state().as_ref(), -EINVAL as u64);
        let cb = &state.override_cb;
        some_or_return!(cb.set, -EINVAL as u64)(cb.data, ctx, v);
    }
    0
}
fn link<T>(read: impl FnOnce(&Link) -> T) -> Option<T> {
    // run pins the link for the TLS entry's lifetime. Never return a borrowed link.
    unsafe { current_link().cast::<Link>().as_ref() }.map(read)
}
pub(crate) fn callback(want_ip: bool) -> Option<u64> {
    let (c, sample) = unsafe { (bpftime_callback_state().as_ref()?, sample()) };
    if let Some(s) = sample.filter(|_| c.signal_depth == 0 || c.depth == 0) {
        return_if!(want_ip, Some(s.func_ip));
        return s.has_cookie.then_some(s.attach_cookie);
    }
    return_if!(!want_ip, link(|l| l.cookie)?);
    Some(c.ip as u64)
}
// Local objects are mapped at setup. They must never alias shared payloads.
pub(crate) fn local<T>(n: usize) -> *mut T {
    extern "C" {
        fn mmap(p: Data, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> Data;
    }
    let linux = cfg!(target_os = "linux");
    let flags = if linux { 0x22 } else { 0x1002 };
    let p = unsafe { mmap(null_mut(), n, 3, flags, -1, 0) };
    return_if!(p as isize == -1, null_mut());
    p.cast()
}
// Count only the handoff from GLOBAL to Context.readers. Close admission
// for the final reader check and unpublish, never across backend callbacks.
static ADMISSION: AtomicU32 = AtomicU32::new(0);
const CLOSED: u32 = 1 << 31;
static GLOBAL: AtomicPtr<Context> = AtomicPtr::new(null_mut());
// A link pins the context, but a reader lease also pins the slot mapping.
fn current<T>(
    frame: &mut Option<LeaseFrame>,
    use_ctx: impl FnOnce(Option<&Context>) -> T,
) -> (T, Option<Execution<'_>>) {
    let active = link(|l| core::ptr::from_ref(l.ctx));
    let ptr = active.or_else(|| {
        (ADMISSION.fetch_add(1, Acquire) & CLOSED == 0).then(|| GLOBAL.load(Acquire).cast_const())
    });
    // Admission or the active callback protects this handoff.
    let c = ptr.and_then(|p| unsafe { p.as_ref() });
    let lease = c.map(|c| Execution::enter(&c.readers, frame));
    if active.is_none() {
        ADMISSION.fetch_sub(1, Release);
    }
    (use_ctx(c), lease)
}
fn backend(c: Option<&Context>, ty: i32) -> Option<&Backend> {
    let c = c?;
    c.backends.get(c.registry.lookup(ty) as usize)
}
pub(crate) fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let stack = |b: &Backend| b.ops.stack.map(|walk| (walk, b.object));
    current(&mut None, |ctx| {
        let active = link(|l| stack(l.backend)).flatten();
        let provider = active.or_else(|| backend(ctx, 6).and_then(stack));
        let (walk, object) = some_or_return!(provider, -ENOTSUP as i32);
        let n = unsafe { walk(object, out.as_mut_ptr(), out.len()) };
        return_if!(n > out.len() as i32, -EFAULT as i32);
        n
    })
    .0
}
pub(crate) fn create_context() -> Ptr {
    let c = local::<Context>(size_of::<Context>());
    return_if!(c.is_null(), null_mut());
    GLOBAL.store(c, Release);
    c.cast()
}
impl Ops {
    /// # Safety
    /// The context must be exclusive. Keep the object and callbacks valid through detach.
    pub unsafe fn register(&self, ctx: Ptr, types: &[i32], obj: Ptr) -> i32 {
        let c = some_or_return!(unsafe { ctx.cast::<Context>().as_mut() }, INVALID);
        c.register(*self, types, obj)
    }
}
impl Context {
    fn backends(&self) -> impl Iterator<Item = &Backend> {
        self.backends.iter().take(self.len)
    }
    fn prepare(&self, fd: i32, desc: &(u64, Handler), late: bool) -> Result<Owner<'_>, i32> {
        let (ticket, h) = desc;
        let s = self.slots().get(fd as usize).ok_or(MISSING)?;
        let (old, owner) = (s.ticket.get(), s.owner.get());
        return_if!(old != 0 && old != *ticket, Err(MISSING));
        s.ticket.set(*ticket);
        return_if!(!matches!(owner, Owner::Empty(_)), Ok(owner));
        let result = match h.kind {
            3 => load(Some(self), fd, Code::Handler(desc)).map(Owner::Program),
            4 if h.ty != 1 => backend(Some(self), h.ty)
                .ok_or(MISSING)
                .and_then(|b| b.parse(h, late)),
            2 => self.attach(fd, *ticket, h, late),
            _ => Ok(Owner::Empty(0)),
        };
        s.owner.set(result.unwrap_or_else(Owner::Empty));
        if let Ok(Owner::Program(p)) = result {
            s.published.store(p, Release);
        }
        result
    }
    fn attach(&self, fd: i32, ticket: u64, h: &Handler, late: bool) -> Result<Owner<'_>, i32> {
        let (prog, event) = (handler(h.ty, 3)?, handler(h.id, 4)?);
        self.prepare(h.ty, &prog, late)?;
        let Owner::Event(backend, data) = self.prepare(h.id, &event, late)? else {
            return Err(MISSING);
        };
        let program = self.program(h.ty);
        return_if!(program.is_null(), Err(MISSING));
        let (ty, obj) = (event.1.ty, backend.object);
        let device = storage::device().filter(|d| d.types.contains(&ty) && (d.owns)(obj));
        // Finish signal compilation before handing the link to the backend.
        unsafe {
            return_if!(device.is_some() != (*program).is_device(), Err(INVALID));
            if backend.ops.signal {
                let rc = rs_load(program, true, null_mut());
                return_if!(rc < 0, Err(rc));
            }
        }
        let attach = backend.ops.attach.ok_or(MISSING)?;
        let link = Link {
            bindings: [(fd, ticket), (h.ty, prog.0), (h.id, event.0)],
            ctx: self,
            program,
            backend,
            cookie: h.has_cookie.then_some(h.value),
            active: ExecutionCount::default(),
        };
        let ptr = NonNull::new(local::<Link>(size_of::<Link>())).ok_or(-ENOMEM as i32)?;
        // Failed attach retains no callback. Success transfers ownership to the slot.
        unsafe {
            ptr.write(link);
            let id = match device {
                Some(d) => (d.attach)(&self.device, data, obj, &*program, ty),
                None => attach(obj, run, ptr.as_ptr().cast(), data, ty),
            };
            return_if!(id >= 0, Ok(Owner::Link(ptr, id)));
            sys::shm::munmap(ptr.as_ptr().cast(), size_of::<Link>());
            Err(id)
        }
    }
    fn register(&mut self, ops: Ops, types: &[i32], obj: Ptr) -> i32 {
        let first = some_or_return!(types.first(), INVALID);
        return_if!(ops.attach.is_none() || ops.detach.is_none(), INVALID);
        return_if!(ops.parse.is_none() || ops.free.is_none(), INVALID);
        let duplicate = !obj.is_null() && self.backends().any(|b| b.object == obj);
        return_if!(duplicate, -sys::EEXIST as i32);
        let Some(b) = self.backends.get_mut(self.len) else {
            return_if!(self.registry.lookup(*first) >= 0, -sys::EEXIST as i32);
            return -ENOMEM as i32;
        };
        *b = Backend { ops, object: obj };
        let rc = self.registry.publish(types, self.len as u32);
        return_if!(rc != 0, rc);
        self.len += 1;
        0
    }
}
pub unsafe fn bpftime_backend(ctx: Ptr, ty: i32) -> Ptr {
    backend(unsafe { ctx.cast::<Context>().as_ref() }, ty).map_or(null_mut(), |b| b.object)
}
pub unsafe fn bpftime_program(ctx: Ptr, fd: i32) -> Program {
    let c = some_or_return!(unsafe { ctx.cast::<Context>().as_ref() }, null_mut());
    let mut frame = None;
    let _lease = Execution::enter(&c.readers, &mut frame);
    c.program(fd)
}
impl Context {
    fn shutdown(&self, close: bool) {
        // Detach drains patched kernels before releasing their mailbox.
        unsafe {
            if close {
                let destroy = |b: &Backend| b.ops.destroy.map_or((), |f| f(b.object));
                self.backends().for_each(destroy);
            }
            let state = self.device.replace(null_mut());
            if let Some(d) = storage::device().filter(|_| !state.is_null()) {
                (d.release)(state);
            }
        }
    }
    fn grow(&self, n: usize) -> Result<(), i32> {
        let len = self.slot_len.load(Acquire);
        return_if!(n <= len, Ok(()));
        let (_, busy) = self.readers.withdraw(&self.slot_len);
        let bytes = n * size_of::<Slot>();
        let p = if busy { null_mut() } else { local::<u8>(bytes) };
        if p.is_null() {
            self.slot_len.store(len, Release);
            return Err(if busy { -EBUSY as i32 } else { -ENOMEM as i32 });
        }
        if len != 0 {
            let old = self.slots.load(Acquire);
            let used = len * size_of::<Slot>();
            unsafe {
                copy_nonoverlapping(old, p, used);
                sys::shm::munmap(old, used);
            }
        }
        self.slots.store(p, Release);
        self.slot_len.store(n, Release);
        Ok(())
    }
    fn slots(&self) -> &[Slot<'_>] {
        let len = self.slot_len.load(SeqCst);
        return_if!(len == 0, &[]);
        let ptr = self.slots.load(Acquire);
        // The writer or a reader lease keeps this mapping live.
        unsafe { core::slice::from_raw_parts(ptr.cast(), len) }
    }
    fn program(&self, fd: i32) -> Program {
        let slot = some_or_return!(self.slots().get(fd as usize), null_mut());
        let p = slot.published.load(SeqCst);
        let prog = some_or_return!(unsafe { p.as_ref() }, null_mut());
        return_if!(prog.ticket != fd_ticket(fd), null_mut());
        p
    }
}

// The high half identifies the process generation. A child can invalidate
// every inherited count without walking slots another thread was replacing.

#[derive(Default)]
struct ExecutionCount(AtomicU64);
impl ExecutionCount {
    fn pin(&self) {
        return_if!(self.acquire(false));
        self.0.fetch_add(1, SeqCst);
    }
    fn acquire(&self, exclusive: bool) -> bool {
        let generation = u64::from(PROCESS.fork_gen.load(Relaxed));
        let old = self.0.load(Relaxed);
        let inherited = old >> 32 != generation;
        return_if!(!inherited && (!exclusive || old as u32 != 0), false);
        let first = (generation << 32) | 1;
        self.0.compare_exchange(old, first, SeqCst, Relaxed).is_ok()
    }
    fn busy(&self) -> bool {
        self.count() != 0
    }
    // A prior lease pins the old publication. Later readers see zero
    // until the writer publishes a new length or callback head.
    fn withdraw(&self, publication: &AtomicUsize) -> (usize, bool) {
        let old = publication.swap(0, SeqCst);
        (old, old != 0 && self.busy())
    }
    fn drain(&self) {
        while self.busy() {
            core::hint::spin_loop();
        }
    }
    fn count(&self) -> u32 {
        let word = self.0.load(SeqCst);
        return_if!((word >> 32) as u32 != PROCESS.fork_gen.load(Relaxed), 0);
        word as u32
    }
}
pub(crate) struct LeaseFrame {
    count: *const ExecutionCount,
    prev: Ptr,
}
pub(crate) struct Execution<'a>(&'a LeaseFrame, &'a AtomicU64);
use sys::task::leases;
// Each frame pins its count until this thread pops the frame.
fn visit_leases(mut visit: impl FnMut(&ExecutionCount)) {
    let mut p = leases().map_or(null_mut(), |h| h.load(Acquire));
    unsafe {
        while let Some(frame) = p.cast::<LeaseFrame>().as_ref() {
            visit(&*frame.count);
            p = frame.prev;
        }
    }
}
impl<'a> Execution<'a> {
    fn enter(count: &'a ExecutionCount, slot: &'a mut Option<LeaseFrame>) -> Self {
        count.pin();
        Self::push(count, slot)
    }
    fn push(count: &'a ExecutionCount, slot: &'a mut Option<LeaseFrame>) -> Self {
        let head = leases();
        let prev = head.map_or(null_mut(), |h| h.load(Acquire));
        let frame = slot.insert(LeaseFrame { count, prev });
        if let Some(h) = head {
            h.store(core::ptr::from_mut(frame).cast(), Release);
        }
        Self(frame, &count.0)
    }
}
impl Drop for Execution<'_> {
    fn drop(&mut self) {
        if let Some(h) = leases() {
            h.store(self.0.prev, Release);
        }
        self.1.fetch_sub(1, AcqRel);
    }
}
// Patches outlive the contexts that own their callbacks. Only the writer
// edits cells. Publish at the tail, withdraw the head before reusing links.
const LIMIT: usize = 1024;
struct Probe {
    owner: AtomicPtr<c_void>,
    site: AtomicUsize,
    next: AtomicUsize,
    callback: Cell<Option<(i32, i32, Run, Ptr)>>,
}
pub struct Hook {
    patch: Cell<(Ptr, Ptr, i32)>,
    head: AtomicUsize,
    readers: ExecutionCount,
    waiting: AtomicU32,
    retired: AtomicBool,
}
struct Hooks {
    sites: [Hook; LIMIT],
    links: [Probe; LIMIT],
    id: Cell<i32>,
    writer: AtomicU32,
}
unsafe impl Sync for Hooks {}
static HOOKS: Hooks = unsafe { core::mem::zeroed() };
// Idle, writer, writer with cleanup pending, or an interrupted child snapshot.
const PENDING: u32 = 2;
const FROZEN: u32 = 3;
type Update = fn(Ptr, bool) -> i32;
type HookCallback = (i32, Run, Ptr);
fn owner_key(owner: Ptr) -> Ptr {
    let key = core::ptr::from_ref(&HOOKS).cast_mut().cast();
    NonNull::new(owner).map_or(key, NonNull::as_ptr)
}
impl Hook {
    fn links(head: usize) -> impl Iterator<Item = &'static Probe> {
        let get = |i: usize| HOOKS.links.get(i.wrapping_sub(1));
        core::iter::successors(get(head), move |p| get(p.next.load(Acquire)))
    }
    pub fn dispatch(
        &self,
        update: Update,
        call: impl FnOnce(&mut dyn Iterator<Item = HookCallback>),
    ) {
        return_if!(HOOKS.writer.load(Acquire) == FROZEN);
        let mut frame = None;
        let lease = Execution::enter(&self.readers, &mut frame);
        let links = Self::links(self.head.load(SeqCst));
        call(&mut links.filter_map(|p| {
            let (_, kind, run, data) = p.callback.get()?;
            (!p.owner.load(SeqCst).is_null()).then_some((kind, run, data))
        }));
        drop(lease);
        if self.retired.load(SeqCst) && !self.readers.busy() {
            Self::request(update);
        }
    }
    fn write(update: Update, edit: impl FnOnce() -> i32) -> i32 {
        let w = &HOOKS.writer;
        return_if!(!PROCESS.fork_ready.load(Acquire), -ENOTSUP as i32);
        return_if!(w.compare_exchange(0, 1, Acquire, Relaxed).is_err(), -16);
        let rc = edit();
        Self::release(update);
        rc
    }
    fn release(update: Update) {
        let w = &HOOKS.writer;
        // A concurrent destruction hands cleanup to this writer.
        for _ in 0..128 {
            return_if!(w.fetch_sub(1, AcqRel) != PENDING);
            for h in HOOKS.sites.iter().filter(|h| h.retired.load(Acquire)) {
                h.remove(0, update);
            }
        }
        w.store(0, Release);
    }
    /// # Safety
    /// Keep the callback and data valid until successful detach or owner destruction.
    /// The installer must retain a non-null handle even after a failed patch.
    pub unsafe fn attach(
        owner: Ptr,
        callback: HookCallback,
        pc: Ptr,
        update: Update,
        install: impl FnOnce(&Hook, &mut Ptr, bool) -> i32,
    ) -> i32 {
        let (kind, run, data) = callback;
        Self::write(update, || {
            let sites = || HOOKS.sites.iter().enumerate();
            let find = |pc| sites().find(|(_, h)| h.patch.get().0 == pc);
            let (index, h) = some_or_return!(find(pc).or_else(|| find(null_mut())), -28);
            let mut slots = HOOKS.links.iter().enumerate();
            let (i, p) = some_or_return!(slots.find(|(_, p)| p.callback.get().is_none()), -28);
            let id = some_or_return!(HOOKS.id.get().checked_add(1), -28);
            let (_, mut handle, fault) = h.patch.get();
            return_if!(fault != 0, fault);
            let head = h.head.load(Relaxed);
            let rc = install(h, &mut handle, head == 0);
            if !handle.is_null() && h.patch.get().1.is_null() {
                h.patch.set((pc, handle, rc));
            }
            return_if!(rc < 0, rc);
            HOOKS.id.set(id);
            p.callback.set(Some((id, kind, run, data)));
            p.site.store(index, Relaxed);
            p.next.store(0, Relaxed);
            p.owner.store(owner_key(owner), Release);
            let tail = Self::links(head).last().map_or(&h.head, |p| &p.next);
            tail.store(i + 1, Release);
            id
        })
    }
    fn remove(&self, id: i32, update: Update) -> i32 {
        return_if!(id != 0 && self.readers.busy(), -16);
        let (head, busy) = self.readers.withdraw(&self.head);
        let first = AtomicUsize::new(head);
        let edit = || {
            return_if!(busy && id != 0, -16);
            // Mark exactly the revocations observed here. A later destroy
            // requests another pass, including a possible leave transition.
            if !busy {
                self.retired.swap(false, SeqCst);
            }
            return_if!(head == 0, 0);
            let (mut live, mut leave) = (false, false);
            for p in Self::links(head) {
                if p.owner.load(Acquire).is_null() {
                    p.site.store(LIMIT, Relaxed);
                } else if let Some((other, kind, ..)) = p.callback.get() {
                    live |= other != id;
                    leave |= other != id && kind == 7;
                }
            }
            if !leave {
                let rc = update(self.patch.get().1, live || busy);
                return_if!(rc < 0, rc);
            }
            return_if!(busy, 0);
            let mut prev = &first;
            for p in Self::links(head) {
                if p.site.load(Relaxed) == LIMIT || p.callback.get().is_some_and(|c| c.0 == id) {
                    prev.store(p.next.load(Relaxed), Relaxed);
                    p.owner.store(null_mut(), Release);
                    p.callback.set(None);
                } else {
                    prev = &p.next;
                }
            }
            0
        };
        let rc = edit();
        self.head.store(first.into_inner(), Release);
        if rc < 0 && !busy {
            self.retired.store(true, Release);
        }
        rc
    }
    pub fn detach(owner: Ptr, id: i32, update: Update) -> i32 {
        let owner = owner_key(owner);
        for _ in 0..128 {
            let rc = Self::write(update, || {
                let p = HOOKS.links.iter().find(|p| {
                    p.owner.load(Acquire) == owner && p.callback.get().is_some_and(|c| c.0 == id)
                });
                let p = some_or_return!(p, MISSING);
                let h = some_or_return!(HOOKS.sites.get(p.site.load(Relaxed)), MISSING);
                h.remove(id, update)
            });
            return_if!(rc != -16, rc);
            core::hint::spin_loop();
        }
        -16
    }
    fn request(update: Update) {
        let w = &HOOKS.writer;
        if w.load(Acquire) != FROZEN && w.swap(PENDING, AcqRel) == 0 {
            Self::release(update);
        }
    }
    pub fn destroy(owner: Ptr, update: Update) {
        let owner = owner_key(owner);
        let frozen = HOOKS.writer.load(Acquire) == FROZEN;
        let revoke = |p: &Probe| {
            return_if!(p.owner.load(Acquire) != owner, None);
            let index = p.site.load(Relaxed);
            p.owner
                .compare_exchange(owner, null_mut(), SeqCst, Relaxed)
                .ok()?;
            HOOKS.sites.get(index).filter(|_| !frozen)
        };
        let mut pinned = None;
        visit_leases(|c| {
            pinned = pinned.or_else(|| HOOKS.sites.iter().find(|h| core::ptr::eq(c, &h.readers)));
        });
        for h in HOOKS.links.iter().filter_map(revoke) {
            h.retired.store(true, SeqCst);
            if !pinned.is_some_and(|p| core::ptr::eq(h, p)) {
                h.readers.drain();
            }
        }
        return_if!(frozen);
        Self::request(update);
        // Reentrant destroyers on one site must leave the drain together.
        if let Some(h) = pinned {
            let group = &h.waiting;
            let parity = group.fetch_add(2, AcqRel) & 1;
            loop {
                let n = group.load(Acquire);
                return_if!(n & 1 != parity);
                if h.readers.count() <= n >> 1 {
                    let release = group.compare_exchange(n, parity ^ 1, AcqRel, Acquire);
                    return_if!(release.is_ok());
                }
                core::hint::spin_loop();
            }
        }
    }
    /// # Safety
    /// Exclude all outstanding calls and returns before freeing a handle.
    pub unsafe fn reclaim(update: Update, free: impl Fn(Ptr) -> i32) -> i32 {
        Self::write(update, || {
            let reclaim = |h: &Hook| {
                let (_, handle, _) = h.patch.get();
                return_if!(handle.is_null(), 0);
                if h.retired.load(Acquire) {
                    h.remove(0, update);
                }
                return_if!(h.head.load(Relaxed) != 0 || h.readers.busy(), -16);
                let rc = free(handle);
                if rc == 0 {
                    h.patch.set(Default::default());
                }
                rc
            };
            HOOKS.sites.iter().map(reclaim).fold(0, i32::min)
        })
    }
}
// Published after arming, withdrawn before detach or exit. The fork handler
// and the loader share this PID so neither can revive a detached session.
pub static ACTIVE_PRELOAD_PID: AtomicI32 = AtomicI32::new(0);

#[cfg(target_os = "linux")]
static SINGLE_THREADED: AtomicBool = AtomicBool::new(false);

pub(crate) extern "C" fn before_fork() {
    // A writer may still race the snapshot. Bound preparation and let
    // the child reject any incomplete edit without entering the backend.
    for _ in 0..128 {
        if HOOKS.writer.load(Acquire) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
    // Check the parent, including threads that never entered a callback.
    #[cfg(target_os = "linux")]
    SINGLE_THREADED.store(
        ACTIVE_PRELOAD_PID.load(Acquire) != 0 && sys::helpers::single_threaded(),
        Relaxed,
    );
}

pub(crate) unsafe extern "C" fn after_fork() {
    if HOOKS.writer.load(Acquire) != 0 {
        HOOKS.writer.store(FROZEN, Release);
    } else if HOOKS.id.get() != 0 {
        for h in &HOOKS.sites {
            h.waiting.store(0, Relaxed);
        }
    }
    unsafe { sys::task::reset_identity() };
    #[cfg(target_os = "linux")]
    if bpftime_mode() == 1 && !GLOBAL.load(Acquire).is_null() {
        // The inherited mapping is already live. Join its atomic peer set
        // without opening the segment again or entering a backend.
        let pid = local_pid();
        if ACTIVE_PRELOAD_PID.swap(0, AcqRel) != 0
            && SINGLE_THREADED.load(Relaxed)
            && bpftime_global_shm_is_initialized()
            && bpftime_agent_pid(pid, true)
        {
            ACTIVE_PRELOAD_PID.store(pid, Release);
        } else {
            // Detached or unable to join. Keep the child inert.
            bind_log_ring(null_mut());
            shm::session::INITIALIZED.store(false, Release);
            unsafe { segment::close_session() };
        }
    }
    ADMISSION.store(0, Relaxed);
    // Re-pin each surviving frame, including nested leases on the same count.
    visit_leases(ExecutionCount::pin);
    if let Some(k) = kernel() {
        unsafe { (k.after_fork)() };
    }
}
pub unsafe fn exec_sample<T>(ctx: Ptr, fd: i32, ticket: u64, sample: &PerfSample, data: &mut [T]) {
    return_if!(ctx.is_null());
    let t = tls();
    return_if!(t.is_null());
    // Keep only the sample field's address across nested callbacks.
    let (c, slot) = unsafe { (&*ctx.cast::<Context>(), &raw mut (*t).sample) };
    let old = unsafe { slot.replace(sample) };
    for retry in [false, true] {
        if retry {
            pass(c, 2, -1);
        }
        let mut frame = None;
        let _lease = Execution::enter(&c.readers, &mut frame);
        if let Some(p) = unsafe { c.program(fd).as_ref() } {
            if ticket == 0 || p.ticket == ticket {
                let ctx = data.as_mut_ptr().cast();
                unsafe { rs_exec(p, ctx, size_of_val(data), &mut 0, false, null_mut()) };
            }
            break;
        }
    }
    unsafe { slot.write(old) };
}
pub(crate) fn attached_program(
    fd: i32,
    frame: &mut Option<LeaseFrame>,
) -> (*const ProgState, Option<Execution<'_>>) {
    current(frame, |c| c.map_or(core::ptr::null(), |c| c.program(fd)))
}
pub(crate) unsafe fn destroy_program(owner: Key) {
    return_if!(owner.is_null());
    let p = owner.cast_mut();
    unsafe {
        let prog = &mut *p.cast::<ProgState>();
        rs_prog_unload(prog, true);
        sys::shm::munmap(p, size_of::<ProgState>() + 40 + prog.count * 8);
    }
}
unsafe extern "C" fn register(p: Ptr, id: u32, name: Name, f: Ptr) -> i32 {
    return_if!(p.is_null() || name.is_null() || f.is_null(), INVALID);
    unsafe { register_helper(&mut *p.cast(), id, name, f) }
}
// Snapshot the handler before callbacks can release or reuse its descriptor.
fn handler(fd: i32, kind: i32) -> Result<(u64, Handler), i32> {
    let ticket = fd_ticket(fd);
    let h = handler_fields(fd, kind, |h| *h).ok_or(MISSING)?;
    return_if!(!matches!(h.kind, 2..=4), Err(MISSING));
    return_if!(ticket == 0 || ticket != fd_ticket(fd), Err(MISSING));
    Ok((ticket, h))
}
enum Code<'a> {
    Handler(&'a (u64, Handler)),
    #[cfg(target_os = "linux")]
    Iterator(&'a CStr, &'a [u8]),
}
// Compile the iterator's validated private copy before publishing the descriptor.
#[cfg(target_os = "linux")]
pub unsafe fn iter_prepare(fd: i32, name: &CStr, code: &[u8]) -> Result<Program, i32> {
    load(None, fd, Code::Iterator(name, code))
}
fn load(c: Option<&Context>, fd: i32, code: Code<'_>) -> Result<Program, i32> {
    let (ticket, name, name_len, data, count) = match code {
        Code::Handler((ticket, h)) => {
            let data: Key = h.data();
            return_if!(h.aux == 0 || h.len / 8 != h.aux, Err(INVALID));
            (Some(*ticket), h.name.as_ptr(), 40, data, h.aux)
        }
        #[cfg(target_os = "linux")]
        Code::Iterator(name, bytes) => {
            let n = bytes.len();
            return_if!(n == 0 || !n.is_multiple_of(8), Err(INVALID));
            let len = name.to_bytes().len().min(39);
            (None, name.as_ptr(), len, bytes.as_ptr(), n / 8)
        }
    };
    let bytes = instruction_bytes(data, count)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or(INVALID)?;
    let p = local::<ProgState>(size_of::<ProgState>() + 40 + bytes);
    return_if!(p.is_null(), Err(-ENOMEM as i32));
    // Both sources cover the copy. Only this fresh private mapping is writable.
    unsafe {
        let owner = p.cast();
        let label = p.add(1).cast::<c_char>();
        let prog = &mut *p;
        copy_nonoverlapping(name, label, name_len);
        prog.name = label;
        prog.owner = owner;
        prog.count = count;
        prog.data = label.add(40).cast();
        copy_nonoverlapping(data, prog.data, bytes);
        prog.cuda = storage::device().is_some_and(|d| {
            d.types
                .iter()
                .find_map(|&ty| backend(c, ty))
                .is_some_and(|b| (d.owns)(b.object))
        });
        rs_prog_init(prog, (*config_ptr()).vm_name.as_ptr());
        prog.fd = fd;
        // Helpers borrow the unpublished VM synchronously.
        let error = c.into_iter().flat_map(Context::backends).find_map(|b| {
            let rc = b.ops.helpers?(b.object, register, p.cast());
            (rc < 0).then_some(rc)
        });
        let rc = error.unwrap_or_else(|| load_program(&mut *p));
        return_if!(
            rc >= 0 && ticket.is_none_or(|t| t != 0 && t == fd_ticket(fd)),
            Ok(p)
        );
        destroy_program(owner);
        Err(if rc < 0 { rc } else { MISSING })
    }
}
pub(crate) fn create_program(fd: i32) -> Program {
    let h = some_or_return!(handler(fd, 3).ok(), null_mut());
    let code = Code::Handler(&h);
    current(&mut None, |c| load(c, fd, code).unwrap_or(null_mut())).0
}
unsafe extern "C" fn run(data: Ptr, mem: Ptr, n: usize, out: *mut u64) -> i32 {
    let l = some_or_return!(unsafe { data.cast::<Link>().as_ref() }, INVALID);
    let t = some_or_return!(platform::tls(), -sys::ENOSPC as i32);
    let mut frame = None;
    let _lease = Execution::enter(&l.active, &mut frame);
    return_if!(!valid(&l.bindings), MISSING);
    let signal = l.backend.ops.signal;
    let missing = if signal { -ENOTSUP as i32 } else { INVALID };
    let out = some_or_return!(unsafe { out.as_mut() }, missing);
    let prev = t.entry.replace((mem as u64, n, data));
    let rc = unsafe { with_window(|| rs_exec(&*l.program, mem, n, out, signal, data)) };
    t.entry.set(prev);
    rc
}
struct Message<'a>(core::slice::IterMut<'a, u8>);
impl Message<'_> {
    fn append(&mut self, bytes: &[u8]) -> core::fmt::Result {
        for &b in bytes {
            *self.0.next().ok_or(core::fmt::Error)? = b;
        }
        Ok(())
    }
}
impl Write for Message<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.append(s.as_bytes())
    }
}
impl Backend {
    fn parse(&self, h: &Handler, late: bool) -> Result<Owner<'_>, i32> {
        let (obj, mut arg) = (self.object, h.label());
        let mut buf = [0u8; 2070];
        if !h.custom && !matches!(h.ty, 8 | 9) {
            let mut text = Message(buf.iter_mut());
            if h.ty != 2 {
                // The handler owns the label, including spilled names.
                let bytes = unsafe {
                    let mapped = self.ops.mapped;
                    return_if!(late && mapped.is_some_and(|f| !f(obj, arg)), Err(MISSING));
                    name_bytes(arg)
                };
                return_if!(bytes.len() >= 2048, Err(MISSING));
                text.append(bytes).map_err(|_| MISSING)?;
                text.write_char(':').map_err(|_| MISSING)?;
            }
            write!(text, "{}", h.value).map_err(|_| MISSING)?;
            arg = buf.as_ptr().cast()
        }
        let mut data = null_mut();
        let rc = unsafe { self.ops.parse.ok_or(MISSING)?(obj, arg, &mut data) };
        return_if!(rc < 0, Err(rc));
        Ok(Owner::Event(self, data))
    }
}
impl Slot<'_> {
    fn unpublish(&self) -> bool {
        return_if!(!matches!(self.owner.get(), Owner::Program(_)), false);
        self.published.store(null_mut(), SeqCst);
        self.ticket.set(0);
        true
    }
    fn detach(&self, action: i32, retiring: bool) -> i32 {
        let Owner::Link(ptr, id) = self.owner.get() else {
            return if action == 3 { MISSING } else { 0 };
        };
        // Only a successful detach or final backend destruction drains the link.
        let rc = unsafe {
            let l = ptr.as_ref();
            let remove = action != 0 || !valid(&l.bindings);
            return_if!((remove || retiring) && l.active.busy(), -EBUSY as i32);
            return_if!(!remove, 0);
            some_or_return!(l.backend.ops.detach, INVALID)(l.backend.object, id)
        };
        if rc >= 0 {
            self.clear();
        }
        return_if!(action == 6 && rc != -EBUSY as i32, 0);
        rc
    }
    fn clear(&self) {
        self.ticket.set(0);
        // Detach or backend destruction has quiesced links. Programs
        // are unpublished and all readers have drained before reclamation.
        unsafe {
            match self.owner.replace(Owner::Empty(0)) {
                Owner::Link(ptr, _) => {
                    ptr.as_ref().active.drain();
                    sys::shm::munmap(ptr.as_ptr().cast(), size_of::<Link>());
                }
                Owner::Event(b, data) => b.ops.free.map_or((), |free| free(data)),
                Owner::Program(p) => destroy_program(p.cast()),
                Owner::Empty(_) => {}
            }
        }
    }
}
fn quiescent(c: &Context, close: bool) -> bool {
    return_if!(!close, !c.readers.busy());
    let gate = ADMISSION.compare_exchange(0, CLOSED, Acquire, Relaxed);
    return_if!(gate.is_err(), false);
    let idle = !c.readers.busy();
    if idle {
        let ptr = core::ptr::from_ref(c).cast_mut();
        let _ = GLOBAL.compare_exchange(ptr, null_mut(), AcqRel, Acquire);
    }
    // A rejected reader may still be subtracting its count.
    ADMISSION.fetch_and(!CLOSED, Release);
    idle
}
fn reset(c: &Context, action: i32) -> i32 {
    let (refresh, close) = (action == 0, action == 6);
    let slots = c.slots();
    let (mut retiring, mut changed) = (false, false);
    if refresh {
        for (i, s) in slots.iter().enumerate() {
            let t = s.ticket.get();
            if t == 0 || t != fd_ticket(i as i32) {
                changed |= t != 0 || !matches!(s.owner.get(), Owner::Empty(_));
                s.ticket.set(0);
                retiring |= s.unpublish();
            }
        }
        return_if!(!changed, 0);
    }
    for s in slots {
        let rc = s.detach(action, retiring);
        return_if!(rc < 0, rc);
    }
    return_if!(action == 4, 0);
    // A reader pins before withdrawal or sees the empty publication.
    if refresh {
        return_if!(retiring && c.readers.busy(), -EBUSY as i32);
    } else {
        for slot in slots {
            slot.unpublish();
        }
        return_if!(!quiescent(c, close), -EBUSY as i32);
        c.shutdown(close);
    }
    let retired = slots.iter().filter(|s| !refresh || s.ticket.get() == 0);
    retired.for_each(Slot::clear);
    0
}
fn pass(c: &Context, action: i32, fd: i32) -> i32 {
    let late = action == 1;
    return_if!(!c.busy.acquire(true), if late { 0 } else { -EBUSY as i32 });
    let mut frame = None;
    let _guard = Execution::push(&c.busy, &mut frame);
    if action == 3 {
        let s = some_or_return!(c.slots().get(fd as usize), MISSING);
        return_if!(s.ticket.get() != fd_ticket(fd), MISSING);
        return s.detach(action, false);
    }
    return_if!(action >= 4, reset(c, action));
    let kind = match action {
        0 => 0,
        1 => 2,
        _ => 3,
    };
    let (n, epoch) = segment::with_mapped((0, 0), |h| (h.count, h.epoch.load(Acquire)));
    return_if!(n == 0, MISSING);
    let changed = epoch != c.epoch.get();
    return_if!(late && changed, 0);
    let rc = reset(c, if changed { 5 } else { 0 });
    return_if!(rc < 0, rc);
    c.epoch.set(epoch);
    status!(c.grow(n));
    let apply = || {
        return_if!(late && read_agent_epoch() != Some(epoch), 0);
        for fd in live_fds() {
            let _ = handler(fd, kind).and_then(|desc| c.prepare(fd, &desc, late));
        }
        0
    };
    return_if!(late, with_shm_lock(apply).max(0));
    apply();
    return_if!(kind != 0, 0);
    let slots = c.slots().iter().take(n);
    let errors = slots.enumerate().filter_map(|(i, s)| match s.owner.get() {
        Owner::Empty(rc) if rc < 0 => Some((i, rc)),
        _ => None,
    });
    let failures = errors.clone().count() as i32;
    return_if!(failures == 0, 0);
    let mut bytes = [0u8; logger::MAX];
    let mut text = Message(bytes.iter_mut());
    let prefix = "handler(s) could not be instantiated: ";
    let _ = write!(text, "bpftime: {failures} {prefix}");
    let _ = errors.enumerate().try_for_each(|(index, (i, rc))| {
        let sep = if index == 0 { "" } else { ", " };
        write!(text, "{sep}{i} ({rc})")
    });
    let n = logger::MAX - text.0.len();
    unsafe { log_emit(3, bytes.get(..n).unwrap_or_default()) };
    failures
}
pub unsafe fn ctx_run(ctx: Ptr, action: i32, fd: i32) -> i32 {
    let c = some_or_return!(unsafe { ctx.cast::<Context>().as_ref() }, INVALID);
    pass(c, action, fd)
}
pub(crate) unsafe fn close_context(ctx: Ptr) -> i32 {
    let c = some_or_return!(unsafe { ctx.cast::<Context>().as_ref() }, 0);
    let rc = pass(c, 6, -1);
    return_if!(rc < 0, rc);
    // The context is unpublished and all readers have drained.
    unsafe {
        let len = c.slot_len.load(Acquire);
        if len != 0 {
            sys::shm::munmap(c.slots.load(Acquire), len * size_of::<Slot>());
        }
        sys::shm::munmap(ctx.cast(), size_of::<Context>());
    }
    0
}
#[test]
fn uprobe_parser_receives_module_and_offset() {
    unsafe extern "C" fn parse(_: Ptr, arg: Name, _: *mut Ptr) -> i32 {
        return_if!(unsafe { name_bytes(arg) } != b"/proc/self/exe:123", INVALID);
        0
    }
    // Empty ops and an inline handler with no spilled name.
    let (mut backend, mut h): (Backend, Handler) = unsafe { core::mem::zeroed() };
    backend.ops.parse = Some(parse);
    h.ty = 6;
    h.spill = -1;
    h.value = 123;
    for (dst, &b) in h.name.iter_mut().zip(b"/proc/self/exe") {
        *dst = b as c_char;
    }
    assert!(backend.parse(&h, false).is_ok());
}

#[cfg(test)]
#[path = "../tests/helpers/mod.rs"]
mod tests;
