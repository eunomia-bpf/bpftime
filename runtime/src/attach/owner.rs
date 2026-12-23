// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Backend objects and private data remain live through the last detach.
use crate::{
    handler::storage,
    map::{Data, Key},
    prog::instruction_bytes,
    shm::segment,
    sys::{self, platform, EFAULT, EINVAL},
    *,
};
use core::{
    cell::{Cell, UnsafeCell},
    fmt::Write,
    ptr::{copy_nonoverlapping, NonNull},
    sync::atomic::{Ordering::*, *},
};
use sys::{EBUSY, ENOMEM, ENOTSUP};
#[path = "ops.rs"]
mod ops;
pub use ops::{Ops, Register, Run};
struct Backend {
    types: core::ops::Range<usize>,
    ops: Ops,
    object: Ptr,
    points: Option<Points<i32>>,
}
struct Context {
    len: AtomicUsize,
    types: [AtomicI32; 64],
    backends: [UnsafeCell<Backend>; 64],
    users: AtomicUsize,
    device: Cell<Ptr>,
    epoch: AtomicU64,
    slots: AtomicPtr<u8>,
    slot_len: AtomicUsize,
}
// WRITER owns the cells. Release publication of len and slot_len exposes
// initialized entries. The last close withdraws both before recycling them.
unsafe impl Sync for Context {}
static CTX: Context = unsafe { core::mem::zeroed() };
// Only the busy writer touches the cells. Readers see just published.
// The mapping starts zeroed, including the Empty discriminant.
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
}
pub use super::{Dispatch, Points, UPROBE_TYPES};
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
// Fresh private mapping, including optional trailing program or slot data.
pub fn local<T>(value: T) -> Result<NonNull<T>, i32> {
    // All supported targets map at least 4 KiB pages.
    return_if!(align_of::<T>() > 4096, Err(INVALID));
    let p = local_bytes::<T>(size_of::<T>())?;
    unsafe { p.write(value) };
    Ok(p)
}
pub(crate) fn local_bytes<T>(n: usize) -> Result<NonNull<T>, i32> {
    extern "C" {
        fn mmap(p: Data, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> Data;
    }
    let linux = cfg!(target_os = "linux");
    let flags = if linux { 0x22 } else { 0x1002 };
    let p = unsafe { mmap(null_mut(), n, 3, flags, -1, 0) };
    return_if!(p as isize == -1, Err(-ENOMEM as i32));
    NonNull::new(p.cast()).ok_or(-ENOMEM as i32)
}
static WRITER: ExecutionCount = ExecutionCount(AtomicU64::new(0));
static READERS: ExecutionCount = ExecutionCount(AtomicU64::new(0));
fn context() -> Ptr {
    return_if!(CTX.users.load(SeqCst) == 0, null_mut());
    (&raw const CTX).cast_mut().cast()
}
pub fn with_attach_writer<T>(f: impl FnOnce() -> T) -> Option<T> {
    return_if!(!WRITER.acquire(true), None);
    let mut frame = None;
    let _writer = Execution::push(&WRITER, &mut frame);
    Some(f())
}
fn current<T>(read: impl FnOnce() -> T) -> T {
    let mut frame = None;
    let _lease = Execution::enter(&READERS, &mut frame);
    read()
}
fn backend(ty: i32) -> Option<&'static Backend> {
    CTX.backends().find(|b| {
        b.types
            .clone()
            .any(|i| CTX.types.get(i).is_some_and(|id| id.load(Relaxed) == ty))
    })
}
pub(crate) fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let stack = |b: &Backend| b.ops.stack.map(|walk| (walk, b.object));
    current(|| {
        let active = link(|l| stack(l.backend)).flatten();
        let provider = active.or_else(|| CTX.backends().find_map(stack));
        let (walk, object) = some_or_return!(provider, -ENOTSUP as i32);
        let n = unsafe { walk(object, out.as_mut_ptr(), out.len()) };
        return_if!(n > out.len() as i32, -EFAULT as i32);
        n
    })
}
pub(crate) fn create_context() -> Ptr {
    with_attach_writer(|| {
        CTX.users.fetch_add(1, Release);
        context()
    })
    .unwrap_or(null_mut())
}
impl Ops {
    /// Keep the context, object and callbacks live through detach.
    pub unsafe fn register(&self, ctx: Ptr, types: &[i32], obj: Ptr) -> i32 {
        unsafe { self.install(ctx, types, obj, None::<fn()>) }
    }
    /// Adapters supplying an initializer manage their own grouped Points.
    pub unsafe fn install(
        &self,
        ctx: Ptr,
        types: &[i32],
        obj: Ptr,
        init: Option<impl FnOnce()>,
    ) -> i32 {
        return_if!(self.attach.is_none() || self.detach.is_none(), INVALID);
        return_if!(self.parse.is_none() || self.free.is_none(), INVALID);
        self.publish(ctx, types, obj, init)
    }
    fn publish(&self, ctx: Ptr, types: &[i32], obj: Ptr, init: Option<impl FnOnce()>) -> i32 {
        with_attach_writer(|| {
            return_if!(ctx.is_null() || types.is_empty(), INVALID);
            return_if!(ctx != context(), INVALID);
            let c = &CTX;
            let duplicate = !obj.is_null() && c.backends().any(|b| b.object == obj);
            return_if!(duplicate, -sys::EEXIST as i32);
            let start = c.backends().last().map_or(0, |b| b.types.end);
            for (i, &ty) in types.iter().enumerate() {
                let exists = backend(ty).is_some() || types.iter().take(i).any(|&v| v == ty);
                return_if!(exists, -sys::EEXIST as i32);
                some_or_return!(c.types.get(start + i), -ENOMEM as i32).store(ty, Relaxed);
            }
            let n = c.len.load(Relaxed);
            let slot = some_or_return!(c.backends.get(n), -ENOMEM as i32);
            let types = start..start + types.len();
            let b = Backend {
                ops: *self,
                object: obj,
                types,
                points: init.is_none().then(Points::new),
            };
            if let Some(f) = init {
                f();
            }
            // WRITER initializes one unpublished slot. A single release publishes all aliases.
            unsafe { slot.get().write(b) };
            c.len.store(n + 1, Release);
            0
        })
        .unwrap_or(-EBUSY as i32)
    }
}
fn prepare(fd: i32, desc: &(u64, Handler), late: bool) -> Result<Owner, i32> {
    let (ticket, h) = desc;
    let s = CTX.slots().get(fd as usize).ok_or(MISSING)?;
    let (old, owner) = (s.ticket.get(), s.owner.get());
    return_if!(old != 0 && old != *ticket, Err(MISSING));
    s.ticket.set(*ticket);
    return_if!(!matches!(owner, Owner::Empty(_)), Ok(owner));
    let result = match h.kind {
        3 => load_handler(fd, desc).map(Owner::Program),
        4 if h.ty != 1 => backend(h.ty)
            .ok_or(MISSING)
            .and_then(|b| b.parse(h, late).map(|p| Owner::Event(b, p))),
        2 => CTX.attach(fd, *ticket, h, late),
        _ => Ok(Owner::Empty(0)),
    };
    s.owner.set(result.unwrap_or_else(Owner::Empty));
    if let Ok(Owner::Program(p)) = result {
        s.published.store(p, Release);
    }
    result
}
impl Context {
    fn backends(&'static self) -> impl Iterator<Item = &'static Backend> {
        let n = self.len.load(SeqCst);
        self.backends.iter().take(n).map(|b| unsafe { &*b.get() })
    }
    fn attach(&'static self, fd: i32, ticket: u64, h: &Handler, late: bool) -> Result<Owner, i32> {
        let (prog, event) = (handler(h.ty, 3)?, handler(h.id, 4)?);
        prepare(h.ty, &prog, late)?;
        let Owner::Event(backend, data) = prepare(h.id, &event, late)? else {
            return Err(MISSING);
        };
        let program = CTX.program(h.ty);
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

        let ptr = local(Link {
            bindings: [(fd, ticket), (h.ty, prog.0), (h.id, event.0)],
            program,
            backend,
            cookie: h.has_cookie.then_some(h.value),
        })?;
        unsafe {
            // Failed attach retains no callback. Success transfers ownership to the slot.
            let id = match device {
                Some(d) => (d.attach)(&self.device, data, obj, &*program, ty),
                None => backend.attach(data, ty, ptr.as_ptr().cast()),
            };
            return_if!(id >= 0, Ok(Owner::Link(ptr, id)));
            sys::shm::munmap(ptr.as_ptr().cast(), size_of::<Link>());
            Err(id)
        }
    }
    fn shutdown(&self, close: bool, n: usize) {
        // Detach drains patched kernels before releasing their mailbox.
        unsafe {
            for b in self.backends.iter().take(n) {
                let b = &*b.get();
                if let Some(points) = &b.points {
                    points.reclaim(|_| 0);
                }
                if let Some(f) = b.ops.destroy.filter(|_| close) {
                    f(b.object)
                }
            }
            let state = self.device.replace(null_mut());
            if let Some(d) = storage::device().filter(|_| !state.is_null()) {
                (d.release)(state);
            }
        }
    }
}
pub fn bpftime_backend(ctx: Ptr, ty: i32) -> Ptr {
    current(|| {
        return_if!(ctx.is_null() || ctx != context(), null_mut());
        backend(ty).map_or(null_mut(), |b| b.object)
    })
}
pub fn bpftime_program(ctx: Ptr, fd: i32) -> Program {
    return_if!(ctx.is_null() || ctx != context(), null_mut());
    attached_program(fd, &mut None).0.cast_mut()
}
impl Context {
    fn grow(&self, n: usize) -> Result<(), i32> {
        let len = self.slot_len.load(Acquire);
        return_if!(n <= len, Ok(()));
        // Withdraw only the length. A reader pinned before this SC store
        // keeps the mapping busy. Later readers see zero or the new length.
        self.slot_len.store(0, SeqCst);
        let p = if len != 0 && READERS.busy() {
            Err(-EBUSY as i32)
        } else {
            local_bytes::<u8>(n * size_of::<Slot>())
        }
        .inspect_err(|_| self.slot_len.store(len, Release))?
        .as_ptr();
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
    fn slots(&self) -> &[Slot] {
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
pub(super) struct ExecutionCount(AtomicU64);
impl ExecutionCount {
    fn pin(&self) {
        return_if!(self.acquire(false));
        self.0.fetch_add(1, SeqCst);
    }
    fn acquire(&self, exclusive: bool) -> bool {
        return_if!(exclusive && FROZEN.load(Relaxed), false);
        let generation = u64::from(PROCESS.fork_gen.load(Relaxed));
        let old = self.0.load(Relaxed);
        let inherited = old >> 32 != generation;
        return_if!(!inherited && (!exclusive || old as u32 != 0), false);
        let first = (generation << 32) | 1;
        self.0.compare_exchange(old, first, SeqCst, Relaxed).is_ok()
    }
    pub(super) fn busy(&self) -> bool {
        let word = self.0.load(SeqCst);
        word as u32 != 0 && (word >> 32) as u32 == PROCESS.fork_gen.load(Relaxed)
    }
}
pub(crate) struct LeaseFrame {
    count: *const ExecutionCount,
    prev: Ptr,
    head: Option<&'static AtomicPtr<c_void>>,
}
pub(crate) struct Execution<'a>(&'a LeaseFrame, &'a AtomicU64);
use sys::task::{fork_locked, leases};
impl<'a> Execution<'a> {
    #[inline]
    pub(super) fn enter(count: &'a ExecutionCount, slot: &'a mut Option<LeaseFrame>) -> Self {
        count.pin();
        Self::push(count, slot)
    }
    #[inline]
    fn push(count: &'a ExecutionCount, slot: &'a mut Option<LeaseFrame>) -> Self {
        let head = leases();
        let prev = head.map_or(null_mut(), |h| h.load(Acquire));
        let frame = slot.insert(LeaseFrame { count, prev, head });
        if let Some(h) = head {
            h.store(core::ptr::from_mut(frame).cast(), Release);
        }
        Self(frame, &count.0)
    }
}
impl Drop for Execution<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(h) = self.0.head {
            h.store(self.0.prev, Release);
        }
        self.1.fetch_sub(1, AcqRel);
    }
}
// Published after arming, withdrawn before detach or exit. The fork handler
// and the loader share this PID so neither can revive a detached session.
pub static ACTIVE_PRELOAD_PID: AtomicI32 = AtomicI32::new(0);

static SINGLE_THREADED: AtomicBool = AtomicBool::new(false);

// The signal backend owns the return stacks. Reset only that pool in the
// existing child callback, even when the context could not be acquired.
static RESET_STACKS: AtomicPtr<()> = AtomicPtr::new(null_mut());
pub unsafe fn signal_fork_reset(reset: fn()) -> Result<(), i32> {
    return_if!(!PROCESS.fork_ready.load(Acquire), Err(-ENOTSUP as i32));
    RESET_STACKS.store(reset as *mut (), Release);
    Ok(())
}
pub(super) static FROZEN: AtomicBool = AtomicBool::new(false);
// Multiple threads can prepare a fork concurrently. Only the winner may unlock.
pub(crate) extern "C" fn before_fork() {
    let Some(locked) = fork_locked() else { return };
    locked.set((0..128).any(|_| WRITER.acquire(true)));
    #[cfg(target_os = "linux")]
    if locked.get() {
        let active = ACTIVE_PRELOAD_PID.load(Acquire) != 0;
        SINGLE_THREADED.store(active && sys::os::single_threaded(), Relaxed);
    }
}
pub(crate) extern "C" fn parent_fork() {
    if fork_locked().is_some_and(|locked| locked.replace(false)) {
        WRITER.0.store(0, Release);
    }
}
pub(crate) unsafe extern "C" fn after_fork() {
    let locked = fork_locked().is_some_and(Cell::get);
    parent_fork();
    unsafe { sys::task::reset_identity() };
    let reset = RESET_STACKS.load(Acquire);
    if !reset.is_null() {
        unsafe { core::mem::transmute::<*mut (), fn()>(reset)() };
    }
    let preload = cfg!(target_os = "linux") && bpftime_mode() == 1 && !context().is_null();
    if !locked || preload {
        let active = ACTIVE_PRELOAD_PID.swap(0, AcqRel);
        if locked
            && active != 0
            && SINGLE_THREADED.load(Relaxed)
            && bpftime_global_shm_is_initialized()
            && bpftime_agent_pid(local_pid(), true)
        {
            ACTIVE_PRELOAD_PID.store(local_pid(), Release);
        } else {
            // Never traverse a partially published target or owner table.
            FROZEN.store(true, Release);
            CTX.users.store(0, Release);
            CTX.len.store(0, Release);
            CTX.slot_len.store(0, Release);
            bind_log_ring(null_mut());
            shm::session::INITIALIZED.store(false, Release);
            unsafe { segment::close_session() };
        }
    }
    // Re-pin each surviving frame, including nested leases on the same count.
    let mut p = leases().map_or(null_mut(), |h| h.load(Acquire));
    unsafe {
        while let Some(frame) = p.cast::<LeaseFrame>().as_ref() {
            (*frame.count).pin();
            p = frame.prev;
        }
        if let Some(k) = kernel() {
            (k.after_fork)();
        }
    }
}
pub unsafe fn exec_sample<T>(fd: i32, ticket: u64, sample: &PerfSample, data: &mut [T]) {
    let t = tls();
    return_if!(t.is_null());
    // Keep only the sample field's address across nested callbacks.
    unsafe {
        let slot = &raw mut (*t).sample;
        let old = slot.replace(sample);
        for retry in [false, true] {
            if retry {
                refresh_samples();
            }
            let mut frame = None;
            let (p, _lease) = attached_program(fd, &mut frame);
            if let Some(p) = p.as_ref() {
                if ticket == 0 || p.ticket == ticket {
                    let ctx = data.as_mut_ptr().cast();
                    rs_exec(p, ctx, size_of_val(data), &mut 0, false, null_mut());
                }
                break;
            }
        }
        slot.write(old);
    }
}
pub(crate) fn attached_program(
    fd: i32,
    frame: &mut Option<LeaseFrame>,
) -> (*const ProgState, Option<Execution<'_>>) {
    let lease = Execution::enter(&READERS, frame);
    let p = CTX.program(fd);
    (p, (!p.is_null()).then_some(lease))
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
fn load_handler(fd: i32, (ticket, h): &(u64, Handler)) -> Result<Program, i32> {
    return_if!(h.aux == 0 || h.len / 8 != h.aux, Err(INVALID));
    load(fd, Some(*ticket), (h.name.as_ptr(), 40), h.data(), h.aux)
}
// Compile the iterator's validated private copy before publishing the descriptor.
#[cfg(target_os = "linux")]
pub unsafe fn iter_prepare(fd: i32, name: &CStr, code: &[u8]) -> Result<Program, i32> {
    let n = code.len();
    return_if!(n == 0 || !n.is_multiple_of(8), Err(INVALID));
    let name = (name.as_ptr(), name.to_bytes().len().min(39));
    load(fd, None, name, code.as_ptr(), n / 8)
}
fn load(
    fd: i32,
    ticket: Option<u64>,
    name: (Name, usize),
    data: Key,
    count: usize,
) -> Result<Program, i32> {
    let bytes = instruction_bytes(data, count)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or(INVALID)?;
    let p = local_bytes::<ProgState>(size_of::<ProgState>() + 40 + bytes)?.as_ptr();
    // Both sources cover the copy. Only this fresh private mapping is writable.
    unsafe {
        let owner = p.cast();
        let label = p.add(1).cast::<c_char>();
        let prog = &mut *p;
        copy_nonoverlapping(name.0, label, name.1);
        prog.name = label;
        prog.owner = owner;
        prog.count = count;
        prog.data = label.add(40).cast();
        copy_nonoverlapping(data, prog.data, bytes);
        prog.cuda = ticket.is_some()
            && storage::device().is_some_and(|d| {
                d.types
                    .iter()
                    .find_map(|&ty| backend(ty))
                    .is_some_and(|b| (d.owns)(b.object))
            });
        rs_prog_init(prog, (*config_ptr()).vm_name.as_ptr());
        prog.fd = fd;
        // Helpers borrow the unpublished VM synchronously.
        let error = ticket
            .into_iter()
            .flat_map(|_| CTX.backends())
            .find_map(|b| {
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
    current(|| load_handler(fd, &h).unwrap_or(null_mut()))
}
unsafe extern "C" fn run(data: Ptr, mem: Ptr, n: usize, out: *mut u64) -> i32 {
    // The backend pins the link and output for this invocation.
    unsafe {
        return_if!(FROZEN.load(Relaxed), MISSING);
        let l = some_or_return!(data.cast::<Link>().as_ref(), INVALID);
        let t = some_or_return!(platform::tls(), -sys::ENOSPC as i32);
        return_if!(!valid(&l.bindings), MISSING);
        let signal = l.backend.ops.signal;
        let missing = if signal { -ENOTSUP as i32 } else { INVALID };
        let out = some_or_return!(out.as_mut(), missing);
        let prev = t.entry.replace((mem as u64, n, data));
        let rc = with_window(|| rs_exec(&*l.program, mem, n, out, signal, data));
        t.entry.set(prev);
        rc
    }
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
    fn attach(&self, target: Ptr, ty: i32, data: Ptr) -> i32 {
        unsafe extern "C" fn dispatch(p: Ptr, mem: Ptr, n: usize, out: *mut u64) -> i32 {
            let mut rc = MISSING;
            unsafe {
                let d = some_or_return!(p.cast::<Dispatch>().as_ref(), INVALID);
                let out = some_or_return!(out.as_mut(), INVALID);
                d.with_lease(|| {
                    d.each(|_, f, ctx| {
                        let mut value = 0;
                        let status = f(ctx, mem, n, &mut value);
                        if status >= 0 {
                            (rc, *out) = (status, value);
                        }
                    })
                });
            }
            rc
        }
        let arm = some_or_return!(self.ops.attach, MISSING);
        unsafe {
            let Some(points) = &self.points else {
                return arm(self.object, run, data, target, ty);
            };
            points
                .attach((target, ty), ty, (run, data), |id, calls, _| {
                    let p = core::ptr::from_ref(calls).cast_mut().cast();
                    *id = arm(self.object, dispatch, p, target, ty);
                    (*id, false)
                })
                .unwrap_or_else(|e| e)
        }
    }
    fn detach(&self, id: i32, device: bool) -> i32 {
        let remove = some_or_return!(self.ops.detach, INVALID);
        unsafe {
            let Some(points) = self.points.as_ref().filter(|_| !device) else {
                return remove(self.object, id);
            };
            points.detach(id, |handle, _, _| remove(self.object, *handle))
        }
    }

    fn parse(&self, h: &Handler, late: bool) -> Result<Ptr, i32> {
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
        Ok(data)
    }
}
impl Slot {
    fn unpublish(&self) -> bool {
        return_if!(!matches!(self.owner.get(), Owner::Program(_)), false);
        self.published.store(null_mut(), SeqCst);
        self.ticket.set(0);
        true
    }
    fn detach(&self, action: i32) -> i32 {
        let Owner::Link(ptr, id) = self.owner.get() else {
            return if action == 3 { MISSING } else { 0 };
        };
        // Only a successful detach or final backend destruction drains the link.
        let rc = unsafe {
            let l = ptr.as_ref();
            return_if!(action == 0 && valid(&l.bindings), 0);
            l.backend.detach(id, (*l.program).is_device())
        };
        if rc >= 0 {
            self.clear();
        }
        rc
    }
    fn clear(&self) {
        self.ticket.set(0);
        // Detach or backend destruction has quiesced links. Programs
        // are unpublished and all readers have drained before reclamation.
        unsafe {
            match self.owner.replace(Owner::Empty(0)) {
                Owner::Link(ptr, _) => {
                    sys::shm::munmap(ptr.as_ptr().cast(), size_of::<Link>());
                }
                Owner::Event(b, data) => b.ops.free.map_or((), |free| free(data)),
                Owner::Program(p) => destroy_program(p.cast()),
                Owner::Empty(_) => {}
            }
        }
    }
}
fn reset(action: i32) -> i32 {
    let (refresh, close) = (action == 0, action == 6);
    let slots = CTX.slots();
    let mut retiring = false;
    if refresh {
        let mut changed = false;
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
        let rc = s.detach(action);
        return_if!(rc < 0, rc);
    }
    return_if!(action == 4, 0);
    // A reader pins before withdrawal or sees the empty publication.
    if refresh {
        return_if!(retiring && READERS.busy(), -EBUSY as i32);
    } else {
        for s in slots {
            s.unpublish();
        }
        let n = CTX.len.load(Relaxed);
        let users = CTX.users.load(Relaxed);
        if close {
            CTX.slot_len.store(0, SeqCst);
            CTX.users.store(0, SeqCst);
            CTX.len.store(0, SeqCst);
        }
        if READERS.busy() {
            CTX.slot_len.store(slots.len(), Release);
            CTX.len.store(n, Release);
            CTX.users.store(users, Release);
            return -EBUSY as i32;
        }
        CTX.shutdown(close, n);
    }
    let retired = slots.iter().filter(|s| !refresh || s.ticket.get() == 0);
    retired.for_each(Slot::clear);
    if close && !slots.is_empty() {
        unsafe { sys::shm::munmap(CTX.slots.load(Acquire), size_of_val(slots)) };
    }
    0
}
fn pass(ctx: Ptr, action: i32, fd: i32) -> i32 {
    let busy = if action == 1 { 0 } else { -EBUSY as i32 };
    with_attach_writer(|| update(ctx, action, fd)).unwrap_or(busy)
}
fn update(ctx: Ptr, action: i32, fd: i32) -> i32 {
    let late = action == 1;
    let sampling = ctx.is_null() && action == 2;
    return_if!(!sampling && ctx != context(), INVALID);
    if action == 3 {
        let s = some_or_return!(CTX.slots().get(fd as usize), MISSING);
        return_if!(s.ticket.get() != fd_ticket(fd), MISSING);
        return s.detach(action);
    }
    if action == 6 && CTX.users.load(Relaxed) > 1 {
        CTX.users.fetch_sub(1, Release);
        return 0;
    }
    return_if!(action >= 4, reset(action));
    let kind = match action {
        0 => 0,
        1 => 2,
        _ => 3,
    };
    let (n, epoch) = segment::with_mapped((0, 0), |h| (h.count, h.epoch.load(Acquire)));
    return_if!(n == 0, MISSING);
    let changed = epoch != CTX.epoch.load(Relaxed);
    return_if!(late && changed, 0);
    let rc = reset(if changed { 5 } else { 0 });
    return_if!(rc < 0, rc);
    CTX.epoch.store(epoch, Relaxed);
    status!(CTX.grow(n));
    let apply = || {
        return_if!(late && read_agent_epoch() != Some(epoch), 0);
        for fd in live_fds() {
            let _ = handler(fd, kind).and_then(|desc| prepare(fd, &desc, late));
        }
        0
    };
    return_if!(late, with_shm_lock(apply).max(0));
    apply();
    return_if!(kind != 0, 0);
    let slots = CTX.slots().iter().take(n);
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
pub fn ctx_run(ctx: Ptr, action: i32, fd: i32) -> i32 {
    return_if!(ctx.is_null() || action >= 6, INVALID);
    pass(ctx, action, fd)
}
pub fn refresh_samples() {
    pass(null_mut(), 2, -1);
}
pub fn release_samples() {
    // The writer only resets a standalone table. Live hooks retain theirs.
    pass(null_mut(), 6, -1);
}
pub(crate) fn close_context(ctx: Ptr) -> i32 {
    return_if!(ctx.is_null(), 0);
    pass(ctx, 6, -1)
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
