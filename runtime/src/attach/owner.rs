// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Backend objects and private data remain live through the last detach.
use crate::*;
use core::cell::{Cell, UnsafeCell};
use core::fmt::Write;
use core::ptr::{copy_nonoverlapping, NonNull};
use core::sync::atomic::{Ordering::*, *};
use handler::storage;
use map::{Data, Key};
use prog::instruction_bytes;
use shm::segment;
use sys::{platform, EBUSY, EFAULT, EINVAL, ENOMEM, ENOTSUP};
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
    epoch: Cell<u64>,
    slots: AtomicPtr<Slot>,
    count: AtomicUsize,
}
// WRITER owns the cells. Readers acquire the published lengths before
// using the immutable registry or a slot's published program.
unsafe impl Sync for Context {}
static CTX: Context = unsafe { core::mem::zeroed() };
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
// Fresh private mapping, including optional trailing program data.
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
    let flags = if cfg!(target_os = "linux") {
        0x22
    } else {
        0x1002
    };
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
    WRITER.acquire(true).then(|| WRITER.scope(f))
}
fn live(ctx: Ptr) -> bool {
    !ctx.is_null() && ctx == context()
}
fn backend(ty: i32) -> Option<&'static Backend> {
    CTX.backends()
        .find(|b| b.types.clone().any(|i| CTX.types[i].load(Relaxed) == ty))
}
pub(crate) fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let stack = |b: &Backend| b.ops.stack.map(|walk| (walk, b.object));
    READERS.with_lease(|| {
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
    pub unsafe fn install<F: FnOnce()>(&self, c: Ptr, ids: &[i32], p: Ptr, init: Option<F>) -> i32 {
        return_if!(self.attach.is_none() || self.detach.is_none(), INVALID);
        return_if!(self.parse.is_none() || self.free.is_none(), INVALID);
        self.publish(c, ids, p, init)
    }
    fn publish(&self, ctx: Ptr, types: &[i32], obj: Ptr, init: Option<impl FnOnce()>) -> i32 {
        with_attach_writer(|| {
            return_if!(!live(ctx) || types.is_empty(), INVALID);
            let c = &CTX;
            let duplicate = !obj.is_null() && c.backends().any(|b| b.object == obj);
            return_if!(duplicate, -sys::EEXIST as i32);
            let start = c.backends().last().map_or(0, |b| b.types.end);
            for (i, &ty) in types.iter().enumerate() {
                let exists = backend(ty).is_some() || types[..i].contains(&ty);
                return_if!(exists, -sys::EEXIST as i32);
                some_or_return!(c.types.get(start + i), -ENOMEM as i32).store(ty, Relaxed);
            }
            let n = c.len.load(Relaxed);
            let slot = some_or_return!(c.backends.get(n), -ENOMEM as i32);
            let b = Backend {
                ops: *self,
                object: obj,
                types: start..start + types.len(),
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
fn prepare(fd: i32, desc @ (ticket, h): &(u64, Handler), late: bool) -> Result<Owner, i32> {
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
    fn slots(&self) -> &[Slot] {
        let n = self.count.load(SeqCst);
        return_if!(n == 0, &[]);
        // Either the writer or a reader lease pins this mapping.
        unsafe { core::slice::from_raw_parts(self.slots.load(Acquire), n) }
    }
    fn backends(&'static self) -> impl ExactSizeIterator<Item = &'static Backend> {
        let n = self.len.load(SeqCst);
        self.backends.iter().take(n).map(|b| unsafe { &*b.get() })
    }
    fn attach(&self, fd: i32, ticket: u64, h: &Handler, late: bool) -> Result<Owner, i32> {
        let (prog, event) = (handler(h.ty, 3)?, handler(h.id, 4)?);
        let pair = (prepare(h.ty, &prog, late)?, prepare(h.id, &event, late)?);
        let (Owner::Program(program), Owner::Event(backend, data)) = pair else {
            return Err(MISSING);
        };
        return_if!(prog.0 != fd_ticket(h.ty), Err(MISSING));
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
            cookie: h.has_cookie.then_some(h.value),
            program,
            backend,
        })?;
        unsafe {
            // Failed attach retains no callback. Success transfers ownership to the slot.
            let id = match device {
                Some(d) => (d.attach)(&self.device, data, obj, &*program, ty),
                None => backend.attach(data, ty, ptr.as_ptr().cast()),
            };
            return_if!(id >= 0, Ok(Owner::Link(ptr, id)));
            super::discard(ptr.as_ptr());
            Err(id)
        }
    }
}
pub fn bpftime_backend(ctx: Ptr, ty: i32) -> Ptr {
    READERS.with_lease(|| {
        return_if!(!live(ctx), null_mut());
        backend(ty).map_or(null_mut(), |b| b.object)
    })
}
pub fn bpftime_program(ctx: Ptr, fd: i32) -> Program {
    return_if!(!live(ctx), null_mut());
    attached_program(fd, |p| core::ptr::from_ref(p).cast_mut()).unwrap_or(null_mut())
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
    pub(super) fn with_lease<T>(&self, f: impl FnOnce() -> T) -> T {
        self.pin();
        self.scope(f)
    }
    // Publish only after the frame reaches its final stack address.
    fn scope<T>(&self, f: impl FnOnce() -> T) -> T {
        let head = leases();
        let prev = head.map_or(null_mut(), |h| h.load(Acquire));
        let frame = LeaseFrame(self, prev, head);
        if let Some(h) = head {
            h.store((&raw const frame).cast_mut().cast(), Release);
        }
        f()
    }
}
use sys::task::{fork_locked, leases};
struct LeaseFrame<'a>(&'a ExecutionCount, Ptr, Option<&'static AtomicPtr<c_void>>);
impl Drop for LeaseFrame<'_> {
    fn drop(&mut self) {
        let LeaseFrame(count, prev, head) = self;
        if let Some(h) = head {
            h.store(*prev, Release);
        }
        count.0.fetch_sub(1, AcqRel);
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
            CTX.count.store(0, Release);
            bind_log_ring(null_mut());
            shm::session::INITIALIZED.store(false, Release);
            unsafe { segment::close_session() };
        }
    }
    // Re-pin each surviving frame, including nested leases on the same count.
    let mut p = leases().map_or(null_mut(), |h| h.load(Acquire));
    unsafe {
        while let Some(LeaseFrame(count, prev, _)) = p.cast::<LeaseFrame>().as_ref() {
            count.pin();
            p = *prev;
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
        let mut exec = |p: &ProgState| {
            return_if!(ticket != 0 && p.ticket != ticket);
            let ctx = data.as_mut_ptr().cast();
            rs_exec(p, ctx, size_of_val(data), &mut 0, false, null_mut());
        };
        if attached_program(fd, &mut exec).is_none() {
            refresh_samples();
            attached_program(fd, exec);
        }
        slot.write(old);
    }
}
pub(crate) fn attached_program<T>(fd: i32, f: impl FnOnce(&ProgState) -> T) -> Option<T> {
    READERS.with_lease(|| {
        let slot = CTX.slots().get(fd as usize)?;
        let prog = unsafe { slot.published.load(SeqCst).as_ref()? };
        (prog.ticket == fd_ticket(fd)).then(|| f(prog))
    })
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
    let h = handler_fields(fd, kind, |h| h.snapshot()).ok_or(MISSING)?;
    return_if!(!matches!(h.kind, 2..=4), Err(MISSING));
    return_if!(ticket == 0 || ticket != fd_ticket(fd), Err(MISSING));
    Ok((ticket, h))
}
fn load_handler(fd: i32, (ticket, h): &(u64, Handler)) -> Result<Program, i32> {
    return_if!(h.aux == 0 || h.len / 8 != h.aux, Err(INVALID));
    load(fd, Some(*ticket), (h.name.as_ptr(), 40), (h.data(), h.aux))
}
// Compile the iterator's validated private copy before publishing the descriptor.
#[cfg(target_os = "linux")]
pub unsafe fn iter_prepare(fd: i32, name: &CStr, code: &[u8]) -> Result<Program, i32> {
    let n = code.len();
    return_if!(n == 0 || !n.is_multiple_of(8), Err(INVALID));
    let name = (name.as_ptr(), name.to_bytes().len().min(39));
    load(fd, None, name, (code.as_ptr(), n / 8))
}
fn load(fd: i32, t: Option<u64>, name: (Name, usize), code: (Key, usize)) -> Result<Program, i32> {
    let (data, n) = code;
    let bytes = instruction_bytes(data, n).ok_or(INVALID)?;
    return_if!(bytes > u32::MAX as usize, Err(INVALID));
    let p = local_bytes::<ProgState>(size_of::<ProgState>() + 40 + bytes)?.as_ptr();
    // Both sources cover the copy. Only this fresh private mapping is writable.
    unsafe {
        let owner = p.cast();
        let label = p.add(1).cast::<c_char>();
        let prog = &mut *p;
        copy_nonoverlapping(name.0, label, name.1);
        (prog.name, prog.owner, prog.count) = (label, owner, n);
        prog.data = label.add(40).cast();
        copy_nonoverlapping(data, prog.data, bytes);
        prog.cuda = t.is_some()
            && storage::device().is_some_and(|d| {
                let b = d.types.iter().find_map(|&ty| backend(ty));
                b.is_some_and(|b| (d.owns)(b.object))
            });
        rs_prog_init(prog, (*config_ptr()).vm_name.as_ptr());
        prog.fd = fd;
        // Helpers borrow the unpublished VM synchronously.
        let helpers = |b: &Backend| {
            let rc = b.ops.helpers?(b.object, register, p.cast());
            (rc < 0).then_some(rc)
        };
        let error = t.and_then(|_| CTX.backends().find_map(helpers));
        let rc = error.unwrap_or_else(|| load_program(&mut *p));
        return_if!(rc >= 0 && t.is_none_or(|id| id == fd_ticket(fd)), Ok(p));
        destroy_program(owner);
        Err(if rc < 0 { rc } else { MISSING })
    }
}
pub(crate) fn create_program(fd: i32) -> Program {
    let h = some_or_return!(handler(fd, 3).ok(), null_mut());
    READERS.with_lease(|| load_handler(fd, &h).unwrap_or(null_mut()))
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
impl Write for Message<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for byte in s.bytes() {
            *self.0.next().ok_or(core::fmt::Error)? = byte;
        }
        Ok(())
    }
}
impl Backend {
    fn attach(&self, target: Ptr, ty: i32, data: Ptr) -> i32 {
        unsafe extern "C" fn dispatch(p: Ptr, mem: Ptr, n: usize, out: *mut u64) -> i32 {
            let mut rc = MISSING;
            unsafe {
                let d = some_or_return!(p.cast::<Dispatch>().as_ref(), INVALID);
                let out = some_or_return!(out.as_mut(), INVALID);
                d.visit(|_, f, ctx| {
                    let mut value = 0;
                    let status = f(ctx, mem, n, &mut value);
                    if status >= 0 {
                        (rc, *out) = (status, value);
                    }
                });
            }
            rc
        }
        let arm = some_or_return!(self.ops.attach, MISSING);
        unsafe {
            let points = some_or_return!(&self.points, arm(self.object, run, data, target, ty));
            let install = |id: &mut i32, calls: &Dispatch, _| {
                let p = core::ptr::from_ref(calls).cast_mut().cast();
                *id = arm(self.object, dispatch, p, target, ty);
                (*id, false)
            };
            status!(points.attach((target, ty), ty, (run, data), install))
        }
    }
    fn detach(&self, id: i32, device: bool) -> i32 {
        let remove = some_or_return!(self.ops.detach, INVALID);
        unsafe {
            let detach = |id| remove(self.object, id);
            let points = self.points.as_ref().filter(|_| !device);
            some_or_return!(points, detach(id)).detach(id, |handle, _, _| detach(*handle))
        }
    }

    fn parse(&self, h: &Handler, late: bool) -> Result<Ptr, i32> {
        let (obj, mut arg) = (self.object, h.label());
        let mut buf = [0u8; 2070];
        if !h.custom && !matches!(h.ty, 8 | 9) {
            let mut tail = buf.as_mut_slice();
            if h.ty != 2 {
                let label = unsafe {
                    let mapped = self.ops.mapped;
                    return_if!(late && mapped.is_some_and(|f| !f(obj, arg)), Err(MISSING));
                    name_bytes(arg)
                };
                let n = label.len();
                return_if!(n >= 2048, Err(MISSING));
                tail[..n].copy_from_slice(label);
                tail[n] = b':';
                tail = &mut tail[n + 1..];
            }
            write!(Message(tail.iter_mut()), "{}", h.value).map_err(|_| MISSING)?;
            arg = buf.as_ptr().cast()
        }
        let mut data = null_mut();
        let rc = unsafe { self.ops.parse.ok_or(MISSING)?(obj, arg, &mut data) };
        (rc >= 0).then_some(data).ok_or(rc)
    }
}
impl Slot {
    fn detach(&self, action: i32) -> i32 {
        let Owner::Link(ptr, id) = self.owner.get() else {
            return if action == 3 { MISSING } else { 0 };
        };
        // Only a successful detach or final backend destruction drains the link.
        let rc = unsafe {
            let l = ptr.as_ref();
            if action == 0 {
                let slots = CTX.slots();
                if l.bindings
                    .iter()
                    .all(|&(fd, t)| slots.get(fd as usize).is_some_and(|s| s.ticket.get() == t))
                {
                    return 0;
                }
            }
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
                Owner::Link(ptr, _) => super::discard(ptr.as_ptr()),
                Owner::Event(b, data) => b.ops.free.map_or((), |free| free(data)),
                Owner::Program(p) => destroy_program(p.cast()),
                Owner::Empty(_) => {}
            }
        }
    }
}
fn reset(action: i32, resize: bool) -> i32 {
    let (refresh, close) = (action == 0, action == 6);
    let slots = CTX.slots();
    let retire = || {
        for (i, s) in slots.iter().enumerate() {
            let t = s.ticket.get();
            if t != 0 && (!refresh || t != fd_ticket(i as i32)) {
                s.ticket.set(0);
                s.published.store(null_mut(), SeqCst);
            }
        }
    };
    if refresh {
        // Snapshot once. A close during detach belongs to the next refresh.
        retire();
    }
    for s in slots {
        let rc = s.detach(action);
        return_if!(rc < 0, rc);
    }
    return_if!(action == 4, 0);
    if !refresh {
        // Surviving links need their tickets and tail-call targets until detach succeeds.
        retire();
    }
    let retired = slots
        .iter()
        .filter(|s| s.ticket.get() == 0 && !matches!(s.owner.get(), Owner::Empty(0)));
    return_if!(refresh && retired.clone().next().is_none(), 0);
    // Withdraw first. A racing reader pins the old publication or sees null.
    let backends = CTX.backends();
    if close {
        CTX.len.store(0, SeqCst);
    }
    let unmap = (close || resize) && !slots.is_empty();
    if unmap {
        CTX.count.store(0, SeqCst);
    }
    if READERS.busy() {
        CTX.len.store(backends.len(), Release);
        CTX.count.store(slots.len(), Release);
        return -EBUSY as i32;
    }
    // Detach drains patched kernels before releasing their mailbox.
    if close {
        CTX.users.store(0, Release);
    }
    if !refresh {
        unsafe {
            for b in backends {
                if let Some(points) = &b.points {
                    points.reclaim(|_| 0);
                }
                if let Some(f) = b.ops.destroy.filter(|_| close) {
                    f(b.object);
                }
            }
            let state = CTX.device.replace(null_mut());
            if let Some(d) = storage::device().filter(|_| !state.is_null()) {
                (d.release)(state);
            }
        }
    }
    retired.for_each(Slot::clear);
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
    let busy = if action == 1 { 0 } else { -EBUSY as i32 };
    with_attach_writer(|| {
        return_if!(ctx != context(), INVALID);
        if action == 6 && CTX.users.load(Relaxed) > 1 {
            CTX.users.fetch_sub(1, Release);
            return 0;
        }
        return_if!(action >= 4, reset(action, false));
        return_if!(action != 3, initialize(action));
        let s = some_or_return!(CTX.slots().get(fd as usize), MISSING);
        return_if!(s.ticket.get() != fd_ticket(fd), MISSING);
        s.detach(action)
    })
    .unwrap_or(busy)
}
fn initialize(action: i32) -> i32 {
    let late = action == 1;
    let kind = match action {
        0 => 0,
        1 => 2,
        _ => 3,
    };
    let (n, epoch) = segment::mapped().map_or((0, 0), |h| (h.table.len(), h.epoch.load(Acquire)));
    return_if!(n == 0, MISSING);
    let changed = epoch != CTX.epoch.get();
    return_if!(late && changed, 0);
    let grow = CTX.count.load(Relaxed) < n;
    let rc = reset(if grow || changed { 5 } else { 0 }, grow);
    return_if!(rc < 0, rc);
    if grow {
        let ptr = status!(local_bytes(n * size_of::<Slot>()));
        CTX.slots.store(ptr.as_ptr(), Release);
        CTX.count.store(n, Release);
    }
    CTX.epoch.set(epoch);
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
    unsafe { log_emit(3, &bytes[..n]) };
    failures
}
pub fn refresh_samples() {
    with_attach_writer(|| initialize(2));
}
pub fn release_samples() {
    // The sampler only owns the table while no context handles exist.
    with_attach_writer(|| context().is_null().then(|| reset(6, false)));
}
pub(crate) fn close_context(ctx: Ptr) -> i32 {
    return_if!(ctx.is_null(), 0);
    update(ctx, 6, -1)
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
