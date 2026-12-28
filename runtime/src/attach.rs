// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Attach points and generation-tagged execution leases shared by native adapters.
pub(crate) mod owner;
use crate::*;
use core::cell::Cell;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering::*};
use owner::{context, ACTIVE_PRELOAD_PID, CTX};
use shm::segment;
use sys::{task::local as thread, ENOTSUP};
const BUSY: i32 = -sys::EBUSY as i32;
const NOMEM: i32 = -sys::ENOMEM as i32;

/// Exclusive writer proof constructed only by `with_attach_writer`.
pub struct AttachGuard(pub(super) PhantomData<*mut ()>);

/// Padding-free integer element types safe to pass across callback byte buffers.
pub trait Plain: Copy {}
impl Plain for i32 {}
impl Plain for i64 {}
impl Plain for u64 {}

/// Safe callback handle passed to attach backends.
/// `Link` resolves through `CTX.slots()` under a reader lease, so stale calls fail safely.
#[derive(Clone, Copy)]
pub enum Callback {
    Link(i32, u64),
    Fn(fn(usize, &mut [u8]) -> Result<u64, i32>, usize),
}
impl Callback {
    /// Invoke the callback with a safe slice of padding-free integer registers.
    #[inline]
    pub fn call<T: Plain>(&self, data: &mut [T]) -> Result<u64, i32> {
        let len = size_of_val(data);
        // SAFETY: `Plain` is implemented only for padding-free primitive integer types.
        let bytes = unsafe { core::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), len) };
        match *self {
            Self::Link(fd, ticket) => owner::run_link(fd, ticket, bytes),
            Self::Fn(func, ctx) => func(ctx, bytes),
        }
    }
}

// The high half identifies the process generation. A child can invalidate
// every inherited count without walking slots another thread was replacing.
#[derive(Default)]
pub(crate) struct ExecutionCount(pub(crate) AtomicU64);
fn generation_busy(old: u64, gen: u64, exclusive: bool) -> bool {
    old >> 32 == gen && (!exclusive || old as u32 != 0)
}
impl ExecutionCount {
    pub(crate) fn pin(&self) {
        return_if!(self.acquire(false));
        self.0.fetch_add(1, SeqCst);
    }
    pub(crate) fn acquire(&self, exclusive: bool) -> bool {
        return_if!(exclusive && CTX.frozen.load(Relaxed), false);
        let gen = u64::from(PROCESS.fork_gen.load(Relaxed));
        let old = self.0.load(Relaxed);
        return_if!(generation_busy(old, gen, exclusive), false);
        let next = (gen << 32) | 1;
        self.0.compare_exchange(old, next, SeqCst, Relaxed).is_ok()
    }
    pub(crate) fn busy(&self) -> bool {
        let word = self.0.load(SeqCst);
        word as u32 != 0 && (word >> 32) as u32 == PROCESS.fork_gen.load(Relaxed)
    }
    pub(crate) fn with_lease<T>(&self, f: impl FnOnce() -> T) -> T {
        self.pin();
        self.scope(f)
    }
    // Publish only after the frame reaches its final stack address.
    pub(crate) fn scope<T>(&self, f: impl FnOnce() -> T) -> T {
        let head = thread().map(|t| &t.leases);
        let frame = LeaseFrame(self, head.map_or(null_mut(), |h| h.load(Acquire)), head);
        if let Some(h) = head {
            h.store((&raw const frame).cast_mut().cast(), Release);
        }
        f()
    }
}
struct LeaseFrame<'a>(&'a ExecutionCount, Ptr, Option<&'static AtomicPtr<c_void>>);
impl Drop for LeaseFrame<'_> {
    fn drop(&mut self) {
        if let Some(head) = self.2 {
            head.store(self.1, Release);
        }
        self.0 .0.fetch_sub(1, AcqRel);
    }
}

// One list per backend. Only its serialized writer touches the target list
// and native state. A callback borrows just the stable dispatch head.
#[derive(Default)]
pub struct Points<T> {
    first: Cell<*mut Target<T>>,
    serial: Cell<i32>,
}
// The writer guard serializes access to the writer cells.
unsafe impl<T> Sync for Points<T> {}
#[derive(Default)]
struct Target<T> {
    next: Cell<*mut Self>,
    key: (usize, i32),
    state: Cell<T>,
    calls: Dispatch,
}
impl<T: Default> Target<T> {
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        let mut st = self.state.take();
        let res = f(&mut st);
        self.state.set(st);
        res
    }
}
#[derive(Default)]
pub struct Dispatch {
    head: AtomicPtr<Member>,
    active: ExecutionCount,
}
// The successor is the only field the writer can change after publication.
// Fields are successor, link ID, probe type and callback.
struct Member(AtomicPtr<Self>, i32, i32, Callback);
pub const UPROBE_TYPES: [i32; 4] = [6, 7, 1008, 1009];

impl Dispatch {
    fn members(&self) -> impl Iterator<Item = (&AtomicPtr<Member>, &Member)> {
        let read = |slot: &'_ AtomicPtr<Member>| unsafe { slot.load(Relaxed).as_ref() };
        core::iter::successors(Some(&self.head), move |slot| Some(&read(slot)?.0))
            .map_while(move |slot| Some((slot, read(slot)?)))
    }
    pub fn with_lease<R>(&self, f: impl FnOnce() -> R) -> R {
        self.active.with_lease(f)
    }
    pub fn visit(&self, call: impl FnMut(i32, Callback)) {
        self.with_lease(|| self.each(call))
    }
    // Copy the successor before calling out. Native address removal may
    // clear the entire list from inside the current callback.
    #[inline(always)]
    fn each(&self, mut call: impl FnMut(i32, Callback)) {
        let mut cur = self.head.load(SeqCst);
        while !CTX.frozen.load(Relaxed) && !cur.is_null() {
            let Member(ref next, _, ty, cb) = *unsafe { &*cur };
            cur = next.load(SeqCst);
            call(ty, cb);
            return_if!(cur.is_null() || self.head.load(Acquire).is_null());
        }
    }
    /// Inline, Frida and trap share one safe scoped entry/return/override dispatcher.
    #[inline]
    pub fn invoke_scoped<C: 'static, const N: usize>(
        &self,
        ctx: &C,
        regs: impl Fn(&C) -> [u64; N],
        kind: i32,
        ip: usize,
        allow_override: bool,
    ) -> (bool, Option<u64>) {
        let local = some_or_return!(thread(), (false, None));
        let (mut result, mut leave) = (None, false);
        let _ = with_callback((), |()| {
            let state = local.callbacks.get();
            let tag = Some(core::any::TypeId::of::<C> as fn() -> core::any::TypeId);
            let prev = local.ctx.replace((core::ptr::from_ref(ctx).cast(), tag));
            let [entry, ret, filter, repl] = UPROBE_TYPES;
            self.with_lease(|| {
                let ip0 = unsafe { (&raw mut (*state).ip).replace(ip) };
                let mut run = |phase: i32| {
                    self.each(|ty, cb| {
                        leave |= ty == ret;
                        return_if!(ty != phase && !(phase == filter && ty == repl));
                        if let Some(out) = cb.call(&mut regs(ctx)).ok().filter(|_| ty == repl) {
                            let _ = set_override(out);
                        }
                    });
                };
                if kind != filter {
                    run(kind);
                }
                if allow_override && (kind == entry || kind == filter) {
                    result = with_override(|| run(filter));
                }
                unsafe { (*state).ip = ip0 };
            });
            local.ctx.set(prev);
        });
        (leave, result)
    }
}
/// # Safety
/// Caller must hold exclusive ownership of `ptr`, originally returned by `local`.
pub(super) unsafe fn discard<T>(ptr: *mut T) {
    unsafe { ptr.drop_in_place() };
    unsafe { sys::shm::munmap(ptr.cast(), size_of::<T>()) };
}

impl<T: Default> Points<T> {
    pub const fn new() -> Self {
        Self {
            first: Cell::new(null_mut()),
            serial: Cell::new(0),
        }
    }
    fn targets(&self) -> impl Iterator<Item = &Target<T>> {
        unsafe { core::iter::successors(self.first.get().as_ref(), |t| t.next.get().as_ref()) }
    }
    pub fn link_count(&self, _g: &AttachGuard) -> usize {
        self.targets().map(|t| t.calls.members().count()).sum()
    }
    pub fn attach<'a>(
        &'a self,
        _g: &mut AttachGuard,
        key: (usize, i32),
        ty: i32,
        callback: Callback,
        arm: impl FnOnce(&mut T, &'a Dispatch, Option<i32>) -> (i32, bool),
    ) -> Result<i32, i32> {
        let id = self.serial.get().checked_add(1).ok_or(NOMEM)?;
        let existing = self.targets().find(|t| t.key == key);
        let mem = local(Member(AtomicPtr::default(), id, ty, callback))?.as_ptr();
        let ptr = match existing {
            Some(node) => node.into(),
            None => local(Target {
                key,
                ..Default::default()
            })
            .inspect_err(|_| unsafe { discard(mem) })?,
        };
        let node: &'a Target<T> = unsafe { ptr.as_ref() };
        let calls = &node.calls;
        let last = calls.members().last().map(|(_, m)| m);
        let (rc, kept) = if last.is_none() && calls.active.busy() {
            (BUSY, false)
        } else if calls.members().any(|(_, member)| member.2 == ty) {
            (0, false)
        } else {
            node.with(|st| arm(st, calls, last.map(|member| member.2)))
        };
        match (existing, rc >= 0 || kept) {
            (None, true) => node.next.set(self.first.replace(ptr.as_ptr())),
            (None, false) => unsafe { discard(ptr.as_ptr()) },
            _ => {}
        }
        if rc < 0 {
            unsafe { discard(mem) };
            return Err(rc);
        }
        last.map_or(&calls.head, |member| &member.0)
            .store(mem, Release);
        self.serial.set(id);
        Ok(id)
    }
    pub fn detach(
        &self,
        _g: &mut AttachGuard,
        id: i32,
        disarm: impl FnOnce(&mut T, i32, bool) -> i32,
    ) -> i32 {
        let hit = self.targets().find_map(|node| {
            let found = node.calls.members().find(|(_, mem)| mem.1 == id)?;
            Some((node, found.0, found.1))
        });
        let (node, slot, mem) = some_or_return!(hit, MISSING);
        let calls = &node.calls;
        return_if!(calls.active.busy(), BUSY);
        // Withdraw before the final reader check. A racing reader either
        // pins the old list or sees the new successor.
        let ptr = slot.swap(mem.0.load(Relaxed), SeqCst);
        let rc = if calls.active.busy() {
            BUSY
        } else if calls.members().any(|(_, other)| other.2 == mem.2) {
            0
        } else {
            node.with(|st| disarm(st, mem.2, calls.head.load(Relaxed).is_null()))
        };
        if rc < 0 {
            slot.store(ptr, Release);
        } else {
            unsafe { discard(ptr) };
        }
        rc
    }
    /// Release empty target states while keeping `Target` / `Dispatch` nodes permanently addressable.
    pub fn reclaim_states(
        &self,
        _g: &mut AttachGuard,
        mut release: impl FnMut(&mut T) -> i32,
    ) -> i32 {
        self.targets().fold(0i32, |rc, n| {
            let ok = n.calls.head.load(Acquire).is_null() && !n.calls.active.busy();
            rc.min(if ok { n.with(&mut release) } else { BUSY })
        })
    }
    /// Exclude other readers. A callback may clear its own target.
    /// # Safety
    /// Caller must exclude concurrent readers before discarding members.
    pub unsafe fn clear(
        &self,
        _g: &mut AttachGuard,
        addr: Option<usize>,
        disarm: impl Fn(&mut T),
    ) -> Result<(), i32> {
        let mut found = false;
        for node in self.targets().filter(|t| addr.is_none_or(|a| a == t.key.0)) {
            let mut cur = node.calls.head.swap(null_mut(), SeqCst);
            if !cur.is_null() {
                found = true;
                node.with(&disarm);
                while let Some(mem) = unsafe { cur.as_ref() } {
                    unsafe { discard(core::mem::replace(&mut cur, mem.0.load(Relaxed))) };
                }
            }
        }
        found.then_some(()).ok_or(MISSING)
    }
    /// # Safety
    /// Caller must exclude all native entries referencing any `&Dispatch` in `self`.
    pub unsafe fn reclaim(&self, _g: &mut AttachGuard) {
        let mut slot = &self.first;
        while let Some(node) = unsafe { slot.get().as_ref() } {
            if node.calls.head.load(Acquire).is_null() {
                unsafe { discard(slot.replace(node.next.get())) };
            } else {
                slot = &node.next;
            }
        }
    }
}

/// The signal backend owns the return stacks. Reset only that pool in the child callback.
/// # Safety
/// `reset` must be async-signal-safe and valid for the lifetime of the process.
pub unsafe fn signal_fork_reset(reset: fn()) -> Result<(), i32> {
    return_if!(!PROCESS.fork_ready.load(Acquire), Err(-ENOTSUP as i32));
    CTX.reset_stacks.store(reset as *mut (), Release);
    Ok(())
}
// Multiple threads can prepare a fork concurrently. Only the winner may unlock.
pub(crate) extern "C" fn before_fork() {
    let Some(t) = thread() else { return };
    let locked = (0..128).any(|_| CTX.writer.acquire(true));
    #[cfg(target_os = "linux")]
    let single = locked && ACTIVE_PRELOAD_PID.load(Acquire) != 0 && sys::os::single_threaded();
    #[cfg(target_os = "macos")]
    let single = false;
    t.fork.set((locked, single));
}
pub(crate) extern "C" fn parent_fork() {
    if thread().is_some_and(|t| t.fork.take().0) {
        CTX.writer.0.store(0, Release);
    }
}
/// Registered with `pthread_atfork` and invoked only in the child immediately after `fork`.
pub(crate) extern "C" fn after_fork() {
    let (locked, single) = thread().map(|local| local.fork.get()).unwrap_or_default();
    parent_fork();
    unsafe { sys::task::reset_identity() };
    let reset = CTX.reset_stacks.load(Acquire);
    if !reset.is_null() {
        unsafe { core::mem::transmute::<Ptr, fn()>(reset.cast())() };
    }
    let preload = cfg!(target_os = "linux") && bpftime_mode() == 1 && !context().is_null();
    if !locked || preload {
        let keep = locked && single && ACTIVE_PRELOAD_PID.swap(0, AcqRel) != 0;
        if keep && bpftime_global_shm_is_initialized() && bpftime_agent_pid(local_pid(), true) {
            ACTIVE_PRELOAD_PID.store(local_pid(), Release);
        } else {
            // Never traverse a partially published target or owner table.
            CTX.frozen.store(true, Release);
            [&CTX.users, &CTX.len, &CTX.count]
                .iter()
                .for_each(|atom| atom.store(0, Release));
            bind_log_ring(null_mut());
            shm::session::INITIALIZED.store(false, Release);
            unsafe { segment::close_session() };
        }
    }
    // Re-pin each surviving frame, including nested leases on the same count.
    let mut cur = thread().map_or(Ptr::default(), |local| local.leases.load(Acquire));
    while let Some(LeaseFrame(cnt, prev, _)) = unsafe { cur.cast::<LeaseFrame>().as_ref() } {
        cnt.pin();
        cur = *prev;
    }
    backend(false).map_or((), MapBackend::after_fork)
}

#[test]
fn failed_arm_discards_target() {
    let points = Points::<i32>::new();
    let mut g = AttachGuard(PhantomData);
    let rc = points.attach(
        &mut g,
        (0, 6),
        6,
        Callback::Fn(|_, _| Ok(0), 0),
        |_, _, _| (INVALID, false),
    );
    assert_eq!(rc, Err(INVALID));
    assert!(points.first.get().is_null());
}
