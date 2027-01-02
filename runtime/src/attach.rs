// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Attach points, backend contract, and generation-tagged execution leases.
pub(crate) mod owner;
use crate::*;
use core::mem::{DropGuard, ManuallyDrop};
use core::ptr::{from_ref, without_provenance_mut, NonNull};
use core::sync::atomic::{AtomicI32, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use core::{cell::Cell, marker::PhantomData};
use owner::{
    active_backend, backend, context, live, local_bytes, with_attach_writer, ACTIVE_PRELOAD_PID,
    BACKENDS, BACKEND_LEN, BACKEND_TYPES, CTX, SLOT_COUNT, TYPE_LEN, USERS,
};
use shm::segment;
use sys::{task::local as thread, EFAULT, ENOTSUP};
const BUSY: i32 = -sys::EBUSY as i32;
const EXIST: i32 = -sys::EEXIST as i32;
const NOMEM: i32 = -sys::ENOMEM as i32;
static RESET_STACKS: AtomicUsize = AtomicUsize::new(0);

pub const ATTACH_SIGNAL: u8 = 1;
pub const ATTACH_UPROBE: u8 = 2;
pub const ATTACH_DEVICE: u8 = 4;
pub const ATTACH_UPROBE_SYM: u8 = 8;
pub type HelperList = &'static [(u32, &'static CStr, Helper)];

/// Exclusive writer proof constructed only by `with_attach_writer`.
pub struct AttachGuard(pub(super) PhantomData<NonNull<()>>);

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

/// Single safe attach interface implemented by Rust backends and the C FFI adapter.
pub trait Attach: Sync {
    fn parse(&self, _arg: &CStr) -> Result<usize, i32> {
        #[cfg(target_os = "linux")]
        if self.flags() & ATTACH_UPROBE != 0 {
            return crate::maps::uprobe_parse(_arg, self.flags() & ATTACH_UPROBE_SYM != 0);
        }
        Err(INVALID)
    }
    fn attach(&self, _: &mut AttachGuard, _: Callback, _: usize, _: i32) -> Result<i32, i32> {
        Err(INVALID)
    }
    fn attach_device(
        &self,
        _: &mut AttachGuard,
        _: usize,
        _: &CStr,
        _: &[[u8; 8]],
        _: i32,
    ) -> Result<i32, i32> {
        Err(INVALID)
    }
    fn detach(&self, _guard: &mut AttachGuard, _id: i32) -> i32 {
        INVALID
    }
    fn free_event(&self, _: usize) {}
    fn is_mapped(&self, _module: &CStr) -> bool {
        #[cfg(target_os = "linux")]
        if self.flags() & ATTACH_UPROBE != 0 {
            return crate::maps::uprobe_mapped(_module, self.flags() & ATTACH_UPROBE_SYM != 0);
        }
        true
    }
    fn destroy(&self, _: &mut AttachGuard, _close: bool) {}
    fn flags(&self) -> u8 {
        0
    }
    fn helpers(&self) -> HelperList {
        &[]
    }
    fn stack(&self, _frames: &mut [u64]) -> Option<i32> {
        None
    }
    fn notify(&self, _args: Option<&[u8]>, _start: bool) {}
}

/// Register one attach backend for `types` on a live attach context.
pub fn register_attach(ctx: Ptr, types: &[i32], imp: &'static dyn Attach) -> i32 {
    with_attach_writer(|guard| register_attach_locked(guard, ctx, types, imp)).unwrap_or(BUSY)
}
pub fn register_attach_locked(
    _guard: &mut AttachGuard,
    ctx: Ptr,
    types: &[i32],
    imp: &'static dyn Attach,
) -> i32 {
    return_if!(!live(ctx) || types.is_empty(), INVALID);
    let dup = size_of_val(imp) != 0 && CTX.backends().any(|ent| core::ptr::addr_eq(ent, imp));
    return_if!(dup, EXIST);
    let (idx, start) = (BACKEND_LEN.load(Relaxed), TYPE_LEN.load(Relaxed));
    for (pos, &ty) in types.iter().enumerate() {
        return_if!(
            backend(ty).is_some() || types.get(..pos).is_some_and(|s| s.contains(&ty)),
            EXIST
        );
        let entry = some_or_return!(BACKEND_TYPES.get(start + pos), NOMEM);
        entry.store(((idx as u64 + 1) << 32) | ty as u32 as u64, Relaxed);
    }
    return_if!(idx >= BACKENDS.len(), NOMEM);
    TYPE_LEN.store(start + types.len(), Relaxed);
    // WRITER initializes one unpublished slot. A single release publishes all aliases.
    unsafe { (*BACKENDS[idx].0.get()).write(imp) };
    BACKEND_LEN.store(idx + 1, Release);
    0
}
pub fn has_backend(ctx: Ptr, ty: i32) -> bool {
    CTX.readers
        .with_lease(|| live(ctx) && backend(ty).is_some())
}
fn with_backend(ctx: Ptr, ty: i32, run: impl FnOnce(&mut AttachGuard, &dyn Attach) -> i32) -> i32 {
    let call = |guard: &mut AttachGuard| match live(ctx).then(|| backend(ty)).flatten() {
        Some((_, imp)) => run(guard, imp),
        None => MISSING,
    };
    with_attach_writer(call).unwrap_or(BUSY)
}
pub fn attach_callback(ctx: Ptr, ty: i32, event: usize, cb: Callback) -> i32 {
    with_backend(ctx, ty, |g, imp| {
        imp.attach(g, cb, event, ty).unwrap_or_else(|e| e)
    })
}
pub fn detach_callback(ctx: Ptr, ty: i32, id: i32) -> i32 {
    with_backend(ctx, ty, |guard, imp| imp.detach(guard, id))
}
pub fn notify_backends(args: Option<&[u8]>, start: bool) {
    CTX.readers
        .with_lease(|| CTX.backends().for_each(|imp| imp.notify(args, start)));
}
pub(crate) fn allow_helper(id: u32, addr: usize) -> bool {
    let has = |&(hid, _, func): &(u32, &CStr, Helper)| hid == id && func as usize == addr;
    let ok = |imp: &dyn Attach| imp.flags() & ATTACH_SIGNAL != 0 && imp.helpers().iter().any(has);
    addr != 0 && CTX.readers.with_lease(|| CTX.backends().any(ok))
}
pub(crate) fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let read = || {
        let hit = active_backend().and_then(|imp| imp.stack(out));
        hit.or_else(|| CTX.backends().find_map(|imp| imp.stack(out)))
    };
    let count = some_or_return!(CTX.readers.with_lease(read), -ENOTSUP as i32);
    return_if!(count > out.len() as i32, -EFAULT as i32);
    count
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
    pub(crate) fn with_lease<T>(&self, run: impl FnOnce() -> T) -> T {
        self.pin();
        self.scope(run)
    }
    // Publish only after the frame reaches its final stack address.
    pub(crate) fn scope<T>(&self, run: impl FnOnce() -> T) -> T {
        let head = thread().map(|loc| &loc.leases);
        let prev = head.map_or(Ptr::default(), |slot| slot.load(Acquire));
        let frame = LeaseFrame(self, prev, head);
        if let Some(slot) = head {
            slot.store(from_ref(&frame).cast_mut().cast(), Release);
        }
        run()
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

// Read an `AtomicPtr` node link storing only null or live `local` nodes under `AttachGuard`.
fn load_node<T>(slot: &AtomicPtr<T>) -> Option<&T> {
    // SAFETY: `Points`/`Dispatch` links store only null or live `local` nodes under `AttachGuard`.
    unsafe { slot.load(Relaxed).as_ref() }
}

// One list per backend. Only its serialized writer touches the target list
// and native state. A callback borrows just the stable dispatch head.
#[derive(Default)]
pub struct Points<T>(AtomicPtr<Target<T>>, AtomicI32);
// The writer guard serializes access to the target list and per-target state.
#[derive(Default)]
struct Target<T> {
    next: AtomicPtr<Self>,
    key: (usize, i32),
    state: Cell<T>,
    calls: Dispatch,
}
impl<T: Default> Target<T> {
    fn with<R>(&self, run: impl FnOnce(&mut T) -> R) -> R {
        let mut st = self.state.take();
        let res = run(&mut st);
        self.state.set(st);
        res
    }
}
#[derive(Default)]
pub struct Dispatch(AtomicPtr<Member>, ExecutionCount);
// The successor is the only field the writer can change after publication.
// Fields are successor, link ID, probe type and callback.
struct Member(AtomicPtr<Self>, i32, i32, Callback);
pub const UPROBE_TYPES: [i32; 4] = [6, 7, 1008, 1009];

impl Dispatch {
    fn members(&self) -> impl Iterator<Item = (&AtomicPtr<Member>, &Member)> {
        core::iter::successors(Some(&self.0), |slot| Some(&load_node(slot)?.0))
            .map_while(|slot| Some((slot, load_node(slot)?)))
    }
    pub fn with_lease<R>(&self, run: impl FnOnce() -> R) -> R {
        self.1.with_lease(run)
    }
    pub fn visit(&self, call: impl FnMut(i32, Callback)) {
        self.with_lease(|| self.each(call))
    }
    // Copy the successor before calling out. Native address removal may
    // clear the entire list from inside the current callback.
    #[inline(always)]
    fn each(&self, mut call: impl FnMut(i32, Callback)) {
        let mut cur = self.0.load(SeqCst);
        while !CTX.frozen.load(Relaxed) && !cur.is_null() {
            let Member(ref next, _, ty, cb) = *unsafe { &*cur };
            cur = next.load(SeqCst);
            call(ty, cb);
            return_if!(cur.is_null() || self.0.load(Acquire).is_null());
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
            let tag = Some(core::any::TypeId::of::<C> as fn() -> _);
            let prev = local.ctx.replace((from_ref(ctx).cast(), tag));
            let [entry, ret, filter, repl] = UPROBE_TYPES;
            self.with_lease(|| {
                let prev_ip = local.callbacks.ip.replace(ip);
                let mut run = |phase: i32| {
                    self.each(|ty, cb| {
                        leave |= ty == ret;
                        return_if!(ty != phase && !(phase == filter && ty == repl));
                        let out = cb.call(&mut regs(ctx)).ok().filter(|_| ty == repl);
                        if let Some(val) = out {
                            set_override(val);
                        }
                    });
                };
                if kind != filter {
                    run(kind);
                }
                let over = allow_override && (kind == entry || kind == filter);
                result = over.then(|| with_override(|| run(filter))).flatten();
                local.callbacks.ip.set(prev_ip);
            });
            local.ctx.set(prev);
        });
        (leave, result)
    }
}
// Fresh private mapping for one page-aligned value.
pub fn local<T>(value: T) -> Result<NonNull<T>, i32> {
    // All supported targets map at least 4 KiB pages.
    return_if!(align_of::<T>() > 4096, Err(INVALID));
    let ptr = local_bytes::<T>(size_of::<T>())?;
    unsafe { ptr.write(value) };
    Ok(ptr)
}
/// # Safety
/// Caller must hold exclusive ownership of `ptr`, originally returned by `local`.
unsafe fn discard<T>(ptr: NonNull<T>) {
    unsafe { ptr.drop_in_place() };
    unsafe { sys::shm::munmap(ptr.as_ptr().cast(), size_of::<T>()) };
}
type LocalGuard<T> = DropGuard<NonNull<T>, fn(NonNull<T>)>;
fn guard_local<T>(value: T) -> Result<LocalGuard<T>, i32> {
    Ok(DropGuard::new(local(value)?, |ptr| unsafe { discard(ptr) }))
}

impl<T: Default> Points<T> {
    pub const fn new() -> Self {
        Self(AtomicPtr::new(without_provenance_mut(0)), AtomicI32::new(0))
    }
    fn targets(&self) -> impl Iterator<Item = &Target<T>> {
        core::iter::successors(load_node(&self.0), |node| load_node(&node.next))
    }
    pub fn link_count(&self, _guard: &AttachGuard) -> usize {
        self.targets()
            .map(|node| node.calls.members().count())
            .sum()
    }
    pub fn attach<'a>(
        &'a self,
        _guard: &mut AttachGuard,
        key: (usize, i32),
        ty: i32,
        callback: Callback,
        arm: impl FnOnce(&mut T, &'a Dispatch, Option<i32>) -> (i32, bool),
    ) -> Result<i32, i32> {
        let id = self.1.load(Relaxed).checked_add(1).ok_or(NOMEM)?;
        let mem = guard_local(Member(AtomicPtr::default(), id, ty, callback))?;
        let (node, fresh) = match self.targets().find(|node| node.key == key) {
            Some(node) => (node, None),
            None => {
                let target = Target {
                    key,
                    ..Target::default()
                };
                let guard = guard_local(target)?;
                // SAFETY: `*guard` is uniquely owned and stays live until linked or discarded.
                (unsafe { (*guard).as_ref() }, Some(guard))
            }
        };
        let calls = &node.calls;
        let (last, has_ty) = calls.members().fold((None, false), |(_, seen), (_, item)| {
            (Some(item), seen || item.2 == ty)
        });
        let (rc, kept) = match (last, has_ty) {
            (None, _) if calls.1.busy() => (BUSY, false),
            (_, true) => (0, false),
            _ => node.with(|st| arm(st, calls, last.map(|item| item.2))),
        };
        if let Some(guard) = fresh.filter(|_| rc >= 0 || kept) {
            let prev = self.0.swap(ManuallyDrop::new(guard).as_ptr(), Relaxed);
            node.next.store(prev, Relaxed);
        }
        return_if!(rc < 0, Err(rc));
        let tail = last.map_or(&calls.0, |item| &item.0);
        tail.store(ManuallyDrop::new(mem).as_ptr(), Release);
        self.1.store(id, Relaxed);
        Ok(id)
    }
    pub fn detach(
        &self,
        _guard: &mut AttachGuard,
        id: i32,
        disarm: impl FnOnce(&mut T, i32, bool) -> i32,
    ) -> i32 {
        let hit = self.targets().find_map(|node| {
            let (slot, mem) = node.calls.members().find(|(_, item)| item.1 == id)?;
            Some((node, slot, mem))
        });
        let (node, slot, mem) = some_or_return!(hit, MISSING);
        let calls = &node.calls;
        return_if!(calls.1.busy(), BUSY);
        // Withdraw before the final reader check. A racing reader either
        // pins the old list or sees the new successor.
        let ptr = slot.swap(mem.0.load(Relaxed), SeqCst);
        let rc = match () {
            _ if calls.1.busy() => BUSY,
            _ if calls.members().any(|(_, other)| other.2 == mem.2) => 0,
            _ => node.with(|st| disarm(st, mem.2, calls.0.load(Relaxed).is_null())),
        };
        if rc < 0 {
            slot.store(ptr, Release);
        } else if let Some(member) = NonNull::new(ptr) {
            unsafe { discard(member) };
        }
        rc
    }
    /// Release empty target states while keeping `Target` / `Dispatch` nodes addressable.
    pub fn reclaim_states(
        &self,
        _guard: &mut AttachGuard,
        mut release: impl FnMut(&mut T) -> i32,
    ) -> i32 {
        self.targets().fold(0i32, |rc, node| {
            let ok = node.calls.0.load(Acquire).is_null() && !node.calls.1.busy();
            rc.min(if ok { node.with(&mut release) } else { BUSY })
        })
    }
    fn detach_matching(
        &self,
        addr: Option<usize>,
        disarm: impl Fn(&mut T),
        mut on_drop: impl FnMut(NonNull<Member>),
    ) -> Result<(), i32> {
        let want = |item: &&Target<T>| addr.is_none_or(|pc| pc == item.key.0);
        let mut found = false;
        for node in self.targets().filter(want) {
            let cur = AtomicPtr::new(node.calls.0.swap(without_provenance_mut(0), SeqCst));
            let Some(_) = load_node(&cur) else { continue };
            found = true;
            node.with(&disarm);
            while let Some(member) = load_node(&cur) {
                let next = member.0.load(Relaxed);
                if let Some(ptr) = NonNull::new(cur.swap(next, Relaxed)) {
                    on_drop(ptr);
                }
            }
        }
        found.then_some(()).ok_or(MISSING)
    }
    /// Exclude other readers. A callback may clear its own target.
    /// # Safety
    /// Caller must exclude concurrent readers before discarding members.
    pub unsafe fn clear(
        &self,
        _guard: &mut AttachGuard,
        addr: Option<usize>,
        disarm: impl Fn(&mut T),
    ) -> Result<(), i32> {
        self.detach_matching(addr, disarm, |member| unsafe { discard(member) })
    }
    fn unlink_empty(&self, mut on_drop: impl FnMut(NonNull<Target<T>>)) {
        let mut slot = &self.0;
        while let Some(node) = load_node(slot) {
            if !node.calls.0.load(Acquire).is_null() {
                slot = &node.next;
            } else if let Some(target) = NonNull::new(slot.swap(node.next.load(Relaxed), Relaxed)) {
                on_drop(target);
            }
        }
    }
    /// # Safety
    /// Caller must exclude all native entries referencing any `&Dispatch` in `self`.
    pub unsafe fn reclaim(&self, _guard: &mut AttachGuard) {
        self.unlink_empty(|target| unsafe { discard(target) });
    }
}

/// The signal backend owns the return stacks. Reset only that pool in the child callback.
/// # Safety
/// `reset` must be async-signal-safe and valid for the lifetime of the process.
pub unsafe fn signal_fork_reset(reset: fn()) -> Result<(), i32> {
    return_if!(!PROCESS.fork_ready.load(Acquire), Err(-ENOTSUP as i32));
    RESET_STACKS.store(reset as usize, Release);
    Ok(())
}
// Multiple threads can prepare a fork concurrently. Only the winner may unlock.
pub(crate) extern "C" fn before_fork() {
    let Some(loc) = thread() else { return };
    let locked = (0..128).any(|_| CTX.writer.acquire(true));
    #[cfg(target_os = "linux")]
    let single = locked && ACTIVE_PRELOAD_PID.load(Acquire) != 0 && sys::os::single_threaded();
    #[cfg(target_os = "macos")]
    let single = false;
    loc.fork.set((locked, single));
}
pub(crate) extern "C" fn parent_fork() {
    if thread().is_some_and(|loc| loc.fork.take().0) {
        CTX.writer.0.store(0, Release);
    }
}
/// Registered with `pthread_atfork` and invoked only in the child immediately after `fork`.
pub(crate) extern "C" fn after_fork() {
    let (locked, single) = thread().map(|loc| loc.fork.get()).unwrap_or_default();
    parent_fork();
    unsafe { sys::task::reset_identity() };
    let raw = RESET_STACKS.load(Acquire);
    // SAFETY: `RESET_STACKS` stores only 0 or a valid `fn()` registered by `signal_fork_reset`.
    if let Some(reset) = unsafe { core::mem::transmute::<usize, Option<fn()>>(raw) } {
        reset();
    }
    let preload = cfg!(target_os = "linux") && bpftime_mode() == 1 && !context().is_null();
    if !locked || preload {
        let keep = locked && single && ACTIVE_PRELOAD_PID.swap(0, AcqRel) != 0;
        if keep && is_shm_initialized() && bpftime_agent_pid(local_pid(), true) {
            ACTIVE_PRELOAD_PID.store(local_pid(), Release);
        } else {
            // Never traverse a partially published target or owner table.
            CTX.frozen.store(true, Release);
            for slot in [&USERS, &BACKEND_LEN, &TYPE_LEN, &SLOT_COUNT] {
                slot.store(0, Release);
            }
            bind_log_ring(false);
            shm::session::INITIALIZED.store(false, Release);
            unsafe { segment::close_session() };
        }
    }
    // Re-pin each surviving frame, including nested leases on the same count.
    let mut cur = thread().map_or(Ptr::default(), |loc| loc.leases.load(Acquire));
    while let Some(LeaseFrame(cnt, prev, _)) = unsafe { cur.cast::<LeaseFrame>().as_ref() } {
        cnt.pin();
        cur = *prev;
    }
    crate::backend(false).map_or((), MapBackend::after_fork)
}

#[test]
fn failed_arm_discards_target() {
    let points = Points::<i32>::new();
    let mut guard = AttachGuard(PhantomData);
    let rc = points.attach(
        &mut guard,
        (0, 6),
        6,
        Callback::Fn(|_, _| Ok(0), 0),
        |_, _, _| (INVALID, false),
    );
    assert_eq!(rc, Err(INVALID));
    assert!(points.0.load(Relaxed).is_null());
}
