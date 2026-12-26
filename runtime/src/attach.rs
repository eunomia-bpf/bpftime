// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Attach points and generation-tagged execution leases shared by native adapters.
pub(crate) mod owner;
use crate::*;
use core::cell::Cell;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering::*};
use owner::{context, ACTIVE_PRELOAD_PID, CTX};
use shm::segment;
use sys::{task::local as thread, ENOTSUP};
const BUSY: i32 = -sys::EBUSY as i32;
const NOMEM: i32 = -sys::ENOMEM as i32;

// The high half identifies the process generation. A child can invalidate
// every inherited count without walking slots another thread was replacing.
#[derive(Default)]
pub(crate) struct ExecutionCount(pub(crate) AtomicU64);
impl ExecutionCount {
    pub(crate) fn pin(&self) {
        return_if!(self.acquire(false));
        self.0.fetch_add(1, SeqCst);
    }
    pub(crate) fn acquire(&self, exclusive: bool) -> bool {
        return_if!(exclusive && CTX.frozen.load(Relaxed), false);
        let gen = u64::from(PROCESS.fork_gen.load(Relaxed));
        let old = self.0.load(Relaxed);
        return_if!(old >> 32 == gen && (!exclusive || old as u32 != 0), false);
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
// The caller serializes access to the writer cells.
unsafe impl<T> Sync for Points<T> {}
#[derive(Default)]
struct Target<T> {
    next: Cell<*mut Self>,
    key: (Ptr, i32),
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
struct Member(AtomicPtr<Self>, i32, i32, (Run, Ptr));
pub const UPROBE_TYPES: [i32; 4] = [6, 7, 1008, 1009];
impl Override {
    /// Keep the result slot live through the synchronous invocation.
    pub fn capture(result: &mut Option<u64>) -> Self {
        /// # Safety
        /// `data` must point to the caller's live `Option<u64>` result slot.
        unsafe extern "C" fn set(data: Ptr, _: u64, value: u64) {
            unsafe { data.cast::<Option<u64>>().write(Some(value)) };
        }
        Self {
            set: Some(set),
            data: core::ptr::from_mut(result).cast(),
        }
    }
}

impl Dispatch {
    fn members(&self) -> impl Iterator<Item = (&AtomicPtr<Member>, &Member)> {
        let read = |slot: &'_ AtomicPtr<Member>| unsafe { slot.load(Relaxed).as_ref() };
        core::iter::successors(Some(&self.head), move |slot| Some(&read(slot)?.0))
            .map_while(move |slot| Some((slot, read(slot)?)))
    }
    pub fn with_lease<R>(&self, f: impl FnOnce() -> R) -> R {
        self.active.with_lease(f)
    }
    pub fn visit(&self, call: impl FnMut(i32, Run, Ptr)) {
        self.with_lease(|| self.each(call))
    }
    // Copy the successor before calling out. Native address removal may
    // clear the entire list from inside the current callback.
    #[inline(always)]
    fn each(&self, mut call: impl FnMut(i32, Run, Ptr)) {
        let mut cur = self.head.load(SeqCst);
        while !CTX.frozen.load(Relaxed) && !cur.is_null() {
            let Member(ref next, _, ty, (run, data)) = *unsafe { &*cur };
            cur = next.load(SeqCst);
            call(ty, run, data);
            return_if!(cur.is_null() || self.head.load(Acquire).is_null());
        }
    }
    /// Inline and trap share one entry hook for entry and override.
    /// # Safety
    /// `state` must point to the current thread's live `Callbacks` frame for the call duration.
    #[inline]
    pub unsafe fn invoke<const N: usize>(
        &self,
        state: *mut Callbacks,
        regs: impl Fn() -> [u64; N],
        kind: i32,
        ip: usize,
        mut cb: Override,
    ) -> bool {
        let [entry, ret, filter, repl] = UPROBE_TYPES;
        let mut leave = false;
        // The adapter owns this callback frame until all phases finish.
        self.with_lease(|| {
            let set = cb.set.take();
            // SAFETY: save values, never a borrow spanning a nested callback.
            let ip0 = unsafe { (&raw mut (*state).ip).replace(ip) };
            let cb0 = unsafe { (&raw mut (*state).override_cb).replace(cb) };
            let extra = (kind == entry && set.is_some()).then_some(filter);
            for phase in core::iter::once(kind).chain(extra) {
                if phase == filter {
                    unsafe { (*state).override_cb.set = set };
                }
                self.each(|ty, run, data| {
                    leave |= ty == ret;
                    return_if!(ty != phase && !(phase == filter && ty == repl));
                    let mut copy = regs();
                    let mut out = 0;
                    let ptr = copy.as_mut_ptr().cast();
                    let rc = unsafe { run(data, ptr, size_of_val(&copy), &mut out) };
                    if ty == repl && rc >= 0 {
                        unsafe { override_value(0, out) };
                    }
                });
            }
            unsafe { ((*state).ip, (*state).override_cb) = (ip0, cb0) };
        });
        leave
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
    /// # Safety
    /// Caller must serialize writer access to `self`.
    pub unsafe fn link_count(&self) -> usize {
        self.targets().map(|t| t.calls.members().count()).sum()
    }
    /// Serialize updates. Keep callback data live until successful removal.
    /// # Safety
    /// Caller must serialize writer access and keep `callback` valid until detached.
    pub unsafe fn attach(
        &self,
        key: (Ptr, i32),
        ty: i32,
        callback: (Run, Ptr),
        arm: impl FnOnce(&mut T, &Dispatch, Option<i32>) -> (i32, bool),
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
        let node = unsafe { ptr.as_ref() };
        let calls = &node.calls;
        let last = calls.members().last().map(|(_, m)| m);
        let (rc, kept) = if last.is_none() && calls.active.busy() {
            (BUSY, false)
        } else if calls.members().any(|(_, m)| m.2 == ty) {
            (0, false)
        } else {
            node.with(|st| arm(st, calls, last.map(|m| m.2)))
        };
        match (existing, rc >= 0 || kept) {
            (None, true) => node.next.set(self.first.replace(ptr.as_ptr())),
            (None, false) => unsafe { discard(ptr.as_ptr()) },
            _ => {}
        }
        return_if!(rc < 0, {
            unsafe { discard(mem) };
            Err(rc)
        });
        last.map_or(&calls.head, |m| &m.0).store(mem, Release);
        self.serial.set(id);
        Ok(id)
    }
    /// # Safety
    /// Caller must serialize writer access to `self`.
    pub unsafe fn detach(&self, id: i32, disarm: impl FnOnce(&mut T, i32, bool) -> i32) -> i32 {
        let hit = self.targets().find_map(|node| {
            let entry = node.calls.members().find(|(_, m)| m.1 == id)?;
            Some((node, entry.0, entry.1))
        });
        let (node, slot, mem) = some_or_return!(hit, MISSING);
        let calls = &node.calls;
        return_if!(calls.active.busy(), BUSY);
        // Withdraw before the final reader check. A racing reader either
        // pins the old list or sees the new successor.
        let ptr = slot.swap(mem.0.load(Relaxed), SeqCst);
        let rc = if calls.active.busy() {
            BUSY
        } else if calls.members().any(|(_, o)| o.2 == mem.2) {
            0
        } else {
            node.with(|st| disarm(st, mem.2, calls.head.load(Relaxed).is_null()))
        };
        match rc < 0 {
            true => slot.store(ptr, Release),
            false => unsafe { discard(ptr) },
        }
        rc
    }
    /// Exclude other readers. A callback may clear its own target.
    /// # Safety
    /// Caller must serialize writer access and exclude concurrent readers.
    pub unsafe fn clear(&self, addr: Option<Ptr>, disarm: impl Fn(&mut T)) -> Result<(), i32> {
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
    /// Caller must serialize writer access after excluding all native entries.
    pub unsafe fn reclaim(&self, mut release: impl FnMut(&mut T) -> i32) -> i32 {
        let mut rc = 0i32;
        let mut slot = &self.first;
        while let Some(node) = unsafe { slot.get().as_ref() } {
            let empty = node.calls.head.load(Acquire).is_null();
            match if empty { node.with(&mut release) } else { BUSY } {
                0 => unsafe { discard(slot.replace(node.next.get())) },
                err => {
                    rc = rc.min(err);
                    slot = &node.next;
                }
            }
        }
        rc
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
/// # Safety
/// Registered with `pthread_atfork` and invoked only in the child immediately after `fork`.
pub(crate) unsafe extern "C" fn after_fork() {
    let (locked, single) = thread().map(|t| t.fork.get()).unwrap_or_default();
    parent_fork();
    unsafe { sys::task::reset_identity() };
    let reset = CTX.reset_stacks.load(Acquire);
    if !reset.is_null() {
        unsafe { core::mem::transmute::<*mut (), fn()>(reset)() };
    }
    let preload = cfg!(target_os = "linux") && bpftime_mode() == 1 && !context().is_null();
    if !locked || preload {
        if locked
            && ACTIVE_PRELOAD_PID.swap(0, AcqRel) != 0
            && single
            && bpftime_global_shm_is_initialized()
            && bpftime_agent_pid(local_pid(), true)
        {
            ACTIVE_PRELOAD_PID.store(local_pid(), Release);
        } else {
            // Never traverse a partially published target or owner table.
            CTX.frozen.store(true, Release);
            let _ = [&CTX.users, &CTX.len, &CTX.count].map(|a| a.store(0, Release));
            bind_log_ring(null_mut());
            shm::session::INITIALIZED.store(false, Release);
            unsafe { segment::close_session() };
        }
    }
    // Re-pin each surviving frame, including nested leases on the same count.
    let mut cur = thread().map_or(null_mut(), |t| t.leases.load(Acquire));
    while let Some(LeaseFrame(cnt, prev, _)) = unsafe { cur.cast::<LeaseFrame>().as_ref() } {
        cnt.pin();
        cur = *prev;
    }
    if let Some(k) = kernel() {
        unsafe { (k.after_fork)() };
    }
}

#[test]
fn failed_arm_discards_target() {
    extern "C" fn callback(_: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
        0
    }
    let points = Points::<i32>::new();
    let key = (null_mut(), 6);
    let rc = unsafe { points.attach(key, 6, (callback, null_mut()), |_, _, _| (INVALID, false)) };
    assert_eq!(rc, Err(INVALID));
    assert!(points.first.get().is_null());
}
