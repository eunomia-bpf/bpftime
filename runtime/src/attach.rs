// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Attach points shared by native adapters and the process-wide owner.
pub(crate) mod owner;
use crate::{
    sys::{self, EBUSY, ENOMEM},
    *,
};
use core::{
    cell::{Cell, UnsafeCell},
    ptr::NonNull,
    sync::atomic::{AtomicPtr, Ordering::*},
};
use owner::{ExecutionCount, FROZEN};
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
    state: UnsafeCell<T>,
    calls: Dispatch,
}
#[derive(Default)]
pub struct Dispatch {
    head: AtomicPtr<Member>,
    active: ExecutionCount,
}
struct Member {
    next: AtomicPtr<Self>,
    id: i32,
    ty: i32,
    callback: (Run, Ptr),
}
pub const UPROBE_TYPES: [i32; 4] = [6, 7, 1008, 1009];
impl Override {
    /// Keep the result slot live through the synchronous invocation.
    pub fn capture(result: &mut Option<u64>) -> Self {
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
        let read = |s: &'_ AtomicPtr<Member>| unsafe { s.load(Relaxed).as_ref() };
        core::iter::successors(Some(&self.head), move |s| Some(&read(s)?.next))
            .map_while(move |s| Some((s, read(s)?)))
    }
    pub fn with_lease<R>(&self, f: impl FnOnce() -> R) -> R {
        let mut frame = None;
        let _lease = Execution::enter(&self.active, &mut frame);
        f()
    }
    pub fn visit(&self, call: impl FnMut(i32, Run, Ptr)) {
        self.with_lease(|| self.each(call))
    }
    // Copy the successor before calling out. Native address removal may
    // clear the entire list from inside the current callback.
    #[inline(always)]
    pub(super) fn each(&self, mut call: impl FnMut(i32, Run, Ptr)) {
        return_if!(FROZEN.load(Relaxed));
        let mut cursor = self.head.load(SeqCst);
        while let Some(m) = unsafe { cursor.as_ref() } {
            cursor = m.next.load(SeqCst);
            call(m.ty, m.callback.0, m.callback.1);
            return_if!(
                cursor.is_null() || FROZEN.load(Relaxed) || self.head.load(Acquire).is_null()
            );
        }
    }
    /// Inline and trap share one entry hook for entry and override.
    /// Frida supplies a separate override hook and a plain entry listener.
    #[inline]
    pub unsafe fn invoke<const N: usize>(
        &self,
        state: *mut Callbacks,
        regs: impl Fn() -> [u64; N],
        kind: i32,
        ip: usize,
        mut cb: Override,
    ) -> bool {
        let [entry, ret, filter, replacement] = UPROBE_TYPES;
        let mut leave = false;
        // The adapter owns this callback frame until all phases finish.
        self.with_lease(|| unsafe {
            let previous = (&raw mut (*state).ip).replace(ip);
            let set = cb.set.take();
            let saved = core::mem::replace(&mut (*state).override_cb, cb);
            let extra = (kind == entry && set.is_some()).then_some(filter);
            for phase in core::iter::once(kind).chain(extra) {
                if phase == filter {
                    (*state).override_cb.set = set;
                }
                self.each(|ty, run, data| {
                    leave |= ty == ret;
                    return_if!(ty != phase && !(phase == filter && ty == replacement));
                    let (mut copy, mut out) = (regs(), 0);
                    let rc = run(data, copy.as_mut_ptr().cast(), size_of_val(&copy), &mut out);
                    if ty == replacement && rc >= 0 {
                        override_value(0, out);
                    }
                });
            }
            (*state).override_cb = saved;
            (*state).ip = previous;
        });
        leave
    }
}
impl<T: Default> Points<T> {
    pub const fn new() -> Self {
        Self {
            first: Cell::new(null_mut()),
            serial: Cell::new(0),
        }
    }
    fn targets(&self) -> impl Iterator<Item = &Target<T>> {
        unsafe { core::iter::successors(self.first.get().as_ref(), |p| p.next.get().as_ref()) }
    }
    /// Serialize updates. Keep callback data live until successful removal.
    /// On failure, arm reports whether a native recovery handle still pins the target.
    pub unsafe fn attach(
        &self,
        key: (Ptr, i32),
        ty: i32,
        callback: (Run, Ptr),
        arm: impl FnOnce(&mut T, &Dispatch, bool) -> (i32, bool),
    ) -> Result<i32, i32> {
        let id = self.serial.get().checked_add(1).ok_or(-ENOMEM as i32)?;
        let existing = self.targets().find(|p| p.key == key);
        let m = local(Member {
            next: AtomicPtr::default(),
            id,
            ty,
            callback,
        })?;
        // Only the writer may publish or discard these private mappings.
        unsafe {
            let target = match existing {
                Some(p) => NonNull::from(p),
                None => local(Target {
                    key,
                    ..Default::default()
                })
                .inspect_err(|_| sys::shm::munmap(m.as_ptr().cast(), size_of::<Member>()))?,
            };
            let p = target.as_ref();
            let d = &p.calls;
            let first = d.head.load(Relaxed).is_null();
            let (rc, retained) = if first && d.active.busy() {
                (-EBUSY as i32, false)
            } else if d.members().any(|(_, m)| m.ty == ty) {
                (0, false)
            } else {
                arm(&mut *p.state.get(), d, first)
            };
            if existing.is_none() && (rc >= 0 || retained) {
                p.next.set(self.first.replace(target.as_ptr()));
            }
            if rc < 0 {
                if existing.is_none() && !retained {
                    target.drop_in_place();
                    sys::shm::munmap(target.as_ptr().cast(), size_of::<Target<T>>());
                }
                sys::shm::munmap(m.as_ptr().cast(), size_of::<Member>());
                return Err(rc);
            }
            let tail = d.members().last().map_or(&d.head, |(_, m)| &m.next);
            tail.store(m.as_ptr(), Release);
            self.serial.set(id);
            Ok(id)
        }
    }
    pub unsafe fn detach(&self, id: i32, disarm: impl FnOnce(&mut T, i32, bool) -> i32) -> i32 {
        for p in self.targets() {
            let d = &p.calls;
            let Some((slot, m)) = d.members().find(|(_, m)| m.id == id) else {
                continue;
            };
            return_if!(d.active.busy(), -EBUSY as i32);
            // Withdraw before the final reader check. A racing reader either
            // pins the old list or sees the new successor.
            slot.store(m.next.load(Relaxed), SeqCst);
            let rc = if d.active.busy() {
                -EBUSY as i32
            } else if !d.members().any(|(_, o)| o.ty == m.ty) {
                let last = d.head.load(Relaxed).is_null();
                disarm(unsafe { &mut *p.state.get() }, m.ty, last)
            } else {
                0
            };
            let ptr = core::ptr::from_ref(m).cast_mut();
            if rc < 0 {
                slot.store(ptr, Release);
            } else {
                unsafe { sys::shm::munmap(ptr.cast(), size_of::<Member>()) };
            }
            return rc;
        }
        MISSING
    }
    /// Exclude other readers. A callback may clear its own target.
    pub unsafe fn clear(&self, addr: Option<Ptr>, disarm: impl Fn(&mut T)) -> Result<(), i32> {
        let mut found = false;
        for p in self.targets().filter(|p| addr.is_none_or(|a| a == p.key.0)) {
            let mut cursor = p.calls.head.swap(null_mut(), SeqCst);
            if cursor.is_null() {
                continue;
            }
            found = true;
            unsafe {
                disarm(&mut *p.state.get());
                while let Some(m) = cursor.as_ref() {
                    let p = core::mem::replace(&mut cursor, m.next.load(Relaxed));
                    sys::shm::munmap(p.cast(), size_of::<Member>());
                }
            }
        }
        found.then_some(()).ok_or(MISSING)
    }
    // Only after excluding all native entries, including delayed returns.
    pub unsafe fn reclaim(&self, mut release: impl FnMut(&mut T) -> i32) -> i32 {
        let mut rc: i32 = 0;
        let mut slot = &self.first;
        while let Some(p) = unsafe { slot.get().as_ref() } {
            let err = if p.calls.head.load(Acquire).is_null() {
                release(unsafe { &mut *p.state.get() })
            } else {
                -EBUSY as i32
            };
            if err == 0 {
                let old = slot.replace(p.next.get());
                unsafe {
                    old.drop_in_place();
                    sys::shm::munmap(old.cast(), size_of::<Target<T>>());
                }
            } else {
                rc = rc.min(err);
                slot = &p.next;
            }
        }
        rc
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
