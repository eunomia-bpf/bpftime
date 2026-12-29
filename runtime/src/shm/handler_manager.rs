/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Only LIVE slots are visible. PREPARING writers own a private payload;
//! reset can revoke their ticket. BUSY protects in-place writes and teardown.
//! RESERVED holds a complete payload that reset can reclaim before publish.

use super::segment::{self, mapped, table, Mapped};
use crate::helper::valid_buffer;
use crate::map::{dispatch, Data, Key};
use crate::sys::{lock::Bss, os::local_pid, EBADF, EBUSY, ECANCELED, EEXIST};
use crate::sys::{ENAMETOOLONG, ENOMEM, ENOSPC};
use crate::{logger, with_log_ring, MapAttr, PerfData, Ptr, INVALID, MISSING, RINGBUF};
use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use core::slice::from_raw_parts;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
pub(crate) type Slots<'a> = &'a [AtomicU64];
type Reserve = fn(i32) -> i32;
type FreeFd = fn(i32);
type Epoll = extern "C" fn(i32) -> i32;
record! { Handler {
    kind: i32, ty: i32, id: i32, owner: i32, value: u64, aux: usize, offset: usize, len: usize,
    spill: i32, enabled: AtomicBool, custom: bool, has_cookie: bool, name: [c_char; 72],
    aot_len: u64, attr: MapAttr,
} }
// Preload hook slots initialized once during setup before concurrent dispatch.
static HOOKS: Bss<(Option<Reserve>, Option<FreeFd>, Option<Epoll>)> = Bss::new((None, None, None));
#[allow(unsafe_code)]
fn release_fd(fd: i32) {
    let _ = unsafe { (*HOOKS.0.get()).1 }.map(|free_fn| free_fn(fd));
}
#[allow(unsafe_code)]
pub unsafe fn bpftime_fd_hooks(reserve: Option<Reserve>, free: Option<FreeFd>, ep: Option<Epoll>) {
    unsafe { *HOOKS.0.get() = (reserve, free, ep) };
}
#[allow(unsafe_code)]
pub unsafe fn bpftime_epoll_hook(func: Option<Epoll>) {
    unsafe { (*HOOKS.0.get()).2 = func };
}
#[allow(unsafe_code)]
pub unsafe fn bpftime_release_fd(fd: i32) {
    release_fd(fd);
}
const FREE: u64 = 0;
const RESERVED: u64 = 1;
const LIVE: u64 = 2;
const BUSY: u64 = 3;
const PREPARING: u64 = 7;
const STATE: u64 = 7;
const GENERATION: u64 = u32::MAX as u64 & !STATE;

// Publish ownership in the same CAS as BUSY. A crash cannot leave a gap
// between taking the slot and identifying its writer.
fn busy(word: u64) -> u64 {
    (local_pid() as u64) << 32 | (word & GENERATION) | BUSY
}
fn next(word: u64) -> u64 {
    word.wrapping_add(STATE + 1) & GENERATION
}
#[allow(unsafe_code)]
impl Mapped {
    #[inline(always)]
    pub(crate) fn handler(&self, fd: i32, kind: i32) -> Option<&Handler> {
        return_if!(live(self.table, fd) == 0, None);
        // LIVE checks the index and publishes the initialized slot until close.
        let ent = unsafe { &*self.slot(fd)?.get() };
        (kind == 0 || ent.kind == kind).then_some(ent)
    }
    #[inline(never)]
    fn dispose(&self, ent: &Handler) {
        match ent.kind {
            1 => self.slab(ent).map_or((), dispatch::release_map),
            3 => {
                segment::deallocate(ent.data());
                _ = object(ent).map(|(ptr, _)| segment::deallocate(ptr));
            }
            4 => {
                if let Some(ev) = ent.perf() {
                    segment::deallocate(ev.buffer().unwrap_or_default().0);
                    unsafe { ev.write_lock.destroy() };
                    segment::deallocate(ent.data());
                }
                release_name(ent.spill);
            }
            _ => {}
        }
    }
    // Only a successful LIVE or reset claim reaches here. BUSY excludes reuse
    // through disposal, including reentry from an external map's free callback.
    pub(crate) fn clear(&self, fd: i32, cascade: bool) {
        let ent = unsafe { &*some_or_return!(self.slot(fd)).get() };
        self.dispose(ent);
        return_if!(!cascade || !matches!(ent.kind, 3 | 4));
        let prog = ent.kind == 3;
        let target = |link: &&Handler| (if prog { link.ty } else { link.id }) == fd;
        for idx in 0..self.table.len() as i32 {
            if let Some(link) = self.handler(idx, 2).filter(target) {
                unpublish(idx, prog, Some(link.owner));
            }
        }
    }
}

pub fn is_free(slot: &AtomicU64) -> bool {
    slot.load(Acquire) & STATE == FREE
}
pub fn live(table: Slots<'_>, fd: i32) -> u64 {
    let word = some_or_return!(table.get(fd as usize), 0).load(Acquire);
    return_if!(word & STATE != LIVE, 0);
    word
}

/// Scan in fd order, skipping free slots and writers still initializing payloads.
pub fn next_live(table: Slots<'_>, start: usize) -> i32 {
    let hit = (start..table.len()).find(|&idx| live(table, idx as i32) != 0);
    hit.map_or(-1, |idx| idx as i32)
}
/// Advance the generation on teardown or replacement, including same-epoch reuse.
fn transition(slot: &AtomicU64, from: u64, to: impl FnOnce(u64) -> u64) -> Option<u64> {
    let old = slot.load(Acquire);
    let word = (old & STATE == from).then(|| to(old))?;
    slot.compare_exchange(old, word, AcqRel, Acquire).ok()?;
    Some(word)
}
pub fn claim_live(slot: &AtomicU64) -> bool {
    transition(slot, LIVE, busy).is_some()
}

/// Keep the old payload intact and exclude reset until the host decides
/// whether to replace the descriptor. Only a dead writer may be displaced.
pub fn replace(table: Slots<'_>, fd: i32, apply: impl FnOnce(bool) -> i32) -> i32 {
    let slot = some_or_return!(table.get(fd as usize), -ENOSPC as i32);
    let old = slot.load(Acquire);
    return_if!(!matches!(old & STATE, FREE | LIVE), -EBUSY as i32);
    let claim = slot.compare_exchange(old, busy(old), AcqRel, Acquire);
    return_if!(claim.is_err(), -EBUSY as i32);
    let rc = apply(old & STATE == LIVE);
    slot.store(if rc < 0 { old } else { next(old) | LIVE }, Release);
    rc
}

pub fn prepare(slot: &AtomicU64, replacing: bool) -> u64 {
    let from = if replacing { BUSY } else { FREE };
    let step = |word| [word & GENERATION, next(word)][usize::from(replacing)];
    transition(slot, from, |word| step(word) | PREPARING).unwrap_or(0)
}

/// Only a matching ticket can install the payload or abandon preparation.
pub fn finish(slot: &AtomicU64, ticket: u64, install: bool) -> bool {
    let next = if install { busy(ticket) } else { next(ticket) };
    ticket & STATE == PREPARING && slot.compare_exchange(ticket, next, AcqRel, Acquire).is_ok()
}
pub fn installed(slot: &AtomicU64) -> bool {
    transition(slot, BUSY, |word| word & GENERATION | RESERVED).is_some()
}

/// Cancel private preparation or take exclusive ownership of a complete payload.
/// Teardown advances the generation before any delayed publisher can reuse the fd.
pub fn claim_reset(slot: &AtomicU64) -> bool {
    slot.try_update(AcqRel, Acquire, |word| match word & STATE {
        PREPARING => Some(next(word)),
        // Payload may be partially written or already disposed. Never drop it twice.
        BUSY if crate::sys::shm::dead((word >> 32) as i32) => Some(next(word)),
        RESERVED | LIVE => Some(busy(word)),
        _ => None,
    })
    .is_ok_and(|word| matches!(word & STATE, RESERVED | LIVE))
}

pub fn clear(slot: &AtomicU64) {
    transition(slot, BUSY, next);
}
pub fn publish(slot: &AtomicU64, ticket: u64) -> bool {
    let base = ticket & !STATE;
    slot.compare_exchange(base | RESERVED, base | LIVE, Release, Acquire)
        .is_ok()
}
#[allow(unsafe_code)]
impl Handler {
    pub fn snapshot(&self) -> Self {
        let enabled = self.enabled.load(Acquire).into();
        Self { enabled, ..*self }
    }
    pub fn data(&self) -> Data {
        let ptr = mapped().and_then(|seg| seg.payload(self.offset, self.len));
        ptr.map_or(Data::default(), NonNull::as_ptr)
    }
    pub(crate) fn perf(&self) -> Option<&'static PerfData> {
        return_if!(self.kind != 4 || self.ty != 1 || self.custom, None);
        let ptr = mapped()?.payload::<PerfData>(self.offset, self.len)?;
        Some(unsafe { ptr.as_ref() })
    }
    pub fn label_cstr(&self) -> &CStr {
        let spill = mapped().and_then(|hdr| hdr.names.get(self.spill as usize));
        unsafe { CStr::from_ptr(spill.map_or(self.name.as_ptr(), |ent| ent.name.get().cast())) }
    }
    pub fn insns(&self) -> Option<&[u8]> {
        let ptr = self.data();
        let ok = self.kind == 3 && self.aux != 0 && self.aux.checked_mul(8) == Some(self.len);
        (ok && !ptr.is_null()).then(|| unsafe { from_raw_parts(ptr, self.len) })
    }
    /// Copy live instruction words by value so callers never borrow shared memory as a slice.
    pub(crate) fn insn_words(
        &self,
    ) -> Option<impl ExactSizeIterator<Item = bpftime_vm::Insn> + Clone> {
        let data = self.data();
        let bytes = crate::prog::instruction_bytes(data as usize, self.aux)?;
        return_if!(bytes > self.len, None);
        Some(unsafe { crate::helper::adapters::words(data, self.aux) })
    }
    // All fields have valid zero representations. Only events may spill a name.
    pub(crate) fn new(kind: i32, name: &[u8]) -> Self {
        let mut ent: Self = unsafe { core::mem::zeroed() };
        (ent.kind, ent.spill) = (kind, -1);
        crate::config::copy(&mut ent.name, name);
        ent
    }
    pub(crate) fn link(fd: i32, prog: i32, target: i32, owner: i32, cookie: Option<u64>) -> i32 {
        let mut ent = Self::new(2, &[]);
        (ent.ty, ent.id, ent.owner) = (prog, target, owner);
        (ent.has_cookie, ent.value) = (cookie.is_some(), cookie.unwrap_or_default());
        ent.install(fd)
    }
    pub(crate) fn install(self, fd: i32) -> i32 {
        Self::install_fd(fd, |_| Ok(self))
    }
    fn install_fd(id: i32, make: impl FnOnce(&Mapped) -> Result<Self, i32>) -> i32 {
        let view = some_or_return!(mapped(), MISSING);
        let fd = if id < 0 { bpftime_reserve_fd() } else { id };
        return_if!(fd < 0, fd);
        // Automatic reservations already checked this table before accepting the fd.
        let slot = some_or_return!(view.table.get(fd as usize), -ENOSPC as i32);
        let rc = make(view).map_or_else(|err| err, |ent| ent.publish(view, slot, fd, id >= 0));
        (rc < 0 && id < 0).then(|| release_fd(fd));
        rc
    }
    fn prepare(&mut self, view: &Mapped, fd: i32) -> Result<(), i32> {
        return_if!(self.kind == 1, dispatch::create(view, self, fd));
        return_if!(self.kind != 4 || self.ty != 1 || self.custom, Ok(()));
        self.len = size_of::<PerfData>();
        self.offset = view.allocate(self.len, 8).ok_or(-ENOMEM as i32)?;
        let mem = view.offset(self.offset);
        // Fresh, aligned and private until the slot is published.
        let perf = unsafe { &mut *mem.cast::<PerfData>() };
        (perf.cpu, perf.config, perf.sample_type) = (self.id, self.value as i64, self.aux as i32);
        (perf.target_pid, perf.pagesize) = ((-1).into(), view.page);
        return_if!(unsafe { perf.write_lock.init() }, Ok(()));
        segment::deallocate(mem);
        Err(-ENOMEM as i32)
    }
    fn publish(mut self, view: &Mapped, slot: &AtomicU64, fd: i32, explicit: bool) -> i32 {
        let replace_live = explicit && self.kind == 1 && claim_live(slot);
        replace_live.then(|| view.clear(fd, true));
        let ticket = prepare(slot, replace_live);
        (ticket == 0 && self.kind == 3).then(|| view.dispose(&self));
        return_if!(ticket == 0, -EEXIST as i32);
        let result = self.prepare(view, fd);
        let owned = finish(slot, ticket, result.is_ok());
        status!(result);
        if !owned {
            self.spill = -1; // The event caller releases its private name.
            view.dispose(&self);
            return -EBUSY as i32;
        }
        let err = [-EBUSY as i32, -ECANCELED][usize::from(self.kind == 4)];
        let _ = view.slot(fd).map(|cell| unsafe { cell.get().write(self) });
        return_if!(installed(slot) && publish(slot, ticket), fd);
        err
    }
}
#[inline]
pub fn bpftime_next_live(start: i32) -> i32 {
    next_live(table(), start as usize)
}
// Reload the table after callbacks that can release descriptors.
#[inline]
pub fn live_fds() -> impl Iterator<Item = i32> {
    let step = |&fd: &i32| Some(bpftime_next_live(fd + 1)).filter(|&next| next >= 0);
    core::iter::successors(step(&-1), step)
}
#[inline]
pub(crate) fn fd_ticket(fd: i32) -> u64 {
    live(table(), fd)
}
#[inline(always)]
pub(crate) fn get(fd: i32, kind: i32) -> Option<&'static Handler> {
    mapped()?.handler(fd, kind)
}
// Only copied fields escape this lookup. Never borrow a slot across a callback.
#[inline]
pub fn handler_fields<T>(fd: i32, kind: i32, read: impl FnOnce(&Handler) -> T) -> Option<T> {
    get(fd, kind).map(read)
}
// Hook-backed handles must own a kernel descriptor. Standalone handles
// count down from the high end, skipping process-local epoll slots.
#[allow(unsafe_code)]
pub fn bpftime_reserve_fd() -> i32 {
    // Registration excludes dispatch. The hooks take only descriptor numbers.
    let (reserve, _, epoll) = unsafe { *HOOKS.0.get() };
    let (slots, full) = (table(), -ENOSPC as i32);
    let free = |fd: i32| slots.get(fd as usize).is_some_and(is_free);
    let Some(reserve) = reserve else {
        let open = |&fd: &i32| free(fd) && epoll.is_none_or(|func| func(fd) == 0);
        return (3..slots.len() as i32).rev().find(open).unwrap_or(full);
    };
    let mut floor = 3;
    loop {
        let fd = reserve(floor);
        return_if!(fd < 0 || free(fd), fd);
        release_fd(fd);
        return_if!(fd as usize >= slots.len(), full);
        floor = fd + 1;
    }
}
fn release_name(idx: i32) {
    _ = mapped()
        .and_then(|hdr| hdr.names.get(idx as usize))
        .map(|ent| ent.state.store(0, Release));
}
/// Create a BPF link handler, validating program and perf-event targets.
pub fn create_link(fd: i32, prog: i32, target: i32, ty: u32, cookie: u64) -> i32 {
    let bad = (ty == 41 && !crate::is_perf_event(target)) || !crate::is_program(prog);
    return_if!(bad, -EBADF);
    Handler::link(fd, prog, target, 0, (ty == 41).then_some(cookie))
}
#[allow(unsafe_code)]
/// Return the mapped AOT ELF object slice for a published program handler, if present.
pub(crate) fn object_slice(handler: &Handler) -> Option<crate::sys::ShmSlice<'static>> {
    let len = handler.aot_len as usize;
    let ptr = mapped()?.payload(handler.value as usize, len)?;
    Some(unsafe { crate::sys::ShmSlice::new(ptr.as_ptr(), len) })
}
pub(crate) fn object(ent: &Handler) -> Option<(Data, usize)> {
    let len = ent.aot_len as usize;
    Some((mapped()?.payload(ent.value as usize, len)?.as_ptr(), len))
}
fn store(view: &Mapped, src: &[u8]) -> Result<usize, i32> {
    let off = view.allocate(src.len(), 8).ok_or(-ENOMEM as i32)?;
    // The fresh reservation is private until the handler publishes its offset.
    let dst = view.arena_slice(off, src.len()).ok_or(-ENOMEM as i32)?;
    dst.store(src);
    Ok(off)
}
#[allow(unsafe_code)]
pub unsafe fn aot(fd: i32, src: Key, len: usize) -> Data {
    let view = some_or_return!(mapped(), Data::default());
    let hit = some_or_return!(view.handler(fd, 3), Data::default());
    return_if!(src.is_null(), object(hit).unwrap_or_default().0);
    return_if!(!valid_buffer(src as u64, len as u64), Data::default());
    let bytes = unsafe { from_raw_parts(src, len) };
    let off = some_or_return!(store(view, bytes).ok(), Data::default());
    let mut prev = Data::default();
    // Claim BUSY via replace() so slot updates never alias concurrent LIVE readers.
    let rc = replace(view.table, fd, |is_live| {
        let cell = some_or_return!(is_live.then(|| view.slot(fd)).flatten(), INVALID);
        let mut next = unsafe { &*cell.get() }.snapshot();
        return_if!(next.kind != 3, INVALID);
        prev = object(&next).unwrap_or_default().0;
        (next.value, next.aot_len) = (off as u64, len as u64);
        unsafe { cell.get().write(next) };
        0
    });
    let fresh = view.offset(off);
    segment::deallocate(if rc < 0 { fresh } else { prev });
    return_if!(rc < 0, Data::default());
    fresh
}
pub fn bpftime_unpublish(fd: i32) {
    unpublish(fd, false, None);
}
pub fn unpublish(fd: i32, cascade: bool, link_owner: Option<i32>) {
    let Some(view) = mapped() else { return };
    let slot = some_or_return!(view.table.get(fd as usize));
    return_if!(!claim_live(slot));
    let release = link_owner.map_or(cascade, |pid| pid != 0 && pid == local_pid());
    // Removing an event only unlinks its dependents. It cannot close itself.
    (cascade || link_owner.is_none()).then(|| view.clear(fd, cascade));
    clear(slot);
    release.then(|| release_fd(fd));
}
// Private to the preload boundary. Prepare the alias while the previous
// handler still owns its resources. Nothing after a successful dup3 can fail.
#[allow(unsafe_code)]
pub fn bpftime_map_dup3(fd: i32, to: i32, flags: i32, dup: fn(i32, i32, i32, Ptr) -> i32) -> i32 {
    let view = some_or_return!(mapped(), -ENOSPC as i32);
    replace(view.table, to, |is_live| {
        return_if!(fd < 0, -EBADF);
        let mut alias = Handler::new(1, &[]);
        alias.id = fd;
        status!(dispatch::create(view, &mut alias, to));
        // BUSY stabilizes the previous payload until dup commits.
        let old = is_live.then(|| view.slot(to)).flatten();
        let ent = old.map(|cell| unsafe { &*cell.get() });
        let ring = ent.filter(|ent| ent.kind == 1 && ent.ty == RINGBUF);
        let slab = ring.and_then(|ent| view.slab(ent));
        let ptr = slab.map_or(Ptr::default(), |sl| sl.data().cast());
        let rc = dup(fd, to, flags, ptr);
        if rc < 0 {
            view.dispose(&alias);
            return rc;
        }
        is_live.then(|| view.clear(to, true));
        let _ = view.slot(to).map(|cell| unsafe { cell.get().write(alias) });
        rc
    })
}
pub fn create_map(fd: i32, name: &[u8], attr: MapAttr) -> i32 {
    return_if!(name.len() >= 40, -ENAMETOOLONG);
    let mut ent = Handler::new(1, name);
    (ent.id, ent.ty, ent.attr) = (-1, attr.ty, attr);
    ent.install(fd)
}
pub fn publish_program(fd: i32, code: &[u8], name: &[u8], prog_type: i32, obj: &[u8]) -> i32 {
    return_if!(code.is_empty() || !code.len().is_multiple_of(8), INVALID);
    return_if!(name.len() >= 40, -ENAMETOOLONG);
    Handler::install_fd(fd, |view| {
        let mut slot = Handler::new(3, name);
        (slot.ty, slot.aux, slot.len, slot.aot_len) =
            (prog_type, code.len() / 8, code.len(), obj.len() as u64);
        // Both validated spans remain live until publication returns.
        slot.offset = store(view, code)?;
        if !obj.is_empty() {
            slot.value = store(view, obj).inspect_err(|_| segment::deallocate(slot.data()))? as u64;
        }
        Ok(slot)
    })
}
pub fn maps_dup(old: i32, new_fd: i32) -> i32 {
    return_if!(old == new_fd && new_fd >= 0, INVALID);
    return_if!(!is_map(old), -EBADF);
    let mut ent = Handler::new(1, &[]);
    ent.id = old;
    ent.install(new_fd)
}
pub fn attach_link(fd: i32, perf_fd: i32, prog: i32, cookie: Option<u64>, owner: i32) -> i32 {
    return_if!(!is_program(prog) || !is_perf_event(perf_fd), MISSING);
    Handler::link(fd, prog, perf_fd, owner, cookie)
}
pub fn custom_event(fd: i32, ty: i32, name: &CStr) -> i32 {
    event(fd, ty, name.to_bytes(), None)
}
#[allow(unsafe_code)]
pub(crate) fn event(fd: i32, ty: i32, name: &[u8], probe: Option<(i32, u64, usize)>) -> i32 {
    let custom = probe.is_none();
    let (id, value, aux) = probe.unwrap_or_default();
    // Only module probes use signed file offsets. Zero denotes the module base.
    let module = !custom && ty >= 6 && !matches!(ty, 8 | 9);
    return_if!(module && i64::try_from(value).is_err(), INVALID);
    let mut ent = Handler::new(4, name);
    if name.len() >= ent.name.len() {
        let view = some_or_return!(mapped(), MISSING);
        return_if!(name.len() >= 2048, -ENAMETOOLONG);
        let mut cells = view.names.iter().enumerate();
        let free = cells.find(|(_, cl)| cl.state.compare_exchange(0, 1, AcqRel, Acquire).is_ok());
        let (idx, cell) = some_or_return!(free, -ENOSPC as i32);
        // The CAS reserves the cell through the release store.
        crate::config::copy(unsafe { &mut *cell.name.get() }, name);
        cell.state.store(2, Release);
        ent.spill = idx as i32;
    }
    (ent.ty, ent.id, ent.value, ent.aux) = (ty, id, value, aux);
    (ent.custom, ent.enabled) = (custom, (!custom && ty >= 1008).into());
    super::perf::finish_event(ent.spill, ent.install(fd), release_name)
}
pub fn probe_event(fd: i32, pid: i32, name: &[u8], value: u64, ty: i32, aux: usize) -> i32 {
    let rc = event(fd, ty, name, Some((pid, value, aux)));
    return_if!(rc < 0 || !matches!(ty, 6 | 7), rc);
    let fmt = c"Created uprobe/uretprobe perf event handler, module name %s, offset %llx";
    with_log_ring(|ring| logger::log_named(ring, 2, fmt, name, value));
    rc
}
pub fn has_handler(fd: i32, kind: i32) -> bool {
    get(fd, kind).is_some()
}
pub fn enabled_event_target(fd: i32) -> Option<i32> {
    let ev = get(fd, 4)?;
    ev.enabled.load(Acquire).then_some(ev.id)
}
pub fn is_map(fd: i32) -> bool {
    has_handler(fd, 1)
}
pub fn is_program(fd: i32) -> bool {
    has_handler(fd, 3)
}
pub fn is_perf_event(fd: i32) -> bool {
    has_handler(fd, 4)
}
pub fn map_type(fd: i32) -> i32 {
    handler_fields(fd, 1, |ent| ent.ty).unwrap_or(-1)
}
pub fn set_event_enabled(fd: i32, value: bool) -> i32 {
    super::perf::perf_set_enabled(get(fd, 4).map(|ent| &ent.enabled), value)
}
#[test]
fn cancelled_writer_cannot_install_over_a_new_reservation() {
    let slot = &AtomicU64::new(0);
    let old = prepare(slot, false);
    assert!(!claim_reset(slot));
    assert!(!publish(slot, old));
    let new = prepare(slot, false);
    assert_ne!(old, new);
    assert!(!finish(slot, old, true));
    assert!(!finish(slot, old, false));
    assert!(finish(slot, new, true));
    assert!(!claim_reset(slot));
    assert!(!publish(slot, old));
    assert!(installed(slot));
    assert!(publish(slot, new));
    assert!(!publish(slot, new));
}
