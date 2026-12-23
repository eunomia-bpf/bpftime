// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::storage;
use crate::{
    map::{perf, Data, Key},
    prog::{helpers::valid_buffer, instruction_bytes},
    shm::{
        handler_manager as hm,
        lock::{self, ShmLock},
        pid_set,
        ring::{Ring, Wrap},
        segment, session,
    },
    sys::{atom64, shm::payload, EBUSY, EINVAL, ENOMEM, ENOSPC},
    *,
};
use core::{
    cell::UnsafeCell,
    mem::transmute,
    ptr::NonNull,
    sync::atomic::{Ordering::*, *},
};
type Reserve = Option<fn(i32) -> i32>;
type ReleaseFd = Option<fn(i32)>;
type Epoll = Option<extern "C" fn(i32) -> i32>;
type Dup = fn(i32, i32, i32, Ptr) -> i32;
use segment::{base, header, slot, table, with_mapped};
record! { Handler {
    kind: i32, ty: i32, id: i32, owner: i32, value: u64, aux: usize, offset: usize, len: usize,
    spill: i32, enabled: bool, custom: bool, has_cookie: bool, name: [c_char; 72],
    aot_len: u64, attr: MapAttr,
}, Clone, Copy }
impl Handler {
    pub fn data(&self) -> Data {
        payload(self.offset, self.len).unwrap_or_default()
    }
    fn perf(&self) -> Option<*mut PerfData> {
        return_if!(self.ty != 1 || self.custom, None);
        payload(self.offset, self.len)
    }
    pub(crate) fn label(&self) -> Name {
        let i = self.spill as usize;
        let name = self.name.as_ptr();
        with_mapped(name, |h| {
            h.names.get(i).map_or(name, |n| n.name.get().cast())
        })
    }
}
struct Configs {
    boot: UnsafeCell<BootstrapConfig>,
    local: UnsafeCell<RuntimeConfig>,
}
// SAFETY: startup and reload exclude all readers and other writers of both configs.
unsafe impl Sync for Configs {}
// Both configs contain only integers, byte arrays and booleans, valid before startup.
static CONFIG: Configs = unsafe { core::mem::zeroed() };
static RESERVE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static RELEASE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static EPOLL: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static MODE: AtomicI32 = AtomicI32::new(2);
static GENERATION: AtomicU64 = AtomicU64::new(0);
pub fn bpftime_fd_hooks(reserve: Reserve, release: ReleaseFd, epoll: Epoll) {
    RESERVE.store(reserve.map_or(null_mut(), |f| f as Ptr), Release);
    RELEASE.store(release.map_or(null_mut(), |f| f as Ptr), Release);
    bpftime_epoll_hook(epoll)
}
pub fn bpftime_epoll_hook(f: Epoll) {
    EPOLL.store(f.map_or(null_mut(), |f| f as Ptr), Release)
}
pub fn agent_config() -> *const BootstrapConfig {
    CONFIG.boot.get()
}
pub(crate) fn shm_name() -> Name {
    let offset = core::mem::offset_of!(BootstrapConfig, global_shm_name);
    agent_config().wrapping_byte_add(offset).cast()
}
pub fn config_ptr() -> *mut RuntimeConfig {
    with_mapped(CONFIG.local.get(), |h| (&raw const h.config).cast_mut())
}
pub(crate) unsafe fn defaults() {
    bootstrap(unsafe { &mut *CONFIG.boot.get() });
    let mut config = crate::config::defaults(b"ubpf", b"");
    apply_config(&mut config);
    unsafe { CONFIG.local.get().write(config) };
}
pub(crate) unsafe fn initialize_global_shm(mode: i32) -> Result<(), i32> {
    // The lifecycle owner has quiesced all users of both configs and the mapping.
    unsafe {
        return_if!(!detach_global_shm(), Err(-EBUSY as i32));
        defaults();
        MODE.store(mode, Release);
        GENERATION.store(session::generation(), Release);
        sys::shm::start(mode, name_bytes(shm_name()), CONFIG.local.get().read())?;
    }
    session::INITIALIZED.store(true, Release);
    Ok(())
}
pub fn bpftime_mode() -> i32 {
    MODE.load(Acquire)
}
pub fn bpftime_generation() -> u64 {
    GENERATION.load(Acquire)
}
/// Advancing requires quiescent payload readers. Reset claims exclude writers only.
pub unsafe fn bpftime_epoch(advance: bool) -> u64 {
    let n = session::epoch(unsafe { header() }.map(|h| &h.epoch), advance);
    return_if!(!advance, n);
    GENERATION.store(session::generation(), Release);
    let slots = unsafe { table() };
    for i in 0..slots.len() as i32 {
        if hm::claim_reset(slots, i) {
            clear(i, false);
            hm::clear(slots, i)
        }
    }
    sys::shm::with_ring((), |r| {
        r.prog_array_gen.fetch_add(1, AcqRel);
        for (_, ready, _) in (0..r.capacity).filter_map(|i| r.flags(i)) {
            ready.swap(0, AcqRel);
        }
    });
    n
}
pub fn read_agent_epoch() -> Option<u64> {
    with_mapped(None, |h| Some(h.epoch.load(Acquire)))
}
/// Keep the session mapped until the last use of the returned slice.
pub unsafe fn pid_slots(server: bool) -> Option<&'static [AtomicI32]> {
    let h = unsafe { header() }?;
    Some(if server { &h.servers } else { &h.clients })
}
pub fn bpftime_agent_pid(pid: i32, add: bool) -> bool {
    with_mapped(true, |h| {
        return_if!(add, pid_set::add(&h.clients, pid));
        pid_set::remove(&h.clients, pid);
        true
    })
}
#[cfg(target_os = "linux")]
impl segment::Header {
    fn idle(&self) -> bool {
        !self.servers.iter().chain(&self.clients).any(|slot| {
            let pid = slot.load(Acquire);
            pid > 0 && !sys::shm::dead(pid)
        })
    }
}

// The server holds the exclusive lifecycle guard through configuration.
#[cfg(target_os = "linux")]
pub unsafe fn open_server_shm(pid: i32) -> Result<bool, i32> {
    let open = |mode| unsafe {
        initialize_global_shm(mode)?;
        header().ok_or(INVALID)
    };
    let mut h = open(3)?; // SHM_CREATE_OR_OPEN
    let created = segment::created();
    let reset = created || h.idle();
    if !created && reset && h.managed.load(Acquire) {
        let name = unsafe { name_bytes(shm_name()) };
        return_if!(!sys::shm::unlink_current(name), Err(-EBUSY as i32));
        h = open(4)?; // SHM_CREATE_ONLY
    }
    return_if!(!pid_set::add(&h.servers, pid), Err(-ENOSPC as i32));
    if segment::created() {
        h.managed.store(true, Release);
    }
    Ok(reset)
}

pub fn leave_shm(pid: i32, server: bool) {
    with_mapped((), |h| {
        let slots = if server { &h.servers } else { &h.clients };
        return_if!(!pid_set::remove(slots, pid));
        #[cfg(target_os = "linux")]
        {
            return_if!((!server && bpftime_mode() != 1) || !h.managed.load(Acquire));
            // Simultaneous departures must not both observe the other PID.
            core::sync::atomic::fence(Ordering::SeqCst);
            return_if!(!h.idle());
            // Never wait in a destructor. Recheck membership and the mapped inode
            // under the same name guard as startup, even after a concurrent restart.
            let name = unsafe { name_bytes(shm_name()) };
            if let Some(_guard) = sys::shm::try_lock(name, false) {
                if h.idle() {
                    sys::shm::unlink_current(name);
                }
            }
        }
    });
}
pub unsafe fn open_shm() -> Result<Name, i32> {
    unsafe { initialize_global_shm(1) }?;
    with_mapped(Err(INVALID), |h| Ok(h.config.logger_output_path.as_ptr()))
}
pub fn with_shm_lock(apply: impl FnOnce() -> i32) -> i32 {
    #[cfg(target_os = "linux")]
    // SAFETY: config::copy zeroes the buffer and rejects oversized names.
    let _guard = some_or_return!(
        sys::shm::try_lock(unsafe { name_bytes(shm_name()) }, true),
        -sys::EAGAIN as i32
    );
    apply()
}
#[inline]
pub fn bpftime_next_live(start: i32) -> i32 {
    return_if!(start < 0, -1);
    with_mapped(-1, |h| hm::next_live(h.table(), start as usize))
}
// Reload the table after callbacks that can release descriptors.
#[inline]
pub(crate) fn live_fds() -> impl Iterator<Item = i32> {
    let mut start = 0;
    core::iter::from_fn(move || {
        let fd = bpftime_next_live(start);
        return_if!(fd < 0, None);
        start = fd + 1;
        Some(fd)
    })
}
#[inline]
pub(crate) fn fd_ticket(fd: i32) -> u64 {
    with_mapped(0, |h| hm::live(h.table(), fd))
}
#[inline]
pub(crate) fn live_slot(fd: i32, kind: i32) -> Option<NonNull<Handler>> {
    with_mapped(None, |h| {
        return_if!(hm::live(h.table(), fd) == 0, None);
        let slot = NonNull::new(h.slot(fd))?;
        // LIVE publishes the immutable kind. Avoid borrowing the mutable flags.
        (kind == 0 || unsafe { (*slot.as_ptr()).kind } == kind).then_some(slot)
    })
}
// Only copied fields escape this lookup. Never borrow a slot across a callback.
#[inline]
pub fn handler_fields<T>(fd: i32, kind: i32, read: impl FnOnce(&Handler) -> T) -> Option<T> {
    Some(read(unsafe { live_slot(fd, kind)?.as_ref() }))
}
// SAFETY: each hook holds null or a function of exactly its original type and ABI.
pub fn bpftime_reserve_fd() -> i32 {
    let busy =
        |fd| unsafe { transmute::<Ptr, Epoll>(EPOLL.load(Acquire)) }.is_some_and(|f| f(fd) != 0);
    let reserve = unsafe { transmute::<Ptr, Reserve>(RESERVE.load(Acquire)) };
    hm::allocate(unsafe { table() }, reserve, bpftime_release_fd, busy)
}
pub fn bpftime_release_fd(fd: i32) {
    unsafe { transmute::<Ptr, ReleaseFd>(RELEASE.load(Acquire)) }.map_or((), |f| f(fd))
}
fn release_name(idx: i32) {
    with_mapped((), |h| {
        if let Some(n) = h.names.get(idx as usize) {
            n.state.store(0, Release);
        }
    })
}
pub(crate) fn object(h: &Handler) -> Option<(Data, usize)> {
    let len = h.aot_len as usize;
    Some((payload(h.value as usize, len)?, len))
}
fn store(bytes: &[u8]) -> Option<Data> {
    let dst = segment::allocate(bytes.len(), 8)?;
    // The fresh reservation is private until the handler publishes its offset.
    unsafe { dst.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    Some(dst)
}
fn store_object(h: &mut Handler, src: &[u8]) -> Option<Data> {
    let p = store(src)?;
    h.value = (p.addr() - base().addr()) as u64;
    h.aot_len = src.len() as u64;
    Some(p)
}
pub unsafe fn aot(fd: i32, src: Key, len: usize) -> Data {
    let mut slot = some_or_return!(live_slot(fd, 3), null_mut());
    let old = object(unsafe { slot.as_ref() });
    return_if!(src.is_null(), old.map_or(null_mut(), |o| o.0));
    return_if!(!valid_buffer(src as u64, len as u64), null_mut());
    // The writer owns this live program slot through replacement.
    let stored = unsafe { store_object(slot.as_mut(), core::slice::from_raw_parts(src, len)) };
    let p = some_or_return!(stored, null_mut());
    if let Some((data, _)) = old {
        segment::deallocate(data)
    }
    p
}
/// Quiesce borrowers of the payload before reclaiming its storage.
pub unsafe fn bpftime_unpublish(fd: i32) {
    unpublish(fd, false, None)
}
/// Quiesce borrowers of the handler and its dependents before cascading close.
pub unsafe fn close_handler(fd: i32) {
    unpublish(fd, true, None)
}
fn unpublish(fd: i32, cascade: bool, link_owner: Option<i32>) {
    with_mapped((), |h| {
        let t = h.table();
        return_if!(!hm::claim_live(t, fd));
        let release = link_owner.map_or(cascade, |pid| pid != 0 && pid == local_pid());
        // Removing an event only unlinks its dependents. It cannot close itself.
        if cascade || link_owner.is_none() {
            clear(fd, cascade);
        }
        hm::clear(t, fd);
        if release {
            bpftime_release_fd(fd)
        }
    })
}
#[inline(never)]
unsafe fn dispose(h: &Handler) {
    match h.kind {
        1 => unsafe { h.slab().map_or((), |m| storage::release_map(m)) },
        3 => {
            segment::deallocate(h.data());
            object(h).map_or((), |(p, _)| segment::deallocate(p))
        }
        4 => unsafe {
            if let Some(p) = h.perf() {
                let event = &*p;
                if event.mapping.offset != 1 {
                    segment::deallocate(base().wrapping_add(event.mapping.offset))
                }
                event.write_lock.destroy();
                segment::deallocate(p.cast())
            }
            release_name(h.spill);
        },
        _ => {}
    }
}
// The claim keeps the slot BUSY through disposal, even on reentry from a free callback.
fn clear(fd: i32, cascade: bool) {
    let h = unsafe { slot(fd).as_ref() };
    let Some(h) = h else { return };
    unsafe { dispose(h) };
    return_if!(!cascade);
    if h.kind == 2 && is_perf_event(h.id) {
        unpublish(h.id, true, None)
    }
    return_if!(!matches!(h.kind, 3 | 4));
    let program = h.kind == 3;
    let link = |l: &Handler| (if program { l.ty } else { l.id }, l.owner);
    for i in live_fds() {
        if let Some((_, owner)) = handler_fields(i, 2, link).filter(|&(target, _)| target == fd) {
            unpublish(i, program, Some(owner))
        }
    }
}
fn prepare(header: &segment::Header, fd: i32, a: &Init) -> Result<Handler, i32> {
    let mut h: Handler = unsafe { core::mem::zeroed() };
    h.spill = -1;
    let name = match *a {
        Init::Map(name, _) | Init::Program(name, ..) | Init::Event(name, .., -1) => name,
        _ => &[],
    };
    return_if!(name.len() >= h.name.len(), Err(-sys::ENAMETOOLONG));
    for (out, &byte) in h.name.iter_mut().zip(name) {
        *out = byte as c_char;
    }
    match *a {
        Init::Map(_, attr) => {
            (h.kind, h.ty, h.attr) = (1, attr.ty, attr);
            storage::create(header, &mut h, fd, false)?;
        }
        Init::Alias(old) => {
            (h.kind, h.id) = (1, old);
            storage::create(header, &mut h, fd, true)?;
        }
        Init::Link(prog, target, owner, cookie) => {
            (h.kind, h.ty, h.id, h.owner) = (2, prog, target, owner);
            h.has_cookie = cookie.is_some();
            h.value = cookie.unwrap_or_default();
        }
        Init::Program(_, ty, code, object) => {
            (h.kind, h.ty, h.aux, h.len) = (3, ty, code.len() / 8, code.len());
            let p = store(code).ok_or(-ENOMEM as i32)?;
            h.offset = p.addr() - base().addr();
            if !object.is_empty() && store_object(&mut h, object).is_none() {
                segment::deallocate(p);
                return Err(-ENOMEM as i32);
            }
        }
        Init::Event(_, ty, id, value, aux, custom, slot) => {
            (h.kind, h.ty, h.id, h.value, h.aux) = (4, ty, id, value, aux);
            (h.spill, h.custom) = (slot, custom);
            h.enabled = !custom && ty >= 1008;
            if ty == 1 && !custom {
                h.len = size_of::<PerfData>();
                let mem = segment::allocate(h.len, 8).ok_or(-ENOMEM as i32)?;
                h.offset = mem.addr() - base().addr();
                // Fresh, aligned and private until the slot is published.
                let p = unsafe { &mut *mem.cast::<PerfData>() };
                (p.cpu, p.config, p.sample_type) = (id, value as i64, aux as i32);
                (p.target_pid, p.pagesize, p.mapping.offset) = (-1, header.page, 1);
                if !unsafe { p.write_lock.init() } {
                    segment::deallocate(mem);
                    return Err(-ENOMEM as i32);
                }
            }
        }
    }
    Ok(h)
}
/// Keep the source live and exclude destination borrows through replacement.
/// Prepare the alias first so nothing after a successful dup3 can fail.
pub unsafe fn bpftime_map_dup3(fd: i32, to: i32, flags: i32, dup: Dup) -> i32 {
    let ring = (map_type(to) == RINGBUF).then(|| bpftime_map_storage(to));
    with_mapped(-ENOSPC as i32, |view| {
        hm::replace(view.table(), to, |live| {
            let alias = status!(prepare(&view, to, &Init::Alias(fd)));
            let rc = dup(fd, to, flags, ring.unwrap_or_default().cast());
            if rc < 0 {
                unsafe { dispose(&alias) };
                return rc;
            }
            if live {
                clear(to, true);
            }
            unsafe { view.slot(to).write(alias) };
            rc
        })
    })
}
fn install(view: &sys::View<segment::Header>, fd: i32, a: &Init, explicit: bool) -> i32 {
    let t = view.table();
    return_if!(fd as usize >= t.len(), -ENOSPC as i32);
    let prepare = || prepare(view, fd, a);
    let program = status!(matches!(a, Init::Program(..)).then(prepare).transpose());
    let replace = explicit && matches!(a, Init::Map(..) | Init::Alias(_)) && hm::claim_live(t, fd);
    if replace {
        clear(fd, true)
    }
    let ticket = hm::prepare(t, fd, replace);
    if ticket == 0 {
        if let Some(h) = program {
            unsafe { dispose(&h) }
        }
        return -sys::EEXIST as i32;
    }
    let h = status!(program.map_or_else(prepare, Ok).inspect_err(|_| {
        hm::finish(t, fd, ticket, false);
    }));
    if !hm::finish(t, fd, ticket, true) {
        if h.kind != 4 || h.spill < 0 {
            unsafe { dispose(&h) }
        }
        return -EBUSY as i32;
    }
    unsafe { view.slot(fd).write(h) };
    return_if!(hm::installed(t, fd) && hm::publish(t, fd, ticket), fd);
    return_if!(h.kind == 4, -sys::ECANCELED);
    -EBUSY as i32
}
record! { PerfData {
    cpu: i32, config: i64, sample_type: i32, sample_period_or_freq: u64,
    is_freq: bool, target_pid: i32, pagesize: usize, mapping: PerfMapping,
    ready: bool, lost_records: u64, write_lock: ShmLock,
} }
pub(crate) unsafe fn perf_ready(p: *mut PerfData) -> bool {
    unsafe { AtomicBool::from_ptr(&raw mut (*p).ready) }.load(Acquire)
}
pub fn bpftime_perf_data(fd: i32) -> *mut PerfData {
    handler_fields(fd, 4, Handler::perf)
        .flatten()
        .unwrap_or_default()
}
/// The creator has exclusive access to the event parameters until configuration finishes.
pub unsafe fn configure_perf(fd: i32, period: u64, freq: bool, pid: i32, on: bool) -> i32 {
    let p = bpftime_perf_data(fd);
    return_if!(p.is_null(), INVALID);
    unsafe { ((*p).sample_period_or_freq, (*p).is_freq, (*p).target_pid) = (period, freq, pid) };
    unsafe { set_event_enabled(fd, on) }
}
/// # Safety
/// Keep the event and its shared segment live through the returned mapping.
pub unsafe fn perf_mapping(event: *mut PerfData, bytes: usize) -> Result<Data, i64> {
    return_if!(event.is_null(), Err(-EINVAL));
    // Borrow only disjoint fields. A ready mapping is shared with readers.
    let page = unsafe { (*event).pagesize };
    return_if!(page < 1056, Err(-EINVAL));
    let ready = unsafe { AtomicBool::from_ptr(&raw mut (*event).ready) };
    let lock = || unsafe { (*event).write_lock.acquire() }.map_err(|_| -EBUSY);
    let guard = (!ready.load(Acquire)).then(lock).transpose()?;
    let mapping = unsafe {
        if (*event).mapping.offset == 1 {
            let offset = segment::perf_mapping(page, bytes)?;
            (*event).mapping.len = bytes;
            (*event).mapping.offset = offset;
        }
        &(*event).mapping
    };
    return_if!(bytes > mapping.len, Err(-EINVAL));
    if guard.is_some() {
        ready.store(true, Release);
    }
    Ok(base().wrapping_add(mapping.offset))
}
pub unsafe fn bpftime_perf_event_output(fd: i32, buf: Key, n: usize) -> i32 {
    let p = bpftime_perf_data(fd);
    if p.is_null() {
        return_if!(is_perf_event(fd), -sys::ENOTSUP as i32);
        return INVALID;
    }
    // The acquire pairs with publication of the immutable mapping.
    let (page, m) = unsafe {
        let page = (*p).pagesize;
        return_if!(page < 1056, INVALID);
        return_if!(!perf_ready(p), shm::perf::admit(n, 0));
        (page, &(*p).mapping)
    };
    let cap = m.len.saturating_sub(page);
    let rc = shm::perf::admit(n, cap);
    return_if!(rc <= 0, rc);
    let b = some_or_return!(payload::<u64>(m.offset, m.len), INVALID).cast::<u8>();
    let (lost, lock) = unsafe { (atom64(&raw const (*p).lost_records), &(*p).write_lock) };
    let Some(_guard) = lock.try_lock_bounded(128) else {
        lost.fetch_add(1, Ordering::Relaxed);
        return -EBUSY as i32;
    };
    unsafe {
        PerfRing {
            head: atom64(b.add(1024).cast()),
            tail: atom64(b.add(1032).cast()),
            base: b.add(page),
            capacity: cap,
        }
        .output(lost, buf, n)
    }
}
pub(crate) fn perf_set_enabled(enabled: Option<&AtomicBool>, value: bool) -> i32 {
    let flag = some_or_return!(enabled, INVALID);
    flag.store(value, Release);
    0
}
record! { PerfMapping { offset: usize, len: usize } }
// The producer owns the write lock while appending either record type.
pub(crate) struct PerfRing<'a> {
    pub(crate) head: &'a AtomicU64,
    pub(crate) tail: &'a AtomicU64,
    pub(crate) base: Data,
    pub(crate) capacity: usize,
}
impl PerfRing<'_> {
    pub(crate) unsafe fn append<T>(
        &self,
        make: impl FnOnce(u16) -> T,
        buf: Key,
        size: usize,
    ) -> i32 {
        let (base, head, tail) = (self.base, self.head, self.tail);
        let ring = Ring::new(base, tail.as_ptr(), head.as_ptr(), self.capacity);
        let ring = some_or_return!(ring, INVALID);
        return_if!(size > 0 && buf.is_null(), INVALID);
        let len = some_or_return!(shm::perf::record_size::<T>(size), -sys::E2BIG as i32);
        let pos = head.load(Acquire);
        let slot = status!(ring.reserve(pos, tail.load(Acquire), len.into(), Wrap::Split));
        let header = make(len);
        unsafe {
            ring.write(base, pos, (&raw const header).cast(), size_of::<T>());
            if size > 0 {
                ring.write(base, pos + size_of::<T>() as u64, buf, size);
            }
        }
        head.store(slot.end, Release);
        0
    }
    pub(crate) unsafe fn output(&self, lost: &AtomicU64, buf: Key, n: usize) -> i32 {
        unsafe {
            perf::flush_lost(lost, |v| {
                self.append(|len| perf::lost(len, v), core::ptr::null(), 0)
            });
            perf::sample_result(lost, self.append(perf::sample, buf, n))
        }
    }
}
// The caller supplies capacity initialized, lock-free atomic int32 slots.
pub fn update_pid(slots: &[AtomicI32], pid: i32, insert: bool) -> bool {
    return_if!(pid <= 0, false);
    return_if!(insert, pid_set::add(slots, pid));
    pid_set::remove(slots, pid)
}
pub(crate) static LOG_RING: AtomicPtr<LogRing> = AtomicPtr::new(null_mut());
// Pair unbind and the reader check with drain entry in a single total order.
static DRAINS: AtomicU64 = AtomicU64::new(0);
pub(crate) fn bind_log_ring(ring: *mut LogRing) -> bool {
    LOG_RING.store(ring, Ordering::SeqCst);
    DRAINS.load(Ordering::SeqCst) == 0
}
pub fn log_level(console: bool) -> i32 {
    let level = |s: &[u8]| logger::level(s, console);
    [c"SPDLOG_LEVEL", c"BPFTIME_LOG_LEVEL"]
        .into_iter()
        .find_map(|key| env(key, |v| v.filter(|s| !s.is_empty()).map(level)))
        .unwrap_or_else(|| level(b""))
}
pub fn log_emit(level: i32, data: &[u8]) {
    // SAFETY: startup publishes the mapped ring and teardown quiesces producers.
    if let Some(ring) = unsafe { LOG_RING.load(Acquire).as_ref() } {
        ring.push(level, data);
    }
}
pub fn drain_logs(out: &mut [LogRecord]) -> usize {
    return_if!(out.is_empty(), 0);
    DRAINS.fetch_add(1, Ordering::SeqCst);
    // Unbinding clears the pointer and checks DRAINS before unmapping.
    let ring = unsafe { LOG_RING.load(Ordering::SeqCst).as_ref() };
    let n = ring.map_or(0, |ring| ring.drain(out));
    DRAINS.fetch_sub(1, Ordering::SeqCst);
    n
}
pub(crate) unsafe fn detach_global_shm() -> bool {
    // Keep the mapping alive until an in-flight drain has finished copying.
    return_if!(!bind_log_ring(null_mut()), false);
    return_if!(!session::INITIALIZED.swap(false, AcqRel), true);
    unsafe {
        if let Some(d) = storage::device() {
            (d.before_unmap)(base());
        }
        segment::close_session();
    }
    true
}

// Only the payload of the selected handler is valid during installation.
pub(crate) enum Init<'a> {
    Map(&'a [u8], MapAttr),
    Alias(i32),
    Link(i32, i32, i32, Option<u64>),
    Program(&'a [u8], i32, &'a [u8], &'a [u8]),
    Event(&'a [u8], i32, i32, u64, usize, bool, i32),
}
impl Init<'_> {
    pub(crate) fn install(self, fd: i32) -> i32 {
        with_mapped(MISSING, |view| {
            // Only the descriptor acquired here needs rollback.
            return_if!(fd >= 0, install(&view, fd, &self, true));
            let fd = bpftime_reserve_fd();
            return_if!(fd < 0, fd);
            let rc = install(&view, fd, &self, false);
            if rc < 0 {
                bpftime_release_fd(fd);
            }
            rc
        })
    }
}
pub unsafe extern "C" fn bpftime_publish_prog(
    fd: i32,
    code: Key,
    n: usize,
    name: Name,
    ty: i32,
    object: Key,
    object_len: usize,
) -> i32 {
    let len = some_or_return!(instruction_bytes(code, n), INVALID);
    return_if!(len == 0, INVALID);
    let name = unsafe { name_bytes(name) };
    return_if!(name.len() >= 40, -sys::ENAMETOOLONG);
    return_if!(!valid_buffer(object as u64, object_len as u64), INVALID);
    // The caller supplies the validated spans for the duration of installation.
    unsafe {
        let code = core::slice::from_raw_parts(code, len);
        let object = core::ptr::slice_from_raw_parts(object, object_len)
            .as_ref()
            .unwrap_or_default();
        Init::Program(name, ty, code, object).install(fd)
    }
}
/// Keep the source live and exclude borrows of any handler replaced at new.
pub unsafe fn maps_dup(old: i32, new: i32) -> i32 {
    return_if!(old == new && new >= 0, INVALID);
    return_if!(!is_map(old), -sys::EBADF);
    Init::Alias(old).install(new)
}
pub fn attach_link(fd: i32, perf: i32, prog: i32, cookie: Option<u64>, owner: i32) -> i32 {
    return_if!(!is_program(prog) || !is_perf_event(perf), MISSING);
    Init::Link(prog, perf, owner, cookie).install(fd)
}
pub fn custom_event(fd: i32, ty: i32, name: &CStr) -> i32 {
    event(fd, ty, name.to_bytes(), None)
}
pub(crate) fn event(fd: i32, ty: i32, name: &[u8], probe: Option<(i32, u64, usize)>) -> i32 {
    let custom = probe.is_none();
    let (id, value, aux) = probe.unwrap_or_default();
    // Only module probes use signed file offsets. Zero denotes the module base.
    let module = !custom && ty >= 6 && !matches!(ty, 8 | 9);
    return_if!(module && i64::try_from(value).is_err(), INVALID);
    let spill = |h: sys::View<segment::Header>| {
        return_if!(name.len() < 72, Ok(-1));
        return_if!(name.len() >= 2048, Err(-sys::ENAMETOOLONG));
        let mut slots = h.names.iter().enumerate();
        let free = slots.find(|(_, n)| n.state.compare_exchange(0, 1, AcqRel, Acquire).is_ok());
        let (i, n) = free.ok_or(-ENOSPC as i32)?;
        // The CAS reserves the cell through the release store.
        let dst = unsafe { &mut *n.name.get() };
        for (d, b) in dst.iter_mut().zip(name.iter().copied().chain([0])) {
            *d = b;
        }
        n.state.store(2, Release);
        Ok(i as i32)
    };
    let slot = status!(with_mapped(Err(MISSING), spill));
    let rc = Init::Event(name, ty, id, value, aux, custom, slot).install(fd);
    shm::perf::finish(slot, rc, release_name)
}
pub unsafe fn probe_event(fd: i32, pid: i32, name: Name, value: u64, ty: i32, aux: usize) -> i32 {
    let name = unsafe { name_bytes(name) };
    let rc = event(fd, ty, name, Some((pid, value, aux)));
    return_if!(rc < 0 || !matches!(ty, 6 | 7), rc);
    if let Some(ring) = unsafe { LOG_RING.load(Acquire).as_ref() } {
        let fmt = c"Created uprobe/uretprobe perf event handler, module name %s, offset %llx";
        log_named(ring, 2, fmt, name, value);
    }
    rc
}
pub fn has_handler(fd: i32, kind: i32) -> bool {
    live_slot(fd, kind).is_some()
}
pub fn enabled_event_target(fd: i32) -> Option<i32> {
    let p = live_slot(fd, 4)?.as_ptr();
    // Borrow only the atomic flag. Other fields are immutable after publication.
    unsafe {
        let flag = AtomicBool::from_ptr(&raw mut (*p).enabled);
        flag.load(Acquire).then(|| (*p).id)
    }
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
    handler_fields(fd, 1, |h| h.ty).unwrap_or(-1)
}
/// # Safety
/// Caller must ensure no concurrent `&Handler` borrow aliases `enabled`.
pub unsafe fn set_event_enabled(fd: i32, value: bool) -> i32 {
    let p = some_or_return!(live_slot(fd, 4), MISSING).as_ptr();
    let flag = unsafe { AtomicBool::from_ptr(&raw mut (*p).enabled) };
    perf_set_enabled(Some(flag), value)
}
pub fn bpftime_shm_lock_try_acquire(m: &ShmLock) -> bool {
    m.take().map(core::mem::forget).is_some()
}
pub fn bpftime_shm_lock_trylock_skips() -> u64 {
    lock::SHM_TRYLOCK_SKIPS.load(Relaxed)
}
pub fn bpftime_capacity() -> usize {
    with_mapped(0, |h| h.count)
}
pub fn in_shm(p: *const c_void) -> bool {
    p.cast::<u8>() != segment::base() && segment::bounds(p as u64, 1)
}
pub(crate) fn log_named(ring: &LogRing, level: i32, fmt: &CStr, name: &[u8], value: u64) {
    let mut buf = [0; crate::logger::MAX];
    let mut out = buf.iter_mut();
    let result = crate::prog::helpers::render(
        fmt.to_bytes_with_nul().iter().copied(),
        [0, value].into_iter(),
        false,
        |_, scratch| {
            scratch.iter_mut().zip(name).for_each(|(d, s)| *d = *s);
            name.len().min(scratch.len())
        },
        |byte, count| out.by_ref().take(count).for_each(|dst| *dst = byte),
    );
    let n = crate::logger::MAX - out.len();
    if let (Ok(()), Some(msg)) = (result, buf.get(..n)) {
        ring.push(level, msg);
    }
}
