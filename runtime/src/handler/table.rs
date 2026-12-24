// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::storage;
use crate::{
    helper::{render, valid_buffer},
    map::{perf, Data, Key},
    prog::instruction_bytes,
    shm::{
        handler_manager as hm,
        lock::{self, ShmLock},
        pid_set,
        ring::{Ring, Wrap},
        segment, session,
    },
    sys::{shm::payload, EBUSY, EINVAL, ENOMEM, ENOSPC},
    *,
};
use core::{
    mem::MaybeUninit,
    sync::atomic::{Ordering::*, *},
};
type Epoll = extern "C" fn(i32) -> i32;
type Dup = fn(i32, i32, i32, Ptr) -> i32;
use segment::{base, mapped, table, Mapped};
record! { Handler {
    kind: i32, ty: i32, id: i32, owner: i32, value: u64, aux: usize, offset: usize, len: usize,
    spill: i32, enabled: AtomicBool, custom: bool, has_cookie: bool, name: [c_char; 72],
    aot_len: u64, attr: MapAttr,
} }
impl Handler {
    pub fn snapshot(&self) -> Self {
        Self {
            enabled: self.enabled.load(Acquire).into(),
            ..*self
        }
    }
    pub fn data(&self) -> Data {
        payload(self.offset, self.len).unwrap_or_default()
    }
    fn perf(&self) -> Option<*mut PerfData> {
        return_if!(self.ty != 1 || self.custom, None);
        payload(self.offset, self.len)
    }
    pub(crate) fn label(&self) -> Name {
        mapped()
            .and_then(|m| m.names.get(self.spill as usize))
            .map_or(self.name.as_ptr(), |n| n.name.get().cast())
    }
}
// Both configs are valid when zeroed, including before startup.
static mut BOOT: MaybeUninit<BootstrapConfig> = MaybeUninit::zeroed();
static mut LOCAL: MaybeUninit<RuntimeConfig> = MaybeUninit::zeroed();
static mut RESERVE: Option<Reserve> = None;
static mut RELEASE: Option<ReleaseFd> = None;
static mut EPOLL: Option<Epoll> = None;
static MODE: AtomicI32 = AtomicI32::new(2);

pub unsafe fn bpftime_fd_hooks(
    reserve: Option<Reserve>,
    release: Option<ReleaseFd>,
    epoll: Option<Epoll>,
) {
    unsafe { (RESERVE, RELEASE, EPOLL) = (reserve, release, epoll) }
}
pub fn agent_config() -> *const BootstrapConfig {
    (&raw const BOOT).cast()
}
pub(crate) fn shm_name() -> Name {
    let offset = core::mem::offset_of!(BootstrapConfig, global_shm_name);
    agent_config().wrapping_byte_add(offset).cast()
}
pub fn config_ptr() -> *mut RuntimeConfig {
    mapped().map_or((&raw mut LOCAL).cast(), |h| h.config.get())
}
pub(crate) unsafe fn defaults() {
    bootstrap(unsafe { &mut *(&raw mut BOOT).cast() });
    let mut config = crate::config::defaults(b"ubpf", b"");
    apply_config(&mut config);
    unsafe { LOCAL = MaybeUninit::new(config) };
}
pub(crate) unsafe fn initialize_global_shm(mode: i32, external_btf: bool) -> Result<(), i32> {
    // The lifecycle owner has quiesced all users of both configs and the mapping.
    unsafe {
        return_if!(!detach_global_shm(), Err(-EBUSY as i32));
        defaults();

        session::GENERATION.fetch_add(1, AcqRel);
        let mut cfg = (&raw const LOCAL).read().assume_init();
        cfg.external_btf = external_btf;
        sys::shm::start(mode, name_bytes(shm_name()), cfg)?;
    }
    MODE.store(mode, Release);
    session::INITIALIZED.store(true, Release);
    Ok(())
}
pub fn bpftime_mode() -> i32 {
    MODE.load(Acquire)
}
pub fn bpftime_generation() -> u64 {
    session::GENERATION.load(Acquire)
}
pub unsafe fn bpftime_epoch(advance: bool) -> u64 {
    return_if!(!advance, read_agent_epoch().unwrap_or(u64::MAX - 1));
    let n = mapped().map_or(0, |m| m.epoch.fetch_add(1, AcqRel).wrapping_add(1));
    session::GENERATION.fetch_add(1, AcqRel);
    let slots = table();
    for i in 0..slots.len() as i32 {
        if hm::claim_reset(slots, i) {
            clear(i, false);
            hm::clear(slots, i)
        }
    }
    if let Some(r) = sys::shm::ring() {
        r.prog_array_gen.fetch_add(1, AcqRel);
        for (_, ready, _) in (0..r.capacity).filter_map(|i| r.flags(i)) {
            ready.swap(0, AcqRel);
        }
    }
    n
}
pub fn read_agent_epoch() -> Option<u64> {
    mapped().map(|h| h.epoch.load(Acquire))
}
pub unsafe fn pid_slots(server: bool) -> Option<&'static [AtomicI32]> {
    let h = mapped()?;
    Some(if server { &h.servers } else { &h.clients })
}
pub fn bpftime_agent_pid(pid: i32, add: bool) -> bool {
    mapped().is_none_or(|h| {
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
pub unsafe fn open_server_shm(pid: i32, external_btf: bool) -> Result<bool, i32> {
    let open = |mode| unsafe {
        initialize_global_shm(mode, external_btf)?;
        mapped().ok_or(INVALID)
    };
    let mut h = open(3)?; // SHM_CREATE_OR_OPEN
    let created = h.created;
    let reset = created || h.idle();
    if !created && reset && h.managed.load(Acquire) {
        let name = unsafe { name_bytes(shm_name()) };
        return_if!(!sys::shm::unlink_current(name), Err(-EBUSY as i32));
        h = open(4)?; // SHM_CREATE_ONLY
    }
    return_if!(!pid_set::add(&h.servers, pid), Err(-ENOSPC as i32));
    if h.created {
        h.managed.store(true, Release);
    }
    Ok(reset)
}

pub fn leave_shm(pid: i32, server: bool) {
    let h = some_or_return!(mapped(), ());
    let slots = if server { &h.servers } else { &h.clients };
    return_if!(!pid_set::remove(slots, pid));
    #[cfg(target_os = "linux")]
    {
        return_if!((!server && bpftime_mode() != 1) || !h.managed.load(Acquire));
        // Simultaneous departures must not both observe the other PID.
        core::sync::atomic::fence(SeqCst);
        return_if!(!h.idle());
        // Recheck membership and inode under the nonblocking startup guard.
        let name = unsafe { name_bytes(shm_name()) };
        if let Some(_guard) = sys::shm::try_lock(name, false) {
            if h.idle() {
                sys::shm::unlink_current(name);
            }
        }
    }
}
pub unsafe fn open_shm() -> Result<Name, i32> {
    unsafe { initialize_global_shm(1, false) }?;
    let h = mapped().ok_or(INVALID)?;
    Ok(h.config().logger_output_path.as_ptr())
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
    hm::next_live(table(), start as usize)
}
// Reload the table after callbacks that can release descriptors.
#[inline]
pub fn live_fds() -> impl Iterator<Item = i32> {
    let mut fd = -1;
    core::iter::from_fn(move || {
        fd = bpftime_next_live(fd + 1);
        (fd >= 0).then_some(fd)
    })
}
#[inline]
pub(crate) fn fd_ticket(fd: i32) -> u64 {
    hm::live(table(), fd)
}
#[inline]
pub(crate) fn get(fd: i32, kind: i32) -> Option<&'static Handler> {
    let m = mapped()?;
    return_if!(hm::live(m.table, fd) == 0, None);
    // LIVE publishes the slot until its owner closes it.
    let h = unsafe { &*m.slot(fd) };
    (kind == 0 || h.kind == kind).then_some(h)
}
// Only copied fields escape this lookup. Never borrow a slot across a callback.
#[inline]
pub fn handler_fields<T>(fd: i32, kind: i32, read: impl FnOnce(&Handler) -> T) -> Option<T> {
    get(fd, kind).map(read)
}
pub unsafe fn bpftime_epoll_hook(f: Option<Epoll>) {
    unsafe { EPOLL = f }
}
pub fn bpftime_reserve_fd() -> i32 {
    // Registration excludes dispatch. The hooks take only descriptor numbers.
    let busy = |fd| unsafe { EPOLL }.is_some_and(|f| f(fd) != 0);
    unsafe { hm::allocate(table(), RESERVE, |fd| bpftime_release_fd(fd), busy) }
}
pub unsafe fn bpftime_release_fd(fd: i32) {
    unsafe { RELEASE }.map_or((), |f| f(fd))
}
fn release_name(idx: i32) {
    if let Some(n) = mapped().and_then(|h| h.names.get(idx as usize)) {
        n.state.store(0, Release);
    }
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
    let old = object(some_or_return!(get(fd, 3), null_mut()));
    return_if!(src.is_null(), old.map_or(null_mut(), |o| o.0));
    return_if!(!valid_buffer(src as u64, len as u64), null_mut());
    // The writer owns this live program slot through replacement.
    let slot = some_or_return!(mapped(), null_mut()).slot(fd);
    let stored = unsafe { store_object(&mut *slot, core::slice::from_raw_parts(src, len)) };
    let p = some_or_return!(stored, null_mut());
    if let Some((data, _)) = old {
        segment::deallocate(data)
    }
    p
}
pub unsafe fn bpftime_unpublish(fd: i32) {
    unpublish(fd, false, None)
}
pub(crate) fn unpublish(fd: i32, cascade: bool, link_owner: Option<i32>) {
    let t = table();
    return_if!(!hm::claim_live(t, fd));
    let release = link_owner.map_or(cascade, |pid| pid != 0 && pid == local_pid());
    // Removing an event only unlinks its dependents. It cannot close itself.
    if cascade || link_owner.is_none() {
        clear(fd, cascade);
    }
    hm::clear(t, fd);
    if release {
        unsafe { bpftime_release_fd(fd) }
    }
}
#[inline(never)]
fn dispose(h: &Handler) {
    match h.kind {
        1 => unsafe { h.slab().map_or((), |m| storage::release_map(m)) },
        3 => {
            segment::deallocate(h.data());
            object(h).map_or((), |(p, _)| segment::deallocate(p))
        }
        4 => unsafe {
            if let Some(p) = h.perf() {
                let event = &*p;
                if event.ready.load(Acquire) {
                    segment::deallocate(base().wrapping_add(event.mapping.offset.load(Relaxed)))
                }
                event.write_lock.destroy();
                segment::deallocate(p.cast())
            }
            release_name(h.spill);
        },
        _ => {}
    }
}
// Only a successful LIVE or reset claim reaches here. BUSY excludes reuse
// through disposal, including reentry from an external map's free callback.
fn clear(fd: i32, cascade: bool) {
    let m = some_or_return!(mapped(), ());
    let h = unsafe { &*m.slot(fd) };
    dispose(h);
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
impl Handler {
    // All fields have valid zero representations. Only events may spill a name.
    pub(crate) fn new(kind: i32, name: &[u8]) -> Self {
        let mut h: Self = unsafe { core::mem::zeroed() };
        h.kind = kind;
        h.spill = -1;
        for (out, &byte) in h.name.iter_mut().zip(name) {
            *out = byte as c_char;
        }
        h
    }
    fn alias(header: &Mapped, fd: i32, old: i32) -> Result<Self, i32> {
        let mut h = Self::new(1, &[]);
        storage::create(header, &mut h, fd, Some(old))?;
        Ok(h)
    }
    pub(crate) fn link(fd: i32, prog: i32, target: i32, owner: i32, cookie: Option<u64>) -> i32 {
        let mut h = Self::new(2, &[]);
        (h.ty, h.id, h.owner) = (prog, target, owner);
        h.has_cookie = cookie.is_some();
        h.value = cookie.unwrap_or_default();
        h.install(fd)
    }
    pub(crate) fn install(self, fd: i32) -> i32 {
        self.install_with(fd, |_| Ok(()))
    }
    fn install_with(self, requested: i32, init: impl FnOnce(&mut Self) -> Result<(), i32>) -> i32 {
        let view = some_or_return!(mapped(), MISSING);
        let explicit = requested >= 0;
        let fd = if explicit {
            requested
        } else {
            bpftime_reserve_fd()
        };
        return_if!(fd < 0, fd);
        let rc = self.publish(view, fd, explicit, init);
        if rc < 0 && !explicit {
            unsafe { bpftime_release_fd(fd) }
        }
        rc
    }
    fn prepare(&mut self, view: &Mapped, fd: i32) -> Result<(), i32> {
        if self.kind == 1 {
            return storage::create(view, self, fd, (self.id >= 0).then_some(self.id));
        }
        if self.kind == 4 && self.ty == 1 && !self.custom {
            self.len = size_of::<PerfData>();
            let mem = segment::allocate(self.len, 8).ok_or(-ENOMEM as i32)?;
            self.offset = mem.addr() - base().addr();
            // Fresh, aligned and private until the slot is published.
            unsafe {
                let p = &mut *mem.cast::<PerfData>();
                (p.cpu, p.config, p.sample_type) = (self.id, self.value as i64, self.aux as i32);
                (p.target_pid, p.pagesize) = ((-1).into(), view.page);
                if !p.write_lock.init() {
                    segment::deallocate(mem);
                    return Err(-ENOMEM as i32);
                }
            }
        }
        Ok(())
    }
    fn publish(
        mut self,
        view: &Mapped,
        fd: i32,
        explicit: bool,
        init: impl FnOnce(&mut Self) -> Result<(), i32>,
    ) -> i32 {
        let t = view.table;
        return_if!(fd as usize >= t.len(), -ENOSPC as i32);
        status!(init(&mut self));
        let replace = explicit && self.kind == 1 && hm::claim_live(t, fd);
        if replace {
            clear(fd, true)
        }
        let ticket = hm::prepare(t, fd, replace);
        if ticket == 0 {
            if self.kind == 3 {
                dispose(&self)
            }
            return -sys::EEXIST as i32;
        }
        if let Err(e) = self.prepare(view, fd) {
            hm::finish(t, fd, ticket, false);
            return e;
        }
        if !hm::finish(t, fd, ticket, true) {
            if self.spill < 0 {
                dispose(&self)
            }
            return -EBUSY as i32;
        }
        let event = self.kind == 4;
        unsafe { view.slot(fd).write(self) };
        return_if!(hm::installed(t, fd) && hm::publish(t, fd, ticket), fd);
        return_if!(event, -sys::ECANCELED);
        -EBUSY as i32
    }
}
// Private to the preload boundary. Prepare the alias while the previous
// handler still owns its resources. Nothing after a successful dup3 can fail.
pub unsafe fn bpftime_map_dup3(fd: i32, to: i32, flags: i32, dup: Dup) -> i32 {
    let ring = (map_type(to) == RINGBUF).then(|| bpftime_map_storage(to));
    let view = some_or_return!(mapped(), -ENOSPC as i32);
    hm::replace(view.table, to, |live| {
        let alias = status!(Handler::alias(view, to, fd));
        let rc = dup(fd, to, flags, ring.unwrap_or_default().cast());
        if rc < 0 {
            dispose(&alias);
            return rc;
        }
        if live {
            clear(to, true);
        }
        unsafe { view.slot(to).write(alias) };
        rc
    })
}
record! { PerfData {
    cpu: i32, config: i64, sample_type: i32, sample_period_or_freq: AtomicU64,
    is_freq: AtomicBool, target_pid: AtomicI32, pagesize: usize, mapping: PerfMapping,
    ready: AtomicBool, lost_records: AtomicU64, write_lock: ShmLock,
} }
pub fn bpftime_perf_data(fd: i32) -> *mut PerfData {
    get(fd, 4).and_then(Handler::perf).unwrap_or_default()
}
pub unsafe fn configure_perf(fd: i32, period: u64, freq: bool, pid: i32, on: bool) -> i32 {
    let p = bpftime_perf_data(fd);
    return_if!(p.is_null(), INVALID);
    let p = unsafe { &*p };
    p.sample_period_or_freq.store(period, Relaxed);
    p.is_freq.store(freq, Relaxed);
    p.target_pid.store(pid, Relaxed);
    set_event_enabled(fd, on)
}
/// # Safety
/// Keep the event and its shared segment live through the returned mapping.
pub unsafe fn perf_mapping(event: *mut PerfData, bytes: usize) -> Result<Data, i64> {
    let p = unsafe { event.as_ref() }.ok_or(-EINVAL)?;
    return_if!(p.pagesize < 1056, Err(-EINVAL));
    let m = &p.mapping;
    if !p.ready.load(Acquire) {
        let _guard = p.write_lock.acquire().map_err(|_| -EBUSY)?;
        if !p.ready.load(Acquire) {
            let off = segment::perf_mapping(p.pagesize, bytes)?;
            m.len.store(bytes, Relaxed);
            m.offset.store(off, Relaxed);
            p.ready.store(true, Release);
        }
    }
    return_if!(bytes > m.len.load(Relaxed), Err(-EINVAL));
    Ok(base().wrapping_add(m.offset.load(Relaxed)))
}
pub unsafe fn bpftime_perf_event_output(fd: i32, buf: Key, n: usize) -> i32 {
    let h = some_or_return!(get(fd, 4), INVALID);
    let p = some_or_return!(h.perf(), -sys::ENOTSUP as i32);
    let p = unsafe { &*p };
    let ring = some_or_return!(p.ring(), shm::perf::admit(n, 0));
    let rc = shm::perf::admit(n, ring.capacity);
    return_if!(rc <= 0, rc);
    let Some(_guard) = p.write_lock.try_lock_bounded(128) else {
        p.lost_records.fetch_add(1, Relaxed);
        return -EBUSY as i32;
    };
    unsafe { ring.output(&p.lost_records, buf, n) }
}
impl PerfData {
    pub(super) fn ring(&self) -> Option<PerfRing<'_>> {
        return_if!(!self.ready.load(Acquire) || self.pagesize < 1056, None);
        let len = self.mapping.len.load(Relaxed);
        let b = payload::<u64>(self.mapping.offset.load(Relaxed), len)?.cast::<u8>();
        let capacity = len.checked_sub(self.pagesize)?;
        let [head, tail] = unsafe { &*b.add(1024).cast::<[AtomicU64; 2]>() };
        Some(PerfRing {
            head,
            tail,
            base: b.wrapping_add(self.pagesize),
            capacity,
        })
    }
}
pub(crate) fn perf_set_enabled(enabled: Option<&AtomicBool>, value: bool) -> i32 {
    let flag = some_or_return!(enabled, INVALID);
    flag.store(value, Release);
    0
}
record! { PerfMapping { offset: AtomicUsize, len: AtomicUsize } }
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
        let ring = some_or_return!(Ring::new(self.capacity), INVALID);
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
pub unsafe fn log_emit(level: i32, data: &[u8]) {
    if let Some(ring) = unsafe { LOG_RING.load(Ordering::Acquire).as_ref() } {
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
    session::INITIALIZED.store(false, Release);
    unsafe {
        if let Some(d) = storage::device().filter(|_| mapped().is_some()) {
            (d.before_unmap)(base());
        }
        segment::close_session();
        MODE.store(0, Release);
    }
    true
}
type Reserve = fn(i32) -> i32;
type ReleaseFd = fn(i32);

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
        Handler::new(3, name).install_with(fd, |h| {
            (h.ty, h.aux, h.len) = (ty, n, len);
            let p = store(code).ok_or(-ENOMEM as i32)?;
            h.offset = p.addr() - base().addr();
            if !object.is_empty() && store_object(h, object).is_none() {
                segment::deallocate(p);
                return Err(-ENOMEM as i32);
            }
            Ok(())
        })
    }
}
pub unsafe fn maps_dup(old: i32, new: i32) -> i32 {
    return_if!(old == new && new >= 0, INVALID);
    return_if!(!is_map(old), -sys::EBADF);
    let mut h = Handler::new(1, &[]);
    h.id = old;
    h.install(new)
}
pub fn attach_link(fd: i32, perf: i32, prog: i32, cookie: Option<u64>, owner: i32) -> i32 {
    return_if!(!is_program(prog) || !is_perf_event(perf), MISSING);
    Handler::link(fd, prog, perf, owner, cookie)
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
    let spill = |h: &Mapped| {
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
    let slot = status!(spill(some_or_return!(mapped(), MISSING)));
    let mut h = Handler::new(4, if slot < 0 { name } else { &[] });
    (h.ty, h.id, h.value, h.aux) = (ty, id, value, aux);
    (h.spill, h.custom) = (slot, custom);
    h.enabled = (!custom && ty >= 1008).into();
    shm::perf::finish(slot, h.install(fd), release_name)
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
    get(fd, kind).is_some()
}
pub fn enabled_event_target(fd: i32) -> Option<i32> {
    let event = get(fd, 4)?;
    event.enabled.load(Acquire).then_some(event.id)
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
pub fn set_event_enabled(fd: i32, value: bool) -> i32 {
    let h = some_or_return!(get(fd, 4), MISSING);
    perf_set_enabled(Some(&h.enabled), value)
}
pub fn bpftime_shm_lock_try_acquire(m: &ShmLock) -> bool {
    m.take().map(core::mem::forget).is_some()
}
pub fn bpftime_shm_lock_trylock_skips() -> u64 {
    lock::SHM_TRYLOCK_SKIPS.load(Relaxed)
}
pub fn bpftime_capacity() -> usize {
    table().len()
}
pub fn in_shm(p: *const c_void) -> bool {
    p.cast::<u8>() != segment::base() && segment::bounds(p as u64, 1)
}
pub(crate) fn log_named(ring: &LogRing, level: i32, fmt: &CStr, name: &[u8], value: u64) {
    let mut buf = [0; crate::logger::MAX];
    let mut out = buf.iter_mut();
    let result = render(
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
