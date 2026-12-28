// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::storage;
use crate::{
    map::Data,
    shm::{handler_manager as hm, segment, session},
    sys::{EBUSY, ENOMEM, ENOSPC},
    *,
};
use bpftime_vm::Insn;
use core::cell::UnsafeCell;
use core::slice::from_raw_parts;
use core::sync::atomic::{Ordering::*, *};
type Reserve = fn(i32) -> i32;
type FreeFd = fn(i32);
type Epoll = extern "C" fn(i32) -> i32;
use segment::{mapped, table, Mapped};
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
        mapped()
            .and_then(|m| m.payload(self.offset, self.len))
            .unwrap_or_default()
    }
    pub(super) fn perf(&self) -> Option<*mut PerfData> {
        return_if!(self.kind != 4 || self.ty != 1 || self.custom, None);
        mapped()?.payload(self.offset, self.len)
    }
    pub fn label_cstr(&self) -> &CStr {
        let spill = mapped().and_then(|hdr| hdr.names.get(self.spill as usize));
        unsafe { CStr::from_ptr(spill.map_or(self.name.as_ptr(), |ent| ent.name.get().cast())) }
    }
    pub fn insns(&self) -> Option<&[u8]> {
        let ok = self.kind == 3 && self.aux != 0 && self.aux.checked_mul(8) == Some(self.len);
        (ok && !self.data().is_null()).then(|| unsafe { from_raw_parts(self.data(), self.len) })
    }
    /// Copy live instruction words by value so callers never borrow shared memory as a slice.
    pub(crate) fn insn_words(&self) -> Option<impl ExactSizeIterator<Item = Insn> + Clone> {
        let data = self.data();
        let bytes = crate::prog::instruction_bytes(data as usize, self.aux)?;
        return_if!(bytes > self.len, None);
        Some(unsafe { crate::helper::adapters::words(data, self.aux) })
    }
}
// All process-local config/hook state zero-inits in .bss (`mode_bias` = 2 - mode).
struct State {
    boot: UnsafeCell<BootstrapConfig>,
    local: UnsafeCell<RuntimeConfig>,
    hooks: UnsafeCell<(Option<Reserve>, Option<FreeFd>, Option<Epoll>)>,
    mode_bias: AtomicI32,
}
unsafe impl Sync for State {}
static STATE: State = unsafe { core::mem::zeroed() };

pub unsafe fn bpftime_fd_hooks(reserve: Option<Reserve>, free: Option<FreeFd>, ep: Option<Epoll>) {
    unsafe { *STATE.hooks.get() = (reserve, free, ep) };
}
pub fn agent_config() -> *const BootstrapConfig {
    STATE.boot.get()
}
pub(crate) fn shm_name() -> Name {
    unsafe { (&raw const (*agent_config()).global_shm_name).cast() }
}
// Startup populates the NUL-terminated SHM name before main.
pub fn with_shm_name<T>(read: impl FnOnce(&[u8]) -> T) -> T {
    read(unsafe { name_bytes(shm_name()) })
}
pub fn config_ptr() -> *mut RuntimeConfig {
    mapped().map_or(STATE.local.get(), |hdr| hdr.config.get())
}
/// Read the active runtime configuration (shared session when mapped, otherwise local).
pub fn with_config<R>(read: impl FnOnce(&RuntimeConfig) -> R) -> R {
    read(unsafe { &*config_ptr() })
}
/// Create a BPF link handler, validating program and perf-event targets.
pub fn create_link(fd: i32, prog: i32, target: i32, ty: u32, cookie: u64) -> i32 {
    // Non-perf targets can be ifindices. Only BPF_PERF_EVENT has a cookie.
    let bad = (ty == 41 && !is_perf_event(target)) || !is_program(prog);
    return_if!(bad, -sys::EBADF);
    Handler::link(fd, prog, target, 0, (ty == 41).then_some(cookie))
}
pub(crate) unsafe fn defaults() {
    bootstrap(unsafe { &mut *STATE.boot.get() });
    let mut config = crate::config::defaults(b"ubpf", b"");
    apply_config(&mut config);
    unsafe { *STATE.local.get() = config };
}
pub unsafe fn initialize_global_shm(mode: i32, external_btf: bool) -> Result<(), i32> {
    // The lifecycle owner has quiesced all users of both configs and the mapping.
    return_if!(!unsafe { detach_global_shm() }, Err(-EBUSY as i32));
    unsafe { defaults() };
    session::GENERATION.fetch_add(1, AcqRel);
    let mut cfg = unsafe { STATE.local.get().read() };
    cfg.external_btf = external_btf;
    unsafe { sys::shm::start(mode, name_bytes(shm_name()), cfg) }?;
    STATE.mode_bias.store(2 - mode, Release);
    session::INITIALIZED.store(true, Release);
    Ok(())
}
pub fn bpftime_mode() -> i32 {
    2 - STATE.mode_bias.load(Acquire)
}
pub fn bpftime_epoch(advance: bool) -> u64 {
    return_if!(!advance, read_agent_epoch().unwrap_or(u64::MAX - 1));
    let epoch = mapped().map(|m| (m, m.epoch.fetch_add(1, AcqRel).wrapping_add(1)));
    session::GENERATION.fetch_add(1, AcqRel);
    let (view, n) = some_or_return!(epoch, 0);
    for (i, slot) in view.table.iter().enumerate() {
        if hm::claim_reset(slot) {
            view.clear(i as i32, false);
            hm::clear(slot);
        }
    }
    if let Some(r) = view.queue.as_ref() {
        r.prog_array_gen.fetch_add(1, AcqRel);
        for (_, ready, _) in (0..r.capacity).filter_map(|i| r.flags(i)) {
            ready.swap(0, AcqRel);
        }
    }
    n
}
pub fn with_pid_slots<T>(server: bool, read: impl FnOnce(&[AtomicI32]) -> T) -> Option<T> {
    mapped().map(|hdr| read(if server { &hdr.servers } else { &hdr.clients }))
}

// Decision: open/reset /dev/shm/<name> directly via O_CREAT|O_EXCL; no /tmp lock files.
#[cfg(target_os = "linux")]
pub unsafe fn open_server_shm(pid: i32, external_btf: bool) -> Result<bool, i32> {
    let open = |mode| {
        unsafe { initialize_global_shm(mode, external_btf) }?;
        mapped().ok_or(INVALID)
    };
    let mut h = open(3)?; // SHM_CREATE_OR_OPEN
    let reset = h.created || h.idle();
    if reset && !h.created && h.managed.load(Acquire) {
        let name = unsafe { name_bytes(shm_name()) };
        return_if!(!sys::shm::unlink_current(h, name), Err(-EBUSY as i32));
        h = open(4)?; // SHM_CREATE_ONLY
    }
    return_if!(!shm::pid_set::add(&h.servers, pid), Err(-ENOSPC as i32));
    if h.created {
        h.managed.store(true, Release);
    }
    Ok(reset)
}

#[inline]
pub fn bpftime_next_live(start: i32) -> i32 {
    hm::next_live(table(), start as usize)
}
// Reload the table after callbacks that can release descriptors.
#[inline]
pub fn live_fds() -> impl Iterator<Item = i32> {
    let mut current = Some(-1);
    core::iter::from_fn(move || {
        current = Some(bpftime_next_live(current? + 1)).filter(|&fd| fd >= 0);
        current
    })
}
#[inline]
pub(crate) fn fd_ticket(fd: i32) -> u64 {
    hm::live(table(), fd)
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
pub unsafe fn bpftime_epoll_hook(f: Option<Epoll>) {
    unsafe { (*STATE.hooks.get()).2 = f }
}
// Hook-backed handles must own a kernel descriptor. Standalone handles
// count down from the high end, skipping process-local epoll slots.
pub fn bpftime_reserve_fd() -> i32 {
    // Registration excludes dispatch. The hooks take only descriptor numbers.
    let (reserve, _, epoll) = unsafe { *STATE.hooks.get() };
    let table = table();
    let free = |fd: i32| table.get(fd as usize).is_some_and(hm::is_free);
    let full = -ENOSPC as i32;
    let Some(reserve) = reserve else {
        return (3..table.len() as i32)
            .rev()
            .find(|&fd| free(fd) && epoll.is_none_or(|f| f(fd) == 0))
            .unwrap_or(full);
    };
    let mut floor = 3;
    loop {
        let fd = reserve(floor);
        return_if!(fd < 0, fd);
        return_if!(free(fd), fd);
        unsafe { bpftime_release_fd(fd) };
        return_if!(fd as usize >= table.len(), full);
        floor = fd + 1;
    }
}
pub unsafe fn bpftime_release_fd(fd: i32) {
    unsafe { (*STATE.hooks.get()).1 }.map_or((), |f| f(fd))
}
fn release_name(idx: i32) {
    if let Some(n) = mapped().and_then(|h| h.names.get(idx as usize)) {
        n.state.store(0, Release);
    }
}
/// Return the mapped AOT ELF object slice for a published program handler, if present.
pub(crate) fn object_slice(handler: &Handler) -> Option<sys::ShmSlice<'static>> {
    let len = handler.aot_len as usize;
    mapped()?
        .payload(handler.value as usize, len)
        .map(|ptr| unsafe { sys::ShmSlice::new(ptr, len) })
}
fn store(view: &Mapped, src: &[u8]) -> Result<usize, i32> {
    let off = view.allocate(src.len(), 8).ok_or(-ENOMEM as i32)?;
    // The fresh reservation is private until the handler publishes its offset.
    let dst = view.offset(off);
    unsafe { dst.copy_from_nonoverlapping(src.as_ptr(), src.len()) };
    Ok(off)
}
pub fn bpftime_unpublish(fd: i32) {
    unpublish(fd, false, None)
}
pub fn unpublish(fd: i32, cascade: bool, link_owner: Option<i32>) {
    let Some(view) = mapped() else { return };
    let slot = some_or_return!(view.table.get(fd as usize));
    return_if!(!hm::claim_live(slot));
    let release = link_owner.map_or(cascade, |pid| pid != 0 && pid == local_pid());
    // Removing an event only unlinks its dependents. It cannot close itself.
    if cascade || link_owner.is_none() {
        view.clear(fd, cascade);
    }
    hm::clear(slot);
    if release {
        unsafe { bpftime_release_fd(fd) }
    }
}
impl Mapped {
    #[inline(never)]
    fn dispose(&self, h: &Handler) {
        match h.kind {
            1 => unsafe { self.slab(h) }.map_or((), storage::release_map),
            3 => {
                segment::deallocate(h.data());
                object_slice(h).map_or((), |obj| segment::deallocate(obj.ptr()))
            }
            4 => {
                if let Some(p) = h.perf() {
                    let event = unsafe { &*p };
                    segment::deallocate(event.buffer().unwrap_or_default().0);
                    unsafe { event.write_lock.destroy() };
                    segment::deallocate(p.cast())
                }
                release_name(h.spill);
            }
            _ => {}
        }
    }
    // Only a successful LIVE or reset claim reaches here. BUSY excludes reuse
    // through disposal, including reentry from an external map's free callback.
    fn clear(&self, fd: i32, cascade: bool) {
        let h = unsafe { &*self.slot(fd) };
        self.dispose(h);
        return_if!(!cascade);
        return_if!(!matches!(h.kind, 3 | 4));
        let program = h.kind == 3;
        let target = |l: &&Handler| (if program { l.ty } else { l.id }) == fd;
        for i in 0..self.table.len() as i32 {
            if let Some(link) = self.handler(i, 2).filter(target) {
                unpublish(i, program, Some(link.owner))
            }
        }
    }
}
impl Handler {
    // All fields have valid zero representations. Only events may spill a name.
    pub(crate) fn new(kind: i32, name: &[u8]) -> Self {
        let mut h: Self = unsafe { core::mem::zeroed() };
        h.kind = kind;
        h.spill = -1;
        crate::config::copy(&mut h.name, name);
        h
    }
    pub(crate) fn link(fd: i32, prog: i32, target: i32, owner: i32, cookie: Option<u64>) -> i32 {
        let mut h = Self::new(2, &[]);
        (h.ty, h.id, h.owner) = (prog, target, owner);
        h.has_cookie = cookie.is_some();
        h.value = cookie.unwrap_or_default();
        h.install(fd)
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
        let rc = make(view).map_or_else(|e| e, |h| h.publish(view, slot, fd, id >= 0));
        if rc < 0 && id < 0 {
            unsafe { bpftime_release_fd(fd) }
        }
        rc
    }
    fn prepare(&mut self, view: &Mapped, fd: i32) -> Result<(), i32> {
        return_if!(self.kind == 1, storage::create(view, self, fd));
        return_if!(self.kind != 4 || self.ty != 1 || self.custom, Ok(()));
        self.len = size_of::<PerfData>();
        self.offset = view.allocate(self.len, 8).ok_or(-ENOMEM as i32)?;
        let mem = view.offset(self.offset);
        // Fresh, aligned and private until the slot is published.
        let p = unsafe { &mut *mem.cast::<PerfData>() };
        (p.cpu, p.config, p.sample_type) = (self.id, self.value as i64, self.aux as i32);
        (p.target_pid, p.pagesize) = ((-1).into(), view.page);
        return_if!(unsafe { p.write_lock.init() }, Ok(()));
        segment::deallocate(mem);
        Err(-ENOMEM as i32)
    }
    fn publish(mut self, view: &Mapped, slot: &AtomicU64, fd: i32, explicit: bool) -> i32 {
        let replace = explicit && self.kind == 1 && hm::claim_live(slot);
        if replace {
            view.clear(fd, true)
        }
        let ticket = hm::prepare(slot, replace);
        if ticket == 0 && self.kind == 3 {
            view.dispose(&self)
        }
        return_if!(ticket == 0, -sys::EEXIST as i32);
        let result = self.prepare(view, fd);
        let owned = hm::finish(slot, ticket, result.is_ok());
        status!(result);
        if !owned {
            self.spill = -1; // The event caller releases its private name.
            view.dispose(&self);
            return -EBUSY as i32;
        }
        let event = self.kind == 4;
        unsafe { view.slot(fd).write(self) };
        return_if!(hm::installed(slot) && hm::publish(slot, ticket), fd);
        return_if!(event, -sys::ECANCELED);
        -EBUSY as i32
    }
}
// Private to the preload boundary. Prepare the alias while the previous
// handler still owns its resources. Nothing after a successful dup3 can fail.
pub fn bpftime_map_dup3(fd: i32, to: i32, flags: i32, dup: fn(i32, i32, i32, Ptr) -> i32) -> i32 {
    let view = some_or_return!(mapped(), -ENOSPC as i32);
    hm::replace(view.table, to, |live| {
        return_if!(fd < 0, -sys::EBADF);
        let mut alias = Handler::new(1, &[]);
        alias.id = fd;
        status!(storage::create(view, &mut alias, to));
        // BUSY stabilizes the previous payload until dup commits.
        let old = live.then(|| unsafe { &*view.slot(to) });
        let ring = old.filter(|h| h.kind == 1 && h.ty == RINGBUF);
        let data = ring.and_then(|h| unsafe { view.slab(h) }).map(|m| m.data());
        let rc = dup(fd, to, flags, data.unwrap_or_default().cast());
        if rc < 0 {
            view.dispose(&alias);
            return rc;
        }
        if live {
            view.clear(to, true);
        }
        unsafe { view.slot(to).write(alias) };
        rc
    })
}
#[cfg(test)]
pub(crate) fn update_pid(slots: &[AtomicI32], pid: i32, insert: bool) -> bool {
    return_if!(pid <= 0, false);
    if insert {
        shm::pid_set::add(slots, pid)
    } else {
        shm::pid_set::remove(slots, pid)
    }
}
pub unsafe fn detach_global_shm() -> bool {
    // Keep the mapping alive until an in-flight drain has finished copying.
    return_if!(!bind_log_ring(null_mut()), false);
    if session::INITIALIZED.swap(false, AcqRel) {
        if let Some(dev) = storage::backend(true) {
            dev.before_unmap();
        }
        unsafe { segment::close_session() };
    }
    STATE.mode_bias.store(2, Release);
    true
}
pub fn create_map(fd: i32, name: &[u8], attr: MapAttr) -> i32 {
    return_if!(name.len() >= 40, -sys::ENAMETOOLONG);
    let mut handler = Handler::new(1, name);
    (handler.id, handler.ty, handler.attr) = (-1, attr.ty, attr);
    handler.install(fd)
}
pub fn publish_program(fd: i32, code: &[u8], name: &[u8], prog_type: i32, object: &[u8]) -> i32 {
    return_if!(code.is_empty() || !code.len().is_multiple_of(8), INVALID);
    return_if!(name.len() >= 40, -sys::ENAMETOOLONG);
    Handler::install_fd(fd, |view| {
        let mut slot = Handler::new(3, name);
        (slot.ty, slot.aux, slot.len, slot.aot_len) =
            (prog_type, code.len() / 8, code.len(), object.len() as u64);
        // Both validated spans remain live until publication returns.
        slot.offset = store(view, code)?;
        if !object.is_empty() {
            slot.value =
                store(view, object).inspect_err(|_| segment::deallocate(slot.data()))? as u64;
        }
        Ok(slot)
    })
}
pub fn maps_dup(old: i32, new: i32) -> i32 {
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
    let mut h = Handler::new(4, name);
    if name.len() >= h.name.len() {
        let view = some_or_return!(mapped(), MISSING);
        return_if!(name.len() >= 2048, -sys::ENAMETOOLONG);
        let mut slots = view.names.iter().enumerate();
        let free = slots.find(|(_, n)| n.state.compare_exchange(0, 1, AcqRel, Acquire).is_ok());
        let (i, n) = some_or_return!(free, -ENOSPC as i32);
        // The CAS reserves the cell through the release store.
        crate::config::copy(unsafe { &mut *n.name.get() }, name);
        n.state.store(2, Release);
        h.spill = i as i32;
    }
    (h.ty, h.id, h.value, h.aux) = (ty, id, value, aux);
    h.custom = custom;
    h.enabled = (!custom && ty >= 1008).into();
    shm::perf::finish(h.spill, h.install(fd), release_name)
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
    get(fd, 4).filter(|e| e.enabled.load(Acquire)).map(|e| e.id)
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
    perf_set_enabled(get(fd, 4).map(|h| &h.enabled), value)
}
