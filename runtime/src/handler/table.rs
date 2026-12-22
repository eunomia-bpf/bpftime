// SPDX-License-Identifier: MIT
use super::*;
use core::sync::atomic::AtomicI32;
use handler_manager as hm;
use segment::{base, header, slot, table};
use sys::{EBUSY, ENOMEM, ENOSPC};
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MapAttr {
    pub ty: i32,
    pub key_size: u32,
    pub value_size: u32,
    pub max_ents: u32,
    pub flags: u64,
    pub ifindex: u32,
    pub btf_vmlinux_value_type_id: u32,
    pub btf_id: u32,
    pub btf_key_type_id: u32,
    pub btf_value_type_id: u32,
    pub map_extra: u64,
    pub kernel_bpf_map_id: u32,
    pub gpu_thread_count: u64,
}
record!(
    Handler {
        kind: i32,
        ty: i32,
        id: i32,
        owner: i32,
        value: u64,
        aux: usize,
        offset: usize,
        len: usize,
        spill: i32,
        enabled: bool,
        custom: bool,
        has_cookie: bool,
        name: [c_char; 72],
        aot_len: u64,
        attr: MapAttr,
    },
    Clone,
    Copy
);
impl Handler {
    pub fn data(&self) -> *mut u8 {
        let p = base().wrapping_add(self.offset);
        return_if!(
            self.offset == 0 || !segment::bounds(p as u64, self.len as u64),
            null_mut()
        );
        p
    }
    pub(crate) unsafe fn label(&self) -> Name {
        header()
            .and_then(|h| h.names.get(self.spill as usize))
            .map_or(self.name.as_ptr(), |n| n.name.get().cast())
    }
}
static mut BOOT: BootstrapConfig = unsafe { core::mem::zeroed() };
static mut LOCAL: RuntimeConfig = unsafe { core::mem::zeroed() };
static mut RESERVE: Option<Reserve> = None;
static mut RELEASE: Option<ReleaseFd> = None;
static mut EPOLL: Option<extern "C" fn(i32) -> i32> = None;
static MODE: AtomicI32 = AtomicI32::new(2);
static GENERATION: AtomicU64 = AtomicU64::new(0);
pub unsafe fn bpftime_fd_hooks(
    reserve: Option<Reserve>,
    release: Option<ReleaseFd>,
    epoll: Option<extern "C" fn(i32) -> i32>,
) {
    RESERVE = reserve;
    RELEASE = release;
    EPOLL = epoll
}
pub fn agent_config() -> *const BootstrapConfig {
    &raw const BOOT
}
pub(crate) unsafe fn shm_name() -> Name {
    (&raw const BOOT.global_shm_name).cast()
}
export!(unsafe fn bpftime_config() -> *mut RuntimeConfig => header().map_or(&raw mut LOCAL, |h| (&raw const h.config).cast_mut()));
// Keep the runtime configuration layout private to the runtime.
export!(unsafe fn bpftime_gpu_config(threads: *mut u64) -> u64 => {
    let c = &*bpftime_config();
    if c.has_map_gpu_thread_count && !threads.is_null() {
        *threads = c.map_gpu_thread_count;
    }
    match (c.enable_gpu_gdrcopy, c.gpu_gdrcopy_max_per_key_bytes) {
        (false, _) => 0,
        (true, 0) => u64::MAX,
        (true, limit) => limit,
    }
});
pub(crate) unsafe fn defaults() {
    let boot = &raw mut BOOT;
    bootstrap(&mut *boot);
    LOCAL = crate::config::defaults(b"ubpf", b"");
    let local = &raw mut LOCAL;
    apply_config(&mut *local);
}
pub(super) unsafe fn initialize_global_shm(mode: i32) -> Result<(), i32> {
    return_if!(!detach_global_shm(), Err(-EBUSY as i32));
    defaults();
    MODE.store(mode, Release);
    GENERATION.store(session::generation(), Release);
    let result = segment::start(mode, shm_name(), core::ptr::read(&raw const LOCAL));
    if result.is_ok() {
        session::INITIALIZED.store(true, Release);
    } else {
        segment::close_session();
    }
    result
}
export!(fn bpftime_mode() -> i32 => MODE.load(Acquire));
pub fn bpftime_generation() -> u64 {
    GENERATION.load(Acquire)
}
pub unsafe fn bpftime_epoch(advance: bool) -> u64 {
    let n = session::epoch(header().map(|h| &h.epoch), advance);
    return_if!(!advance, n);
    GENERATION.store(session::generation(), Release);
    for i in 0..table().len() as i32 {
        if hm::claim_reset(table(), i) {
            clear(i, false);
            hm::clear(table(), i)
        }
    }
    let raw_ring = bpftime_async_ring();
    if let Some(r) = raw_ring.as_ref() {
        bump_generation();
        for i in 0..r.capacity {
            if let Some(slot) = ring_slot(raw_ring, i as i32).as_ref() {
                slot.frame.ready.swap(0, AcqRel);
            }
        }
    }
    n
}
pub unsafe fn read_agent_epoch() -> Option<u64> {
    header().map(|_| bpftime_epoch(false))
}
pub unsafe fn pid_slots(server: bool) -> Option<&'static [AtomicI32]> {
    let h = header()?;
    Some(if server { &h.servers } else { &h.clients })
}
pub unsafe fn bpftime_agent_pid(pid: i32, add: bool) -> bool {
    let h = some_or_return!(header(), true);
    return_if!(add, pid_set::add(&h.clients, pid));
    pid_set::remove(&h.clients, pid);
    true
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
    initialize_global_shm(3)?; // SHM_CREATE_OR_OPEN
    let mut h = header().ok_or(INVALID)?;
    let created = segment::created();
    let reset = created || h.idle();
    if !created && reset && h.managed.load(Acquire) {
        return_if!(
            !segment::unlink_current(name_bytes(shm_name())),
            Err(-EBUSY as i32)
        );
        initialize_global_shm(4)?; // SHM_CREATE_ONLY
        h = header().ok_or(INVALID)?;
    }
    return_if!(!pid_set::add(&h.servers, pid), Err(-ENOSPC as i32));
    if segment::created() {
        h.managed.store(true, Release);
    }
    Ok(reset)
}

pub unsafe fn leave_shm(pid: i32, server: bool) {
    let Some(h) = header() else { return };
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
        let name = name_bytes(shm_name());
        let fd = sys::shm::flock(name, sys::shm::TRY_EXCLUSIVE);
        return_if!(fd < 0);
        if h.idle() {
            segment::unlink_current(name);
        }
        lifecycle_unlock(fd);
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_shm_open() -> Name {
    open_shm().unwrap_or(core::ptr::null())
}
pub unsafe fn open_shm() -> Result<Name, i32> {
    initialize_global_shm(1)?;
    header()
        .map(|h| h.config.logger_output_path.as_ptr())
        .ok_or(INVALID)
}
pub unsafe fn with_shm_lock(apply: impl FnOnce() -> i32) -> i32 {
    #[cfg(target_os = "linux")]
    let fd = lifecycle_lock(name_bytes(shm_name()), true);
    #[cfg(target_os = "linux")]
    return_if!(fd < 0, -sys::EAGAIN as i32);
    let rc = apply();
    #[cfg(target_os = "linux")]
    lifecycle_unlock(fd);
    rc
}
pub fn bpftime_next_live(start: i32) -> i32 {
    unsafe { hm::next_live(table(), start as usize) }
}
// Reload the table after callbacks that can release descriptors.
pub(super) unsafe fn live_fds() -> impl Iterator<Item = i32> {
    let mut start = 0;
    core::iter::from_fn(move || {
        let fd = bpftime_next_live(start);
        return_if!(fd < 0, None);
        start = fd + 1;
        Some(fd)
    })
}
pub(crate) unsafe fn fd_ticket(fd: i32) -> u64 {
    hm::live(table(), fd)
}
pub(crate) unsafe fn get(fd: i32, kind: i32) -> Option<&'static Handler> {
    return_if!(fd_ticket(fd) == 0, None);
    slot(fd).as_ref().filter(|h| kind == 0 || h.kind == kind)
}
export!(fn bpftime_handler(fd: i32, kind: i32) -> *const Handler => unsafe {
    get(fd, kind).map_or(core::ptr::null(), core::ptr::from_ref)});
export!(unsafe fn bpftime_handler_name(fd: i32) -> Name => get(fd, 0).map_or(null_mut(), |h| h.label()));
export!(unsafe fn bpftime_handler_data(fd: i32, kind: i32) -> *mut u8 => get(fd, kind).map_or(null_mut(), Handler::data));
pub unsafe fn bpftime_epoll_hook(f: Option<extern "C" fn(i32) -> i32>) {
    EPOLL = f
}
pub unsafe fn bpftime_reserve_fd() -> i32 {
    hm::allocate(
        table(),
        RESERVE,
        |fd| bpftime_release_fd(fd),
        |fd| EPOLL.is_some_and(|f| f(fd) != 0),
    )
}
pub unsafe fn bpftime_release_fd(fd: i32) {
    if let Some(f) = RELEASE {
        f(fd)
    }
}
pub(crate) unsafe fn spill(name: Name, idx: i32) -> i32 {
    let h = some_or_return!(header(), MISSING);
    if name.is_null() {
        if let Some(s) = h.names.get(idx as usize) {
            s.state.store(0, Release)
        }
        return 0;
    }
    let bytes = name_bytes(name);
    return_if!(bytes.len() >= 2048, -sys::ENAMETOOLONG);
    for (i, n) in h.names.iter().enumerate() {
        if n.state.compare_exchange(0, 1, AcqRel, Acquire).is_ok() {
            copy_nonoverlapping(name, n.name.get().cast(), bytes.len() + 1);
            n.state.store(2, Release);
            return i as i32;
        }
    }
    -ENOSPC as i32
}
pub(crate) fn object(h: &Handler) -> Option<(*mut u8, usize)> {
    let (off, n) = (h.value as usize, h.aot_len as usize);
    let p = base().wrapping_add(off);
    (off != 0 && n != 0 && segment::bounds(p as u64, n as u64)).then_some((p, n))
}
unsafe fn store_object(h: &mut Handler, src: *const u8, len: usize) -> Option<*mut u8> {
    let p = segment::allocate(len, 8)?;
    copy_nonoverlapping(src, p, len);
    h.value = p as u64 - base() as u64;
    h.aot_len = len as u64;
    Some(p)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_aot(fd: i32, src: *const u8, len: usize) -> *mut u8 {
    let h = some_or_return!(get(fd, 3), null_mut());
    let old = object(h).map_or(null_mut(), |o| o.0);
    return_if!(src.is_null(), old);
    let p = some_or_return!(store_object(&mut *slot(fd), src, len), null_mut());
    if !old.is_null() {
        segment::deallocate(old)
    }
    p
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_unpublish(fd: i32) {
    if hm::claim_live(table(), fd) {
        clear(fd, false);
        hm::clear(table(), fd)
    }
}
unsafe fn dispose(h: &Handler) {
    match h.kind {
        1 => storage::drop_map(h),
        3 => {
            segment::deallocate(h.data());
            if let Some((p, _)) = object(h) {
                segment::deallocate(p)
            }
        }
        4 => {
            if h.ty == 1 && !h.custom {
                drop_perf(h)
            }
            spill(null_mut(), h.spill);
        }
        _ => {}
    }
}
unsafe fn clear(fd: i32, cascade: bool) {
    let h = &*slot(fd);
    dispose(h);
    return_if!(!cascade);
    if h.kind == 2 && get(h.id, 4).is_some() {
        bpftime_close(h.id)
    }
    return_if!(!matches!(h.kind, 3 | 4));
    for i in live_fds() {
        let Some(link) = get(i, 2) else { continue };
        let target = if h.kind == 3 { link.ty } else { link.id };
        if target != fd || !hm::claim_live(table(), i) {
            continue;
        }
        let own = link.owner != 0 && link.owner == local_pid();
        if h.kind == 3 {
            clear(i, true)
        }
        hm::clear(table(), i);
        if own {
            bpftime_release_fd(i)
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_close(fd: i32) {
    if hm::claim_live(table(), fd) {
        clear(fd, true);
        hm::clear(table(), fd);
        bpftime_release_fd(fd)
    }
}
unsafe fn prepare(fd: i32, a: &Init) -> Result<Handler, i32> {
    let mut h: Handler = core::mem::zeroed();
    h.spill = -1;
    let name = match *a {
        Init::Map(name, _) | Init::Program(name, ..) => name,
        Init::Event(name, .., slot) if slot < 0 => name,
        _ => core::ptr::null(),
    };
    let n = name_bytes(name);
    return_if!(n.len() >= h.name.len(), Err(-sys::ENAMETOOLONG));
    copy_nonoverlapping(n.as_ptr(), h.name.as_mut_ptr().cast(), n.len());
    match *a {
        Init::Map(_, attr) => {
            (h.kind, h.ty, h.attr) = (1, attr.ty, attr);
            storage::create(&mut h, fd, None)?;
        }
        Init::Alias(old) => {
            (h.kind, h.id) = (1, old);
            storage::create(&mut h, fd, Some(old))?;
        }
        Init::Link(prog, target, owner, cookie) => {
            (h.kind, h.ty, h.id, h.owner) = (2, prog, target, owner);
            h.has_cookie = cookie.is_some();
            h.value = cookie.unwrap_or_default();
        }
        Init::Program(_, ty, code, n, object, len) => {
            (h.kind, h.ty, h.aux) = (3, ty, n);
            h.len = n.checked_mul(8).ok_or(-ENOMEM as i32)?;
            let p = segment::allocate(h.len, 8).ok_or(-ENOMEM as i32)?;
            copy_nonoverlapping(code, p, h.len);
            h.offset = p as usize - base() as usize;
            if len != 0 && store_object(&mut h, object, len).is_none() {
                segment::deallocate(p);
                return Err(-ENOMEM as i32);
            }
        }
        Init::Event(_, ty, id, value, aux, custom, slot) => {
            (h.kind, h.ty, h.id, h.value, h.aux) = (4, ty, id, value, aux);
            h.spill = slot;
            h.custom = custom;
            h.enabled = !custom && ty >= 1008;
            if ty == 1 && !custom {
                init_perf(&mut h)?
            }
        }
    }
    Ok(h)
}
// Private to the preload boundary. Prepare the alias while the previous
// handler still owns its resources. Nothing after a successful dup3 can fail.
pub unsafe fn bpftime_map_dup3(
    fd: i32,
    to: i32,
    flags: i32,
    dup: fn(i32, i32, i32, Ptr) -> i32,
) -> i32 {
    let ring = if map_type(to) == RINGBUF {
        bpftime_map_storage(to)
    } else {
        null_mut()
    };
    hm::replace(table(), to, |live| {
        let alias = status!(prepare(to, &Init::Alias(fd)));
        let rc = dup(fd, to, flags, ring.cast());
        if rc < 0 {
            dispose(&alias);
            return rc;
        }
        if live {
            clear(to, true);
        }
        slot(to).write(alias);
        rc
    })
}
pub(super) unsafe fn install(fd: i32, a: &Init, explicit: bool) -> i32 {
    let t = table();
    return_if!(fd as usize >= t.len(), -ENOSPC as i32);
    let eager = matches!(a, Init::Program(..));
    let program = status!(eager.then(|| prepare(fd, a)).transpose());
    let replace = explicit && matches!(a, Init::Map(..) | Init::Alias(_)) && hm::claim_live(t, fd);
    if replace {
        clear(fd, true)
    }
    let ticket = hm::prepare(t, fd, replace);
    if ticket == 0 {
        if let Some(h) = program {
            dispose(&h)
        }
        return -sys::EEXIST as i32;
    }
    let prepared = program.map_or_else(|| prepare(fd, a), Ok);
    let h = status!(prepared.inspect_err(|_| {
        hm::finish(t, fd, ticket, false);
    }));
    if !hm::finish(t, fd, ticket, true) {
        if h.kind != 4 || h.spill < 0 {
            dispose(&h)
        }
        return -EBUSY as i32;
    }
    slot(fd).write(h);
    if !hm::installed(t, fd) || !hm::publish(t, fd, ticket) {
        return_if!(h.kind == 4, -sys::ECANCELED);
        return -EBUSY as i32;
    }
    fd
}
record!(PerfData {
    cpu: i32,
    config: i64,
    sample_type: i32,
    sample_period_or_freq: u64,
    is_freq: bool,
    target_pid: i32,
    pagesize: usize,
    mapping: PerfMapping,
    ready: bool,
    lost_records: u64,
    write_lock: ShmLock,
});
pub(super) unsafe fn perf_ready(p: *mut PerfData) -> bool {
    AtomicBool::from_ptr(&raw mut (*p).ready).load(Acquire)
}
unsafe fn init_perf(h: &mut Handler) -> Result<(), i32> {
    h.len = size_of::<PerfData>();
    let p = segment::allocate(h.len, 8)
        .ok_or(-ENOMEM as i32)?
        .cast::<PerfData>();
    h.offset = p as usize - base() as usize;
    (*p).cpu = h.id;
    (*p).config = h.value as i64;
    (*p).sample_type = h.aux as i32;
    (*p).target_pid = -1;
    (*p).pagesize = header().map_or(0, |h| h.page);
    (*p).mapping.offset = 1;
    if !(*p).write_lock.init() {
        segment::deallocate(p.cast());
        return Err(-ENOMEM as i32);
    }
    Ok(())
}
unsafe fn drop_perf(h: &Handler) {
    let p = h.data().cast::<PerfData>();
    return_if!(p.is_null());
    if (*p).mapping.offset != 1 {
        segment::deallocate(base().wrapping_add((*p).mapping.offset))
    }
    (*p).write_lock.destroy();
    segment::deallocate(p.cast())
}
pub fn bpftime_perf_data(fd: i32) -> *mut PerfData {
    unsafe {
        get(fd, 4)
            .filter(|h| h.ty == 1 && !h.custom)
            .map_or(null_mut(), |h| h.data().cast())
    }
}
pub unsafe fn configure_perf(fd: i32, period: u64, freq: bool, pid: i32, on: bool) -> i32 {
    let p = bpftime_perf_data(fd);
    return_if!(p.is_null(), INVALID);
    (*p).sample_period_or_freq = period;
    (*p).is_freq = freq;
    (*p).target_pid = pid;
    set_event_enabled(fd, on)
}
pub use segment::perf_mapping;
pub unsafe fn bpftime_perf_event_output(fd: i32, buf: *const u8, n: usize) -> i32 {
    let p = bpftime_perf_data(fd);
    if p.is_null() {
        return_if!(is_perf_event(fd), -sys::ENOTSUP as i32);
        return INVALID;
    }
    let page = (*p).pagesize;
    let cap = if perf_ready(p) {
        (*p).mapping.len.saturating_sub(page)
    } else {
        0
    };
    let rc = shm::perf::admit(n, cap);
    return_if!(rc <= 0, rc);
    let b = base().wrapping_add((*p).mapping.offset);
    let lost = sys::atom64(&raw const (*p).lost_records);
    let Some(_guard) = (*p).write_lock.try_lock_bounded(128) else {
        lost.fetch_add(1, Ordering::Relaxed);
        return -EBUSY as i32;
    };
    PerfRing {
        head: b.add(1024).cast(),
        tail: b.add(1032).cast(),
        base: b.add(page),
        capacity: cap,
    }
    .output(lost, buf, n)
}
