pub(crate) mod handler_manager;
pub(crate) mod lock;
pub(crate) mod perf;
pub(crate) mod pid_set;
pub(crate) mod ring;
pub(crate) mod segment;
pub(crate) mod session;
use crate::*;
use core::sync::atomic::AtomicI32;
use handler_manager as hm;
use segment::{header, table};
use sys::EBUSY;
mod async_ring;
pub use async_ring::*;
// The caller supplies capacity initialized, lock-free atomic int32 slots.
pub fn update_pid(slots: &[core::sync::atomic::AtomicI32], pid: i32, insert: bool) -> bool {
    return_if!(pid <= 0, false);
    if insert {
        pid_set::add(slots, pid)
    } else {
        pid_set::remove(slots, pid)
    }
}
#[export_name = "bpftime_global_shm_is_initialized"]
pub extern "C" fn initialized() -> bool {
    session::INITIALIZED.load(Acquire)
}
pub unsafe fn detach() -> bool {
    // Keep the mapping alive until an in-flight drain has finished copying.
    return_if!(!bind_log_ring(null_mut()), false);
    if session::INITIALIZED.swap(false, AcqRel) {
        storage::gpu_before_unmap();
        segment::close_session();
    }
    true
}
#[export_name = "bpftime_remove_global_shm"]
pub unsafe extern "C" fn remove() {
    unlink(name_bytes(shm_name()));
}
pub fn lifecycle_lock(name: &[u8], reader: bool) -> i32 {
    #[cfg(target_os = "linux")]
    return sys::shm::lock(&session::lock_path(name), reader);
    #[cfg(target_os = "macos")]
    {
        let _ = (name, reader);
        0
    }
}
pub fn lifecycle_unlock(fd: i32) {
    #[cfg(target_os = "linux")]
    sys::shm::unlock(fd);
    #[cfg(target_os = "macos")]
    let _ = fd;
}
pub fn try_lock(m: &ShmLock) -> bool {
    m.take(false).map(core::mem::forget).is_some()
}
pub fn lock_skips() -> u64 {
    lock::SHM_TRYLOCK_SKIPS.load(core::sync::atomic::Ordering::Relaxed)
}
record!(AsyncRule {
    is_index: bool,
    prog_index: i32,
    nth: u8,
    pattern: [c_char; 32]
});
pub use session::rules as async_rules;
record!(AsyncFrame {
    ready: core::sync::atomic::AtomicU8,
    executing: core::sync::atomic::AtomicU8,
    tail_call_depth: u8,
    has_cookie: u8,
    target_prog_fd: i32,
    target_ticket: u64,
    pid: i32,
    tid: i32,
    ctx_len: u32,
    stack_len: u32,
    comm: [c_char; 16],
    fsbase: u64,
    stack_rsp: usize,
    ktime_ns: u64,
    attach_cookie: u64,
    func_ip: u64,
    ctx_buf: [u8; 320],
});
pub use segment::created;
pub fn capacity() -> usize {
    unsafe { segment::table().len() }
}
#[export_name = "bpftime_in_shm"]
pub extern "C" fn in_shm(p: Ptr) -> bool {
    p.cast() != segment::base() && segment::bounds(p as u64, 1)
}
#[export_name = "bpftime_state_mapping"]
pub unsafe extern "C" fn state_mapping(size: *mut usize) -> Ptr {
    let (h, size) = some_or_return!(segment::header().zip(size.as_mut()), null_mut());
    *size = h.size;
    segment::base().cast()
}

static mut BOOT: BootstrapConfig = unsafe { core::mem::zeroed() };
static mut LOCAL: RuntimeConfig = unsafe { core::mem::zeroed() };

static MODE: AtomicI32 = AtomicI32::new(2);
static GENERATION: AtomicU64 = AtomicU64::new(0);

pub fn agent_config() -> *const BootstrapConfig {
    &raw const BOOT
}
pub(crate) unsafe fn shm_name() -> Name {
    (&raw const BOOT.global_shm_name).cast()
}
#[export_name = "bpftime_config"]
pub unsafe extern "C" fn config() -> *mut RuntimeConfig {
    header().map_or(&raw mut LOCAL, |h| (&raw const h.config).cast_mut())
}
pub unsafe fn fuzzy_backtracer() -> bool {
    (*shm::config()).enable_frida_fuzzy_backtracer
}
pub(crate) unsafe fn defaults() {
    let boot = &raw mut BOOT;
    bootstrap(&mut *boot);
    LOCAL = config::defaults(b"ubpf", b"");
    let local = &raw mut LOCAL;
    apply_config(&mut *local);
}
pub unsafe fn initialize(mode: i32) -> Result<(), i32> {
    return_if!(!detach(), Err(-EBUSY as i32));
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
#[export_name = "bpftime_mode"]
pub extern "C" fn mode() -> i32 {
    MODE.load(Acquire)
}
pub fn generation() -> u64 {
    GENERATION.load(Acquire)
}
pub unsafe fn epoch(advance: bool) -> u64 {
    let n = session::epoch(header().map(|h| &h.epoch), advance);
    return_if!(!advance, n);
    GENERATION.store(session::generation(), Release);
    for i in 0..table().len() as i32 {
        if hm::claim_reset(table(), i) {
            clear(i, false);
            hm::clear(table(), i)
        }
    }
    if let Some(r) = shm::async_ring().as_ref() {
        bump_generation();
        for i in 0..r.capacity {
            if let Some(slot) = shm::async_slot(i as i32).as_ref() {
                slot.frame.ready.swap(0, AcqRel);
            }
        }
    }
    n
}
pub unsafe fn read_agent_epoch() -> Option<u64> {
    header().map(|_| shm::epoch(false))
}
pub unsafe fn pid_slots(server: bool) -> Option<&'static [AtomicI32]> {
    let h = header()?;
    Some(if server { &h.servers } else { &h.clients })
}
pub unsafe fn agent_pid(pid: i32, add: bool) -> bool {
    let h = some_or_return!(header(), true);
    return_if!(add, pid_set::add(&h.clients, pid));
    pid_set::remove(&h.clients, pid);
    true
}
pub unsafe fn open_shm() -> Result<Name, i32> {
    initialize(1)?;
    header()
        .map(|h| h.config.logger_output_path.as_ptr())
        .ok_or(-EINVAL as i32)
}
pub unsafe fn with_shm_lock(apply: impl FnOnce() -> i32) -> i32 {
    let f = shm::lifecycle_lock(name_bytes(shm_name()), true);
    return_if!(f < 0, -sys::EAGAIN as i32);
    let rc = apply();
    shm::lifecycle_unlock(f);
    rc
}

pub fn unlink(name: &[u8]) -> bool {
    session::file(name, sys::shm::unlink) == 0
}
pub fn status(name: &[u8]) -> i32 {
    let (fd, _) = session::acquire(name, 3);
    return_if!(fd < 0, fd);
    sys::shm::close(fd)
}
