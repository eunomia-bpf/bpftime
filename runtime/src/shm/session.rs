// SPDX-License-Identifier: MIT
use super::{async_ring::ring, handler_manager as hm, segment};
use crate::btf::{SignalStruct, TaskStruct};
use crate::sys::task::{slot_index, tp, MAX_THREADS, SUPPORTED, ZERO_STACK};
#[cfg(target_os = "linux")]
use crate::sys::ENOSPC;
use crate::sys::{lock::Bss, EBUSY};
use crate::{apply_config, bind_log_ring, bootstrap, AsyncRule, BootstrapConfig};
use crate::{Name, RuntimeConfig, INVALID};
use core::ffi::{c_char, CStr};
use core::mem::MaybeUninit;
use core::ptr::{from_mut, from_ref};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering::*};
pub static GENERATION: AtomicU64 = AtomicU64::new(0);
pub static INITIALIZED: AtomicBool = AtomicBool::new(false);
// Decision: runtime only names /dev/shm/<name>; no /tmp lock files.
pub fn path<'a>(buf: &'a mut [u8; 265], name: &[u8]) -> Result<&'a CStr, i32> {
    let name = name.strip_prefix(b"/").unwrap_or(name);
    let invalid = matches!(name, b"" | b"." | b"..") || name.contains(&b'/');
    return_if!(invalid || name.len() > 255, Err(crate::INVALID));
    let pre: &[u8] = if cfg!(target_os = "linux") {
        b"/dev/shm/"
    } else {
        b"/"
    };
    let bytes = pre.iter().chain(name).chain(&[0]);
    buf.iter_mut().zip(bytes).for_each(|(dst, src)| *dst = *src);
    CStr::from_bytes_until_nul(buf).map_err(|_| crate::INVALID)
}
pub fn shm_status(name: &[u8]) -> i32 {
    let fd = crate::sys::shm::segment(status!(path(&mut [0; 265], name)), false, true);
    return_if!(fd < 0, fd);
    crate::sys::shm::close(fd)
}
/// Return whether this process currently holds a mapped global shared-memory session.
pub fn is_shm_initialized() -> bool {
    INITIALIZED.load(Acquire)
}
/// Unlink a named POSIX shared-memory segment from the host namespace.
pub fn remove_shm(name: &[u8]) -> bool {
    path(&mut [0; 265], name).is_ok_and(|shm| crate::sys::shm::unlink(shm) == 0)
}
/// Unlink the configured process global shared-memory segment.
pub fn remove_global_shm() -> bool {
    crate::with_shm_name(remove_shm)
}

pub fn rules(spec: &[u8]) -> impl Iterator<Item = AsyncRule> + '_ {
    spec.split(|&byte| byte == b',')
        .filter_map(|part| {
            let sep = part.iter().rposition(|&ch| ch == b':');
            let (pattern, digits) = part.split_at(sep.unwrap_or(part.len()));
            let pattern = pattern.trim_ascii();
            return_if!(pattern.is_empty(), None);
            let mut rule = AsyncRule {
                prog_index: -1,
                ..Default::default()
            };
            for dig in digits.iter().filter(|dig| dig.is_ascii_digit()) {
                let cur = rule.nth.saturating_mul(10).saturating_add(dig - b'0');
                rule.nth = cur.min(32);
            }
            if let Some(num) = pattern.strip_prefix(b"#").filter(|nm| !nm.is_empty()) {
                return_if!(!num.iter().all(u8::is_ascii_digit), None);
                rule.prog_index = core::str::from_utf8(num).ok()?.parse().ok()?;
                (rule.is_index, rule.nth) = (true, rule.nth.max(1));
            } else {
                crate::config::copy(&mut rule.pattern, pattern.get(..31).unwrap_or(pattern));
            }
            Some(rule)
        })
        .take(16)
}
impl AsyncRule {
    pub fn matches(&self, name: &[u8], index: i32) -> bool {
        return_if!((self.nth == 0) != (index < 0), false);
        return_if!(self.is_index, self.prog_index == index);
        // Anchor the ends, then consume the literal runs between stars in order.
        let bytes = self.pattern.map(|byte| byte as u8);
        let pattern = bytes.split(|&byte| byte == 0).next().unwrap_or_default();
        let mut parts = pattern.split(|&byte| byte == b'*');
        let prefix = parts.next().unwrap_or_default();
        let suffix = some_or_return!(parts.next_back(), name == prefix);
        let text = some_or_return!(name.strip_prefix(prefix), false);
        let mut rest = some_or_return!(text.strip_suffix(suffix), false);
        for part in parts.filter(|seg| !seg.is_empty()) {
            let pos = rest.windows(part.len()).position(|win| win == part);
            rest = some_or_return!(pos.and_then(|idx| rest.get(idx + part.len()..)), false);
        }
        true
    }
}

pub fn bpftime_generation() -> u64 {
    GENERATION.load(Acquire)
}
pub fn read_agent_epoch() -> Option<u64> {
    segment::mapped().map(|hdr| hdr.epoch.load(Acquire))
}
pub fn bpftime_agent_pid(pid: i32, add: bool) -> bool {
    segment::mapped().is_none_or(|hdr| {
        return_if!(add, add_pid(&hdr.clients, pid));
        remove_pid(&hdr.clients, pid);
        true
    })
}
#[cfg(target_os = "linux")]
impl segment::Header {
    pub(crate) fn idle(&self) -> bool {
        let mut live = live_pids(&self.servers).chain(live_pids(&self.clients));
        live.all(crate::sys::shm::dead)
    }
}
// Decision: neither agent nor syscall-server unlinks /dev/shm on exit;
// open_server_shm (when idle) or bpftime remove owns cleanup.
pub fn leave_shm(pid: i32, server: bool) {
    with_pid_slots(server, |slots| remove_pid(slots, pid));
}
pub fn bpftime_capacity() -> usize {
    segment::table().len()
}
pub fn in_shm(ptr: *const core::ffi::c_void) -> bool {
    crate::state_mapping()
        .is_some_and(|(base, len)| (1..len).contains(&ptr.addr().wrapping_sub(base.addr())))
}
pub fn live_pids(slots: &[AtomicI32]) -> impl Iterator<Item = i32> + '_ {
    slots
        .iter()
        .filter_map(|slot| Some(slot.load(Acquire)).filter(|&pid| pid > 0))
}
// Racing inserts and removals can transiently leave more than one match.
pub fn remove_pid(slots: &[AtomicI32], pid: i32) -> bool {
    let clear = |slot: &AtomicI32| {
        slot.load(Acquire) == pid && slot.compare_exchange(pid, 0, AcqRel, Acquire).is_ok()
    };
    slots.iter().fold(false, |found, slot| found | clear(slot))
}
// A full table lets the caller reclaim dead processes and retry.
// Only probe for stale PIDs on a full table. Never evict a reused slot.
pub fn add_pid(slots: &[AtomicI32], pid: i32) -> bool {
    return_if!(pid <= 0, false);
    for reclaim in [false, true] {
        loop {
            let mut free = None;
            for slot in slots {
                let mut old = slot.load(Acquire);
                if reclaim && old > 0 && old != pid && crate::sys::shm::dead(old) {
                    let cas = slot.compare_exchange(old, 0, AcqRel, Acquire);
                    old = cas.err().unwrap_or(0);
                }
                return_if!(old == pid, true);
                free = free.or((old == 0).then_some(slot));
            }
            // Rescan on a lost race so a second writer cannot insert a duplicate.
            let Some(slot) = free else { break };
            return_if!(slot.compare_exchange(0, pid, AcqRel, Acquire).is_ok(), true);
        }
    }
    false
}
#[cfg(test)]
pub(crate) fn update_pid(slots: &[AtomicI32], pid: i32, insert: bool) -> bool {
    return_if!(pid <= 0, false);
    [remove_pid, add_pid][usize::from(insert)](slots, pid)
}
// All process-local config state zero-inits in .bss (`MODE_BIAS` = 2 - mode).
static BOOT: Bss<MaybeUninit<BootstrapConfig>> = Bss::new(MaybeUninit::zeroed());
static LOCAL: Bss<MaybeUninit<RuntimeConfig>> = Bss::new(MaybeUninit::zeroed());
static MODE_BIAS: AtomicI32 = AtomicI32::new(0);
pub fn agent_config() -> *const BootstrapConfig {
    BOOT.0.get().cast()
}
#[allow(unsafe_code)]
pub(crate) fn boot_config() -> &'static BootstrapConfig {
    unsafe { &*BOOT.0.get().cast() }
}
// Startup populates the NUL-terminated SHM name before main.
pub fn with_shm_name<T>(read: impl FnOnce(&[u8]) -> T) -> T {
    let bytes = boot_config().global_shm_name.map(|ch| ch as u8);
    read(bytes.split(|&byte| byte == 0).next().unwrap_or_default())
}
pub fn config_ptr() -> *mut RuntimeConfig {
    segment::mapped().map_or(LOCAL.0.get().cast(), |hdr| hdr.config.get())
}
#[allow(unsafe_code)]
pub(crate) fn runtime_config() -> &'static RuntimeConfig {
    segment::mapped().map_or_else(|| unsafe { &*LOCAL.0.get().cast() }, |hdr| hdr.config())
}
pub fn with_config<R>(read: impl FnOnce(&RuntimeConfig) -> R) -> R {
    read(runtime_config())
}
#[allow(unsafe_code)]
pub(crate) unsafe fn defaults(external_btf: bool) {
    bootstrap(unsafe { &mut *BOOT.0.get().cast::<BootstrapConfig>() });
    let mut cfg = crate::config::defaults(b"ubpf", b"");
    apply_config(&mut cfg);
    cfg.external_btf = external_btf;
    unsafe { LOCAL.0.get().cast::<RuntimeConfig>().write(cfg) };
}
#[allow(unsafe_code)]
pub unsafe fn initialize_global_shm(mode: i32, external_btf: bool) -> Result<(), i32> {
    // The lifecycle owner has quiesced all users of both configs and the mapping.
    return_if!(!unsafe { detach_global_shm() }, Err(-EBUSY as i32));
    unsafe { defaults(external_btf) };
    GENERATION.fetch_add(1, AcqRel);
    if mode != 2 {
        let cfg = unsafe { LOCAL.0.get().cast::<RuntimeConfig>().read() };
        let seg = with_shm_name(|name| segment::open_mapped(mode, name, cfg))?;
        let _ = unsafe { segment::SESSION.publish(seg) };
        bind_log_ring(true);
    }
    MODE_BIAS.store(2 - mode, Release);
    INITIALIZED.store(true, Release);
    Ok(())
}
pub fn bpftime_mode() -> i32 {
    2 - MODE_BIAS.load(Acquire)
}
pub fn bpftime_epoch(advance: bool) -> u64 {
    return_if!(!advance, read_agent_epoch().unwrap_or(u64::MAX - 1));
    let epoch = segment::mapped().map(|seg| (seg, seg.epoch.fetch_add(1, AcqRel).wrapping_add(1)));
    GENERATION.fetch_add(1, AcqRel);
    let (view, next) = some_or_return!(epoch, 0);
    for (idx, slot) in view.table.iter().enumerate() {
        if hm::claim_reset(slot) {
            view.clear(idx as i32, false);
            hm::clear(slot);
        }
    }
    if let Some(que) = ring() {
        que.prog_array_gen.fetch_add(1, AcqRel);
        for (_, rdy, _) in (0..que.capacity).filter_map(|idx| que.flags(idx)) {
            rdy.swap(0, AcqRel);
        }
    }
    next
}
pub fn with_pid_slots<T>(server: bool, read: impl FnOnce(&[AtomicI32]) -> T) -> Option<T> {
    segment::mapped().map(|hdr| read(if server { &hdr.servers } else { &hdr.clients }))
}
// Decision: open/reset /dev/shm/<name> directly via O_CREAT|O_EXCL; no /tmp lock files.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
pub unsafe fn open_server_shm(pid: i32, external_btf: bool) -> Result<bool, i32> {
    unsafe { initialize_global_shm(3, external_btf)? }; // SHM_CREATE_OR_OPEN
    let mut hdr = segment::mapped().ok_or(INVALID)?;
    let reset = hdr.created || hdr.idle();
    if reset && !hdr.created && hdr.managed.load(Acquire) {
        let ok = with_shm_name(|nm| path(&mut [0; 265], nm).is_ok_and(|pt| hdr.unlink_if_same(pt)));
        return_if!(!ok, Err(-EBUSY as i32));
        unsafe { initialize_global_shm(4, external_btf)? }; // SHM_CREATE_ONLY
        hdr = segment::mapped().ok_or(INVALID)?;
    }
    return_if!(!add_pid(&hdr.servers, pid), Err(-ENOSPC as i32));
    hdr.created.then(|| hdr.managed.store(true, Release));
    Ok(reset)
}
#[allow(unsafe_code)]
pub unsafe fn open_shm() -> Result<Name, i32> {
    unsafe { initialize_global_shm(1, false)? };
    let hdr = segment::mapped().ok_or(INVALID)?;
    Ok(hdr.config().logger_output_path.as_ptr())
}
#[allow(unsafe_code)]
pub unsafe fn detach_global_shm() -> bool {
    // Keep the mapping alive until an in-flight drain has finished copying.
    return_if!(!bind_log_ring(false), false);
    if INITIALIZED.swap(false, AcqRel) {
        _ = crate::map::dispatch::backend(true).map(|dev| dev.before_unmap());
        unsafe { segment::SESSION.close() };
    }
    MODE_BIAS.store(2, Release);
    true
}
// Per-thread synthetic task_struct and signal_struct buffers indexed by ThreadSlot.
#[repr(C)]
pub(crate) struct TaskBuf(pub(crate) TaskStruct, pub(crate) SignalStruct);
pub(crate) static TASK_BUFS: [Bss<MaybeUninit<TaskBuf>>; MAX_THREADS] =
    [const { Bss::new(MaybeUninit::zeroed()) }; MAX_THREADS];
#[cfg(target_os = "linux")]
pub(crate) fn in_task_buf(src: usize, len: usize) -> bool {
    let slot = some_or_return!(slot_index().and_then(|idx| TASK_BUFS.get(idx)), false);
    let base = slot.0.get() as usize;
    let sig = base + core::mem::offset_of!(TaskBuf, 1);
    let has = |lo, sz| src >= lo && src.checked_add(len).is_some_and(|hi| hi <= lo + sz);
    has(base, size_of::<TaskStruct>()) || has(sig, size_of::<SignalStruct>())
}
#[allow(unsafe_code)]
pub fn current_task() -> u64 {
    return_if!(!SUPPORTED || runtime_config().external_btf, 0);
    let buf = some_or_return!(slot_index().and_then(|idx| TASK_BUFS.get(idx)), 0);
    let id = crate::identity();
    let sample = crate::thread_state()
        .and_then(|state| state.with_sample(|ev| (ev.fsbase, ev.task_flags, ev.nr_threads)));
    let (base, flags, threads) = sample.unwrap_or_else(|| (tp(), 0, 0));
    // The active callback owns both the task bytes and the optional sample.
    let TaskBuf(task, signal) = unsafe { &mut *buf.0.get().cast::<TaskBuf>() };
    signal.nr_threads = threads;
    (task.pid, task.tgid, task.flags) = (id as u32, (id >> 32) as u32, flags);
    (task.thread.fsbase, task.thread.uw.tp_value) = (base, base);
    (task.stack, task.group_leader) = (ZERO_STACK.as_ptr() as usize, from_mut(task) as usize);
    task.signal = usize::from(threads != 0) * (from_ref(signal) as usize);
    let mut name = [0 as c_char; 16];
    crate::comm_slice(&mut name);
    for (dst, src) in task.comm.iter_mut().zip(name) {
        *dst = src as u8;
    }
    task.group_leader as u64
}
