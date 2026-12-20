/* SPDX-License-Identifier: MIT */
//! Flat ctrl/state mappings. Cross-process memory is accessed only by
//! field/slot atomics, never through slices or `&mut` aliases.
use super::shm_region::{self, host_errno};
use core::ptr;
use core::sync::atomic::{fence, AtomicI32, AtomicU32, AtomicU64, Ordering};
const MAGIC: u32 = 0x4250_4654;
const STATE_MAGIC: u32 = 0x5354_4154;
const VERSION: u32 = 2;
const EINVAL: i32 = -22;
const ENOSPC: i32 = -28;
const ENOTSUPP: i32 = -93;
const NAME_WORDS: usize = CTRL_NAME_LEN / 8;
pub const CTRL_NAME_LEN: usize = 64;
pub const MAX_HANDLER_SLOTS: usize = 6144;
pub const AGENT_PID_CAP: usize = 4096;
pub const SERVER_PID_CAP: usize = 64;
pub const VCPU_LOCKS_RESERVED: usize = 131072;
pub const KIND_UNUSED: u32 = 0;
#[cfg(test)] pub const KIND_MAP: u32 = 1;
#[repr(C)] struct Header { magic: AtomicU32, version: AtomicU32 }
#[repr(C)] struct CtrlSlot { seq: AtomicU64, kind: AtomicU32, name: [AtomicU64; NAME_WORDS] }
#[repr(C)] struct CtrlSegment { header: Header, slots: AtomicU32, stride: AtomicU32, reserved: u64, entries: [CtrlSlot; MAX_HANDLER_SLOTS] }
#[repr(C)] struct StateSegment { header: Header, vcpu_ready: AtomicU32, epoch: AtomicU64, agent_pids: [AtomicI32; AGENT_PID_CAP], server_pids: [AtomicI32; SERVER_PID_CAP], vcpu_locks: [u8; VCPU_LOCKS_RESERVED] }
pub(crate) type PidCallback = Option<extern "C" fn(i32, *mut u8)>;
macro_rules! field { ($p:expr, $f:ident) => { &*ptr::addr_of!((*$p).$f) } }
unsafe fn slot(base: *const u8, i: u32) -> *const CtrlSlot { ptr::addr_of!((*base.cast::<CtrlSegment>()).entries).cast::<CtrlSlot>().add(i as usize) }
unsafe fn pid(base: *mut i32, i: usize) -> &'static AtomicI32 { &*base.add(i).cast::<AtomicI32>() }
unsafe fn name_word(s: *const CtrlSlot, i: usize) -> &'static AtomicU64 { &*ptr::addr_of!((*s).name).cast::<AtomicU64>().add(i) }
pub(crate) extern "C" fn bpftime_rs_ctrl_size() -> usize { size_of::<CtrlSegment>() }
pub(crate) extern "C" fn bpftime_rs_state_size() -> usize { size_of::<StateSegment>() }
unsafe fn init(base: *mut u8, magic: u32) -> i32 { if base.is_null() { return EINVAL; } let h = base.cast::<Header>(); field!(h, magic).store(magic, Ordering::Relaxed); field!(h, version).store(VERSION, Ordering::Release); 0 }
unsafe fn check(base: *const u8, magic: u32) -> i32 {
    if base.is_null() { return EINVAL; } let h = base.cast::<Header>();
    for _ in 0..1_000_000 { if field!(h, magic).load(Ordering::Acquire) == magic && field!(h, version).load(Ordering::Acquire) == VERSION { return 0; } core::hint::spin_loop(); }
    ENOTSUPP
}
pub(crate) unsafe extern "C" fn bpftime_rs_ctrl_init(base: *mut u8) -> i32 {
    let rc = init(base, MAGIC);
    if rc == 0 { field!(base.cast::<CtrlSegment>(), slots).store(MAX_HANDLER_SLOTS as u32, Ordering::Relaxed); field!(base.cast::<CtrlSegment>(), stride).store(size_of::<CtrlSlot>() as u32, Ordering::Relaxed); }
    rc
}
pub(crate) unsafe extern "C" fn bpftime_rs_state_init(base: *mut u8) -> i32 { init(base, STATE_MAGIC) }
unsafe fn open_one(name: *const u8, size: usize, mode: i32, writable: bool,
    init: unsafe extern "C" fn(*mut u8) -> i32, magic: u32,
) -> Result<*mut u8, i32> {
    let mut created = mode >= 2;
    let p = match if created { Err(-2) } else { shm_region::map(name, size, writable) } {
        Ok(p) => p, Err(-2) if mode != 0 => { created = true; match shm_region::create(name, size) {
            Ok(p) => p,
            Err(-17) if mode == 1 => { let p = shm_region::map(name, size, writable)?; let rc = check(p, magic); if rc == 0 { return Ok(p); } shm_region::unmap(p, size); return Err(rc); }
            Err(rc) => return Err(rc),
        } }, Err(rc) => return Err(rc),
    };
    let rc = if created { init(p) } else { check(p, magic) };
    if rc == 0 { Ok(p) } else { shm_region::unmap(p, size); Err(rc) }
}
/// mode 0: agent RO ctrl/RW state; 1: open-or-create RW; 2: recreate after winning Boost create.
pub(crate) unsafe extern "C" fn bpftime_rs_flat_attach(prefix: *const u8, mode: i32, ctrl_out: *mut *mut u8, state_out: *mut *mut u8) -> i32 {
    let mut cn = [0u8; 32]; let mut sn = [0u8; 32];
    let mut rc = shm_region::make_name(cn.as_mut_ptr(), prefix, b'c');
    if rc < 0 { return rc; }
    rc = shm_region::make_name(sn.as_mut_ptr(), prefix, b's');
    if rc < 0 { return rc; }
    if mode == 2 { shm_region::unlink(cn.as_ptr()); shm_region::unlink(sn.as_ptr()); }
    let cs = bpftime_rs_ctrl_size(); let ss = bpftime_rs_state_size();
    let ctrl = match open_one(cn.as_ptr(), cs, mode, mode != 0, bpftime_rs_ctrl_init, MAGIC) { Ok(p) => p, Err(rc) => return rc };
    let state = match open_one(sn.as_ptr(), ss, mode, true, bpftime_rs_state_init, STATE_MAGIC) {
        Ok(p) => p, Err(rc) => { shm_region::unmap(ctrl, cs); return rc; }
    };
    *ctrl_out = ctrl; *state_out = state; 0
}
pub(crate) unsafe extern "C" fn bpftime_rs_flat_detach(ctrl: *mut u8, state: *mut u8) {
    shm_region::unmap(ctrl, bpftime_rs_ctrl_size()); shm_region::unmap(state, bpftime_rs_state_size());
}
pub(crate) unsafe extern "C" fn bpftime_rs_flat_unlink(prefix: *const u8) {
    let mut n = [0u8; 32];
    for tag in [b'c', b's'] { if shm_region::make_name(n.as_mut_ptr(), prefix, tag) >= 0 { shm_region::unlink(n.as_ptr()); } }
}
pub(crate) unsafe extern "C" fn bpftime_rs_vcpu_ptr(s: *mut u8) -> *mut u8 { if s.is_null() { ptr::null_mut() } else { ptr::addr_of_mut!((*s.cast::<StateSegment>()).vcpu_locks).cast() } }
pub(crate) unsafe extern "C" fn bpftime_rs_vcpu_mark_ready(s: *mut u8) { if !s.is_null() { field!(s.cast::<StateSegment>(), vcpu_ready).store(1, Ordering::Release); } }
pub(crate) unsafe extern "C" fn bpftime_rs_vcpu_ready(s: *const u8) -> i32 { if s.is_null() { 0 } else { field!(s.cast::<StateSegment>(), vcpu_ready).load(Ordering::Acquire) as i32 } }
pub(crate) unsafe extern "C" fn bpftime_rs_epoch_bump(s: *mut u8) -> u64 { if s.is_null() { 0 } else { field!(s.cast::<StateSegment>(), epoch).fetch_add(1, Ordering::AcqRel) + 1 } }
pub(crate) unsafe extern "C" fn bpftime_rs_epoch_read(s: *const u8) -> u64 { if s.is_null() { u64::MAX - 1 } else { field!(s.cast::<StateSegment>(), epoch).load(Ordering::Acquire) } }
unsafe fn publish(s: *const CtrlSlot, kind: u32, name: *const u8) {
    let old = field!(s, seq).load(Ordering::Relaxed);
    field!(s, seq).store(old | 1, Ordering::Relaxed);
    fence(Ordering::Release);
    let mut local = [0u8; CTRL_NAME_LEN];
    if !name.is_null() {
        let mut n = 0;
        while n < CTRL_NAME_LEN - 1 && *name.add(n) != 0 { n += 1; }
        ptr::copy_nonoverlapping(name, local.as_mut_ptr(), n);
    }
    field!(s, kind).store(kind, Ordering::Relaxed);
    for j in 0..NAME_WORDS { name_word(s, j).store(local.as_ptr().add(j * 8).cast::<u64>().read_unaligned(), Ordering::Relaxed); }
    fence(Ordering::Release);
    field!(s, seq).store((old | 1).wrapping_add(1), Ordering::Release);
}
pub(crate) unsafe extern "C" fn bpftime_rs_ctrl_slot_set(base: *mut u8, i: u32, kind: u32, name: *const u8) -> i32 {
    if base.is_null() || i as usize >= MAX_HANDLER_SLOTS { return if base.is_null() { 0 } else { ENOSPC }; }
    if kind == KIND_UNUSED || kind > 4 { return EINVAL; }
    publish(slot(base, i), kind, name); 0
}
/// Bounded coherent snapshot; an interrupted publication fails open as unused.
pub(crate) unsafe extern "C" fn bpftime_rs_ctrl_read(base: *const u8, i: u32, out: *mut u8) -> u32 {
    if base.is_null() || i as usize >= MAX_HANDLER_SLOTS { return KIND_UNUSED; }
    let s = slot(base, i);
    for _ in 0..8 {
        let first = field!(s, seq).load(Ordering::Acquire);
        if first & 1 != 0 { core::hint::spin_loop(); continue; }
        let kind = field!(s, kind).load(Ordering::Relaxed);
        if !out.is_null() {
            for j in 0..NAME_WORDS { out.add(j * 8).cast::<u64>().write_unaligned(name_word(s, j).load(Ordering::Relaxed)); }
        }
        fence(Ordering::Acquire);
        if first == field!(s, seq).load(Ordering::Acquire) { return kind; }
    }
    if !out.is_null() { ptr::write_bytes(out, 0, CTRL_NAME_LEN); }
    KIND_UNUSED
}
extern "C" { fn kill(pid: i32, sig: i32) -> i32; }
unsafe fn pid_table(s: *mut u8, server: i32) -> (*mut i32, usize) {
    if s.is_null() { return (ptr::null_mut(), 0); }
    let state = s.cast::<StateSegment>();
    if server == 0 { (ptr::addr_of_mut!((*state).agent_pids).cast(), AGENT_PID_CAP) } else { (ptr::addr_of_mut!((*state).server_pids).cast(), SERVER_PID_CAP) }
}
unsafe fn reclaim(base: *mut i32, cap: usize) -> i32 {
    let mut count = 0;
    for i in 0..cap {
        let p = pid(base, i); let value = p.load(Ordering::Acquire);
        // EPERM means the process exists but belongs to another user.
        if value == 0 || (value > 0 && (kill(value, 0) == 0 || host_errno() == 1)) { continue; }
        if p.compare_exchange(value, 0, Ordering::AcqRel, Ordering::Acquire).is_ok() { count += 1; }
    }
    count
}
pub(crate) unsafe extern "C" fn bpftime_rs_pid_add(s: *mut u8, server: i32, value: i32) -> i32 {
    let (base, cap) = pid_table(s, server);
    if base.is_null() || value <= 0 { return if base.is_null() { 1 } else { 0 }; }
    loop {
        let mut empty = None;
        for i in 0..cap {
            match pid(base, i).load(Ordering::Acquire) {
                v if v == value => return 1,
                0 if empty.is_none() => empty = Some(i),
                _ => {}
            }
        }
        let Some(i) = empty else { if reclaim(base, cap) == 0 { return 0; } continue; };
        if pid(base, i).compare_exchange(0, value, Ordering::AcqRel, Ordering::Acquire).is_ok() { return 1; }
    }
}
pub(crate) unsafe extern "C" fn bpftime_rs_pid_remove(s: *mut u8, server: i32, value: i32) -> i32 {
    let (base, cap) = pid_table(s, server);
    if base.is_null() || value <= 0 { return 1; }
    let mut removed = 0;
    for i in 0..cap {
        let mut current = pid(base, i).load(Ordering::Acquire);
        while current == value {
            match pid(base, i).compare_exchange_weak(current, 0, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => { removed = 1; break; } Err(v) => current = v,
            }
        }
    }
    removed
}
pub(crate) unsafe extern "C" fn bpftime_rs_pid_iterate(s: *const u8, server: i32, cb: PidCallback, ctx: *mut u8) -> i32 {
    let (base, cap) = pid_table(s.cast_mut(), server);
    let Some(f) = cb else { return 1 };
    if base.is_null() { return 1; }
    for i in 0..cap { let value = pid(base, i).load(Ordering::Acquire); if value != 0 { f(value, ctx); } }
    1
}
#[cfg(test)] mod tests {
    use super::*; extern crate std; fn memory(size: usize) -> std::vec::Vec<u64> { std::vec![0; (size + 7) / 8] }
    #[test] fn pid_set_and_ctrl_seqlock_stay_coherent() { unsafe {
        let mut state = memory(bpftime_rs_state_size()); let s = state.as_mut_ptr().cast::<u8>();
        assert_eq!(bpftime_rs_state_init(s), 0);
        assert_eq!(bpftime_rs_pid_add(s, 0, 11), 1); assert_eq!(bpftime_rs_pid_add(s, 0, 11), 1);
        assert_eq!(bpftime_rs_pid_remove(s, 0, 11), 1); assert_eq!(bpftime_rs_pid_remove(s, 0, 11), 0);
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let dead = child.id() as i32; child.wait().unwrap();
        assert_eq!(bpftime_rs_pid_add(s, 0, dead), 1); assert_eq!(reclaim(pid_table(s, 0).0, AGENT_PID_CAP), 1);
        let addr = s as usize; std::thread::scope(|scope| for t in 0..4 { scope.spawn(move || for r in 0..100 {
            let p = addr as *mut u8; let pid = t * 100 + r + 1;
            assert_eq!(bpftime_rs_pid_add(p, 0, pid), 1);
            assert_eq!(bpftime_rs_pid_remove(p, 0, pid), 1);
        }); });
        let (base, cap) = pid_table(s, 0); assert!((0..cap).all(|i| pid(base, i).load(Ordering::Acquire) == 0));
        let mut ctrl = memory(bpftime_rs_ctrl_size()); assert_eq!(bpftime_rs_ctrl_init(ctrl.as_mut_ptr().cast()), 0);
        let mut names = [[0u8; CTRL_NAME_LEN]; 2];
        for (i, byte) in [b'm', b'a'].into_iter().enumerate() { names[i].fill(byte); names[i][CTRL_NAME_LEN - 1] = 0; }
        assert_eq!(bpftime_rs_ctrl_slot_set(ctrl.as_mut_ptr().cast(), 3, KIND_MAP, names[0].as_ptr()), 0);
        let cp = ctrl.as_mut_ptr().cast::<u8>() as usize; let ok = core::sync::atomic::AtomicBool::new(true);
        std::thread::scope(|scope| {
            for _ in 0..4 { scope.spawn(|| {
                let cp = cp as *const u8; let mut out = [0u8; CTRL_NAME_LEN];
                for _ in 0..1000 {
                    let kind = bpftime_rs_ctrl_read(cp, 3, out.as_mut_ptr());
                    if kind != KIND_UNUSED && (kind != KIND_MAP || (out != names[0] && out != names[1])) { ok.store(false, Ordering::Relaxed); }
                }
            }); }
            for i in 0..2000 { bpftime_rs_ctrl_slot_set(cp as *mut u8, 3, KIND_MAP, names[i & 1].as_ptr()); }
        });
        assert!(ok.load(Ordering::Relaxed));
    } }
}
