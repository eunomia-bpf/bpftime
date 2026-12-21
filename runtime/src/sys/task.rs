// SPDX-License-Identifier: MIT
use super::helpers::local;
use crate::ffi::{agent_config, identity};
use core::ptr::null_mut;
use core::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
pub const SUPPORTED: bool = cfg!(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
));
pub unsafe fn tp() -> u64 {
    let p: u64;
    #[cfg(target_arch = "x86_64")]
    core::arch::asm!("mov {}, fs:[0]",out(reg)p,options(readonly,nostack));
    #[cfg(target_arch = "aarch64")]
    core::arch::asm!("mrs {}, tpidr_el0",out(reg)p,options(nomem,nostack));
    #[cfg(target_arch = "riscv64")]
    core::arch::asm!("mv {}, tp",out(reg)p,options(nomem,nostack));
    p
}

// BTF offsets can reach the last word of the image. Exhaustion affects
// only get_current_task, never callback admission or execution.
pub const SIZE: usize = 65536;
pub const TASK: usize = 0xffff_c0de_0000_0000;
pub const STACK: usize = TASK + SIZE;
const SLOTS: usize = 32;
#[repr(align(64))]
struct Images([[u8; SIZE]; SLOTS]);
static mut POOL: Images = Images([[0; SIZE]; SLOTS]);
// C layout in attach_callback.h. Pointers are owned by the active callback.
#[repr(C)]
pub struct Callbacks {
    pub function: Option<unsafe extern "C" fn(*mut (), u64, u64)>,
    pub context: *mut (),
    pub ip: usize,
    pub depth: u32,
    pub suppressed: bool,
    pub generation: u64,
    pub signal: *mut (),
    pub signal_depth: u32,
    pub cpu_context: *mut (),
    pub next_callback: *mut (),
}
static USED: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];
#[cfg(target_os = "macos")]
type Key = usize;
#[cfg(target_os = "linux")]
type Key = u32;
static KEY: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(usize::MAX);
extern "C" {
    fn pthread_key_delete(key: Key) -> i32;
    fn pthread_key_create(key: *mut Key, release: unsafe extern "C" fn(*mut u8)) -> i32;
    fn pthread_setspecific(key: Key, p: *mut u8) -> i32;
}
unsafe extern "C" fn release(raw: *mut u8) {
    (*local()).task.store(null_mut(), Release);
    let i = raw.offset_from((&raw mut POOL.0).cast()) as usize / SIZE;
    USED.get_unchecked(i).store(false, Release)
}
pub unsafe fn init() {
    let mut key = 0;
    if SUPPORTED && pthread_key_create(&mut key, release) == 0 {
        // Higher glibc keys may allocate a second-level block.
        if cfg!(target_env = "gnu") && key >= 32 {
            pthread_key_delete(key);
        } else {
            #[cfg(target_os = "linux")]
            let key = key as usize;
            KEY.store(key, Release)
        }
    }
}
pub unsafe fn after_fork() {
    let key = KEY.load(Acquire);
    let t = local();
    if key != usize::MAX && !(*t).task.load(Acquire).is_null() {
        pthread_setspecific(key as Key, null_mut());
    }
    (&raw mut (*t).helper).write_bytes(0, 1);
    (*t).task.store(null_mut(), Release);
    let _ = LAYOUT.compare_exchange(1, 0, Relaxed, Relaxed);
    for used in &USED {
        used.store(false, Relaxed)
    }
}
#[cold]
unsafe fn claim(slot: &AtomicPtr<u8>) -> *mut u8 {
    let key = KEY.load(Acquire);
    return_if!(key == usize::MAX, null_mut());
    for (i, used) in USED.iter().enumerate() {
        if used.load(Relaxed) || used.swap(true, Acquire) {
            continue;
        }
        let p = (&raw mut POOL.0).cast::<u8>().add(i * SIZE);
        p.write_bytes(0, SIZE);
        // A signal may already have installed a slot while we were claiming.
        if let Err(old) = slot.compare_exchange(null_mut(), p, Release, Acquire) {
            used.store(false, Release);
            return old;
        }
        return_if!(pthread_setspecific(key as Key, p) == 0, p);
        release(p);
        break;
    }
    slot.load(Acquire)
}
// Resolve optional BTF at registration, never inside the task helper.
// Unregistered and racing callers see the conservative layout.
// Four 16-bit offsets. The stack field reserves 0 and 1 for cold/busy.
const DEFAULT_STACK_OFFSET: usize = 4096;
static LAYOUT: AtomicU64 = AtomicU64::new(0);
pub fn prepare() {
    if SUPPORTED && LAYOUT.compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
        let (mut stack, mut tp, mut pid, mut tgid) = (-1, -1, -1, -1);
        unsafe {
            crate::ffi::kernel_layout(&mut stack, &mut tp, &mut pid, &mut tgid);
        }
        let field = |v: i64| u16::try_from(v).map_or(0, |n| n.saturating_add(1) as u64);
        let stack = if (0..=SIZE as i64 - 8).contains(&stack) {
            stack as u64
        } else {
            DEFAULT_STACK_OFFSET as u64
        };
        LAYOUT.store(
            (field(tgid) << 48) | (field(pid) << 32) | (field(tp) << 16) | (stack + 2),
            Release,
        );
    }
}
fn stack_offset(layout: u64) -> usize {
    ((layout & 65535) as usize)
        .checked_sub(2)
        .unwrap_or(DEFAULT_STACK_OFFSET)
}
fn offset(layout: u64) -> i64 {
    let cfg = unsafe { &*agent_config() };
    match (layout >> 16) & 65535 {
        _ if !SUPPORTED => -1,
        _ if cfg.has_system_analysis_tpbase_offset
            && cfg.system_analysis_tpbase_offset <= SIZE as u64 - 8 =>
        {
            cfg.system_analysis_tpbase_offset as i64
        }
        0 if cfg!(target_arch = "x86_64") => 0x14d0,
        0 => 0x8c0,
        n => n as i64 - 1,
    }
}
pub fn tp_offset() -> i64 {
    offset(LAYOUT.load(Acquire))
}
#[cfg(target_os = "linux")]
pub unsafe fn contains(src: usize, n: usize) -> bool {
    let p = (*local()).task.load(Acquire);
    !p.is_null() && crate::prog::helpers::contains(p as usize, SIZE, src, n)
}
pub unsafe fn current() -> u64 {
    return_if!(!SUPPORTED, 0);
    let t = local();
    let slot = &(*t).task;
    let mut p = slot.load(Acquire);
    if p.is_null() {
        p = claim(slot);
        return_if!(p.is_null(), 0);
    }
    let layout = LAYOUT.load(Acquire);
    let off = offset(layout) as usize;
    let stack = stack_offset(layout);
    if stack.abs_diff(off) >= 8 {
        p.add(stack).cast::<usize>().write_unaligned(STACK);
    }
    let fields = layout >> 32;
    if fields != 0 {
        let id = identity();
        for (pos, v) in [(fields & 65535, id), (fields >> 16, id >> 32)] {
            if (1..=65533).contains(&pos) {
                p.add(pos as usize - 1)
                    .cast::<u32>()
                    .write_unaligned(v as u32)
            }
        }
    }
    if off <= SIZE - 8 {
        p.add(off).cast::<u64>().write_unaligned(
            (*t).helper
                .sample
                .as_ref()
                .map_or_else(|| tp(), |s| s.fsbase),
        );
    }
    p as u64
}
#[no_mangle]
pub(crate) unsafe extern "C" fn bpftime_callback_state() -> *mut Callbacks {
    &raw mut (*local()).callbacks
}
