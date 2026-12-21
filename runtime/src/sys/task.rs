// SPDX-License-Identifier: MIT
use super::helpers::tls;
use crate::ffi::{agent_config, identity};
use core::ptr::null_mut;
use core::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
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

// Keep the 64 KiB task out of initial-exec TLS. The key only returns a
// claimed slot on thread exit. Exhaustion is a helper miss, never a wait.
pub const SIZE: usize = 65536;
const SLOTS: usize = 32;
#[repr(align(64))]
struct Pool([[u8; SIZE]; SLOTS]);
static mut POOL: Pool = Pool([[0; SIZE]; SLOTS]);
static USED: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];
static KEY: AtomicU32 = AtomicU32::new(u32::MAX);
extern "C" {
    fn pthread_key_delete(key: u32) -> i32;
    fn pthread_key_create(key: *mut u32, release: extern "C" fn(*mut u8)) -> i32;
    fn pthread_setspecific(key: u32, p: *mut u8) -> i32;
}
extern "C" fn release(p: *mut u8) {
    unsafe {
        (*tls()).task = null_mut();
    }
    if let Some(used) = USED.get((p as usize).wrapping_sub(1)) {
        used.store(false, Release)
    }
}
pub unsafe fn init() {
    let mut key = 0;
    if SUPPORTED && pthread_key_create(&mut key, release) == 0 {
        // Higher glibc keys can allocate a second-level block on first use.
        if !cfg!(target_env = "gnu") || key < 32 {
            KEY.store(key, Release)
        } else {
            pthread_key_delete(key);
        }
    }
}
pub unsafe fn after_fork() {
    let key = KEY.load(Acquire);
    if key != u32::MAX && !(*tls()).task.is_null() {
        pthread_setspecific(key, null_mut());
    }
    let _ = LAYOUT.compare_exchange(1, 0, Relaxed, Relaxed);
    for used in &USED {
        used.store(false, Relaxed)
    }
}
unsafe fn claim() -> *mut u8 {
    let key = KEY.load(Acquire);
    if key != u32::MAX {
        for (i, used) in USED.iter().enumerate() {
            if used.load(Relaxed) || used.swap(true, Acquire) {
                continue;
            }
            if pthread_setspecific(key, (i + 1) as *mut u8) != 0 {
                used.store(false, Release);
                break;
            }
            let p = (&raw mut POOL.0).cast::<u8>().add(i * SIZE);
            p.write_bytes(0, SIZE);
            return p;
        }
    }
    null_mut()
}
// Resolve optional BTF at registration, never inside the task helper.
// Unregistered and racing callers see the conservative layout.
static LAYOUT: AtomicU64 = AtomicU64::new(0);
pub fn prepare() {
    if SUPPORTED && LAYOUT.compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
        let (mut size, mut tp, mut pid, mut tgid) = (SIZE, -1, -1, -1);
        unsafe {
            crate::ffi::kernel_layout(&mut size, &mut tp, &mut pid, &mut tgid);
        }
        let field = |v: i64| u16::try_from(v).map_or(0, |n| n.saturating_add(1) as u64);
        LAYOUT.store(
            (field(tgid) << 48) | (field(pid) << 32) | (field(tp) << 16) | 2,
            Release,
        );
    }
}
pub fn offset() -> i64 {
    match (LAYOUT.load(Acquire) >> 16) & 65535 {
        _ if !SUPPORTED => -1,
        0 if cfg!(target_arch = "x86_64") => 0x14d0,
        0 => 0x8c0,
        n => n as i64 - 1,
    }
}
pub unsafe fn current() -> u64 {
    if !SUPPORTED {
        return 0;
    }
    let t = tls();
    if (*t).task.is_null() {
        let p = claim();
        if p.is_null() {
            return 0;
        }
        (*t).task = p;
    }
    let p = (*t).task;
    let cfg = &*agent_config();
    let off = if cfg.has_system_analysis_tpbase_offset
        && cfg.system_analysis_tpbase_offset <= SIZE as u64 - 8
    {
        cfg.system_analysis_tpbase_offset as usize
    } else {
        offset() as usize
    };
    let fields = LAYOUT.load(Acquire) >> 32;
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
        p.add(off)
            .cast::<u64>()
            .write_unaligned((*t).sample.as_ref().map_or_else(|| tp(), |s| s.fsbase));
    }
    p as u64
}
