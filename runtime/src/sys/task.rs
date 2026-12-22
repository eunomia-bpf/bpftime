// SPDX-License-Identifier: MIT
use super::helpers::{local, tls, with_task};
use crate::ffi::{bpftime_config, identity};
use core::cell::Cell;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering::*};
pub const SUPPORTED: bool = cfg!(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
));
pub fn tp() -> u64 {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64"
        )
    ))]
    unsafe {
        let p: u64;
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("mov {}, fs:[0]",out(reg)p,options(readonly,nostack));
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("mrs {}, tpidr_el0",out(reg)p,options(nomem,nostack));
        #[cfg(target_arch = "riscv64")]
        core::arch::asm!("mv {}, tp",out(reg)p,options(nomem,nostack));
        p
    }
    #[cfg(not(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64"
        )
    )))]
    {
        0
    }
}

// BTF offsets can reach the last word of the image. Exhaustion affects
// only get_current_task, never callback admission or execution.
pub const SIZE: usize = 65536;
const SLOTS: usize = u32::BITS as usize;
#[repr(C, align(64))]
struct TaskSlot {
    task_image: [Cell<u8>; SIZE],
    stack: [Cell<u8>; SIZE],
}
// Only the thread holding the reservation writes its image. A pointer
// returned to a program remains valid until that thread exits.
unsafe impl Sync for TaskSlot {}
static POOL: [TaskSlot; SLOTS] = [const {
    TaskSlot {
        task_image: [const { Cell::new(0) }; SIZE],
        stack: [const { Cell::new(0) }; SIZE],
    }
}; SLOTS];
#[forbid(unsafe_code)]
impl TaskSlot {
    fn put<const N: usize>(&self, offset: usize, bytes: [u8; N]) {
        if let Some(field) = self.task_image.get(offset..offset.saturating_add(N)) {
            for (dst, byte) in field.iter().zip(bytes) {
                dst.set(byte);
            }
        }
    }
}
// C layout in attach_callback.h. Pointers are owned by the active callback.
#[repr(C)]
pub struct Override {
    pub set: Option<unsafe extern "C" fn(*mut core::ffi::c_void, u64, u64)>,
    pub data: *mut core::ffi::c_void,
}
#[repr(C)]
pub struct Callbacks {
    pub override_cb: Override,
    pub ip: usize,
    pub depth: u32,
    pub suppressed: bool,
    pub generation: u64,
    pub signal: *mut core::ffi::c_void,
    pub signal_depth: u32,
    pub cpu_context: *const u64,
    pub next_callback: *mut core::ffi::c_void,
}
// One bit per slot. A full pool needs only a load, even on repeated misses.
static USED: AtomicU32 = AtomicU32::new(0);
#[cfg(target_os = "macos")]
type Key = usize;
#[cfg(target_os = "linux")]
type Key = u32;
static KEY: AtomicUsize = AtomicUsize::new(usize::MAX);
extern "C" {
    fn pthread_key_delete(key: Key) -> i32;
    fn pthread_key_create(key: *mut Key, release: extern "C" fn(*mut u8)) -> i32;
    fn pthread_setspecific(key: Key, p: *mut u8) -> i32;
}
#[forbid(unsafe_code)]
extern "C" fn release(bit: *mut u8) {
    with_task(|task| task.store(0, Release));
    USED.fetch_and(!(bit.addr() as u32), Release);
}
// Register at startup while the destructor is guaranteed to outlive all users.
pub unsafe fn init() {
    let mut key = 0;
    return_if!(!SUPPORTED || pthread_key_create(&mut key, release) != 0);
    // Higher glibc keys may allocate a second-level block.
    if cfg!(target_env = "gnu") && key >= 32 {
        pthread_key_delete(key);
    } else {
        #[cfg(target_os = "linux")]
        let key = key as usize;
        KEY.store(key, Release)
    }
}
// Only the single surviving thread may reset the entire pool.
pub unsafe fn after_fork() {
    let key = KEY.load(Acquire);
    if key != usize::MAX {
        pthread_setspecific(key as Key, core::ptr::null_mut());
    }
    tls().write_bytes(0, 1);
    with_task(|task| task.store(0, Release));
    USED.store(0, Relaxed);
}

#[cold]
fn claim(index: &AtomicUsize) -> Option<&'static TaskSlot> {
    let mut free = !USED.load(Relaxed);
    let key = KEY.load(Acquire);
    return_if!(free == 0 || key == usize::MAX, None);
    // A signal interrupting initialization must not publish a second slot.
    index
        .compare_exchange(0, usize::MAX, Acquire, Relaxed)
        .ok()?;
    while free != 0 {
        let i = free.trailing_zeros() as usize;
        let Some(slot) = POOL.get(i) else { break };
        let bit = 1u32 << i;
        free &= !bit;
        if USED.fetch_or(bit, Acquire) & bit != 0 {
            continue;
        }
        // The destructor needs only the reserved bit, never an allocated record.
        let value = core::ptr::without_provenance_mut(bit as usize);
        if unsafe { pthread_setspecific(key as Key, value) } != 0 {
            USED.fetch_and(!bit, Release);
            break;
        }
        for byte in slot.task_image.iter().chain(&slot.stack) {
            byte.set(0);
        }
        index.store(i + 1, Release);
        return Some(slot);
    }
    index.store(0, Release);
    None
}
// One atomic snapshot of the four byte offsets shared by the server.
fn offsets() -> [usize; 4] {
    decode(unsafe { super::load64(&raw const (*bpftime_config()).task_offsets) })
}
#[forbid(unsafe_code)]
fn decode(word: u64) -> [usize; 4] {
    [0, 16, 32, 48].map(|shift| (word >> shift) as u16 as usize)
}
#[forbid(unsafe_code)]
pub fn tp_offset() -> i64 {
    return_if!(!SUPPORTED, -1);
    offsets()[1] as i64
}
#[cfg(target_os = "linux")]
#[forbid(unsafe_code)]
pub fn contains(src: usize, n: usize) -> bool {
    crate::prog::helpers::contains(POOL.as_ptr() as usize, size_of_val(&POOL), src, n)
}
/// # Safety
/// Keep the session mapped while reading task offsets and using the returned thread-local image.
pub unsafe fn current() -> u64 {
    return_if!(!SUPPORTED, 0);
    let slot = with_task(|index| {
        POOL.get(index.load(Acquire).wrapping_sub(1))
            .or_else(|| claim(index))
    });
    let slot = some_or_return!(slot, 0);
    let [stack, off, pid, tgid] = offsets();
    if stack.abs_diff(off) >= 8 {
        slot.put(stack, (slot.stack.as_ptr() as usize).to_ne_bytes());
    }
    if pid <= SIZE - 4 && tgid <= SIZE - 4 {
        let id = identity();
        slot.put(pid, (id as u32).to_ne_bytes());
        slot.put(tgid, ((id >> 32) as u32).to_ne_bytes());
    }
    let base = (*tls()).sample.as_ref().map_or_else(tp, |s| s.fsbase);
    slot.put(off, base.to_ne_bytes());
    slot.task_image.as_ptr() as u64
}
/// # Safety
/// Only the calling thread may access its callback state.
#[no_mangle]
pub unsafe extern "C" fn bpftime_callback_state() -> *mut Callbacks {
    &raw mut (*local()).callbacks
}
