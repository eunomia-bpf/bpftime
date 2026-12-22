// SPDX-License-Identifier: MIT
use super::helpers::{local, tls, with_task};
use crate::ffi::{bpftime_config, identity};
use core::cell::Cell;
use core::sync::atomic::{compiler_fence, fence, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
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

// Keep the readable stack independent of the bounded task image.
pub const SIZE: usize = 16 * 1024;
pub const STACK_SIZE: usize = 64 * 1024;
const SLOTS: usize = 4096;
const WORDS: usize = SLOTS / 64;
// Preserve aligned word reads and keep unrelated writes off the zero pages.
#[repr(align(4096))]
struct ZeroStack([u8; STACK_SIZE]);
#[cfg_attr(target_os = "linux", link_section = ".bss.zero_stack")]
static ZERO_STACK: ZeroStack = ZeroStack([0; STACK_SIZE]);
// Keep the last four u16 offsets outside the page-aligned images. Invert
// the packed layout so fresh .bss decodes to four out-of-range offsets.
static PREVIOUS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
#[repr(C, align(4096))]
struct TaskSlot {
    task_image: Cell<[u8; SIZE]>,
}
const POOL_SIZE: usize = SLOTS * size_of::<TaskSlot>();
static POOL_PTR: AtomicPtr<TaskSlot> = AtomicPtr::new(core::ptr::null_mut());

// Called at program setup, not by the preload constructor. The winning
// mapping lives for the process lifetime, including across fork (private COW).
pub(crate) fn ensure_pool() {
    return_if!(!SUPPORTED || !POOL_PTR.load(Acquire).is_null());
    #[cfg(target_os = "linux")]
    let p = unsafe {
        // mmap(PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE).
        // Use the raw ABI so e.g. RLIMIT_AS failure leaves host errno alone.
        let nr = if super::helpers::X86 { 9 } else { 222 };
        super::raw(nr, [0, POOL_SIZE, 3, 0x22 | 0x4000, usize::MAX, 0]) as *mut TaskSlot
    };
    #[cfg(target_os = "macos")]
    let p = unsafe {
        extern "C" {
            fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        }
        mmap(core::ptr::null_mut(), POOL_SIZE, 3, 0x1002, -1, 0).cast::<TaskSlot>()
    };
    return_if!(p.is_null() || p.addr() >= (-4095isize) as usize);
    if POOL_PTR
        .compare_exchange(core::ptr::null_mut(), p, Release, Relaxed)
        .is_err()
    {
        unsafe {
            super::shm::munmap(p.cast(), POOL_SIZE);
        }
    }
}
#[forbid(unsafe_code)]
impl TaskSlot {
    fn put<const N: usize>(&self, offset: usize, bytes: [u8; N]) {
        let image: &Cell<[u8]> = &self.task_image;
        if let Some(field) = image
            .as_slice_of_cells()
            .get(offset..offset.saturating_add(N))
        {
            for (dst, byte) in field.iter().zip(bytes) {
                dst.set(byte);
            }
        }
    }

    fn fill(
        &self,
        [stack, off, pid, tgid]: [usize; 4],
        stack_ptr: usize,
        base: u64,
        identity: impl FnOnce() -> u64,
    ) {
        if stack.abs_diff(off) >= 8 {
            self.put(stack, stack_ptr.to_ne_bytes());
        }
        if pid <= SIZE - 4 && tgid <= SIZE - 4 {
            let id = identity();
            self.put(pid, (id as u32).to_ne_bytes());
            self.put(tgid, ((id >> 32) as u32).to_ne_bytes());
        }
        self.put(off, base.to_ne_bytes());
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
static USED: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];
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
extern "C" fn release(value: *mut u8) {
    with_task(|task| task.store(0, Release));
    let i = value.addr().wrapping_sub(1);
    if let Some(word) = USED.get(i / 64) {
        word.fetch_and(!(1u64 << (i % 64)), Release);
    }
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
    for word in &USED {
        word.store(0, Relaxed);
    }
}

#[forbid(unsafe_code)]
fn reserve() -> Option<usize> {
    for (w, word) in USED.iter().enumerate() {
        let mut free = !word.load(Relaxed);
        while free != 0 {
            let bit = free.trailing_zeros() as usize;
            let mask = 1u64 << bit;
            if word.fetch_or(mask, Acquire) & mask == 0 {
                return Some(w * 64 + bit);
            }
            free &= !mask;
        }
    }
    None
}

#[cfg(test)]
#[forbid(unsafe_code)]
pub(crate) fn reserve_for_test(count: usize) {
    for i in 0..count {
        assert_eq!(reserve(), Some(i));
    }
}

#[cold]
fn claim(index: &AtomicUsize) -> Option<usize> {
    let key = KEY.load(Acquire);
    return_if!(key == usize::MAX, None);
    index
        .compare_exchange(0, usize::MAX, Acquire, Relaxed)
        .ok()?;
    if POOL_PTR.load(Acquire).is_null() {
        // Direct users (including standalone tests) may have no program.
        // Never retry a failed setup from a hook or signal callback.
        let callbacks = unsafe { bpftime_callback_state() };
        if unsafe { (*callbacks).depth == 0 && (*callbacks).signal_depth == 0 } {
            ensure_pool();
        }
        if POOL_PTR.load(Acquire).is_null() {
            index.store(0, Release);
            return None;
        }
    }
    let Some(i) = reserve() else {
        index.store(0, Release);
        return None;
    };
    let value = core::ptr::without_provenance_mut(i + 1);
    if unsafe { pthread_setspecific(key as Key, value) } != 0 {
        release(value);
        return None;
    }
    Some(i)
}
// One atomic snapshot of the four byte offsets shared by the server.
fn offsets() -> u64 {
    unsafe { super::load64(&raw const (*bpftime_config()).task_offsets) }
}
#[forbid(unsafe_code)]
fn decode(word: u64) -> [usize; 4] {
    [0, 16, 32, 48].map(|shift| (word >> shift) as u16 as usize)
}
#[forbid(unsafe_code)]
pub fn tp_offset() -> i64 {
    return_if!(!SUPPORTED, -1);
    decode(offsets())[1] as i64
}
#[cfg(target_os = "linux")]
#[forbid(unsafe_code)]
pub fn contains(src: usize, n: usize) -> bool {
    use crate::prog::helpers::contains;
    let pool = POOL_PTR.load(Acquire);
    !pool.is_null()
        && (contains(pool.addr(), POOL_SIZE, src, n)
            || contains(ZERO_STACK.0.as_ptr() as usize, STACK_SIZE, src, n))
}
/// # Safety
/// Keep the session mapped while reading task offsets and using the returned thread-local image.
pub unsafe fn current() -> u64 {
    return_if!(!SUPPORTED, 0);
    with_task(|index| {
        // A signal must not claim twice or interrupt a layout change with
        // another write to the same image.
        let i = match index.load(Acquire) {
            0 => some_or_return!(claim(index), 0),
            usize::MAX => return 0,
            id => {
                index.store(usize::MAX, Relaxed);
                id - 1
            }
        };
        // Keep image writes inside the guard on both the claim and reuse paths.
        compiler_fence(AcqRel);
        let image = populate(i);
        index.store(i + 1, Release);
        image
    })
}

unsafe fn populate(i: usize) -> u64 {
    let previous = some_or_return!(PREVIOUS.get(i), 0);
    let pool = POOL_PTR.load(Acquire);
    return_if!(pool.is_null(), 0);
    // PREVIOUS bounds the index. Only the reserving thread writes this slot.
    let slot = &*pool.add(i);
    let layout = offsets();
    // The server accepts wider offsets. Never point callers at a neighboring
    // image for a kernel layout we cannot represent. Standalone IDs are absent.
    let fields @ [stack, off, pid, tgid] = decode(layout);
    return_if!(
        off > SIZE - 8
            || (layout >> 32 != u32::MAX as u64
                && (stack > SIZE - 8 || pid > SIZE - 4 || tgid > SIZE - 4)),
        0
    );
    let last = !previous.load(Relaxed);
    if last != layout {
        if last != u64::MAX {
            slot.fill(decode(last), 0, 0, || 0);
        }
        // A fork must see old fields cleared before the layout changes,
        // and the new layout before any of its fields become visible.
        previous.store(!layout, Release);
        fence(Release);
    }
    let base = (*tls()).sample.as_ref().map_or_else(tp, |s| s.fsbase);
    slot.fill(fields, ZERO_STACK.0.as_ptr() as usize, base, || identity());
    slot.task_image.as_ptr() as u64
}
/// # Safety
/// Only the calling thread may access its callback state.
#[no_mangle]
pub unsafe extern "C" fn bpftime_callback_state() -> *mut Callbacks {
    &raw mut (*local()).callbacks
}
