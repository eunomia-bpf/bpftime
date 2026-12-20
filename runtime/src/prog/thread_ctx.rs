/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Fixed per-thread storage. The 128-byte header is followed by a 64 KiB task
//! region and cold execution state. The 4,096-slot array lives in demand-paged
//! `.bss`; untouched pages cost no resident memory. Released slots are zeroed
//! and recycled through an ABA-tagged atomic freelist. Exhaustion and binding
//! failure return null so callers can fail open.

use core::ffi::c_void;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub(crate) const TASK_STORAGE_SIZE: usize = 65_536;
const SLOT_COUNT: u32 = 4096;
const SENTINEL: *mut BpfThreadCtx = 1usize as *mut BpfThreadCtx;
const ACTIVE: u8 = 1;
const RELEASED: u8 = 2;

#[repr(C)]
#[repr(align(64))]
pub struct BpfThreadCtx {
    pub(crate) next_free: AtomicU32,
    pub(crate) state: u8,
    pub(crate) flags: u8,
    header_pad0: [u8; 2],
    pub(crate) bpf_cookie: u64,
    pub(crate) tail_call_ret: u64,
    pub(crate) prng_state: u64,
    pub(crate) cached_host_identity: u64,
    pub(crate) cached_tid: i64,
    pub(crate) tail_call_depth: u32,
    header_pad: [u8; 76],
    pub(crate) task: [u8; 65_536],
    pub(crate) exec_ctx_ptr: *const u8,
    pub(crate) exec_ctx_size: usize,
}

#[repr(C)]
pub struct TaskStruct {
    pid: i32,
    tgid: i32,
    state: u32,
    flags: u32,
    nvcsw: u64,
    nivcsw: u64,
    sum_exec_runtime: u64,
    tpbase: u64,
    comm: [u8; 16],
    reserved: [u8; 64],
}

#[repr(C)]
pub struct ExecCtxSaved {
    ptr: *const u8,
    size: usize,
    has: u8,
}

// All-zero bytes are valid for fresh slots and pthread once/key storage.
static mut SLOTS: [BpfThreadCtx; SLOT_COUNT as usize] = unsafe { core::mem::zeroed() };
static BUMP: AtomicU32 = AtomicU32::new(0);
// Low word: next free index plus one. High word: ABA generation tag.
static FREE_HEAD: AtomicU64 = AtomicU64::new(0);
const TAG_MASK: u64 = 0xffff_ffff_0000_0000;
const TAG_INC: u64 = 1 << 32;
static mut KEY_ONCE: [usize; 2] = [0; 2];
static mut KEY: usize = 0;
static KEY_READY: AtomicU32 = AtomicU32::new(0);

extern "C" {
    fn pthread_once(once: *mut [usize; 2], init: extern "C" fn()) -> i32;
    fn pthread_key_create(key: *mut usize, destructor: extern "C" fn(*mut c_void)) -> i32;
    fn pthread_setspecific(key: usize, value: *const c_void) -> i32;
    fn pthread_getspecific(key: usize) -> *mut c_void;
    fn clock_gettime(clock: i32, ts: *mut TimeSpec) -> i32;
}

#[repr(C)]
struct TimeSpec {
    sec: i64,
    nsec: i64,
}

fn slot(index: u32) -> *mut BpfThreadCtx {
    unsafe { core::ptr::addr_of_mut!(SLOTS).cast::<BpfThreadCtx>().add(index as usize) }
}

fn push_free(index: u32) {
    let ctx = slot(index);
    let mut head = FREE_HEAD.load(Ordering::Acquire);
    loop {
        unsafe { (*ctx).next_free.store(head as u32, Ordering::Relaxed) };
        let next = (head & TAG_MASK).wrapping_add(TAG_INC) | (index as u64 + 1);
        match FREE_HEAD.compare_exchange_weak(head, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(actual) => head = actual,
        }
    }
}

fn pop_free() -> *mut BpfThreadCtx {
    let mut head = FREE_HEAD.load(Ordering::Acquire);
    while head as u32 != 0 {
        let ctx = slot(head as u32 - 1);
        let next = unsafe { (*ctx).next_free.load(Ordering::Relaxed) };
        let desired = (head & TAG_MASK).wrapping_add(TAG_INC) | next as u64;
        match FREE_HEAD.compare_exchange_weak(head, desired, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return ctx,
            Err(actual) => head = actual,
        }
    }
    core::ptr::null_mut()
}

fn acquire() -> *mut BpfThreadCtx {
    let recycled = pop_free();
    if !recycled.is_null() {
        return recycled;
    }
    let mut index = BUMP.load(Ordering::Relaxed);
    loop {
        if index >= SLOT_COUNT {
            return core::ptr::null_mut();
        }
        match BUMP.compare_exchange_weak(index, index + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return slot(index),
            Err(actual) => index = actual,
        }
    }
}

extern "C" fn destroy(value: *mut c_void) {
    let ctx = value.cast::<BpfThreadCtx>();
    if ctx.is_null() || ctx == SENTINEL {
        return;
    }
    unsafe {
        (*ctx).state = RELEASED;
        (*ctx).flags = 0;
        let base = core::ptr::addr_of_mut!(SLOTS).cast::<BpfThreadCtx>();
        let index = ctx.offset_from(base) as u32;
        // Preserve next_free and state while clearing every owned field.
        let start = core::ptr::addr_of_mut!((*ctx).bpf_cookie).cast::<u8>();
        let count = core::mem::size_of::<BpfThreadCtx>()
            - core::mem::offset_of!(BpfThreadCtx, bpf_cookie);
        core::ptr::write_bytes(start, 0, count);
        push_free(index);
    }
}

extern "C" fn create_key() {
    unsafe {
        if pthread_key_create(core::ptr::addr_of_mut!(KEY), destroy) == 0 {
            KEY_READY.store(1, Ordering::Release);
        }
    }
}

fn key_ctx() -> *mut BpfThreadCtx {
    if KEY_READY.load(Ordering::Acquire) == 0 {
        return core::ptr::null_mut();
    }
    let ctx = unsafe { pthread_getspecific(KEY) }.cast::<BpfThreadCtx>();
    if ctx.is_null() || ctx == SENTINEL || unsafe { (*ctx).state } != ACTIVE {
        core::ptr::null_mut()
    } else {
        ctx
    }
}

fn get() -> *mut BpfThreadCtx {
    let ctx = key_ctx();
    if !ctx.is_null() {
        return ctx;
    }
    unsafe { pthread_once(core::ptr::addr_of_mut!(KEY_ONCE), create_key) };
    if KEY_READY.load(Ordering::Acquire) == 0 {
        return core::ptr::null_mut();
    }
    let key = unsafe { KEY };
    let raw = unsafe { pthread_getspecific(key) }.cast::<BpfThreadCtx>();
    if raw == SENTINEL || (!raw.is_null() && unsafe { (*raw).state } == RELEASED) {
        return core::ptr::null_mut();
    }
    let ctx = acquire();
    if ctx.is_null() {
        return core::ptr::null_mut();
    }
    unsafe {
        if pthread_setspecific(key, SENTINEL.cast()) != 0
            || pthread_setspecific(key, ctx.cast()) != 0
        {
            destroy(ctx.cast());
            return core::ptr::null_mut();
        }
        (*ctx).state = ACTIVE;
    }
    ctx
}

pub(crate) unsafe fn bind(tls: *mut *mut BpfThreadCtx) -> *mut BpfThreadCtx {
    if *tls == SENTINEL || (!(*tls).is_null() && (**tls).state != ACTIVE) {
        *tls = SENTINEL;
        return core::ptr::null_mut();
    }
    let ctx = get();
    *tls = if ctx.is_null() { SENTINEL } else { ctx };
    ctx
}

unsafe fn exec_remaining(ctx: *mut BpfThreadCtx, addr: usize) -> usize {
    const HAS_EXEC: u8 = 4;
    if ctx.is_null() || (*ctx).flags & HAS_EXEC == 0 {
        return 0;
    }
    let begin = (*ctx).exec_ctx_ptr as usize;
    let Some(end) = begin.checked_add((*ctx).exec_ctx_size) else { return 0 };
    if addr >= begin && addr < end { end - addr } else { 0 }
}

pub(crate) unsafe fn tail_context(ctx_addr: u64, out: *mut u8) -> i32 {
    if ctx_addr == 0 {
        core::ptr::write_bytes(out, 0, 64);
        return 0;
    }
    let ctx = key_ctx();
    let remaining = exec_remaining(ctx, ctx_addr as usize);
    let copy_size = if remaining == 0 { 64 } else { remaining.min(64) };
    core::ptr::copy_nonoverlapping(ctx_addr as *const u8, out, copy_size);
    if copy_size < 64 {
        core::ptr::write_bytes(out.add(copy_size), 0, 64 - copy_size);
    }
    (ctx.is_null() || (*ctx).flags & 4 == 0) as i32
}

pub(crate) unsafe fn tail_exec_remaining(addr: u64) -> usize {
    exec_remaining(key_ctx(), addr as usize)
}

fn splitmix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn seed(aslr: usize) -> u64 {
    let mut ts = TimeSpec { sec: 0, nsec: 0 };
    #[cfg(target_os = "macos")]
    const CLOCK: i32 = 6;
    #[cfg(not(target_os = "macos"))]
    const CLOCK: i32 = 1;
    unsafe { clock_gettime(CLOCK, &mut ts) };
    #[cfg(target_arch = "x86_64")]
    let cycles: u64;
    #[cfg(target_arch = "aarch64")]
    let cycles: u64;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let cycles: u64 = 0;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let (lo, hi): (u32, u32);
        core::arch::asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack));
        cycles = ((hi as u64) << 32) | lo as u64;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe { core::arch::asm!("mrs {0}, cntvct_el0", out(reg) cycles, options(nomem, nostack)) };
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = ts.sec as u64 * 1_000_000_000 + ts.nsec as u64;
    let mut z = splitmix(nanos ^ cycles ^ aslr as u64);
    z ^= splitmix(core::ptr::addr_of!(ts) as usize as u64
        ^ SEQ.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed));
    z = splitmix(z);
    if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z }
}

pub(crate) unsafe fn prandom(ctx: *mut BpfThreadCtx) -> u32 {
    // The caller supplies its initial-exec TLS slot; no pthread lookup per draw.
    let mut state = if ctx.is_null() { 0 } else { unsafe { (*ctx).prng_state } };
    if state == 0 {
        state = seed(if ctx.is_null() {
            core::ptr::addr_of!(state) as usize
        } else {
            ctx as usize
        });
    }
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    if !ctx.is_null() {
        unsafe { (*ctx).prng_state = state };
    }
    state.wrapping_mul(0x2545_F491_4F6C_DD1D) as u32
}

const _: () = {
    assert!(core::mem::offset_of!(BpfThreadCtx, task) == 128);
    assert!(core::mem::size_of::<BpfThreadCtx>() >= 128 + TASK_STORAGE_SIZE);
    assert!(core::mem::size_of::<TaskStruct>() == 128);
    assert!(core::mem::size_of::<ExecCtxSaved>() == 24);
};
