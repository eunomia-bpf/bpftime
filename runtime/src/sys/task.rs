// SPDX-License-Identifier: MIT
use super::helpers::{local, tls};
use crate::ffi::{bpftime_config, identity, live_identity};
use core::sync::atomic::{AtomicU64, Ordering::*};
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

pub const SIZE: usize = 65536;
static SHARED_TASK: [AtomicU64; SIZE / 8] = [const { AtomicU64::new(0) }; SIZE / 8];

#[forbid(unsafe_code)]
pub fn offset(src: usize) -> usize {
    src.wrapping_sub(SHARED_TASK.as_ptr() as usize)
}

// Callers also load register words directly at stack + 4096.
pub static ZERO_STACK: [u64; SIZE / 8] = [0; SIZE / 8];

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
// One atomic snapshot of the four byte offsets shared by the server.
fn offsets() -> u64 {
    unsafe { super::load64(&raw const (*bpftime_config()).task_offsets) }
}
#[forbid(unsafe_code)]
fn decode(word: u64) -> [usize; 4] {
    let [mut stack, off, pid, tgid] = [0, 16, 32, 48].map(|shift| (word >> shift) as u16 as usize);
    if stack.abs_diff(off) < 8 {
        stack = SIZE;
    }
    if pid.max(tgid) > SIZE - 4 || pid.abs_diff(tgid) < 4 {
        return [stack, off, SIZE, SIZE];
    }
    [stack, off, pid, tgid]
}
#[forbid(unsafe_code)]
pub fn tp_offset() -> i64 {
    return_if!(!SUPPORTED, -1);
    decode(offsets())[1] as i64
}

// The active callback owns its sample for the duration of the probe.
fn thread_fields(ids: bool) -> (u64, u64) {
    unsafe {
        let base = (*tls()).sample.as_ref().map_or_else(tp, |s| s.fsbase);
        (base, if ids { identity() } else { 0 })
    }
}

// Clip the read, never the field. Later fields win on overlap.
#[forbid(unsafe_code)]
fn render(dst: &mut [u8], start: usize, fields: &[(usize, &[u8])]) {
    dst.fill(0);
    for &(offset, bytes) in fields {
        if offset + bytes.len() > SIZE {
            continue;
        }
        let out = dst.iter_mut().skip(offset.saturating_sub(start));
        let input = bytes.iter().skip(start.saturating_sub(offset));
        for (to, from) in out.zip(input) {
            *to = *from;
        }
    }
}

// Configuration changes under the session lifecycle lock, with readers quiescent.
// This is the layout of the published image, including the words to retire.
static PUBLISHED: AtomicU64 = AtomicU64::new(0);

#[cold]
#[forbid(unsafe_code)]
fn publish(old: u64, layout: u64) {
    let [prev_stack, _, _, prev_tgid] = decode(old);
    let [stack, _, _, tgid] = decode(layout);
    let id = if tgid < SIZE { live_identity() } else { 0 };
    let pointer = (ZERO_STACK.as_ptr() as usize).to_ne_bytes();
    let process = ((id >> 32) as u32).to_ne_bytes();
    // Render even retired words from the new layout. Concurrent first callers
    // publish identical words once, including a zero PID half next to TGID.
    for (at, len) in [(prev_stack, 8), (prev_tgid, 4), (stack, 8), (tgid, 4)] {
        for i in at / 8..(at + len).div_ceil(8) {
            let Some(word) = SHARED_TASK.get(i) else {
                continue;
            };
            let value = |stack, tgid| {
                let mut bytes = [0; 8];
                render(&mut bytes, i * 8, &[(stack, &pointer), (tgid, &process)]);
                u64::from_ne_bytes(bytes)
            };
            let new = value(stack, tgid);
            if old == layout {
                word.store(new, Release); // Single surviving thread after fork.
            } else {
                let previous = if new == 0 {
                    word.load(Acquire)
                } else {
                    value(prev_stack, prev_tgid)
                };
                if previous != new {
                    let _ = word.compare_exchange(previous, new, Release, Acquire);
                }
            }
        }
    }
    PUBLISHED.store(layout, Release);
}

#[forbid(unsafe_code)]
pub fn after_fork() {
    let old = PUBLISHED.load(Acquire);
    if old != 0 {
        publish(old, old);
    }
}

#[forbid(unsafe_code)]
pub fn current() -> u64 {
    return_if!(!SUPPORTED, 0);
    let layout = offsets();
    let old = PUBLISHED.load(Acquire);
    if old != layout {
        publish(old, layout);
    }
    SHARED_TASK.as_ptr() as u64
}

#[forbid(unsafe_code)]
pub fn read(src: usize, n: usize, dst: &mut [u8]) -> bool {
    let start = offset(src);
    return_if!(start >= SIZE || n > SIZE - start, false);
    let dst = some_or_return!(dst.get_mut(..n), false);
    let [stack, off, pid, tgid] = decode(offsets());
    let (base, id) = thread_fields(pid < SIZE);
    let fields: [(usize, &[u8]); 4] = [
        (stack, &(ZERO_STACK.as_ptr() as usize).to_ne_bytes()),
        (pid, &(id as u32).to_ne_bytes()),
        (tgid, &((id >> 32) as u32).to_ne_bytes()),
        (off, &base.to_ne_bytes()),
    ];
    render(dst, start, &fields);
    true
}
/// # Safety
/// Only the calling thread may access its callback state.
#[no_mangle]
pub unsafe extern "C" fn bpftime_callback_state() -> *mut Callbacks {
    &raw mut (*local()).callbacks
}
