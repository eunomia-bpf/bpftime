// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::ffi::{Ptr, Ufunc};
use core::ffi::{c_void, CStr};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicPtr, AtomicU8, AtomicUsize, Ordering::*};

struct Slot {
    name: [AtomicU8; 64],
    func: AtomicPtr<c_void>,
    mask: AtomicU8,
}

const MAX: usize = 32768;
static SLOTS: [Slot; MAX] = [const {
    Slot {
        name: [const { AtomicU8::new(0) }; 64],
        func: AtomicPtr::new(null_mut()),
        mask: AtomicU8::new(0),
    }
}; MAX];
static COUNT: AtomicUsize = AtomicUsize::new(0);

// Integer, double and pointer tags pass the raw register bits unchanged.
pub fn value(tag: u32, bits: u64) -> u64 {
    match tag {
        2..=9 | 11 | 12 => bits,
        _ => 0,
    }
}

pub fn register(id: u64, f: Ufunc) {
    let Some(slot) = SLOTS.get(id as usize) else {
        return;
    };
    for (dst, byte) in slot.name.iter().zip(f.name) {
        dst.store(byte, Relaxed);
    }
    // Bits 0..4 select arguments, bit 5 the return. The ABI ignores arg 6.
    let n = f.count as usize;
    let mut mask = value(f.ret, 32) as u8;
    for (i, tag) in f.args.into_iter().take(n.min(5)).enumerate() {
        mask |= value(tag, 1 << i) as u8;
    }
    slot.mask.store(if n > 6 { 255 } else { mask }, Relaxed);
    slot.func
        .store(if f.attached { null_mut() } else { f.func }, Release);
}

// Writers must serialize setup. Only resolution extends name lookup.
pub fn resolve(mut f: Ufunc, lookup: impl FnOnce(&CStr) -> Ptr) -> i32 {
    let Ok(name) = CStr::from_bytes_until_nul(&f.name) else {
        return -1;
    };
    f.func = lookup(name);
    let i = COUNT.load(Relaxed);
    if f.func.is_null() || i >= SLOTS.len() - 1 {
        return -1;
    }
    register(i as u64, f);
    COUNT.store(i + 1, Release);
    0
}

pub fn find(read: impl Fn(usize) -> u8) -> i64 {
    for (id, slot) in SLOTS.iter().take(COUNT.load(Acquire)).enumerate() {
        for (i, byte) in slot.name.iter().enumerate() {
            let c = byte.load(Relaxed);
            if c != read(i) {
                break;
            }
            if c == 0 {
                return id as i64;
            }
        }
    }
    -1
}

pub fn dispatch(
    id: u64,
    has_args: bool,
    read: impl Fn(usize) -> u64,
    call: impl FnOnce(Ptr, [Ptr; 5]) -> u64,
) -> u64 {
    let Some(s) = SLOTS.get(id as usize) else {
        return u64::MAX;
    };
    let p = s.func.load(Acquire);
    if p.is_null() {
        return 0;
    }
    let mask = s.mask.load(Relaxed);
    if mask == 255 || (!has_args && mask & 31 != 0) {
        return u64::MAX;
    }
    let args = core::array::from_fn(|i| if mask & (1 << i) != 0 { read(i) } else { 0 } as Ptr);
    let result = call(p, args);
    if mask & 32 == 0 {
        0
    } else {
        result
    }
}
