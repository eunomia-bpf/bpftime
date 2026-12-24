// SPDX-License-Identifier: MIT
use crate::{null_mut, Ptr};
use core::ffi::{c_void, CStr};
use core::sync::atomic::{AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};

// By-value ebpf_ufunc_func_info with integer type tags.
record! { Ufunc {
    name: [u8; 64], func: Ptr, ret: u32,
    args: [u32; 6], count: i32, id: i32, attached: bool,
} }

pub(super) struct Slot {
    name: [AtomicU64; 8],
    pub func: AtomicPtr<c_void>,
    pub mask: AtomicU8,
}

pub(super) static SLOTS: [Slot; 32768] = [const {
    Slot {
        name: [const { AtomicU64::new(0) }; 8],
        func: AtomicPtr::new(null_mut()),
        mask: AtomicU8::new(0),
    }
}; 32768];
static COUNT: AtomicUsize = AtomicUsize::new(0);

// Ignore padding after NUL so lookup can compare whole words.
fn name(bytes: impl Iterator<Item = u8>) -> [u64; 8] {
    let mut key = [[0; 8]; 8];
    let out = key.as_flattened_mut();
    for (dst, byte) in out.iter_mut().zip(bytes.take_while(|&b| b != 0)) {
        *dst = byte;
    }
    key.map(u64::from_ne_bytes)
}

pub fn register(id: u64, f: Ufunc) {
    let Some(slot) = SLOTS.get(id as usize) else {
        return;
    };
    for (dst, word) in slot.name.iter().zip(name(f.name.into_iter())) {
        dst.store(word, Relaxed);
    }

    // Integer, double and pointer tags pass the raw register bits unchanged.
    // Bits 0..4 select arguments, bit 5 the return. The ABI ignores arg 6.
    let pass = |tag| u8::from(matches!(tag, 2..=9 | 11 | 12));
    let n = f.count as usize;
    let mut mask = pass(f.ret) << 5;
    for (i, tag) in f.args.into_iter().take(n.min(5)).enumerate() {
        mask |= pass(tag) << i;
    }
    // Publish the mask before the release store read by the dispatcher.
    slot.mask.store(if n > 6 { 255 } else { mask }, Relaxed);
    slot.func
        .store(if f.attached { null_mut() } else { f.func }, Release);
}

// Writers must serialize setup. Only resolution extends name lookup.
pub fn resolve(mut f: Ufunc, lookup: impl FnOnce(&CStr) -> Ptr) -> i32 {
    let name = some_or_return!(CStr::from_bytes_until_nul(&f.name).ok(), -1);
    f.func = lookup(name);
    let i = COUNT.load(Relaxed);
    return_if!(f.func.is_null() || i >= SLOTS.len() - 1, -1);
    register(i as u64, f);
    COUNT.store(i + 1, Release);
    0
}

pub(super) fn find(read: impl Fn(usize) -> u8) -> u64 {
    let count = COUNT.load(Acquire);
    return_if!(count == 0, u64::MAX);
    let key = name((0..64).map(read));
    return_if!(!key[7].to_ne_bytes().contains(&0), u64::MAX);
    let mut slots = SLOTS.iter().take(count);
    let matches = |(w, k): (&AtomicU64, u64)| w.load(Relaxed) == k;
    let id = slots.position(|s| s.name.iter().zip(key).all(matches));
    id.map_or(u64::MAX, |i| i as u64)
}
