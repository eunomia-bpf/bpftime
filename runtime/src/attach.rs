// SPDX-License-Identifier: MIT
//! Writers hold the context mutex. A single release publishes every alias
//! of a fully initialized backend. Published slots never change.
pub(crate) mod owner;
pub use crate::sys::task::{bpftime_callback_state, Callbacks, Override};
use core::sync::atomic::AtomicU32;
pub use owner::*;
pub(crate) struct AttachRegistry {
    pub len: AtomicU32,
    pub types: [AtomicU32; 64],
    pub backends: [AtomicU32; 64],
}

use crate::sys::{EEXIST, EINVAL, ENOMEM};
use core::sync::atomic::Ordering::{Acquire, Relaxed, Release};
#[forbid(unsafe_code)]
impl AttachRegistry {
    pub(crate) fn lookup(&self, ty: i32) -> i32 {
        self.types
            .iter()
            .zip(&self.backends)
            .take(self.len.load(Acquire) as usize)
            .find(|(key, _)| key.load(Relaxed) == ty as u32)
            .map_or(-1, |(_, slot)| slot.load(Relaxed) as i32)
    }
    pub(crate) fn publish(&self, types: &[i32], backend: u32) -> i32 {
        let start = self.len.load(Relaxed) as usize;
        return_if!(types.is_empty() || backend as usize > start, -EINVAL as i32);
        let mut slots = self.types.iter().zip(&self.backends).skip(start);
        for (i, &ty) in types.iter().enumerate() {
            return_if!(
                self.lookup(ty) >= 0 || types.iter().take(i).any(|&prev| prev == ty),
                -EEXIST as i32
            );
            let (key, slot) = some_or_return!(slots.next(), -ENOMEM as i32);
            key.store(ty as u32, Relaxed);
            slot.store(backend, Relaxed);
        }
        self.len.store((start + types.len()) as u32, Release);
        0
    }
}
