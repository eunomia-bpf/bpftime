/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */

//! Lock-free longest-prefix-match trie in one flat preallocated shared-memory
//! buffer. This `no_std` port of `kernel/bpf/lpm_trie.c` has `2 * max_entries`
//! fixed nodes linked by `u32` indices; intermediate nodes have two children.
//!
//! Concurrency follows the previous C++ implementation.
//! - Lookups take no lock. A writer publishes a built node, or unlinks one,
//!   with a single release store, so readers always walk a well-formed tree.
//! - Freed nodes use a FIFO ring and recycle in order. A lookup snapshots the
//!   ring position; if allocation advanced past it, rewritten nodes may have
//!   affected the walk, so it retries and returns `-EBUSY` after 8 attempts.
//! - Writers are serialized by the robust recovering mutex in the caller.
//!   A writer that dies leaves the tree intact and leaks at most two nodes.
//!
//! All state is caller-owned; no heap, globals or allocation. Checked offsets
//! and indices keep every path panic-free.
use super::{Data, Key};
use crate::shm::segment::{Trie, MAX_DATA, TRIE_MAGIC};
use crate::sys::{atomic_load_bytes, fail, View, EINVAL};

const BPF_NOEXIST: u64 = 1; // linux/bpf.h update flags.
const BPF_EXIST: u64 = 2;

impl Trie {
    // Snapshot live keys once, so search and publication use the same bits.
    #[inline(always)]
    #[allow(unsafe_code)]
    unsafe fn snapshot<'a>(&self, key: Key, buf: &'a mut [u8]) -> Option<(&'a [u8], u32)> {
        return_if!(key.is_null(), None);
        let mut n = 0u32;
        unsafe { atomic_load_bytes(key, (&raw mut n).cast(), 4) };
        return_if!(n > self.max_prefixlen, None);
        let data = buf.get_mut(..self.data_size as usize)?;
        unsafe { atomic_load_bytes(key.add(4), data.as_mut_ptr(), data.len()) };
        Some((data, n))
    }
    /// # Safety
    /// The slab must contain a published trie for `'a`.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn at<'a>(slab: &View<'a, crate::Slab>) -> Option<View<'a, Self>> {
        unsafe { slab.payload::<Self>() }.filter(|h| h.magic == TRIE_MAGIC)
    }
}

impl View<'_, Trie> {
    #[allow(unsafe_code)]
    pub(crate) unsafe fn lookup(&self, key: Key, err: &mut i32) -> Data {
        let mut buf = [0; MAX_DATA];
        let (key, prefix) =
            some_or_return!(unsafe { self.snapshot(key, &mut buf) }, fail(err, -EINVAL));
        *err = 0;
        self.longest(key, prefix, err)
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn change(&self, key: Key, value: Key, update: Option<u64>) -> i64 {
        return_if!(
            update.is_some_and(|f| value.is_null() || f > BPF_EXIST),
            -EINVAL
        );
        let mut buf = [0; MAX_DATA];
        let (key, prefix) = some_or_return!(unsafe { self.snapshot(key, &mut buf) }, -EINVAL);
        let flags = update.unwrap_or_default();
        let value =
            update.map(|_| unsafe { crate::sys::ShmSlice::new(value, self.value_size as usize) });
        self.modify(key, prefix, value, flags != BPF_EXIST, flags != BPF_NOEXIST)
    }
}
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) unsafe fn entry_count(base: Data) -> u64 {
    unsafe { View::<Trie>::new(base) }.map_or(0, |h| {
        h.n_entries.load(core::sync::atomic::Ordering::Relaxed)
    })
}
