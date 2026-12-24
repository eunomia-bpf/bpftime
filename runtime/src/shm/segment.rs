// SPDX-License-Identifier: MIT
//! Segment-relative addresses only. Publish magic after every fixed field is ready.
use super::lock::ShmLock;
use crate::map::Data;
pub(crate) use crate::sys::shm::{close_session, mapped, table, Mapped};
pub use crate::sys::shm::{created, state_mapping};
use crate::sys::{
    align_up, atomic_prefix, atomic_store_bytes, fail, ShmSlice, View, EBUSY, EEXIST, EINVAL,
    ENOENT, ENOMEM, ENOSPC,
};
use crate::{AsyncRing, AsyncSlot, Handler, LogRing, MapPlan, PerfData, RuntimeConfig};
use core::cell::{Cell, UnsafeCell};
use core::sync::atomic::{Ordering::*, *};
pub(crate) type Pids = [AtomicI32; 1024];
record! { Slab {
    refs: AtomicU32, seed: u32, state: AtomicU64, offset: usize, locks: usize, plan: MapPlan,
}, Default }

impl Mapped {
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn entry(&self, fd: i32) -> Option<(&Handler, View<'_, Slab>)> {
        let h = self.handler(fd, 1)?;
        Some((h, unsafe { self.slab(h)? }))
    }
    /// The caller keeps the map live or holds its exclusive teardown claim.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn slab(&self, h: &Handler) -> Option<View<'_, Slab>> {
        let base = self.payload::<Slab>(h.offset, h.len)?;
        // Retain the allocation pointer. A pointer derived from &Slab cannot
        // address the aligned locks and payload that follow the header.
        let m = unsafe { View::<Slab>::from_region(base.cast(), h.len, 0)? };
        return_if!(m.offset & 7 != 0 || m.locks > super::hash::STRIPES, None);
        let header = size_of::<Slab>() + m.locks * size_of::<ShmLock>();
        return_if!(m.offset < header, None);
        (m.plan.bytes <= h.len.checked_sub(m.offset)?).then_some(m)
    }
}

impl<'a> View<'a, Slab> {
    pub(crate) fn writer(&self) -> Result<super::lock::ShmLockGuard<'_>, i64> {
        Ok(self.locks().first().ok_or(-EINVAL)?.acquire()?)
    }
    pub(crate) fn retain(&self) {
        self.refs.fetch_add(1, AcqRel);
    }
    #[inline(always)]
    pub(crate) fn data(&self) -> Data {
        self.offset(self.offset)
    }
    #[allow(unsafe_code)]
    pub(crate) fn locks(&self) -> &'a [ShmLock] {
        // Reserve initializes exactly this many aligned locks after the header.
        unsafe { self.slice(size_of::<Slab>(), self.locks) }.unwrap_or_default()
    }
    #[allow(unsafe_code)]
    pub(crate) fn bytes(&self) -> ShmSlice<'a> {
        // The published slab extent includes the plan's entire data region.
        unsafe { ShmSlice::new(self.data(), self.plan.bytes) }
    }
    /// The caller selects T from the backend that initialized this payload.
    #[allow(unsafe_code)]
    #[inline(always)]
    pub(crate) unsafe fn payload<T>(&self) -> Option<View<'a, T>> {
        unsafe { View::from_region(self.data(), self.plan.bytes, 0) }
    }
}

// The table geometry alone cannot detect incompatible out-of-line payloads.
// Bump the seed for format changes that preserve sizes and alignments.
pub(crate) const MAGIC: u64 = {
    use core::alloc::Layout;
    let mut rest: &[Layout] = &[
        Layout::new::<Header>(),
        Layout::new::<Handler>(),
        Layout::new::<Slab>(),
        Layout::new::<MapPlan>(),
        Layout::new::<super::hash::Map>(),
        Layout::new::<Trie>(),
        Layout::new::<super::ring::Claims>(),
        Layout::new::<PerfData>(),
        Layout::new::<AsyncRing>(),
        Layout::new::<AsyncSlot>(),
    ];
    let mut tag = 0x42504654494d4508_u64;
    while let [l, tail @ ..] = rest {
        tag = (tag ^ l.size() as u64).wrapping_mul(0x100000001b3);
        tag = (tag ^ l.align() as u64).wrapping_mul(0x100000001b3);
        rest = tail;
    }
    tag
};
// The status words and Handler entries follow the fixed header.
record! { Header {
    magic: AtomicU64, size: usize, first: usize, lock: ShmLock, epoch: AtomicU64,
    config: UnsafeCell<RuntimeConfig>, log: LogRing,
    clients: Pids, servers: Pids, cpus: u32, managed: AtomicBool,
    page: usize, vcpu: [ShmLock;1024], names: [Spill;32], count: AtomicUsize, ring: AtomicUsize,
} }
record! { Spill { state: AtomicU32, name: UnsafeCell<[core::ffi::c_char;2048]> } }
pub fn bounds(addr: u64, n: u64) -> bool {
    let (p, len) = some_or_return!(state_mapping(), false);
    let off = addr.wrapping_sub(p as u64);
    off <= len as u64 && n <= len as u64 - off
}
pub(crate) fn layout(n: usize) -> usize {
    size_of::<Header>() + n * (size_of::<AtomicU64>() + size_of::<Handler>())
}
impl Header {
    #[allow(unsafe_code)]
    pub fn config(&self) -> &RuntimeConfig {
        // Only the creator writes config, before release-publishing magic.
        unsafe { &*self.config.get() }
    }
    pub fn vcpus(&self) -> &[ShmLock] {
        self.vcpu.get(..self.cpus as usize).unwrap_or_default()
    }
}
#[cfg(test)]
pub fn allocate(bytes: usize, align: usize) -> Option<*mut u8> {
    let m = mapped()?;
    Some(m.offset(m.allocate(bytes, align)?))
}
impl Mapped {
    // Each span includes its length word. Merge free neighbours before splitting.
    // Publish the tail before setting the busy bit so owner death leaves a chain.
    #[allow(unsafe_code)]
    pub fn allocate(&self, bytes: usize, align: usize) -> Option<usize> {
        let size = self.arena.end;
        return_if!(!align.is_power_of_two() || align > size || bytes == 0, None);
        let guard = self.lock.try_lock_bounded(255)?;
        let mut i = self.arena.start;
        while let Some(word) = self.word(i) {
            let mut span = word.load(Acquire) as usize;
            if span & 7 == 1 && span > 1 {
                i = i.checked_add(span - 1)?;
                continue;
            }
            return_if!(span < 8 || span & 7 != 0 || span > size - i, None);
            while let Some(next) = self.word(i + span) {
                let next = next.load(Acquire) as usize;
                if next & 7 != 0 || next < 8 || next > size - i - span {
                    break;
                }
                span += next;
            }
            word.store(span as u64, Release);
            let off = align_up(i + 16, align)?;
            if off <= i + span && bytes <= i + span - off {
                let used = align_up(off + bytes - i, 8)?;
                if used < span {
                    self.word(i + used)?.store((span - used) as u64, Release);
                }
                word.store((used | 1) as u64, Release);
                self.word(off - 8)?.store(i as u64, Relaxed);
                drop(guard);
                // The busy span is private until publication. Fault in its pages unlocked.
                unsafe { self.offset(off).write_bytes(0, bytes) };
                return Some(off);
            }
            i += span;
        }
        None
    }
}
pub fn deallocate(p: *mut u8) {
    let Some(h) = mapped() else { return };
    let off = p.addr().wrapping_sub(h.offset(0).addr());
    return_if!(off < h.arena.start + 16 || off >= h.arena.end);
    let guard = h.lock.try_lock_bounded(255);
    let owner = guard.as_ref().and_then(|_| h.word(off - 8));
    if let Some(word) = owner.and_then(|o| h.word(o.load(Relaxed) as usize)) {
        word.store(word.load(Acquire) & !1, Release);
    }
}
// Prefer vacant slots. Only a locked slot marked executing by a dead
// collector may be reclaimed on the second pass. Queued work stays live.
pub fn claim(hint: &core::cell::Cell<u32>) -> Option<(i32, i32)> {
    let s = crate::sys::shm::ring()?;
    if hint.get() == 0 {
        hint.set(s.prod_seed.fetch_add(1, Relaxed).wrapping_add(1));
    }
    let start = hint.replace(hint.get().wrapping_add(1));
    super::ring::scan(start as usize, s.capacity as usize).find_map(|(idx, reclaim)| {
        let idx = idx as u32;
        let (lock, ready, executing) = s.flags(idx)?;
        let available = || ready.load(Acquire) == 0 || reclaim && executing.load(Relaxed) != 0;
        return_if!(!available(), None);
        let guard = lock.take().filter(|_| available())?;
        if ready.load(Acquire) != 0 {
            executing.store(0, Relaxed);
            ready.store(0, Release);
            s.dead_skipped.fetch_add(1, Relaxed);
        }
        core::mem::forget(guard);
        Some((idx as i32, s.real_ncpu.wrapping_add(idx) as i32))
    })
}

// Fixed nodes and a FIFO of retired indices share the trie allocation.
// Key bytes follow each node header. The inline value starts at val_off.
pub(crate) const MAX_DATA: usize = 256;
pub(crate) const TRIE_MAGIC: u32 = 0x4C50_4D31; // "LPM1".
const NIL: u32 = u32::MAX;
const FLAG_IM: u32 = 1; // Intermediate node: no value.
const LOOKUP_ATTEMPTS: u32 = 8;
record! { NodeHdr { child: [AtomicU32; 2], prefixlen: AtomicU32, flags: AtomicU32 } }
const _: () = assert!(size_of::<NodeHdr>() == 16);
impl NodeHdr {
    fn intermediate(&self) -> bool {
        self.flags.load(Acquire) & FLAG_IM != 0
    }
}
type Node<'a> = (u32, &'a NodeHdr, &'a [AtomicU8]);

// Geometry is immutable after initialization. Only writers touch the fresh
// cursor and FIFO slots. Readers use the atomic positions to detect reuse.
record! { Trie {
    magic: u32, root: AtomicU32, fresh: Cell<u32>, n_entries: AtomicU64,
    ring_head: AtomicU64, ring_tail: AtomicU64, value_size: u32, max_entries: u32,
    data_size: u32, max_prefixlen: u32, pool_size: u32, nodes_off: usize,
    val_off: usize, stride: usize, ring_off: usize,
}, Default }
impl Trie {
    /// As for the hash table, reserve returns private zeroed storage of the requested size.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn create(
        p: &MapPlan,
        reserve: impl FnOnce(usize) -> Result<Data, i32>,
    ) -> Result<(), i32> {
        let invalid = crate::INVALID;
        // Mirrors map_init and the public LPM creation limits.
        return_if!(!(5..=4 + MAX_DATA as u32).contains(&p.key), Err(invalid));
        return_if!(p.size == 0 || p.entries == 0, Err(invalid));
        let pool = p.entries.checked_mul(2).ok_or(invalid)?;
        let data = p.key - 4;
        let value = (size_of::<NodeHdr>() + data as usize).next_multiple_of(8);
        let stride = (value + p.size as usize).next_multiple_of(8);
        let bytes = (pool as usize).checked_mul(stride + 4).ok_or(invalid)?;
        let len = size_of::<Self>().checked_add(bytes).ok_or(invalid)?;
        let base = reserve(len)?;
        let h = unsafe { &mut *base.cast::<Self>() };
        (h.magic, h.root) = (TRIE_MAGIC, NIL.into());
        (h.value_size, h.max_entries, h.pool_size) = (p.size, p.entries, pool);
        (h.data_size, h.max_prefixlen) = (data, data * 8);
        (h.nodes_off, h.val_off, h.stride) = (size_of::<Self>(), value, stride);
        h.ring_off = len - pool as usize * 4;
        Ok(())
    }
}
#[inline(always)]
fn bit(data: &[u8], index: usize) -> usize {
    data.get(index / 8)
        .map_or(0, |b| ((b >> (7 - index % 8)) & 1) as usize)
}
// Node publication uses the same atomic widths as the comparison.
impl View<'_, Trie> {
    #[allow(unsafe_code)]
    #[inline(always)]
    fn node(&self, idx: u32) -> Option<Node<'_>> {
        return_if!(idx >= self.pool_size, None);
        let off = self.node_offset(idx);
        // SAFETY: each stride holds an aligned header followed by data_size atomic key bytes.
        unsafe {
            let data = self.slice(off + size_of::<NodeHdr>(), self.data_size as usize)?;
            Some((idx, self.slice(off, 1)?.first()?, data))
        }
    }
    #[allow(unsafe_code)]
    fn ring_slot(&self, position: u64) -> Option<&Cell<u32>> {
        // SAFETY: layout reserves one aligned FIFO entry per pool node.
        let ring = unsafe { self.slice(self.ring_off, self.pool_size as usize)? };
        ring.get(position.checked_rem(self.pool_size as u64)? as usize)
    }
    fn node_offset(&self, idx: u32) -> usize {
        self.nodes_off + idx as usize * self.stride
    }
    #[allow(unsafe_code)]
    fn value(&self, idx: u32) -> Option<ShmSlice<'_>> {
        let off = self.node_offset(idx) + self.val_off;
        // The inline value follows the atomic key, entirely within this node.
        unsafe { self.slice(off, self.value_size as usize) }.map(ShmSlice)
    }
    /// Fresh nodes first, then the FIFO ring. Under the writer lock, one
    /// counter moves per step; a dead writer leaks at most its handed node.
    fn alloc(&self) -> Option<u32> {
        let fresh = self.fresh.get();
        if fresh < self.pool_size {
            self.fresh.set(fresh + 1);
            return Some(fresh);
        }
        let head = self.ring_head.load(Relaxed);
        return_if!(head == self.ring_tail.load(Relaxed), None);
        let idx = self.ring_slot(head)?.get();
        self.ring_head.store(head + 1, Relaxed);
        // Move head before rewriting; readers checking it discard this walk.
        fence(Release);
        Some(idx)
    }
    /// Queue an already-unlinked node in the FIFO ring.
    fn free(&self, idx: u32) {
        let tail = self.ring_tail.load(Relaxed);
        if let Some(slot) = self.ring_slot(tail) {
            slot.set(idx);
            self.ring_tail.store(tail + 1, Release);
        }
    }
    // Both lock-free walks must finish reading (including any key copy)
    // before checking whether a node was recycled during the walk.
    #[inline(always)]
    fn walk(&self, visit: impl Fn(Node<'_>, &mut u32) -> u32) -> Result<u32, i64> {
        for _ in 0..LOOKUP_ATTEMPTS {
            let tail = self.ring_tail.load(Acquire);
            let mut idx = self.root.load(Acquire);
            let mut found = NIL;
            for _ in 0..=self.max_prefixlen {
                let Some(node) = self.node(idx) else { break };
                idx = visit(node, &mut found);
            }
            fence(Acquire);
            if self.ring_head.load(Relaxed) <= tail {
                return (found != NIL).then_some(found).ok_or(-ENOENT);
            }
        }
        Err(-EBUSY)
    }

    pub(crate) fn longest(&self, key: &[u8], prefix: u32, err: &mut i32) -> Data {
        // For IPv4 the same big-endian word compares the prefix and selects
        // the next child. Wide keys retain the bounded atomic chunk walk.
        let ipv4 = <[u8; 4]>::try_from(key).map(u32::from_be_bytes);
        let result = self.walk(|(idx, n, data), found| {
            let plen = n.prefixlen.load(Acquire);
            return_if!(plen > prefix, NIL);
            let child = if let Ok(word) = ipv4 {
                let node = u32::from_be_bytes(ShmSlice(data).input().word().as_chunks::<4>().0[0]);
                return_if!((node ^ word).leading_zeros() < plen, NIL);
                (word.wrapping_shl(plen) >> 31) as usize
            } else {
                return_if!(atomic_prefix(data, key, plen) < plen as usize, NIL);
                bit(key, plen as usize)
            };
            if !n.intermediate() {
                *found = idx;
            }
            return_if!(plen == prefix, NIL);
            n.child[child].load(Acquire)
        });
        if result == Err(-EBUSY) {
            crate::shm::lock::skipped();
        }
        result
            .and_then(|i| self.value(i).ok_or(-EINVAL))
            .map_or_else(|rc| fail(err, rc), ShmSlice::ptr)
    }

    #[allow(unsafe_code)]
    pub(crate) unsafe fn first_key(&self, out: Data) -> i32 {
        self.walk(|(idx, n, data), found| {
            if n.intermediate() {
                let left = n.child[0].load(Acquire);
                return_if!(left != NIL, left);
                return n.child[1].load(Acquire);
            }
            *found = idx;
            let prefix = n.prefixlen.load(Acquire);
            unsafe { atomic_store_bytes(out, (&raw const prefix).cast(), 4) };
            unsafe { ShmSlice::new(out.add(4), data.len()) }.copy(ShmSlice(data).input());
            NIL
        })
        .map_or_else(|err| err as i32, |_| 0)
    }

    // Writers hold the trie lock. Keep the incoming link and its parent
    // during the single descent so deletion can promote a leaf's sibling.
    pub(crate) fn modify(
        &self,
        key: &[u8],
        key_prefix: u32,
        value: Option<crate::sys::Input>,
        insert: bool,
        replace: bool,
    ) -> i64 {
        let mut link = &self.root;
        let mut parent = None;
        let (node, at, hit) = loop {
            let Some(node @ (idx, n, data)) = self.node(link.load(Relaxed)) else {
                break (None, 0, None);
            };
            let plen = n.prefixlen.load(Relaxed);
            let at = atomic_prefix(data, key, plen.min(key_prefix));
            if at != plen as usize || plen == key_prefix {
                break (Some(node), at, (at == plen as usize).then_some((idx, n)));
            }
            let side = bit(key, at);
            parent = Some((link, idx, n, &n.child[side ^ 1]));
            link = &n.child[side];
        };
        let count = self.n_entries.load(Relaxed);
        if let Some((idx, n)) = hit.filter(|(_, n)| !n.intermediate()) {
            if let Some(value) = value {
                return_if!(!replace, -EEXIST);
                some_or_return!(self.value(idx), -EINVAL).copy(value);
                return 0;
            }
            let [left, right] = n.child.each_ref().map(|c| c.load(Relaxed));
            let branching = left.max(right) != NIL;
            let child = left.min(right); // NIL sorts last.
            let parent = parent.filter(|(_, _, n, _)| child == NIL && n.intermediate());
            // Keep a branching prefix, or promote the remaining child or sibling.
            match parent {
                Some((incoming, _, _, sibling)) => incoming.store(sibling.load(Relaxed), Release),
                None if branching => n.flags.store(FLAG_IM, Release),
                None => link.store(child, Release),
            }
            // Restore capacity before a dying writer can publish either node for reuse.
            self.n_entries.store(count - 1, Release);
            let retired = [parent.map(|p| p.1), (!branching).then_some(idx)];
            for idx in retired.into_iter().flatten() {
                self.free(idx);
            }

            return 0;
        }
        let value = some_or_return!(value.filter(|_| insert), -ENOENT);
        return_if!(count >= self.max_entries as u64, -ENOSPC);

        // Initialize both links once, before publishing the node.
        let build = |prefix, flags, children: [u32; 2]| {
            let (idx, n, data) = self.node(self.alloc()?)?;
            for (link, child) in n.child.iter().zip(children) {
                link.store(child, Relaxed);
            }
            n.prefixlen.store(prefix, Relaxed);
            n.flags.store(flags, Relaxed);
            ShmSlice(data).store(key);
            Some(idx)
        };
        let (leaf, top) = if let Some((idx, n)) = hit {
            link = &n.flags; // Promote an intermediate node in place.
            (idx, 0)
        } else {
            let mut children = [NIL; 2];
            if let Some((idx, _, data)) = node.filter(|_| at == key_prefix as usize) {
                // The new prefix covers the old node.
                let byte = some_or_return!(data.get(at / 8), -EINVAL).load(Relaxed);
                children[((byte >> (7 - at % 8)) & 1) as usize] = idx;
            }
            let leaf = some_or_return!(build(key_prefix, 0, children), -ENOMEM);
            let top = if let Some((idx, _, _)) = node.filter(|_| at < key_prefix as usize) {
                let mut links = [idx; 2];
                links[bit(key, at)] = leaf;
                some_or_return!(build(at as u32, FLAG_IM, links), {
                    self.free(leaf);
                    -ENOMEM
                })
            } else {
                leaf
            };
            (leaf, top)
        };
        some_or_return!(self.value(leaf), -EINVAL).copy(value);

        // The caller serializes writers. Count before publishing so an
        // interrupted insertion can only overcount, never exceed capacity.
        self.n_entries.store(count + 1, Relaxed);
        link.store(top, Release);
        0
    }
}
