// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Program loading, execution, relocation and async eligibility.
use super::{
    audit::{self, Insn},
    instruction_bytes,
};
use crate::{
    helper::algorithms::map_fd,
    map::Key,
    shm::segment,
    sys::{self, platform},
    *,
};
use core::sync::atomic::{Ordering::*, *};
// The caller supplies count readable ebpf_inst words. Copy each word by
// value: the async audit can also read shared memory, never a Rust slice.
unsafe fn instructions(p: Key, n: usize) -> impl ExactSizeIterator<Item = Insn> + Clone {
    (0..n).map(move |i| unsafe { p.cast::<Insn>().add(i).read_unaligned() })
}
pub fn audit_async(words: &[u64]) -> u8 {
    let code = unsafe { instructions(words.as_ptr().cast(), words.len()) };
    audit::inspect(code, &[], false).1
}
record!(ProgState {
    owner: Key, next: Key, name: Name, data: *mut u8, count: usize, vm: Ptr, native: AtomicNative,
    loaded: bool, signal_ready: AtomicBool, aot: bool, fd: i32, async_bits: u8, cuda: bool, rocm: bool,
    exec_error_logged: AtomicU32, ticket: u64, async_cache: AtomicU64, helpers: [u8; 1024],
});
pub(crate) type Program = *mut ProgState;
type AtomicNative = AtomicPtr<c_void>;
type Native = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
use bpftime_vm::*;

impl ProgState {
    fn native(&self) -> Native {
        // Only a null pointer or a live VM entry with the C signature is published.
        unsafe { core::mem::transmute::<Ptr, Native>(self.native.load(Acquire)) }
    }
    fn set_native(&self, entry: Native) {
        self.native
            .store(entry.map_or(null_mut(), |f| f as Ptr), Release);
    }
    pub(crate) fn is_device(&self) -> bool {
        self.cuda || self.rocm
    }
    fn code_len(&self) -> Option<u32> {
        return_if!(!self.data.cast::<Insn>().is_aligned(), None);
        instruction_bytes(self.data, self.count)?.try_into().ok()
    }
}

// The nonmoving owner retains the name and private instruction copy until destruction.
pub unsafe fn rs_prog_init(p: &mut ProgState, backend: Name) {
    let name = unsafe { name_bytes(p.name) };
    (p.cuda, p.rocm) = bpftime_attach_common::device_program(name, p.cuda, p.rocm);
    p.fd = -1;
    p.ticket = 0;
    if p.count != 0 {
        return_if!(p.code_len().is_none());
        let code = unsafe { core::slice::from_raw_parts_mut(p.data.cast(), p.count) };
        audit::neutralize(code);
    }
    p.vm = unsafe { ebpf_create(backend) }.cast();
    if let Some(vm) = unsafe { p.vm.cast::<Vm>().as_mut() } {
        vm.set_data_bounds_check(Some(in_segment));
        vm.set_lddw_helpers(Some(map_ptr_by_fd), None, Some(map_val), None, None);
    }
}

vm_helper!(tail_call(ctx, array, index, _, _) =>
    (unsafe { super::tail::run(ctx, map_fd(array), index as i32) }) as u64);
pub fn helper_entries(group: u32) -> &'static [HelperEntry] {
    macro_rules! entry {
        ($id:ident) => { entry!($id => $id) };
        ($id:ident => $f:path) => { entry!($id as $id => $f) };
        ($id:ident as $name:ident => $f:path) => {
            entry!(@emit helper::$id, concat!("bpf_",stringify!($name)), $f)
        };
        ($id:literal, $f:ident) => {entry!(@emit $id, stringify!($f), $f)};
        (@emit $id:expr, $name:expr, $f:path) => {
            HelperEntry {
                id: $id as u32,
                name: concat!($name, "\0").as_ptr().cast(),
                // Erase the signature for registration only. The VM supplies the registers.
                func: $f as *const (),
            }
        };
    }
    // The UAPI id normally determines both the public name and the implementation.
    macro_rules! entries {
        ($($(#[$attr:meta])* $id:ident $(as $alias:ident)? $(=> $f:path)?),* $(,)?) => {
            &[$($(#[$attr])* entry!($id $(as $alias)? $(=> $f)?)),*]
        }
    }
    const KERNEL: &[HelperEntry] = entries! {
        probe_read,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        get_numa_node_id,
        get_smp_processor_id, csum_diff, xdp_adjust_head, xdp_adjust_tail,
        probe_read_kernel => probe_read, probe_read_user => probe_read,
        ktime_get_ns, ktime_get_boot_ns, ktime_get_tai_ns,
        #[cfg(target_os = "linux")]
        seq_printf,
        #[cfg(target_os = "linux")]
        copy_from_user_task,
        seq_write, snprintf, trace_printk, trace_vprintk,
        get_prandom_u32, get_current_pid_tgid,
        #[cfg(target_os = "linux")]
        get_current_cgroup_id => helper::identity::cgroup_id,
        get_ns_current_pid_tgid, get_current_uid_gid,
        get_current_task, get_current_task_btf => get_current_task, get_current_comm,
        override_return => override_value, strncmp, probe_write_user, set_retval,
        probe_read_user_str as probe_read_str => bpf_probe_read_str,
        probe_read_kernel_str => bpf_probe_read_str,
        probe_read_str as probe_str => bpf_probe_read_str,
        get_stack => bpftime_get_stack, get_stackid,
        ktime_get_coarse_ns, ringbuf_reserve, ringbuf_submit, ringbuf_discard,
        perf_event_output => bpf_perf_event_output, ringbuf_output, ringbuf_query,
        tail_call, get_attach_cookie, get_func_ip,
    };
    const MAPS: &[HelperEntry] = entries! {
        map_lookup_elem, map_update_elem, map_delete_elem, map_push_elem,
        map_pop_elem, map_peek_elem, map_lookup_percpu_elem,
    };
    const UFUNC: &[HelperEntry] = &[
        entry!(1001, __ebpf_call_find_ufunc_id),
        entry!(1000, __ebpf_call_ufunc_dispatcher),
    ];
    // The public group numbers start at one. Zero and unknown groups are empty.
    const GROUPS: [&[HelperEntry]; 4] = [&[], KERNEL, MAPS, UFUNC];
    GROUPS.get(group as usize).copied().unwrap_or_default()
}

pub unsafe fn register_helper(p: &mut ProgState, id: u32, name: Name, func: Ptr) -> i32 {
    let slot = some_or_return!(p.helpers.get_mut(id as usize), INVALID);
    // The live VM retains the supplied label and function until destruction.
    let vm = some_or_return!(unsafe { p.vm.cast::<Vm>().as_mut() }, -1);
    let name = if name.is_null() { c"".as_ptr() } else { name };
    let rc = unsafe { vm.register(id, CStr::from_ptr(name), func) };
    if rc == 0 {
        p.signal_ready.store(false, Release);
        *slot = audit::registered(signal_safe(id, func.cast()));
    }
    rc
}
#[cold]
unsafe fn program_error(p: &ProgState, fmt: &CStr, rc: i32, once: bool) -> i32 {
    let ring = some_or_return!(unsafe { LOG_RING.load(Acquire).as_ref() }, rc);
    return_if!(once && p.exec_error_logged.swap(1, Relaxed) != 0, rc);
    log_named(ring, 4, fmt, unsafe { name_bytes(p.name) }, rc as u64);
    rc
}

unsafe fn register_groups(p: &mut ProgState, groups: impl Iterator<Item = u32>) {
    for h in groups.flat_map(helper_entries) {
        unsafe { register_helper(p, h.id, h.name, h.func as Ptr) };
    }
}

pub unsafe fn bpftime_init_standalone(p: &mut ProgState) -> Name {
    let vm = unsafe { (*config_ptr()).vm_name.as_ptr() };
    unsafe { rs_prog_init(p, vm) };
    unsafe { register_groups(p, 1..=2) };
    vm
}

pub unsafe fn bpftime_rs_prog_aot(p: &mut ProgState, data: Key, len: usize) -> i32 {
    p.reset(true);
    p.set_native(None);
    let vm = p.vm.cast::<Vm>();
    let entry = unsafe { vm.as_mut().and_then(|v| v.load_aot_object(data, len)) };
    p.set_native(entry);
    p.loaded = entry.is_some();
    return_if!(p.loaded, 0);
    unsafe { program_error(p, c"Program %s AOT load failed", -1, false) }
}
pub unsafe fn rs_prog_unload(p: &mut ProgState, destroy: bool) -> i32 {
    p.signal_ready.store(false, Release);
    p.loaded = false;
    return_if!(!destroy && !p.aot && p.native().is_some(), 0);
    p.set_native(None);
    if let Some(vm) = unsafe { p.vm.cast::<Vm>().as_mut() } {
        vm.unload();
    }
    if destroy {
        unsafe { ebpf_destroy(p.vm.cast()) };
    }
    0
}
// Initial loading is exclusive. The context writer serializes later signal
// loads with each other, but not with callbacks executing this program.
pub unsafe fn rs_load(p: Program, signal: bool, backend: Name) -> i32 {
    return_if!(!p.is_aligned(), INVALID);
    let state = some_or_return!(unsafe { p.as_ref() }, INVALID);
    let len = some_or_return!(state.code_len(), INVALID);
    let vm = state.vm.cast::<Vm>();
    let unsupported = -sys::ENOTSUP as i32;
    let msg = c"Program %s JIT failed, trap rejected";
    let reject_trap = |state: &ProgState| unsafe { program_error(state, msg, unsupported, false) };

    if signal {
        return_if!(state.signal_ready.load(Acquire), 0);
        return_if!(!state.loaded, INVALID);
        let vm = some_or_return!(unsafe { vm.as_ref() }, unsupported);
        // AOT also needs an audit of the relocated helper implementations.
        let external = state.is_device() || (state.aot && !vm.aot_signal_safe(signal_safe));
        return_if!(external, reject_trap(state));
    } else {
        let p = unsafe { &mut *p };
        p.reset(false);
        // Device backends consume the original instructions and resolve their own helpers.
        if p.is_device() {
            p.set_native(None);
            p.loaded = true;
            return 0;
        }
        let rc = unsafe { ebpf_load(vm, p.data, len, None) };
        return_if!(rc < 0, unsafe {
            program_error(p, c"Program %s load failed (%d)", rc, false)
        });
    }

    // Both paths audit the same private bytecode. Only the initial load may
    // mutate ordinary fields. Signal promotion publishes through atomics.
    let state = unsafe { &*p };
    let words = unsafe { instructions(state.data, state.count) };
    let (pc, bits) = audit::inspect(words.clone(), &state.helpers, signal);
    if pc < state.count {
        unsafe { log_emit(4, name_bytes(state.name)) };
        return if signal { unsupported } else { INVALID };
    }
    let jit = !state.aot && (signal || !backend.is_null());
    let safe = jit && audit::ubpf_jit_safe(words);
    return_if!(signal && jit && !safe, reject_trap(state));
    if !signal || state.native().is_none() {
        let entry = unsafe { vm.as_ref() }
            .filter(|_| safe)
            .and_then(Vm::compile);
        return_if!(signal && entry.is_none(), reject_trap(state));
        state.set_native(entry);
    }
    if signal {
        state.signal_ready.store(true, Release);
    } else {
        let p = unsafe { &mut *p };
        p.async_bits = bits;
        p.loaded = true;
    }
    0
}

pub(crate) unsafe fn async_flags(p: &ProgState) -> u8 {
    let t = some_or_return!(unsafe { tls().as_ref() }, 0);
    return_if!(!t.sample.is_null() || !t.iter.is_null(), 0);
    let gen = async_generation();
    return_if!(gen == 0, 0);
    p.flags(gen, || unsafe { chain_flags(p) })
}
// Follow tail calls through at most sixteen distinct program arrays.
// A kernel fd or an incomplete chain makes the whole chain ineligible.
unsafe fn chain_flags(p: &ProgState) -> u8 {
    let bits = p.async_bits;
    let entry = matches_rule(unsafe { name_bytes(p.name) }, -1, |_, _| true);
    let entries = |fd| unsafe { map_slab(fd) }?.descriptors(PROG_ARRAY);
    let (code, ty, _) = some_or_return!(unsafe { program(p.fd, -1) }, 0);
    let device = u8::from(bits & 4 != 0 && matches!(ty, 2 | 7)) << 3;
    let ok = bits & 1 != 0;
    let result = device | (u8::from(ok && entry) << 1) | (u8::from(ok) << 2);
    return_if!(bits & 2 == 0, result);
    let mut matched = false;
    let mut work = [-1; 16];
    let enqueue = |code, work: &mut [i32]| {
        for map in audit::map_fds(code, false) {
            if map >= 0 && !work.contains(&map) && entries(map).is_some() {
                *some_or_return!(work.iter_mut().find(|v| **v == -1), false) = map;
            }
        }
        true
    };
    return_if!(!enqueue(code, &mut work) || work[0] == -1, device);
    // Enqueuing only fills the unused suffix, so an empty cell ends the walk.
    let mut head = 0;
    while let Some(&map @ 0..) = work.get(head) {
        head += 1;
        let Some(array) = entries(map) else { continue };
        let slots = array.iter().map(|s| s.load(Acquire)).enumerate();
        for (i, item) in slots.filter(|&(_, fd)| fd != -1) {
            let fd = (-2i32).wrapping_sub(item);
            let (next, _, hit) = some_or_return!(unsafe { program(fd, i as i32) }, device);
            let flags = audit::inspect(next.clone(), &[], false).1;
            return_if!(flags & 1 == 0, device);
            return_if!(flags & 2 != 0 && !enqueue(next, &mut work), device);
            matched |= hit;
        }
    }
    result | u8::from(matched)
}
pub(crate) fn current_link() -> *const c_void {
    platform::tls().map_or(core::ptr::null(), |t| t.entry.get().2)
}
pub unsafe fn rs_exec(
    prog: &ProgState,
    ctx: Ptr,
    len: usize,
    out: &mut u64,
    signal: bool,
    link: *const c_void,
) -> i32 {
    let unsupported = -sys::ENOTSUP as i32;
    if signal {
        return_if!(!prog.signal_ready.load(Acquire), unsupported);
        let f = some_or_return!(prog.native(), unsupported);
        *out = unsafe { f(ctx, len) };
        return 0;
    }
    return_if!(prog.is_device(), INVALID);
    let t = some_or_return!(platform::tls(), -sys::ENOSPC as i32);
    let flags = unsafe { async_flags(prog) };
    // Only the outermost invocation may offload or release the shared vCPU.
    let entry = flags & 2 != 0;
    let outer = t.enter(!entry && flags & 1 != 0);
    let saved = t.entry.get();
    // Tail calls inherit the link borrowed by the enclosing callback.
    let link = if link.is_null() { saved.2 } else { link };
    t.entry.set((ctx as u64, len, link));

    let mut val = 0;
    let mut rc = 0;
    if !(outer && entry && unsafe { super::tail::offload(prog, ctx, len, None, flags) }) {
        if let Some(f) = prog.native() {
            val = unsafe { f(ctx, len) };
        } else {
            rc = unsafe { ebpf_exec(prog.vm.cast(), ctx, len, &mut val) };
        }
        val = t.tail.take().unwrap_or(val);
    }
    *out = val;
    if outer {
        t.leave();
    }
    t.entry.set(saved);
    return_if!(rc == 0 || prog.exec_error_logged.load(Relaxed) != 0, rc);
    unsafe { program_error(prog, c"Program %s ebpf_exec failed (%d)", rc, true) }
}
#[cfg(target_os = "linux")]
pub unsafe fn iter_release(p: Program) {
    unsafe { destroy_program(p.cast()) }
}

#[cfg(target_os = "linux")]
pub unsafe fn iter_exec(p: Program, ctx: Ptr, seq: *mut Seq) -> i32 {
    let p = some_or_return!(unsafe { p.as_ref() }, crate::INVALID);
    let t = tls();
    return_if!(t.is_null(), -sys::ENOSPC as i32);
    // An iterator runs in the collector. Only copy_from_user_task reads the target.
    let saved = unsafe { ((*t).sample, (*t).iter) };
    unsafe { ((*t).sample, (*t).iter) = (core::ptr::null(), seq.cast()) };
    let rc = unsafe { rs_exec(p, ctx, 16, &mut 0, false, null_mut()) };
    unsafe { ((*t).sample, (*t).iter) = saved };
    rc
}
fn matches_rule(name: &[u8], index: i32, mut hit: impl FnMut(usize, u8) -> bool) -> bool {
    sys::shm::ring().is_some_and(|r| {
        // Count every matching rule, even after a previous rule fired.
        let rules = r.rules.iter().take(r.rule_count as usize).enumerate();
        rules
            .filter(|(_, rule)| rule.matches(name, index))
            .fold(false, |matched, (i, rule)| matched | hit(i, rule.nth))
    })
}
pub(crate) fn trigger(t: &platform::Tls, name: &[u8], index: i32) -> bool {
    let hits: &core::cell::Cell<[u8]> = &t.hits;
    matches_rule(name, index, |i, nth| {
        let counter = some_or_return!(hits.as_slice_of_cells().get(i), false);
        counter.set(counter.get().saturating_add(1));
        counter.get() >= nth
    })
}
extern "C" fn map_ptr_by_fd(fd: u32) -> u64 {
    return_if!(!is_map(fd as i32), u64::MAX);
    fd.into()
}
extern "C" fn map_val(map: u64) -> u64 {
    // Keep the large relocation scratch off the common stack frame.
    #[inline(never)]
    fn first<const N: usize>(fd: i32, size: usize) -> u64 {
        return_if!(size > N * 8, 0);
        let mut key = [0u64; N];
        let p = key.as_mut_ptr().cast();
        // Both operations use the live map whose key fits this buffer.
        unsafe {
            return_if!(apply(fd, 4, core::ptr::null(), p, 0, true) < 0, 0);
            lookup(fd, p, false) as u64
        }
    }
    let fd = map as i32;
    let size = some_or_return!(handler_fields(fd, 1, |h| h.attr.key_size as usize), 0);
    return_if!(size <= 512, first::<64>(fd, size));
    first::<512>(fd, size)
}
unsafe fn program(
    fd: i32,
    idx: i32,
) -> Option<(impl ExactSizeIterator<Item = Insn> + Clone, i32, bool)> {
    let h = get(fd, 3)?;
    let code = h.data();
    return_if!(instruction_bytes(code, h.aux)? > h.len, None);
    let hit = idx >= 0 && matches_rule(unsafe { name_bytes(h.name.as_ptr()) }, idx, |_, _| true);
    Some((unsafe { instructions(code, h.aux) }, h.ty, hit))
}
pub unsafe fn bpftime_is_map_referenced_by_prog(fd: i32) -> i32 {
    return_if!(!is_map(fd), 0);
    live_fds()
        .filter_map(|i| unsafe { program(i, -1) })
        .any(|(code, _, _)| audit::map_fds(code, true).any(|map| map == fd))
        .into()
}
extern "C" fn in_segment(_: Ptr, addr: u64, n: u64) -> bool {
    segment::bounds(addr, n)
}
pub unsafe fn load_program(p: &mut ProgState) -> i32 {
    p.ticket = fd_ticket(p.fd);
    let cfg = unsafe { &*config_ptr() };
    let groups = [
        cfg.enable_kernel_helper_group.then_some(1),
        cfg.enable_shm_maps_helper_group.then_some(2),
        cfg.enable_ufunc_helper_group.then_some(3),
    ];
    unsafe { register_groups(p, groups.into_iter().flatten()) };
    #[cfg(feature = "llvm-aot")]
    if cfg.jit_enabled && !p.is_device() {
        if let Some(h) = get(p.fd, 3).filter(|h| h.value != 0 || h.aot_len != 0) {
            let (bytes, len) = object(h).unwrap_or((null_mut(), 0));
            return unsafe { bpftime_rs_prog_aot(p, bytes, len) };
        }
    }
    let vm = cfg.vm_name.as_ptr();
    unsafe { rs_load(p, false, if cfg.jit_enabled { vm } else { null_mut() }) }
}
