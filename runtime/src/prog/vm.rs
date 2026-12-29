// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Program loading, execution, relocation and async eligibility.
use super::{aot, aot::AotMap, audit, instruction_bytes, tail};
use crate::{helper::algorithms::map_fd, *};
use bpftime_vm::*;
use core::sync::atomic::{Ordering::*, *};
use core::{cell::Cell, ptr::NonNull, slice::from_raw_parts as slice};

const UNSUPPORTED: i32 = -sys::ENOTSUP as i32;

record!(ProgState {
    name: Option<NonNull<c_char>>, data: Option<NonNull<u8>>, count: usize, vm: Option<VmHandle>,
    native: AtomicUsize, aot_map: Option<AotMap>, aot_mask: u64, loaded: bool,
    signal_ready: AtomicBool, aot: bool, fd: i32, async_bits: u8, cuda: bool, rocm: bool,
    exec_error_logged: AtomicU32, ticket: u64, next: Option<NonNull<ProgState>>,
    async_cache: AtomicU64,
}, Default);
pub(crate) type Program = *mut ProgState;
impl ProgState {
    pub(crate) fn register_groups(&mut self, enabled: [bool; GROUPS.len()]) {
        let groups = GROUPS.into_iter().zip(enabled).filter(|&(_, on)| on);
        for entry in groups.flat_map(|(group, _)| group) {
            let func = unsafe { core::mem::transmute::<Ptr, Helper>(entry.func.cast_mut().cast()) };
            register_helper(self, entry.id, unsafe { CStr::from_ptr(entry.name) }, func);
        }
    }
    /// Bind a VM backend and neutralize instructions in the program's private copy.
    // The nonmoving owner retains the name and private instruction copy until destruction.
    pub fn init_vm(&mut self, name: &[u8], code: &mut [Insn], backend: Option<&CStr>) {
        (self.cuda, self.rocm) = crate::device_program(name, self.cuda, self.rocm);
        (self.fd, self.ticket) = (-1, 0);
        (!code.is_empty()).then(|| audit::neutralize(code));
        self.vm = backend.and_then(VmHandle::create);
        if let Some(vm) = self.vm.as_deref_mut() {
            unsafe { vm.set_data_bounds_check(Some(in_segment)) };
            vm.set_lddw_helpers((Some(map_ptr_by_fd), None, Some(map_val), None, None));
        }
    }
    pub fn reset(&mut self, aot: bool) {
        self.signal_ready.store(false, Release);
        (!aot).then(|| (self.aot_mask, self.aot_map) = (0, None));
        (self.aot, self.async_bits) = (aot, 0);
        self.async_cache.store(0, Relaxed);
    }
    pub(super) fn set_native(&self, entry: Option<usize>) {
        self.native.store(entry.unwrap_or(0), Release);
    }
    pub(crate) fn is_device(&self) -> bool {
        self.cuda || self.rocm
    }
    pub(crate) fn name_bytes(&self) -> &[u8] {
        unsafe { name_bytes(self.name.map_or(core::ptr::null(), |ptr| ptr.as_ptr())) }
    }
    pub(crate) fn code_ok(&self) -> bool {
        let raw = some_or_return!(self.data.map(NonNull::as_ptr), false);
        let bytes = instruction_bytes(raw as usize, self.count);
        raw.cast::<Insn>().is_aligned() && bytes.is_some_and(|len| len <= u32::MAX as usize)
    }
}

vm_helper!(tail_call(ctx, array, index, _, _) => tail::run(ctx, map_fd(array), index as i32, |dst| {
    let src = core::ptr::with_exposed_provenance(ctx as usize);
    unsafe { core::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
}) as u64);

// The UAPI id normally determines both the public name and the implementation.
// Keep the historical string aliases and the two private ufunc IDs explicit.
macro_rules! entries {
    (@one $id:ident) => { entries!(@one $id => $id) };
    (@one $id:ident => $f:path) => { entries!(@one $id as $id => $f) };
    (@one $id:ident as $name:ident => $f:path) => {
        entries!(@emit helper::$id, concat!("bpf_", stringify!($name)), $f)
    };
    (@private $($id:literal => $f:ident),*) => {
        &[$(entries!(@emit $id, stringify!($f), $f)),*]
    };
    (@emit $id:expr, $name:expr, $f:path) => {
        HelperEntry {
            id: $id as u32,
            name: concat!($name, "\0").as_ptr().cast(),
            // Erase the signature for registration only. The VM supplies the registers.
            func: $f as *const (),
        }
    };
    ($($(#[$attr:meta])* $id:ident $(as $alias:ident)? $(=> $f:path)?),* $(,)?) => {
        &[$($(#[$attr])* entries!(@one $id $(as $alias)? $(=> $f)?)),*]
    };
}

// Kernel, shared maps, then ufuncs. Both loaders use this same order.
const GROUPS: [&[HelperEntry]; 3] = [
    entries! {
        probe_read,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        get_numa_node_id,
        get_smp_processor_id, csum_diff, xdp_adjust_head, xdp_adjust_tail,
        probe_read_kernel => probe_read, probe_read_user => probe_read,
        ktime_get_ns, ktime_get_boot_ns, ktime_get_tai_ns,
        snprintf, trace_printk, trace_vprintk,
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
    },
    entries! {
        map_lookup_elem, map_update_elem, map_delete_elem, map_push_elem,
        map_pop_elem, map_peek_elem, map_lookup_percpu_elem,
    },
    entries! { @private 1001 => __ebpf_call_find_ufunc_id, 1000 => __ebpf_call_ufunc_dispatcher },
];

pub fn helper_entries(group: u32) -> &'static [HelperEntry] {
    // Public group numbers are one-based. Zero and unknown groups are empty.
    GROUPS
        .get(group.wrapping_sub(1) as usize)
        .map_or(&[], |entries| *entries)
}

pub(crate) fn signal_safe(id: u32, addr: usize) -> bool {
    let has = |entry: &HelperEntry| entry.id == id && entry.func as usize == addr;
    (matches!(id, 58 | 173 | 174 | 187) && GROUPS[0].iter().any(has)) || allow_helper(id, addr)
}

/// Register a safe BPF helper callback by UAPI id, invalidating any prior load.
pub fn register_helper(prog: &mut ProgState, id: u32, name: &'static CStr, func: Helper) -> i32 {
    return_if!(id >= 1024, INVALID);
    // The live VM retains the supplied label and function until destruction.
    let vm = some_or_return!(prog.vm.as_deref_mut(), -1);
    let rc = vm.register(id, name, func);
    if rc == 0 {
        prog.loaded = false;
        prog.signal_ready.store(false, Release);
    }
    rc
}
#[cold]
pub(super) fn program_error(prog: &ProgState, fmt: &CStr, rc: i32, once: bool) -> i32 {
    return_if!(once && prog.exec_error_logged.swap(1, Relaxed) != 0, rc);
    with_log_ring(|ring| log_named(ring, 4, fmt, prog.name_bytes(), rc as u64));
    rc
}

fn run_reps(fd: i32, buf: &mut [u8], rep: u32, mode: u8) -> Result<(u64, u64), i32> {
    let (kind, test_run) = (mode & 3, mode & 3 == 3);
    let cpu = test_run.then(execution_tls).flatten();
    return_if!(test_run && cpu.is_none(), Err(-sys::ENOSPC as i32));
    let hdr = handler_fields(fd, 3, Handler::snapshot).ok_or(-sys::EBADF)?;
    let insns = hdr.insns().ok_or(-sys::EFAULT as i32)?;
    let prog = StandaloneProg::alloc(fd, hdr.label_cstr().to_bytes(), insns, mode & 12)?;
    let state = unsafe { &mut *prog.0 };
    (kind != 3).then(|| state.register_groups([true, true, false]));
    // Borrow AOT bytes only after standalone VM setup; all modes share one unload.
    let aot_load = |obj: sys::ShmSlice<'_>| aot::load_input(state, obj.input());
    let rc = match kind {
        3 => load_program(state),
        2 => get(fd, 3).and_then(object_slice).map_or(MISSING, aot_load),
        _ => load_prog(Ok(state), kind == 1 && !config_ptr().is_null()),
    };
    return_if!(kind == 2 && rc == MISSING, Err(MISSING));
    return_if!(rc < 0, Err(INVALID));
    let (outer, mut ret, start) = (cpu.filter(|tls| tls.enter(false)), 0, clock(1));
    let mut run = || (0..rep).all(|_| unsafe { rs_exec(state, buf, &mut ret, false) } >= 0);
    let ok = if test_run {
        with_tail_cache(run)
    } else {
        run()
    };
    let ns = clock(1).wrapping_sub(start) / u64::from(rep.max(1));
    if let Some(tls_cpu) = outer {
        tls_cpu.leave();
    }
    ok.then_some((ret, ns))
        .ok_or(if test_run { INVALID } else { -sys::abi::EIO })
}

/// Run published program `fd` `rep` times and return the program result and average runtime in ns.
/// `mode & 3`: 0=interp, 1=JIT, 2=AOT, 3=test_run; bits 2..4=CUDA/ROCm.
/// # Safety
/// Executes native AOT/JIT code from SHM against `buf`; SHM code must be trusted and match ABI.
pub unsafe fn run_program(fd: i32, buf: &mut [u8], rep: u32, mode: u8) -> Result<(u64, u64), i32> {
    run_reps(fd, buf, rep, mode)
}

pub use aot::load_aot_bytes;
pub fn rs_prog_unload(prog: &mut ProgState, destroy: bool) -> i32 {
    prog.signal_ready.store(false, Release);
    prog.loaded = false;
    return_if!(!destroy && !prog.aot && prog.native.load(Acquire) != 0, 0);
    prog.set_native(None);
    (prog.aot_mask, prog.aot_map) = (0, None);
    if destroy {
        prog.vm = None;
    } else if let Some(vm) = prog.vm.as_deref_mut() {
        vm.unload();
    }
    0
}
/// Initial loading takes exclusive `&mut ProgState`; signal promotion
/// serializes against other signal loads while allowing concurrent execution.
pub(crate) fn load_prog(mut target: Result<&mut ProgState, &ProgState>, jit: bool) -> i32 {
    let state = target.as_deref().unwrap_or_else(|&st| st);
    return_if!(!state.code_ok(), INVALID);
    let msg = c"Program %s JIT failed, trap rejected";
    let reject = |st: &ProgState| program_error(st, msg, UNSUPPORTED, false);
    let signal = target.is_err();
    let ptr = state.data.map_or(null_mut(), NonNull::as_ptr).cast();
    let insns = unsafe { slice(ptr, state.count) };
    match &mut target {
        Err(st) => {
            return_if!(st.signal_ready.load(Acquire), 0);
            return_if!(!st.loaded, INVALID);
            return_if!(st.is_device(), reject(st));
        }
        Ok(st) => {
            st.reset(false);
            // Device backends consume the original instructions and resolve their own helpers.
            if st.is_device() {
                st.set_native(None);
                st.loaded = true;
                return 0;
            }
            let rc = st.vm.as_deref_mut().map_or(-1, |vm| vm.load_insns(insns));
            let err = c"Program %s load failed (%d)";
            return_if!(rc < 0, program_error(st, err, rc, false));
        }
    }
    // Both paths audit the same private bytecode. Only the initial load may
    // mutate ordinary fields. Signal promotion publishes through atomics.
    let state = target.as_deref().unwrap_or_else(|&st| st);
    let vm = some_or_return!(state.vm.as_deref(), UNSUPPORTED);
    // AOT also needs an audit of the relocated helper implementations.
    let bad_aot = signal && state.aot && !aot::signal_safe(state, vm, signal_safe);
    return_if!(bad_aot, reject(state));
    let ok = |id| {
        vm.helper(Some(id))
            .is_some_and(|(_, addr)| !signal || signal_safe(id, addr))
    };
    let (pc, bits) = audit::inspect(insns.iter().copied(), signal, ok);
    if pc < insns.len() {
        log_emit(4, state.name_bytes());
        return if signal { UNSUPPORTED } else { INVALID };
    }
    let safe = !state.aot && (signal || jit) && audit::ubpf_jit_safe(insns.iter().copied());
    if !signal || state.native.load(Acquire) == 0 {
        let entry = safe.then_some(vm).and_then(|cur| unsafe { cur.compile() });
        return_if!(signal && entry.is_none(), reject(state));
        state.set_native(entry.map(|func| func as usize));
    }
    match target {
        Err(st) => st.signal_ready.store(true, Release),
        Ok(st) => (st.async_bits, st.loaded) = (bits, true),
    }
    0
}

fn async_flags(prog: &ProgState) -> u8 {
    let gen = async_generation();
    let state = some_or_return!(sys::task::thread_state(), 0);
    let busy = !state.sample.get().is_null() || !state.iter.get().is_null();
    return_if!(gen == 0 || busy, 0);
    // The low four bits hold the eligibility flags for this array generation.
    let old = prog.async_cache.load(Acquire);
    return_if!(old >> 4 == gen, old as u8 & 15);
    let flags = chain_flags(prog) & 15;
    prog.async_cache.store(gen << 4 | flags as u64, Release);
    flags
}

// Follow tail calls through at most sixteen distinct program arrays.
// A kernel fd or an incomplete chain makes the whole chain ineligible.
fn chain_flags(prog: &ProgState) -> u8 {
    let (bits, ok) = (prog.async_bits, prog.async_bits & 1 != 0);
    let ring = some_or_return!(shm::async_ring::ring(), 0);
    let rules = ring.rules.iter().take(ring.rule_count as usize);
    let matches = |name: &[u8], index| rules.clone().any(|rule| rule.matches(name, index));
    let has_array =
        |fd| map::with_slab(fd, |slab| slab.descriptors(PROG_ARRAY).is_some()).unwrap_or(false);
    let hdr = some_or_return!(get(prog.fd, 3), 0);
    let code = some_or_return!(hdr.insn_words(), 0);
    let device = u8::from(bits & 4 != 0 && matches!(hdr.ty, 2 | 7)) << 3;
    let entry = ok && matches(prog.name_bytes(), -1);
    let result = device | (u8::from(entry) << 1) | (u8::from(ok) << 2);
    return_if!(bits & 2 == 0, result);
    let (mut matched, mut work, mut head) = (false, [-1; 16], 0);
    let enqueue = |code, work: &mut [i32]| {
        for map in audit::map_fds(code, false).filter(|&fd| fd >= 0 && has_array(fd)) {
            if !work.contains(&map) {
                *some_or_return!(work.iter_mut().find(|slot| **slot == -1), false) = map;
            }
        }
        true
    };
    return_if!(!enqueue(code, &mut work) || work[0] == -1, device);
    // Enqueuing only fills the unused suffix, so an empty cell ends the walk.
    while let Some(&map @ 0..) = work.get(head) {
        head += 1;
        let step = map::with_slab(map, |slab| {
            let array = some_or_return!(slab.descriptors(PROG_ARRAY), true);
            let slots = array.iter().map(|slot| slot.load(Acquire)).enumerate();
            for (idx, item) in slots.filter(|&(_, fd)| fd != -1) {
                let target = some_or_return!(get((-2i32).wrapping_sub(item), 3), false);
                let next = some_or_return!(target.insn_words(), false);
                let flags = audit::inspect(next.clone(), false, |_| true).1;
                let bad = flags & 1 == 0 || (flags & 2 != 0 && !enqueue(next, &mut work));
                return_if!(bad, false);
                matched |= matches(target.label_cstr().to_bytes(), idx as i32);
            }
            true
        });
        return_if!(step == Some(false), device);
    }
    result | u8::from(matched)
}
unsafe fn exec_one(prog: &ProgState, mem: &mut [u8], signal: bool) -> Result<u64, i32> {
    // Only a null pointer or a live VM entry with the C signature is published.
    let entry = unsafe { core::mem::transmute::<usize, Option<Entry>>(prog.native.load(Acquire)) };
    if let Some(func) = entry {
        let raw = mem.as_mut_ptr().cast();
        let ptr = if mem.is_empty() { Ptr::default() } else { raw };
        return Ok(unsafe { func(ptr, mem.len()) });
    }
    return_if!(signal || prog.aot, Err(-1));
    prog.vm.as_deref().map_or(Err(-1), |vm| vm.exec(mem))
}
// Unbounded per-invocation cache for unattached userspace tail-call targets.
type Cache = Cell<Option<NonNull<ProgState>>>;
unsafe fn drop_targets(mut node: Option<NonNull<ProgState>>) {
    while let Some(cur) = node {
        node = unsafe { cur.as_ref().next };
        unsafe { attach::owner::destroy_program(cur.as_ptr()) };
    }
}
pub(crate) fn with_tail_cache<R>(run: impl FnOnce() -> R) -> R {
    let state = some_or_return!(sys::task::thread_state(), run());
    let head = Cache::new(None);
    let prev = state.cache.replace(core::ptr::from_ref(&head).cast());
    let res = run();
    state.cache.set(prev);
    unsafe { drop_targets(head.get()) };
    res
}
pub(super) fn with_pending<R>(read: impl FnOnce(&tail::Pending) -> R) -> Option<R> {
    let addr = sys::platform::tls()?.tail.get()? as usize;
    unsafe { core::ptr::with_exposed_provenance::<tail::Pending>(addr).as_ref() }.map(read)
}
pub(super) fn resolve_tail(fd: i32) -> Option<Result<NonNull<ProgState>, i32>> {
    let cache = sys::task::thread_state()?.cache.get().cast::<Cache>();
    let head = unsafe { cache.as_ref() }.and_then(Cell::get);
    let next_of = |cur: &NonNull<ProgState>| unsafe { cur.as_ref().next };
    let same = |cur: &NonNull<ProgState>| {
        let st = unsafe { cur.as_ref() };
        st.fd == fd && st.ticket == fd_ticket(fd)
    };
    let mut target = core::iter::successors(head, next_of).find(same).ok_or(fd);
    if target.is_err() && (!cache.is_null() || attached_program(fd, |_| ()).is_none()) {
        return_if!(sys::task::active(), None);
        let next = unsafe { create_program(fd).as_mut() }?;
        if let Some(slot) = unsafe { cache.as_ref() } {
            next.next = slot.replace(Some(NonNull::from(&*next)));
        }
        target = Ok(NonNull::from(next));
    }
    Some(target)
}
const EXEC_ERR: &CStr = c"Program %s ebpf_exec failed (%d)";
/// Run the program and iterative userspace/kernel tail calls on one bounded stack.
fn exec_loop(
    prog: &ProgState,
    mut cur_mem: &mut [u8],
    out: &mut u64,
    signal: bool,
    mut step: impl FnMut(&ProgState, &mut [u8], bool) -> Result<u64, i32>,
) -> i32 {
    if signal {
        return_if!(!prog.signal_ready.load(Acquire), UNSUPPORTED);
        *out = some_or_return!(step(prog, cur_mem, true).ok(), UNSUPPORTED);
        return 0;
    }
    return_if!(prog.is_device(), INVALID);
    let fail = |rc, target: &ProgState| program_error(target, EXEC_ERR, rc, true);
    let cpu = some_or_return!(sys::platform::tls(), fail(-sys::ENOSPC as i32, prog));
    let (flags, thread) = (async_flags(prog), sys::task::thread_state());
    let (depth, uncached) =
        thread.map_or((0, true), |st| (st.depth.get(), st.cache.get().is_null()));
    // Only the outermost invocation may offload or release the shared vCPU.
    let (entry, saved) = (flags & 2 != 0, cpu.entry.get());
    let outer = cpu.enter(!entry && flags & 1 != 0);
    // Tail calls inherit the link borrowed by the enclosing callback.
    let pending = tail::Pending::default();
    pending.target.set(Some(Ok(NonNull::from(prog))));
    let pend_addr = core::ptr::from_ref(&pending) as usize as u64;
    let saved_tail = cpu.tail.replace(Some(pend_addr));
    let (mut val, mut may_offload, mut rc) = (0, outer && entry, 0);
    while let Some(target) = pending.target.take() {
        let (hop_index, mut scratch) = (pending.index.get(), pending.scratch.get());
        let off = hop_index.and(pending.ctx_off.get()).unwrap_or(0);
        let hop_mem: &mut [u8] = if hop_index.is_some() && pending.ctx_off.get().is_none() {
            scratch.as_flattened_mut()
        } else if let Some(next) = cur_mem.get_mut(off..) {
            cur_mem = next;
            cur_mem
        } else {
            rc = -1;
            break;
        };
        let raw = hop_mem.as_ptr() as u64;
        let base = if hop_mem.is_empty() { 0 } else { raw };
        cpu.entry.set((base, hop_mem.len(), saved.2));
        pending.ret.set(None);
        let mut run_one = |target_prog: &ProgState| {
            let hop_flags = hop_index.map_or(flags, |_| async_flags(target_prog));
            let label = hop_index.map_or(&[][..], |_| target_prog.name_bytes());
            let try_off = may_offload && hop_mem.len() <= 320;
            if try_off && tail::offload(target_prog, label, hop_mem, hop_index, hop_flags) {
                val = 0;
                return 0;
            }
            let res = step(target_prog, hop_mem, false);
            val = pending.ret.get().unwrap_or(res.unwrap_or(0));
            res.map_or_else(|err| fail(err, target_prog), |_| 0)
        };
        match target {
            Err(fd) => rc = attached_program(fd, run_one).unwrap_or(-1),
            Ok(ptr) => {
                rc = run_one(unsafe { ptr.as_ref() });
                (hop_index.is_some() && uncached).then(|| unsafe { drop_targets(Some(ptr)) });
            }
        }
        let Some(st) = thread.filter(|_| rc == 0 && pending.target.get().is_some()) else {
            break;
        };
        st.depth.set(st.depth.get() + 1);
        may_offload = true;
    }
    *out = val;
    if let Some(st) = thread {
        st.depth.set(depth);
    }
    outer.then(|| cpu.leave());
    cpu.tail.set(saved_tail);
    cpu.entry.set(saved);
    rc
}
/// # Safety
/// `mem` must satisfy the program's expected context layout and native/AOT code must be trusted.
pub unsafe fn rs_exec(prog: &ProgState, mem: &mut [u8], out: &mut u64, sig: bool) -> i32 {
    exec_loop(prog, mem, out, sig, |cur, buf, fl| unsafe {
        exec_one(cur, buf, fl)
    })
}
extern "C" fn map_ptr_by_fd(fd: u32) -> u64 {
    return_if!(!is_map(fd as i32), u64::MAX);
    fd.into()
}
extern "C" fn map_val(map: u64) -> u64 {
    // Keep the large relocation scratch off the common stack frame.
    #[inline(never)]
    fn first(fd: i32, size: usize) -> u64 {
        return_if!(size > 4096, 0);
        let mut key = [0u64; 512];
        let ptr = key.as_mut_ptr().cast();
        // Both operations use the live map whose key fits this buffer.
        return_if!(unsafe { apply(fd, 4, Key::default(), ptr, 0, true) } < 0, 0);
        unsafe { lookup(fd, ptr, i32::MIN, &mut 0) as u64 }
    }
    let fd = map as i32;
    handler_fields(fd, 1, |hdr| hdr.attr.key_size as usize).map_or(0, |size| first(fd, size))
}
pub fn bpftime_is_map_referenced_by_prog(fd: i32) -> i32 {
    return_if!(!is_map(fd), 0);
    let has = |code| audit::map_fds(code, true).any(|id| id == fd);
    let refs = |hdr: &Handler| hdr.insn_words().is_some_and(has);
    live_fds().filter_map(|id| get(id, 3)).any(refs).into()
}
extern "C" fn in_segment(_: Ptr, addr: u64, n: u64) -> bool {
    shm::segment::bounds(addr, n)
}
pub(crate) fn load_program(prog: &mut ProgState) -> i32 {
    prog.ticket = fd_ticket(prog.fd);
    let (groups, jit) = with_config(|cfg| (config::helper_groups(cfg), cfg.jit_enabled));
    prog.register_groups(groups);
    #[cfg(feature = "llvm-aot")]
    if jit && !prog.is_device() {
        if let Some(slot) = get(prog.fd, 3).filter(|slot| slot.value != 0 || slot.aot_len != 0) {
            let input = object_slice(slot).map_or(sys::Input::Local(&[]), |obj| obj.input());
            return aot::load_input(prog, input);
        }
    }
    load_prog(Ok(prog), jit)
}
