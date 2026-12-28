// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Program loading, execution, relocation and async eligibility.
use super::{aot, aot::AotMap, aot::EMPTY_AOT, audit, instruction_bytes, tail};
use crate::{helper::adapters::words as instructions, helper::algorithms::map_fd, map::Key, *};
use bpftime_vm::*;
use core::ptr::NonNull;
use core::slice::from_raw_parts as slice;
use core::sync::atomic::{Ordering::*, *};

const UNSUPPORTED: i32 = -sys::ENOTSUP as i32;

record!(ProgState {
    owner: Key, next: Key, name: Name, data: *mut u8, count: usize, vm: Option<VmHandle>, native: AtomicNative,
    aot_map: AotMap, aot_mask: u64,
    loaded: bool, signal_ready: AtomicBool, aot: bool, fd: i32, async_bits: u8, cuda: bool, rocm: bool,
    exec_error_logged: AtomicU32, ticket: u64, async_cache: AtomicU64,
});
pub(crate) type Program = *mut ProgState;
type AtomicNative = AtomicPtr<c_void>;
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
        if !code.is_empty() {
            audit::neutralize(code);
        }
        self.vm = backend.and_then(VmHandle::create);
        if let Some(vm) = self.vm.as_deref_mut() {
            unsafe { vm.set_data_bounds_check(Some(in_segment)) };
            vm.set_lddw_helpers((Some(map_ptr_by_fd), None, Some(map_val), None, None));
        }
    }

    pub fn reset(&mut self, aot: bool) {
        self.signal_ready.store(false, Release);
        if !aot {
            (self.aot_mask, self.aot_map) = (0, EMPTY_AOT);
        }
        (self.aot, self.async_bits) = (aot, 0);
        self.async_cache.store(0, Relaxed);
    }

    pub(super) fn set_native(&self, entry: Option<usize>) {
        self.native.store(entry.unwrap_or(0) as Ptr, Release);
    }
    pub(crate) fn is_device(&self) -> bool {
        self.cuda || self.rocm
    }
    pub(crate) fn code_ok(&self) -> bool {
        self.data.cast::<Insn>().is_aligned()
            && instruction_bytes(self.data, self.count).is_some_and(|n| u32::try_from(n).is_ok())
    }
}

vm_helper!(tail_call(ctx, array, index, _, _) =>
    unsafe { tail::run(ctx, map_fd(array), index as i32) } as u64);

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
    let index = group.wrapping_sub(1) as usize;
    GROUPS.get(index).copied().unwrap_or_default()
}

pub(crate) fn signal_safe(id: u32, addr: *const c_void) -> bool {
    let in_base = GROUPS[0]
        .iter()
        .any(|entry| entry.id == id && entry.func.cast() == addr);
    (matches!(id, 58 | 173 | 174 | 187) && in_base) || allow_helper(id, addr.cast_mut())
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
pub(super) fn program_error(p: &ProgState, fmt: &CStr, rc: i32, once: bool) -> i32 {
    let ring = some_or_return!(unsafe { LOG_RING.load(Acquire).as_ref() }, rc);
    return_if!(once && p.exec_error_logged.swap(1, Relaxed) != 0, rc);
    log_named(ring, 4, fmt, unsafe { name_bytes(p.name) }, rc as u64);
    rc
}

fn run_reps(fd: i32, buf: &mut [u8], rep: u32, mode: u8) -> Result<(u64, u64), i32> {
    let (kind, test_run) = (mode & 3, mode & 3 == 3);
    let pair = || execution_tls().zip(NonNull::new(helper_tls()));
    let tls = test_run.then(pair).flatten();
    return_if!(test_run && tls.is_none(), Err(-sys::ENOSPC as i32));
    let hdr = handler_fields(fd, 3, Handler::snapshot).ok_or(-sys::EBADF)?;
    let insns = hdr.insns().ok_or(-sys::EFAULT as i32)?;
    let label = unsafe { name_bytes(hdr.name.as_ptr()) };
    let prog = StandaloneProg::alloc(fd, label, insns, mode & 12)?;
    let state = unsafe { &mut *prog.0 };
    (kind != 3).then(|| state.register_groups([true, true, false]));
    // Borrow AOT bytes only after standalone VM setup; all modes share one unload.
    let rc = match kind {
        3 => load_program(state),
        2 => match get(fd, 3).and_then(object) {
            Some((obj, len)) => unsafe { bpftime_rs_prog_aot(state, obj, len) },
            None => MISSING,
        },
        _ => load_prog(Ok(state), kind == 1 && !config_ptr().is_null()),
    };
    return_if!(kind == 2 && rc == MISSING, Err(MISSING));
    return_if!(rc < 0, Err(INVALID));
    let (mut ret, mut head, mut start) = (0, core::ptr::without_provenance(0), clock(1));
    let saved = tls.map(|(cpu, helpers)| {
        start = clock(1);
        let prev = unsafe { (&raw mut (*helpers.as_ptr()).cache).replace(&raw mut head) };
        (cpu.enter(false), prev)
    });
    let ok = (0..rep).all(|_| unsafe { rs_exec(state, buf, &mut ret, false) } >= 0);
    let ns = clock(1).wrapping_sub(start) / u64::from(rep.max(1));
    if let Some(((cpu, helpers), (outer, prev))) = tls.zip(saved) {
        unsafe { (&raw mut (*helpers.as_ptr()).cache).write(prev) };
        unsafe { tail::drop_targets(NonNull::new(head.cast_mut().cast())) };
        outer.then(|| cpu.leave());
    }
    let miss = if test_run { INVALID } else { -sys::abi::EIO };
    ok.then_some((ret, ns)).ok_or(miss)
}

/// Run published program `fd` `rep` times and return the program result and average runtime in ns.
/// `mode & 3`: 0=interp, 1=JIT, 2=AOT, 3=test_run; bits 2..4=CUDA/ROCm.
/// # Safety
/// Executes native AOT/JIT code from SHM against `buf`; SHM code must be trusted and match ABI.
pub unsafe fn run_program(fd: i32, buf: &mut [u8], rep: u32, mode: u8) -> Result<(u64, u64), i32> {
    run_reps(fd, buf, rep, mode)
}

pub use aot::bpftime_rs_prog_aot;
pub fn rs_prog_unload(p: &mut ProgState, destroy: bool) -> i32 {
    p.signal_ready.store(false, Release);
    p.loaded = false;
    return_if!(!destroy && !p.aot && !p.native.load(Acquire).is_null(), 0);
    p.set_native(None);
    (p.aot_mask, p.aot_map) = (0, EMPTY_AOT);
    if destroy {
        p.vm = None;
    } else if let Some(vm) = p.vm.as_deref_mut() {
        vm.unload();
    }
    0
}
/// Initial loading takes exclusive `&mut ProgState`; signal promotion
/// serializes against other signal loads while allowing concurrent execution.
pub(crate) fn load_prog(mut target: Result<&mut ProgState, &ProgState>, jit: bool) -> i32 {
    let state = target.as_deref().unwrap_or_else(|&s| s);
    return_if!(!state.code_ok(), INVALID);
    let msg = c"Program %s JIT failed, trap rejected";
    let reject = |s: &ProgState| program_error(s, msg, UNSUPPORTED, false);
    let signal = target.is_err();
    let insns = unsafe { slice(state.data.cast(), state.count) };
    match &mut target {
        Err(s) => {
            return_if!(s.signal_ready.load(Acquire), 0);
            return_if!(!s.loaded, INVALID);
            return_if!(s.is_device(), reject(s));
        }
        Ok(s) => {
            s.reset(false);
            // Device backends consume the original instructions and resolve their own helpers.
            if s.is_device() {
                s.set_native(None);
                s.loaded = true;
                return 0;
            }
            let rc = s.vm.as_deref_mut().map_or(-1, |v| v.load_insns(insns));
            if rc < 0 {
                return program_error(s, c"Program %s load failed (%d)", rc, false);
            }
        }
    }
    // Both paths audit the same private bytecode. Only the initial load may
    // mutate ordinary fields. Signal promotion publishes through atomics.
    let state = target.as_deref().unwrap_or_else(|&s| s);
    let vm = some_or_return!(state.vm.as_deref(), UNSUPPORTED);
    // AOT also needs an audit of the relocated helper implementations.
    let bad_aot = signal && state.aot && !aot::signal_safe(state, vm, signal_safe);
    return_if!(bad_aot, reject(state));
    let (pc, bits) = audit::inspect(insns.iter().copied(), signal, |id| {
        vm.helper(Some(id))
            .is_some_and(|(_, f)| !signal || signal_safe(id, f as Ptr))
    });
    if pc < insns.len() {
        log_emit(4, unsafe { name_bytes(state.name) });
        return if signal { UNSUPPORTED } else { INVALID };
    }
    let safe = !state.aot && (signal || jit) && audit::ubpf_jit_safe(insns.iter().copied());
    if !signal || state.native.load(Acquire).is_null() {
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

fn async_flags(p: &ProgState) -> u8 {
    let gen = async_generation();
    let t = some_or_return!(unsafe { tls().as_ref() }, 0);
    return_if!(gen == 0 || !t.sample.is_null() || !t.iter.is_null(), 0);
    // The low four bits hold the eligibility flags for this array generation.
    let old = p.async_cache.load(Acquire);
    return_if!(old >> 4 == gen, old as u8 & 15);
    let flags = chain_flags(p) & 15;
    p.async_cache.store(gen << 4 | flags as u64, Release);
    flags
}

// Follow tail calls through at most sixteen distinct program arrays.
// A kernel fd or an incomplete chain makes the whole chain ineligible.
fn chain_flags(p: &ProgState) -> u8 {
    let (bits, ok) = (p.async_bits, p.async_bits & 1 != 0);
    let ring = some_or_return!(sys::shm::ring(), 0);
    let rules = ring.rules.iter().take(ring.rule_count as usize);
    let matches = |name: &[u8], index| rules.clone().any(|r| r.matches(name, index));
    let has_array =
        |fd| map::with_slab(fd, |slab| slab.descriptors(PROG_ARRAY).is_some()).unwrap_or(false);
    let h = some_or_return!(get(p.fd, 3), 0);
    let code = some_or_return!(program(h), 0);
    let device = u8::from(bits & 4 != 0 && matches!(h.ty, 2 | 7)) << 3;
    let entry = ok && matches(unsafe { name_bytes(p.name) }, -1);
    let result = device | (u8::from(entry) << 1) | (u8::from(ok) << 2);
    return_if!(bits & 2 == 0, result);
    let (mut matched, mut work, mut head) = (false, [-1; 16], 0);
    let enqueue = |code, work: &mut [i32]| {
        for map in audit::map_fds(code, false) {
            if map >= 0 && !work.contains(&map) && has_array(map) {
                *some_or_return!(work.iter_mut().find(|v| **v == -1), false) = map;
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
                let next = some_or_return!(program(target), false);
                let flags = audit::inspect(next.clone(), false, |_| true).1;
                let bad = flags & 1 == 0 || (flags & 2 != 0 && !enqueue(next, &mut work));
                return_if!(bad, false);
                matched |= matches(unsafe { name_bytes(target.name.as_ptr()) }, idx as i32);
            }
            true
        });
        return_if!(step == Some(false), device);
    }
    result | u8::from(matched)
}
unsafe fn exec_one(prog: &ProgState, mem: &mut [u8], signal: bool) -> Result<u64, i32> {
    // Only a null pointer or a live VM entry with the C signature is published.
    let entry = unsafe { core::mem::transmute::<Ptr, Option<Entry>>(prog.native.load(Acquire)) };
    if let Some(func) = entry {
        let raw = mem.as_mut_ptr().cast();
        let ptr = if mem.is_empty() { Ptr::default() } else { raw };
        return Ok(unsafe { func(ptr, mem.len()) });
    }
    return_if!(signal || prog.aot, Err(-1));
    prog.vm.as_deref().map_or(Err(-1), |vm| vm.exec(mem))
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
    let (flags, thread) = (async_flags(prog), tls());
    let (depth, uncached) =
        unsafe { thread.as_ref() }.map_or((0, true), |st| (st.depth, st.cache.is_null()));
    // Only the outermost invocation may offload or release the shared vCPU.
    let (entry, saved) = (flags & 2 != 0, cpu.entry.get());
    let outer = cpu.enter(!entry && flags & 1 != 0);
    // Tail calls inherit the link borrowed by the enclosing callback.
    let mut pending = tail::Pending {
        target: Some(Ok(NonNull::from(prog))),
        ..Default::default()
    };
    let pend_addr = core::ptr::from_mut(&mut pending) as usize as u64;
    let saved_tail = cpu.tail.replace(Some(pend_addr));
    let (mut val, mut may_offload, mut rc) = (0, outer && entry, 0);
    while let Some(target) = pending.target.take() {
        let (hop_index, mut scratch) = (pending.index, pending.scratch);
        let hop_mem: &mut [u8] = if hop_index.is_some() && pending.ctx_off.is_none() {
            scratch.as_flattened_mut()
        } else if let Some(next) = cur_mem.get_mut(hop_index.and(pending.ctx_off).unwrap_or(0)..) {
            cur_mem = next;
            cur_mem
        } else {
            rc = -1;
            break;
        };
        let raw = hop_mem.as_ptr() as u64;
        let base = if hop_mem.is_empty() { 0 } else { raw };
        cpu.entry.set((base, hop_mem.len(), saved.2));
        pending.ret = None;
        let mut run_one = |target_prog: &ProgState| {
            let hop_flags = hop_index.map_or(flags, |_| async_flags(target_prog));
            if may_offload && hop_mem.len() <= 320 {
                let label = hop_index.map_or(&[][..], |_| unsafe { name_bytes(target_prog.name) });
                if tail::offload(target_prog, label, hop_mem, hop_index, hop_flags) {
                    val = 0;
                    return 0;
                }
            }
            let res = step(target_prog, hop_mem, false);
            val = pending.ret.unwrap_or(res.unwrap_or(0));
            res.map_or_else(|err| fail(err, target_prog), |_| 0)
        };
        match target {
            Err(fd) => rc = attached_program(fd, run_one).unwrap_or(-1),
            Ok(ptr) => {
                rc = run_one(unsafe { ptr.as_ref() });
                (hop_index.is_some() && uncached).then(|| unsafe { tail::drop_targets(Some(ptr)) });
            }
        }
        let keep = rc == 0 && pending.target.is_some();
        match unsafe { thread.as_mut() }.filter(|_| keep) {
            Some(st) => (st.depth, may_offload) = (st.depth + 1, true),
            None => break,
        }
    }
    *out = val;
    if let Some(st) = unsafe { thread.as_mut() } {
        st.depth = depth;
    }
    outer.then(|| cpu.leave());
    cpu.tail.set(saved_tail);
    cpu.entry.set(saved);
    rc
}
/// # Safety
/// `mem` must satisfy the program's expected context layout and native/AOT code must be trusted.
pub unsafe fn rs_exec(prog: &ProgState, mem: &mut [u8], out: &mut u64, sig: bool) -> i32 {
    exec_loop(prog, mem, out, sig, |cur, buf, flag| unsafe {
        exec_one(cur, buf, flag)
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
        let p = key.as_mut_ptr().cast();
        // Both operations use the live map whose key fits this buffer.
        return_if!(unsafe { apply(fd, 4, Key::default(), p, 0, true) } < 0, 0);
        unsafe { lookup(fd, p, i32::MIN, &mut 0) as u64 }
    }
    let fd = map as i32;
    handler_fields(fd, 1, |h| h.attr.key_size as usize).map_or(0, |size| first(fd, size))
}
// The live handler must cover all instruction words. Copy each by value:
// the async audit can also read shared memory, never a Rust slice.
fn program(h: &Handler) -> Option<impl ExactSizeIterator<Item = Insn> + Clone> {
    let code = h.data();
    return_if!(instruction_bytes(code, h.aux)? > h.len, None);
    Some(unsafe { instructions(code, h.aux) })
}
pub fn bpftime_is_map_referenced_by_prog(fd: i32) -> i32 {
    return_if!(!is_map(fd), 0);
    let references = |h| program(h).is_some_and(|code| audit::map_fds(code, true).any(|m| m == fd));
    live_fds().filter_map(|i| get(i, 3)).any(references).into()
}
extern "C" fn in_segment(_: Ptr, addr: u64, n: u64) -> bool {
    shm::segment::bounds(addr, n)
}
pub(crate) fn load_program(prog: &mut ProgState) -> i32 {
    prog.ticket = fd_ticket(prog.fd);
    let cfg = some_or_return!(unsafe { config_ptr().as_ref() }, INVALID);
    prog.register_groups([
        cfg.enable_kernel_helper_group,
        cfg.enable_shm_maps_helper_group,
        cfg.enable_ufunc_helper_group,
    ]);
    #[cfg(feature = "llvm-aot")]
    if cfg.jit_enabled && !prog.is_device() {
        if let Some(slot) = get(prog.fd, 3).filter(|slot| slot.value != 0 || slot.aot_len != 0) {
            let (ptr, len) = object(slot).unwrap_or((null_mut(), 0));
            return unsafe { bpftime_rs_prog_aot(prog, ptr, len) };
        }
    }
    load_prog(Ok(prog), cfg.jit_enabled)
}
