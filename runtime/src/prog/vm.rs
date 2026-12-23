// SPDX-License-Identifier: MIT
//! Program loading, execution, relocation and async eligibility.
use super::{
    audit::{self, Insn},
    instruction_bytes,
};
use crate::{
    shm::{handler_manager, segment},
    sys::{self, load32, platform, EINVAL},
    *,
};
use core::sync::atomic::{Ordering::*, *};
// The caller supplies count readable ebpf_inst words. Copy each word by
// value: the async audit can also read shared memory, never a Rust slice.
unsafe fn instructions(p: *const u8, n: usize) -> impl ExactSizeIterator<Item = Insn> + Clone {
    let len = instruction_bytes(p, n).map_or(0, |_| n);
    (0..len).map(move |i| p.cast::<Insn>().add(i).read_unaligned())
}
pub fn audit_async(words: &[u64]) -> u8 {
    let code = unsafe { instructions(words.as_ptr().cast(), words.len()) };
    audit::inspect(code, &[], false).1
}
record!(ProgState {
    owner: *const u8, next: *const u8, name: Name, data: *mut u8, count: usize, vm: *mut c_void, native: Native,
    loaded: bool, signal_ready: bool, aot: bool, fd: i32, async_bits: u8, cuda: bool, rocm: bool,
    exec_error_logged: AtomicU32, ticket: u64, async_cache: AtomicU64, helpers: [u8; 1024],
});
pub(crate) type Program = *mut ProgState;
type Native = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
use bpftime_vm::*;

impl ProgState {
    fn code_len(&self) -> Option<u32> {
        return_if!(!self.data.cast::<Insn>().is_aligned(), None);
        instruction_bytes(self.data, self.count)?.try_into().ok()
    }
}

// The nonmoving owner retains the name and private instruction copy until destruction.
pub unsafe fn rs_prog_init(p: &mut ProgState, backend: Name) {
    let name = name_bytes(p.name);
    p.cuda &= name.starts_with(b"cuda__");
    p.rocm &= name.ends_with(b"__rocm");
    p.fd = -1;
    p.ticket = 0;
    if p.count != 0 {
        return_if!(p.code_len().is_none());
        let code = core::slice::from_raw_parts_mut(p.data.cast(), p.count);
        audit::neutralize(code);
    }
    p.vm = ebpf_create(backend).cast();
    if let Some(vm) = p.vm.cast::<Vm>().as_mut() {
        vm.set_data_bounds_check(Some(in_segment));
        vm.set_lddw_helpers(Some(map_ptr_by_fd), None, Some(map_val), None, None);
    }
}

pub unsafe fn register_helper(p: &mut ProgState, id: u32, name: Name, func: Ptr) -> i32 {
    let slot = some_or_return!(p.helpers.get_mut(id as usize), INVALID);
    let vm = some_or_return!(p.vm.cast::<Vm>().as_mut(), -1);
    let label = if name.is_null() {
        c""
    } else {
        CStr::from_ptr(name)
    };
    let rc = vm.register(id, label, func);
    if rc == 0 {
        p.signal_ready = false;
        *slot = audit::registered(signal_safe(id, func.cast()));
    }
    rc
}
#[cold]
unsafe fn program_error(p: &ProgState, fmt: &CStr, rc: i32, once: bool) {
    let Some(ring) = LOG_RING.load(Acquire).as_ref() else {
        return;
    };
    return_if!(once && p.exec_error_logged.swap(1, Ordering::Relaxed) != 0);
    log_named(ring, 4, fmt, name_bytes(p.name), rc as u64);
}
pub unsafe fn bpftime_init_standalone(p: &mut ProgState) -> Name {
    let vm = (*config_ptr()).vm_name.as_ptr();
    rs_prog_init(p, vm);
    register_group(p, 1);
    register_group(p, 2);
    vm
}
unsafe fn register_group(p: &mut ProgState, id: u32) {
    for h in helper_entries(id) {
        register_helper(p, h.id, h.name, h.func as Ptr);
    }
}

pub unsafe fn bpftime_rs_prog_aot(p: &mut ProgState, data: *const u8, len: usize) -> i32 {
    p.reset(true);
    p.native = None;
    p.loaded = false;
    let vm = p.vm.cast::<Vm>().as_mut();
    let Some(f) = vm.and_then(|v| v.load_aot_object(data, len)) else {
        program_error(p, c"Program %s AOT load failed", -1, false);
        return -1;
    };
    p.native = Some(f);
    p.loaded = true;
    0
}
pub unsafe fn rs_prog_unload(p: &mut ProgState, destroy: bool) -> i32 {
    p.signal_ready = false;
    p.loaded = false;
    if destroy || p.aot || p.native.is_none() {
        p.native = None;
        if let Some(vm) = p.vm.cast::<Vm>().as_mut() {
            vm.unload();
        }
    }
    if destroy {
        ebpf_destroy(p.vm.cast());
    }
    0
}
pub unsafe fn rs_load(p: Program, signal: bool, backend: Name) -> i32 {
    return_if!(p.is_null() || !p.is_aligned(), INVALID);
    let len = some_or_return!((*p).code_len(), INVALID);
    let device = (*p).cuda || (*p).rocm;
    let vm = (*p).vm.cast::<Vm>();
    // Additional links must not write state visible to armed traps.
    let jit = match signal {
        true if (*p).signal_ready => return 0,
        true if !(*p).loaded => return INVALID,
        // The VM still reports uBPF when the signal handler runs an AOT image.
        true if (*p).aot && (*p).native.is_some() => None,
        true => vm.as_ref().map(|_| Vm::NAME.to_bytes()),
        false => {
            (*p).reset(false);
            (*p).loaded = false;
            // Device backends consume the original instructions and resolve their own helpers.
            if !device {
                let rc = ebpf_load(vm, (*p).data, len, None);
                if rc < 0 {
                    program_error(&*p, c"Program %s load failed (%d)", rc, false);
                    return rc;
                }
            }
            (!backend.is_null()).then(|| CStr::from_ptr(backend).to_bytes())
        }
    };
    let words = instructions((*p).data, (*p).count);
    // A signal link requires both the bytecode audit and the actual
    // relocated helper implementations to pass before it can be armed.
    let external = device
        || ((*p).aot && (!signal || vm.as_ref().is_none_or(|v| !v.aot_signal_safe(signal_safe))));
    let (pc, bits) = audit::validate(words.clone(), &(*p).helpers, signal, jit, external);
    let rejected = (pc as usize) < words.len();
    if !signal {
        (*p).async_bits = bits;
        (*p).loaded = !rejected;
    }
    if rejected {
        let name = name_bytes((*p).name);
        log_emit(4, name);
        return -(if signal { sys::ENOTSUP } else { EINVAL }) as i32;
    }
    if !signal || (*p).native.is_none() {
        (*p).native = match jit {
            Some(_) if pc >= 0 => vm.as_mut().and_then(Vm::compile),
            _ => None,
        };
    }
    return_if!(!signal, 0);
    (*p).signal_ready = pc >= 0 && (*p).native.is_some();
    return_if!((*p).signal_ready, 0);
    let rc = -sys::ENOTSUP as i32;
    program_error(&*p, c"Program %s JIT failed, trap rejected", rc, false);
    rc
}
pub(crate) unsafe fn async_flags(p: &ProgState) -> u8 {
    return_if!(
        tls()
            .as_ref()
            .is_none_or(|t| !t.sample.is_null() || !t.iter.is_null()),
        0
    );
    let gen = async_generation();
    return_if!(gen == 0, 0);
    p.flags(gen, || chain_flags(p))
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
        let f = some_or_return!(prog.native.filter(|_| prog.signal_ready), unsupported);
        *out = f(ctx, len);
        return 0;
    }
    return_if!(prog.cuda || prog.rocm, INVALID);
    let flags = async_flags(prog);
    // Tail calls inherit the link borrowed by the enclosing callback.
    let link = if link.is_null() { current_link() } else { link };
    let rc = crate::prog::execute(
        (ctx as u64, len, link),
        flags,
        || super::tail::offload(prog, ctx, len, None, flags),
        |val| match prog.native {
            Some(f) => {
                *val = f(ctx, len);
                0
            }
            None => ebpf_exec(prog.vm.cast(), ctx, len, val),
        },
        |val| *out = val,
    );
    if rc != 0 && prog.exec_error_logged.load(Ordering::Relaxed) == 0 {
        program_error(prog, c"Program %s ebpf_exec failed (%d)", rc, true);
    }
    rc
}
unsafe fn matching_rules(name: Name, index: i32) -> impl Iterator<Item = (usize, u8)> {
    bpftime_async_ring()
        .as_ref()
        .into_iter()
        .flat_map(|r| r.rules.iter().take(r.rule_count as usize))
        .enumerate()
        .filter_map(move |(i, rule)| {
            rule.matches(name_bytes(name), index)
                .then_some((i, rule.nth))
        })
}
pub(crate) unsafe fn trigger(name: Name, index: i32) -> bool {
    let t = some_or_return!(platform::tls(), false);
    let mut trigger = false;
    for (i, nth) in matching_rules(name, index) {
        t.dirty.set(true);
        let hit = t.hits.as_ptr().cast::<u8>().add(i);
        *hit = (*hit).saturating_add(1);
        trigger |= *hit >= nth;
    }
    trigger
}
extern "C" fn map_ptr_by_fd(fd: u32) -> u64 {
    if is_map(fd as i32) {
        fd as u64
    } else {
        u64::MAX
    }
}
extern "C" fn map_val(map: u64) -> u64 {
    unsafe {
        // Keep the large relocation scratch off the common stack frame.
        #[inline(never)]
        unsafe fn first<const N: usize>(fd: i32) -> u64 {
            let mut key = [0u64; N];
            let p = key.as_mut_ptr().cast();
            let rc = apply(fd, 4, core::ptr::null(), p, 0, true);
            return_if!(rc < 0, 0);
            lookup(fd, p, false) as u64
        }
        match get(map as i32, 1).map_or(0, |h| h.attr.key_size) {
            0..=512 => first::<64>(map as i32),
            513..=4096 => first::<512>(map as i32),
            _ => 0,
        }
    }
}
unsafe fn program(
    fd: i32,
    idx: i32,
) -> Option<(impl ExactSizeIterator<Item = Insn> + Clone, i32, bool)> {
    let h = get(fd, 3)?;
    Some((
        instructions(h.data(), h.aux),
        h.ty,
        idx >= 0 && matching_rules(h.name.as_ptr(), idx).next().is_some(),
    ))
}
unsafe fn chain_flags(p: &ProgState) -> u8 {
    handler_manager::async_flags(
        p.fd,
        p.async_bits,
        matching_rules(p.name, -1).next().is_some(),
        |f, i| program(f, i),
        |f| {
            let h = get(f, 1).filter(|h| h.ty == 3)?;
            let p = bpftime_map_storage(f).cast::<u32>();
            Some((0..h.attr.max_ents as usize).map(move |i| load32(p.add(i)) as i32))
        },
    )
}
pub unsafe fn bpftime_is_map_referenced_by_prog(fd: i32) -> i32 {
    return_if!(!is_map(fd), 0);
    live_fds()
        .any(|i| {
            program(i, -1)
                .is_some_and(|(code, _, _)| audit::map_fds(code, true).any(|map| map == fd))
        })
        .into()
}
extern "C" fn in_segment(_: Ptr, addr: u64, n: u64) -> bool {
    segment::bounds(addr, n)
}
pub unsafe fn load_program(p: &mut ProgState) -> i32 {
    p.ticket = fd_ticket(p.fd);
    let cfg = &*config_ptr();
    for (id, on) in [
        (1, cfg.enable_kernel_helper_group),
        (2, cfg.enable_shm_maps_helper_group),
        (3, cfg.enable_ufunc_helper_group),
    ] {
        if on {
            register_group(p, id);
        }
    }
    #[cfg(feature = "llvm-aot")]
    if cfg.jit_enabled && !p.cuda && !p.rocm {
        if let Some(h) = get(p.fd, 3).filter(|h| h.value != 0 || h.aot_len != 0) {
            let (bytes, len) = object(h).unwrap_or((null_mut(), 0));
            return bpftime_rs_prog_aot(p, bytes, len);
        }
    }
    let vm = cfg.vm_name.as_ptr();
    rs_load(p, false, if cfg.jit_enabled { vm } else { null_mut() })
}
