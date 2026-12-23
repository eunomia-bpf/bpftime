// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Program loading, execution, relocation and async eligibility.
use super::{
    audit::{self, Insn},
    instruction_bytes,
};
use crate::{
    map::Key,
    shm::{handler_manager, segment},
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
    owner: Key, next: Key, name: Name, data: *mut u8, count: usize, vm: Ptr, native: Native,
    loaded: bool, signal_ready: bool, aot: bool, fd: i32, async_bits: u8, cuda: bool, rocm: bool,
    exec_error_logged: AtomicU32, ticket: u64, async_cache: AtomicU64, helpers: [u8; 1024],
});
pub(crate) type Program = *mut ProgState;
type Native = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
use bpftime_vm::*;

impl ProgState {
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

pub unsafe fn register_helper(p: &mut ProgState, id: u32, name: Name, func: Ptr) -> i32 {
    let slot = some_or_return!(p.helpers.get_mut(id as usize), INVALID);
    let vm = some_or_return!(unsafe { p.vm.cast::<Vm>().as_mut() }, -1);
    let label = if name.is_null() {
        c""
    } else {
        unsafe { CStr::from_ptr(name) }
    };
    let rc = unsafe { vm.register(id, label, func) };
    if rc == 0 {
        p.signal_ready = false;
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
pub unsafe fn bpftime_init_standalone(p: &mut ProgState) -> Name {
    let vm = unsafe { (*config_ptr()).vm_name.as_ptr() };
    unsafe { rs_prog_init(p, vm) };
    for h in helper_entries(1).iter().chain(helper_entries(2)) {
        unsafe { register_helper(p, h.id, h.name, h.func as Ptr) };
    }
    vm
}

pub unsafe fn bpftime_rs_prog_aot(p: &mut ProgState, data: Key, len: usize) -> i32 {
    p.reset(true);
    p.loaded = false;
    p.native = None;
    let vm = unsafe { p.vm.cast::<Vm>().as_mut() };
    p.native = vm.and_then(|v| unsafe { v.load_aot_object(data, len) });
    p.loaded = p.native.is_some();
    return_if!(p.loaded, 0);
    unsafe { program_error(p, c"Program %s AOT load failed", -1, false) }
}
pub unsafe fn rs_prog_unload(p: &mut ProgState, destroy: bool) -> i32 {
    p.signal_ready = false;
    p.loaded = false;
    if destroy || p.aot || p.native.is_none() {
        p.native = None;
        if let Some(vm) = unsafe { p.vm.cast::<Vm>().as_mut() } {
            vm.unload();
        }
    }
    if destroy {
        unsafe { ebpf_destroy(p.vm.cast()) };
    }
    0
}
pub unsafe fn rs_load(p: Program, signal: bool, backend: Name) -> i32 {
    return_if!(p.is_null() || !p.is_aligned(), INVALID);
    let len = some_or_return!(unsafe { (*p).code_len() }, INVALID);
    // A second link to an armed trap must not take an exclusive borrow.
    return_if!(signal && unsafe { (*p).signal_ready }, 0);
    return_if!(signal && !unsafe { (*p).loaded }, INVALID);
    let p = unsafe { &mut *p };
    let device = p.is_device();
    let vm = p.vm.cast::<Vm>();
    let unsupported = -sys::ENOTSUP as i32;
    let jit = match signal {
        // The VM still reports uBPF when the signal handler runs an AOT image.
        true if p.aot && p.native.is_some() => None,
        true => unsafe { vm.as_ref() }.map(|_| Vm::NAME.to_bytes()),
        false => {
            p.reset(false);
            p.loaded = false;
            // Device backends consume the original instructions and resolve their own helpers.
            if !device {
                let rc = unsafe { ebpf_load(vm, p.data, len, None) };
                if rc < 0 {
                    return unsafe { program_error(p, c"Program %s load failed (%d)", rc, false) };
                }
            }
            (!backend.is_null()).then(|| unsafe { CStr::from_ptr(backend) }.to_bytes())
        }
    };
    let words = unsafe { instructions(p.data, p.count) };
    // A signal link requires both the bytecode audit and the actual
    // relocated helper implementations to pass before it can be armed.
    let external = device
        || (p.aot
            && (!signal || unsafe { vm.as_ref() }.is_none_or(|v| !v.aot_signal_safe(signal_safe))));
    let (pc, bits) = audit::validate(words, &p.helpers, signal, jit, external);
    let rejected = (pc as usize) < p.count;
    if !signal {
        p.async_bits = bits;
        p.loaded = !rejected;
    }
    if rejected {
        unsafe { log_emit(4, name_bytes(p.name)) };
        return if signal { unsupported } else { INVALID };
    }
    if !signal || p.native.is_none() {
        p.native = match jit {
            Some(_) if pc >= 0 => unsafe { vm.as_mut() }.and_then(Vm::compile),
            _ => None,
        };
    }
    return_if!(!signal, 0);
    p.signal_ready = pc >= 0 && p.native.is_some();
    return_if!(p.signal_ready, 0);
    let msg = c"Program %s JIT failed, trap rejected";
    unsafe { program_error(p, msg, unsupported, false) }
}
pub(crate) unsafe fn async_flags(p: &ProgState) -> u8 {
    let t = some_or_return!(unsafe { tls().as_ref() }, 0);
    return_if!(!t.sample.is_null() || !t.iter.is_null(), 0);
    let gen = async_generation();
    return_if!(gen == 0, 0);
    p.flags(gen, || {
        handler_manager::async_flags(
            p.fd,
            p.async_bits,
            matches_rule(unsafe { name_bytes(p.name) }, -1, |_, _| true),
            |f, i| unsafe { program(f, i) },
            |f| {
                let slots = unsafe { map_slab(f) }?.descriptors(PROG_ARRAY)?;
                Some(slots.iter().map(|v| v.load(Acquire)))
            },
        )
    })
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
        *out = unsafe { f(ctx, len) };
        return 0;
    }
    return_if!(prog.is_device(), INVALID);
    let flags = unsafe { async_flags(prog) };
    // Tail calls inherit the link borrowed by the enclosing callback.
    let link = if link.is_null() { current_link() } else { link };
    let rc = crate::prog::execute(
        (ctx as u64, len, link),
        flags,
        || unsafe { super::tail::offload(prog, ctx, len, None, flags) },
        |val| match prog.native {
            Some(f) => {
                *val = unsafe { f(ctx, len) };
                0
            }
            None => unsafe { ebpf_exec(prog.vm.cast(), ctx, len, val) },
        },
        |val| *out = val,
    );
    return_if!(rc == 0 || prog.exec_error_logged.load(Relaxed) != 0, rc);
    unsafe { program_error(prog, c"Program %s ebpf_exec failed (%d)", rc, true) }
}
fn matches_rule(name: &[u8], index: i32, mut hit: impl FnMut(usize, u8) -> bool) -> bool {
    sys::shm::with_ring(false, |r| {
        // Count every matching rule, even after a previous rule fired.
        let rules = r.rules.iter().take(r.rule_count as usize).enumerate();
        rules
            .filter(|(_, rule)| rule.matches(name, index))
            .fold(false, |matched, (i, rule)| matched | hit(i, rule.nth))
    })
}
pub(crate) unsafe fn trigger(name: Name, index: i32) -> bool {
    let t = some_or_return!(platform::tls(), false);
    let hits: &core::cell::Cell<[u8]> = &t.hits;
    matches_rule(unsafe { name_bytes(name) }, index, |i, nth| {
        let counter = some_or_return!(hits.as_slice_of_cells().get(i), false);
        t.dirty.set(true);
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
    let h = unsafe { get(fd, 3) }?;
    let code = h.data();
    return_if!(instruction_bytes(code, h.aux)? > h.len, None);
    let hit = idx >= 0 && matches_rule(unsafe { name_bytes(h.name.as_ptr()) }, idx, |_, _| true);
    Some((unsafe { instructions(code, h.aux) }, h.ty, hit))
}
pub unsafe fn bpftime_is_map_referenced_by_prog(fd: i32) -> i32 {
    return_if!(!is_map(fd), 0);
    live_fds()
        .any(|i| {
            unsafe { program(i, -1) }
                .is_some_and(|(code, _, _)| audit::map_fds(code, true).any(|map| map == fd))
        })
        .into()
}
extern "C" fn in_segment(_: Ptr, addr: u64, n: u64) -> bool {
    segment::bounds(addr, n)
}
pub unsafe fn load_program(p: &mut ProgState) -> i32 {
    p.ticket = fd_ticket(p.fd);
    let cfg = unsafe { &*config_ptr() };
    let groups = [
        (1, cfg.enable_kernel_helper_group),
        (2, cfg.enable_shm_maps_helper_group),
        (3, cfg.enable_ufunc_helper_group),
    ];
    let enabled = groups.into_iter().filter(|&(_, on)| on);
    for h in enabled.flat_map(|(id, _)| helper_entries(id)) {
        unsafe { register_helper(p, h.id, h.name, h.func as Ptr) };
    }
    #[cfg(feature = "llvm-aot")]
    if cfg.jit_enabled && !p.is_device() {
        if let Some(h) = unsafe { get(p.fd, 3) }.filter(|h| h.value != 0 || h.aot_len != 0) {
            let (bytes, len) = object(h).unwrap_or((null_mut(), 0));
            return unsafe { bpftime_rs_prog_aot(p, bytes, len) };
        }
    }
    let vm = cfg.vm_name.as_ptr();
    unsafe { rs_load(p, false, if cfg.jit_enabled { vm } else { null_mut() }) }
}
