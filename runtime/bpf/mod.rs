// SPDX-License-Identifier: MIT
use crate::*;
pub(crate) mod audit;
pub(crate) mod builtins;
mod execute;
pub(crate) mod helpers;
pub mod ufunc;
pub use builtins::*;
pub use execute::{execute, instruction_bytes};
// The caller supplies count readable ebpf_inst words. Copy each word by
// value: the async audit can also read shared memory, never a Rust slice.
unsafe fn instructions(p: *const u8, n: usize) -> impl ExactSizeIterator<Item = Insn> + Clone {
    let len = prog::instruction_bytes(p, n).map_or(0, |_| n);
    (0..len).map(move |i| p.cast::<Insn>().add(i).read_unaligned())
}
pub fn audit_async(words: &[u64]) -> u8 {
    audit::inspect(
        unsafe { instructions(words.as_ptr().cast(), words.len()) },
        &[],
        false,
    )
    .1
}
record!(ProgState {
    owner: *const u8, next: *const u8, name: Name, data: *mut u8, count: usize, vm: *mut c_void, native: Native,
    loaded: bool, signal_ready: bool, aot: bool, fd: i32, async_bits: u8, cuda: bool, rocm: bool,
    exec_error_logged: AtomicU32, ticket: u64, async_cache: AtomicU64, helpers: [u8; 1024],
});
pub(crate) type Program = *mut ProgState;
type Native = Option<unsafe extern "C" fn(Ptr, usize) -> u64>;
use bpftime_vm::*;

// The nonmoving owner retains the name and private instruction copy until destruction.
#[export_name = "bpftime_rs_prog_init"]
pub unsafe extern "C" fn init(p: Program, backend: Name) {
    let p = &mut *p;
    let name = CStr::from_ptr(p.name).to_bytes();
    p.cuda &= name.starts_with(b"cuda__");
    p.rocm &= name.ends_with(b"__rocm");
    p.fd = -1;
    p.ticket = 0;
    if p.count != 0 {
        let code = core::slice::from_raw_parts_mut(p.data.cast(), p.count);
        audit::neutralize(code);
    }
    p.vm = ebpf_create(backend).cast();
    ebpf_register_data_bounds_check(p.vm.cast(), Some(in_segment), null_mut());
    ebpf_set_lddw_helpers(
        p.vm.cast::<Vm>().as_mut(),
        Some(map_ptr_by_fd),
        None,
        Some(map_val),
        None,
        None,
    );
}
#[export_name = "bpftime_rs_register"]
pub unsafe extern "C" fn register_helper(p: Program, id: u32, name: Name, func: Ptr) -> i32 {
    let p = &mut *p;
    let slot = some_or_return!(p.helpers.get_mut(id as usize), -EINVAL as i32);
    let label = if name.is_null() { c"".as_ptr() } else { name };
    let rc = ebpf_register(p.vm.cast(), id, label, func);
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
pub unsafe fn init_standalone(p: Program) -> Name {
    let vm = (*shm::config()).vm_name.as_ptr();
    prog::init(p, vm);
    register_group(p, 1);
    register_group(p, 2);
    vm
}
pub(crate) unsafe fn register_group(p: Program, id: u32) {
    for h in helper_entries(id) {
        prog::register_helper(p, h.id, h.name, h.func as Ptr);
    }
}

pub unsafe fn load_aot(p: Program, data: *const u8, len: usize) -> i32 {
    (*p).reset(true);
    (*p).native = None;
    (*p).loaded = false;
    let Some(f) = ebpf_load_aot_object((*p).vm.cast(), data, len) else {
        program_error(&*p, c"Program %s AOT load failed", -1, false);
        return -1;
    };
    (*p).native = Some(f);
    (*p).loaded = true;
    0
}
#[export_name = "bpftime_rs_prog_unload"]
pub unsafe extern "C" fn unload(p: Program, destroy: bool) -> i32 {
    (*p).signal_ready = false;
    (*p).loaded = false;
    if destroy || (*p).aot || (*p).native.is_none() {
        (*p).native = None;
        ebpf_unload_code((*p).vm.cast());
    }
    if destroy {
        ebpf_destroy((*p).vm.cast());
    }
    0
}
#[export_name = "bpftime_rs_load"]
pub unsafe extern "C" fn load(p: Program, signal: bool, mut backend: Name) -> i32 {
    let device = (*p).cuda || (*p).rocm;
    let vm = (*p).vm.cast::<Vm>();
    // Additional links must not write state visible to armed traps.
    match signal {
        true if (*p).signal_ready => return 0,
        true if !(*p).loaded => return -EINVAL as i32,
        true => backend = ebpf_get_vm_name(vm.as_ref()),
        false => {
            (*p).reset(false);
            (*p).loaded = false;
            // Device backends consume the original instructions and resolve their own helpers.
            if !device {
                let len = ((*p).count * size_of::<Insn>()) as u32;
                let rc = ebpf_load(vm, (*p).data, len, null_mut());
                if rc < 0 {
                    program_error(&*p, c"Program %s load failed (%d)", rc, false);
                    return rc;
                }
            }
        }
    }
    let mut words = instructions((*p).data, (*p).count);
    let jit = (!backend.is_null()).then(|| CStr::from_ptr(backend).to_bytes());
    // A signal link requires both the bytecode audit and the actual
    // relocated helper implementations to pass before it can be armed.
    let external =
        device || ((*p).aot && (!signal || !ebpf_aot_signal_safe(vm.as_ref(), signal_safe)));
    let (pc, bits) = audit::validate(words.clone(), &(*p).helpers, signal, jit, external);
    let rejected = words.nth(pc as usize);
    if !signal {
        (*p).async_bits = bits;
        (*p).loaded = rejected.is_none();
    }
    if rejected.is_some() {
        let name = name_bytes((*p).name);
        log_emit(4, name);
        return -(if signal { sys::ENOTSUP } else { EINVAL }) as i32;
    }
    if !signal || (*p).native.is_none() {
        (*p).native = match jit {
            Some(_) if pc >= 0 => ebpf_compile(vm, null_mut()),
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
pub(crate) unsafe fn async_flags(p: *const ProgState) -> u8 {
    return_if!(sample().is_some(), 0);
    let gen = async_generation();
    return_if!(gen == 0, 0);
    (*p).flags(gen, || chain_flags(&*p))
}
pub(crate) fn current_link() -> *const c_void {
    platform::tls().entry.get().2
}
#[cfg_attr(native_tests, export_name = "bpftime_rs_exec")]
pub unsafe extern "C" fn exec(
    p: *const ProgState,
    ctx: Ptr,
    len: usize,
    out: *mut u64,
    signal: bool,
    link: *const c_void,
) -> i32 {
    if signal {
        if let (true, Some(f)) = ((*p).signal_ready && !out.is_null(), (*p).native) {
            *out = f(ctx, len);
            return 0;
        }
        return -sys::ENOTSUP as i32;
    }
    return_if!(out.is_null() || (*p).cuda || (*p).rocm, -EINVAL as i32);
    let flags = async_flags(p);
    // Tail calls inherit the link borrowed by the enclosing callback.
    let link = if link.is_null() { current_link() } else { link };
    let rc = prog::execute(
        (ctx as u64, len, link),
        flags,
        || sys::tail::offload(p, ctx, len, None, flags),
        |val| match (*p).native {
            Some(f) => {
                *val = f(ctx, len);
                0
            }
            None => ebpf_exec((*p).vm.cast(), ctx, len, val),
        },
        |val| *out = val,
    );
    if rc != 0 && (*p).exec_error_logged.load(Ordering::Relaxed) == 0 {
        program_error(&*p, c"Program %s ebpf_exec failed (%d)", rc, true);
    }
    rc
}
pub use crate::sys::platform::{my_sched_getcpu, possible_cpus, vcpu_slot_count};
pub fn get_current_cpu() -> i32 {
    platform::current_cpu(platform::tls())
}
pub fn get_perf_output_cpu() -> i32 {
    let n = prog::possible_cpus();
    let t = platform::tls();
    let b = t.cpu.get();
    return_if!((0..n).contains(&b), b);
    let cpu = platform::current_cpu(t);
    return_if!((0..n).contains(&cpu), cpu);
    b.max(0) % n
}
pub(crate) fn claim_or_get_async_slot() -> i32 {
    let t = platform::tls();
    return_if!(
        t.slot.get() < 0 && t.cpu.get() == platform::LAZY_UNSET,
        t.claim(platform::LAZY_UNSET)
    );
    t.slot.get()
}
unsafe fn matching_rules(name: Name, index: i32) -> impl Iterator<Item = (usize, u8)> {
    shm::async_ring()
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
    let t = platform::tls();
    let mut trigger = false;
    for (i, nth) in matching_rules(name, index) {
        t.dirty.set(true);
        let hit = t.hits.as_ptr().cast::<u8>().add(i);
        *hit = (*hit).saturating_add(1);
        trigger |= *hit >= nth;
    }
    trigger
}
pub fn enter_bpf_exec(prefer_async_slot: bool) -> bool {
    platform::tls().enter(prefer_async_slot)
}
pub fn leave_bpf_exec() {
    platform::tls().leave()
}
pub fn override_vcpu(vcpu: i32) -> (i32, bool) {
    let t = platform::tls();
    let old = (t.cpu.get(), t.leased.get());
    if vcpu >= 0 {
        t.cpu.set(vcpu);
        t.leased.set(false);
    }
    old
}
pub fn restore_vcpu((cpu, leased): (i32, bool)) {
    let t = platform::tls();
    t.cpu.set(cpu);
    t.leased.set(leased);
}
// By-value ebpf_ufunc_func_info with integer type tags.
#[repr(C)]
pub struct Ufunc {
    pub name: [u8; 64],
    pub func: Ptr,
    pub ret: u32,
    pub args: [u32; 6],
    pub count: i32,
    pub id: i32,
    pub attached: bool,
}
pub(crate) type Callback = unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr;

extern "C" fn map_ptr_by_fd(fd: u32) -> u64 {
    unsafe { get(fd as i32, 1).map_or(u64::MAX, |_| fd as u64) }
}
extern "C" fn map_val(map: u64) -> u64 {
    unsafe {
        // Keep the large relocation scratch off the common stack frame.
        #[inline(never)]
        unsafe fn first<const N: usize>(fd: i32) -> u64 {
            let mut key = [0u64; N];
            let p = key.as_mut_ptr().cast();
            return_if!(map::apply(fd, 4, core::ptr::null(), p, 0, true) < 0, 0);
            map::lookup(fd, p, false) as u64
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
            let p = map::storage_ptr(f).cast::<u32>();
            Some((0..h.attr.max_ents as usize).map(move |i| load32(p.add(i)) as i32))
        },
    )
}
pub unsafe fn references_map(fd: i32) -> bool {
    return_if!(!is_map(fd), false);
    live_fds().any(|i| {
        program(i, -1).is_some_and(|(code, _, _)| audit::map_fds(code, true).any(|map| map == fd))
    })
}
pub use sys::tail::drop_targets;
pub(crate) extern "C" fn in_segment(_: Ptr, addr: u64, n: u64) -> bool {
    segment::bounds(addr, n)
}
