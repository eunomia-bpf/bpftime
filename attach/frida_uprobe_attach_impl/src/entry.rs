// SPDX-License-Identifier: MIT
use super::*;
use core::{
    arch::global_asm,
    mem::{size_of, transmute},
    ptr,
};

const LEAVE: u32 = 1;
const ENOMEM: i32 = -12;

#[repr(C)]
pub(super) struct Invocation {
    function: Ptr,
    cpu: *const u64,
}

#[repr(C)]
struct ReplaceOptions {
    // The pinned LP64 interceptor options occupy 40 bytes before replacement_data.
    instrumentation: [u64; 5],
    replacement_data: Target,
}

#[repr(C)]
#[derive(Default)]
struct ReturnAddresses {
    len: u32,
    items: [u64; 16],
}

type Listener = unsafe extern "C" fn(*mut Invocation, Target);
extern "C" {
    fn gum_init_embedded();
    fn gum_interceptor_obtain() -> Ptr;
    fn gum_backtracer_make_fuzzy() -> Ptr;
    fn gum_backtracer_make_accurate() -> Ptr;
    fn gum_backtracer_generate(tracer: Ptr, cpu: *const u64, array: *mut ReturnAddresses);
    fn gum_invocation_context_get_replacement_data(ctx: *const Invocation) -> Target;
    fn gum_interceptor_begin_transaction(gum: Ptr);
    fn gum_interceptor_end_transaction(gum: Ptr);
    fn gum_interceptor_replace(
        gum: Ptr,
        addr: Ptr,
        replacement: unsafe extern "C" fn() -> Ptr,
        original: *mut Ptr,
        options: *const ReplaceOptions,
    ) -> i32;
    fn gum_interceptor_revert(gum: Ptr, addr: Ptr);
    fn gum_make_call_listener(
        enter: Option<Listener>,
        leave: Listener,
        data: Target,
        destroy: Ptr,
    ) -> Ptr;
    fn gum_make_probe_listener(enter: Listener, data: Target, destroy: Ptr) -> Ptr;
    fn gum_interceptor_attach(gum: Ptr, addr: Ptr, listener: Ptr, options: Ptr) -> i32;
    fn gum_interceptor_detach(gum: Ptr, listener: Ptr);
    #[cfg_attr(target_os = "macos", link_name = "g_try_malloc0")]
    pub(super) fn _frida_g_try_malloc0(size: usize) -> Target;
    #[cfg_attr(target_os = "macos", link_name = "g_free")]
    pub(super) fn _frida_g_free(entry: Target);
    #[cfg_attr(target_os = "macos", link_name = "g_object_unref")]
    pub(super) fn _frida_g_object_unref(object: Ptr);
}

#[cfg(target_os = "linux")]
global_asm!(".hidden frida_init, frida_destroy, convert_gum_cpu_context_to_pt_regs");

#[cfg(target_os = "macos")]
global_asm!(".private_extern _frida_init, _frida_destroy, _convert_gum_cpu_context_to_pt_regs");

include!("../../common/callback.rs");

#[no_mangle]
pub(super) unsafe extern "C" fn frida_stack(m: Ptr, frames: *mut u64, cap: usize) -> i32 {
    let bt = (*m.cast::<Manager>()).tracer;
    let cpu = (*bpftime_callback_state()).cpu_context;
    let mut array = ReturnAddresses::default();
    if !cpu.is_null() && !bt.is_null() {
        gum_backtracer_generate(bt, cpu, &mut array);
    }
    let n = cap.min(array.len as usize).min(array.items.len());
    ptr::copy_nonoverlapping(array.items.as_ptr(), frames, n);
    n as i32
}

#[cfg(target_arch = "x86_64")]
fn registers(cpu: &[u64; 17]) -> [u64; 21] {
    let [ip, r15, r14, r13, r12, r11, r10, r9, r8, di, si, bp, sp, bx, dx, cx, ax] = *cpu;
    [
        r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, 0x33, 0, sp, 0x2b,
    ]
}

#[cfg(target_arch = "aarch64")]
fn registers(cpu: &[u64; 34]) -> [u64; 34] {
    // pc, sp, nzcv, x0..x28, fp, lr -> x0..x30, sp, pc, pstate.
    let mut regs = [0; 34];
    regs[..31].copy_from_slice(&cpu[3..]);
    regs[31..].copy_from_slice(&[cpu[1], cpu[0], cpu[2] & !15]);
    regs
}

#[no_mangle]
unsafe extern "C" fn convert_gum_cpu_context_to_pt_regs(cpu: *const u64, out: *mut u64) {
    ptr::write(out.cast(), registers(&*cpu.cast()));
}

unsafe extern "C" fn dispatch<const KIND: u32>(ctx: *mut Invocation, entry: Target) {
    if let Some(state) = enter() {
        invoke((*ctx).cpu, entry, KIND, state);
        (*state).depth = 0;
    }
}

unsafe fn invoke(cpu: *const u64, entry: Target, kind: u32, state: *mut Callbacks) {
    let mut regs = registers(&*cpu.cast());
    (*state).cpu_context = if kind == LEAVE { ptr::null() } else { cpu };
    let saved = (*state).ip;
    let (mut cb, addr) = probe::route(&*entry, kind);
    while let Some(link) = cb.as_ref() {
        // A callback can detach any link, including itself. Reload from TLS.
        (*state).next_callback = link.next.load(Acquire).cast();
        (*state).ip = addr;
        let mut value = 0;
        let replace = link.kind == 3;
        let regs_ptr = regs.as_mut_ptr().cast();
        let status = (link.run)(link.data, regs_ptr, size_of_val(&regs), &mut value);
        if replace && status >= 0 {
            if let Override { set: Some(f), data } = (*state).override_cb {
                f(data, 0, value)
            }
        }
        cb = (*state).next_callback.cast();
    }
    (*state).ip = saved;
    (*state).cpu_context = ptr::null();
}

unsafe extern "C" fn set_result(data: Ptr, _: u64, value: u64) {
    *data.cast::<Option<u64>>() = Some(value);
}

unsafe extern "C" fn override_handler() -> Ptr {
    let ctx = gum_interceptor_get_current_invocation();
    if let Some(state) = enter() {
        let entry = gum_invocation_context_get_replacement_data(ctx);
        let mut result: Option<u64> = None;
        let slot = &raw mut (*state).override_cb;
        let saved = slot.replace(Override {
            set: Some(set_result),
            data: (&raw mut result).cast(),
        });
        invoke((*ctx).cpu, entry, OVERRIDE, state);
        slot.write(saved);
        (*state).depth = 0;
        if let Some(value) = result {
            return value as Ptr;
        }
    }
    let original: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr = transmute((*ctx).function);
    let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|i| gum_invocation_context_get_nth_argument(ctx, i));

    original(a, b, c, d, e)
}

#[no_mangle]
pub(super) unsafe extern "C" fn frida_init(m: State, fuzzy: bool) {
    gum_init_embedded();
    (*m).gum = gum_interceptor_obtain();
    (*m).tracer = if fuzzy {
        gum_backtracer_make_fuzzy()
    } else {
        gum_backtracer_make_accurate()
    };
}

pub(super) unsafe fn arm(m: State, slot: *mut Target, addr: Ptr, kind: u32) -> i32 {
    let mut entry = *slot;
    if entry.is_null() {
        entry = _frida_g_try_malloc0(size_of::<Entry>());
        if entry.is_null() {
            return ENOMEM;
        }
        (*entry).function = addr;
    }
    let gum = (*m).gum;
    gum_interceptor_begin_transaction(gum);
    let err = if kind == OVERRIDE {
        let options = ReplaceOptions {
            instrumentation: [0; 5],
            replacement_data: entry,
        };
        let status = gum_interceptor_replace(gum, addr, override_handler, null_mut(), &options);
        (*entry).replaced = status == 0;
        status
    } else {
        let listener = if kind == LEAVE {
            gum_make_call_listener(None, dispatch::<LEAVE>, entry, null_mut())
        } else {
            gum_make_probe_listener(dispatch::<0>, entry, null_mut())
        };
        if listener.is_null() {
            ENOMEM
        } else {
            let status = gum_interceptor_attach(gum, addr, listener, null_mut());
            if status < 0 {
                _frida_g_object_unref(listener);
            } else {
                (*entry).listeners[usize::from(kind == LEAVE)] = listener;
            }
            status
        }
    };
    gum_interceptor_end_transaction(gum);
    if err == 0 {
        *slot = entry;
    } else if (*slot).is_null() {
        _frida_g_free(entry);
    }
    err
}

pub(super) unsafe fn release(cb: Node) {
    // A callback can detach the next link while dispatch is iterating.
    let state = bpftime_callback_state();
    if (*state).next_callback == cb.cast() {
        (*state).next_callback = (*cb).next.load(Acquire).cast();
    }
    if let Some(drop) = (*cb).destroy {
        drop((*cb).data)
    }
    _frida_g_free(cb.cast());
}

pub(super) unsafe fn disarm(m: State, entry: Target) {
    for listener in (*entry).listeners {
        if !listener.is_null() {
            gum_interceptor_detach((*m).gum, listener);
            _frida_g_object_unref(listener);
        }
    }
    if (*entry).replaced {
        gum_interceptor_revert((*m).gum, (*entry).function);
    }
    _frida_g_free(entry);
}

#[no_mangle]
pub(super) unsafe extern "C" fn frida_destroy(m: Ptr) {
    let m = m.cast::<Manager>();
    // Disarm every hook before invoking any callback destructor.
    for slot in &mut (*m).targets {
        while let Some(e) = slot.as_ref() {
            disarm(m, core::mem::replace(slot, e.next));
        }
    }
    for slot in &mut (*m).links {
        while let Some(cb) = slot.as_ref() {
            release(core::mem::replace(slot, cb.by_id));
        }
    }
    let tracer = core::mem::take(&mut (*m).tracer);
    if !tracer.is_null() {
        _frida_g_object_unref(tracer);
    }
    _frida_g_object_unref((*m).gum);
}

#[test]
fn user_registers() {
    let cpu = core::array::from_fn(|i| if i == 2 { 0xf000000f } else { i as u64 + 1 });
    let r = registers(&cpu);
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!([r[10], r[14], r[16], r[19]], [17, 10, 1, 13]);
        assert_eq!([r[15], r[17], r[18], r[20]], [0, 0x33, 0, 0x2b]);
    }
    #[cfg(target_arch = "aarch64")]
    assert_eq!(
        [r[0], r[30], r[31], r[32], r[33]],
        [4, 34, 2, 1, 0xf0000000]
    );
}

// Drive dispatch directly so the workspace tests also cover hosts without
// the native interceptor or a JIT.
#[cfg(test)]
fn dispatch_once(ty: i32, status: i32) -> (bool, Option<u64>) {
    struct Hit {
        state: *mut Callbacks,
        ip: usize,
        has_cpu: bool,
        status: i32,
    }
    unsafe extern "C" fn run(data: Ptr, _: Ptr, _: usize, out: *mut u64) -> i32 {
        let hit = &mut *data.cast::<Hit>();
        hit.ip = (*hit.state).ip;
        hit.has_cpu = !(*hit.state).cpu_context.is_null();
        *out = 42;
        hit.status
    }
    let mut result: Option<u64> = None;
    let (mut state, mut e): (Callbacks, Entry) = unsafe { core::mem::zeroed() };
    state.ip = 123;
    state.override_cb = Override {
        set: Some(set_result),
        data: (&raw mut result).cast(),
    };
    let mut hit = Hit {
        state: &raw mut state,
        ip: 0,
        has_cpu: false,
        status,
    };
    let cpu = [0u64; 34];
    e.function = cpu.as_ptr().cast_mut().cast();
    let kind = probe::kind(ty, true).unwrap();
    let mut link = Link {
        next: AtomicPtr::default(),
        by_id: null_mut(),
        owner: &raw mut e,
        id: 1,
        kind,
        run,
        data: (&raw mut hit).cast(),
        destroy: None,
    };
    probe::head(&e, kind).store(&raw mut link, Release);
    unsafe { invoke(cpu.as_ptr(), &raw mut e, kind.min(OVERRIDE), &raw mut state) };
    assert_eq!(state.ip, 123);
    assert!(state.cpu_context.is_null());
    let addr = e.function as usize;
    assert_eq!(hit.ip, if kind < OVERRIDE { addr } else { 0 });
    (hit.has_cpu, result)
}

#[test]
fn only_entry_exposes_a_stack_context_during_probes() {
    assert!(dispatch_once(6, 0).0);
    assert!(!dispatch_once(7, 0).0);
}

#[test]
fn only_successful_replacement_commits_the_program_result() {
    assert_eq!(dispatch_once(1008, 0).1, None);
    assert_eq!(dispatch_once(1009, -1).1, None);
    assert_eq!(dispatch_once(1009, 0).1, Some(42));
}
