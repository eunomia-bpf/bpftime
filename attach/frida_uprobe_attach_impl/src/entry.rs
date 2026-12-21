// SPDX-License-Identifier: MIT
use super::*;
use core::{
    arch::global_asm,
    mem::{size_of, transmute},
    ptr,
    sync::atomic::AtomicBool,
};

const LEAVE: u32 = 1;
const ENOMEM: i32 = -12;

#[repr(C)]
struct Invocation {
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
    static process_attach_callbacks_suppressed: AtomicBool;
    fn gum_init_embedded();
    fn gum_interceptor_obtain() -> Ptr;
    fn gum_backtracer_make_fuzzy() -> Ptr;
    fn gum_backtracer_make_accurate() -> Ptr;
    fn gum_backtracer_generate(tracer: Ptr, cpu: *const u64, array: *mut ReturnAddresses);
    fn gum_invocation_context_get_replacement_data(ctx: Ptr) -> Target;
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
    fn _frida_g_try_malloc0(size: usize) -> Target;
    #[cfg_attr(target_os = "macos", link_name = "g_free")]
    fn _frida_g_free(entry: Target);
    #[cfg_attr(target_os = "macos", link_name = "g_object_unref")]
    pub(super) fn _frida_g_object_unref(object: Ptr);
}

// Stable no_std has no extern thread-local statics. Use the same TLS
// relocations as the host callbacks (initial-exec on ELF, TLV on Darwin).
#[repr(C)]
struct Active {
    cpu: *const u64,
    next: Node,
}

#[cfg(target_os = "linux")]
global_asm!(
    ".hidden frida_init, frida_destroy, convert_gum_cpu_context_to_pt_regs",
    ".pushsection .tbss,\"awT\",@nobits",
    ".balign 8",
    ".type bpftime_frida_active, @tls_object",
    "bpftime_frida_active: .zero 16",
    ".popsection",
);

#[cfg(target_os = "macos")]
global_asm!(
    ".private_extern _frida_init, _frida_destroy, _convert_gum_cpu_context_to_pt_regs",
    ".tbss _bpftime_frida_active$tlv$init, 16, 3",
    ".section __DATA,__thread_vars,thread_local_variables",
    "_bpftime_frida_active:",
    ".quad __tlv_bootstrap, 0, _bpftime_frida_active$tlv$init",
    ".text",
);

include!("../../src/callback.rs");

#[no_mangle]
unsafe extern "C" fn frida_stack(bt: Ptr, name: Str, len: usize, data: Ptr, cap: usize) -> Ptr {
    let Some(walk) = data.cast::<Walk>().as_mut() else {
        return null_mut();
    };
    if core::slice::from_raw_parts(name.cast::<u8>(), len) != b"generate_stack" {
        return null_mut();
    }
    let cpu = (*tls!("bpftime_frida_active", Active)).cpu;
    let mut array = ReturnAddresses::default();
    if !cpu.is_null() && !bt.is_null() {
        gum_backtracer_generate(bt, cpu, &mut array);
    }
    walk.count = cap.min(array.len as usize).min(array.items.len());
    if walk.count == 0 {
        return null_mut();
    }
    ptr::copy_nonoverlapping(array.items.as_ptr(), walk.frames.as_mut_ptr(), walk.count);
    data
}

unsafe fn enter() -> bool {
    let depth = tls!("current_thread_attach_callback_depth", u32);
    if *depth != 0
        || process_attach_callbacks_suppressed.load(Acquire)
        || *tls!("current_thread_attach_callbacks_suppressed", bool)
    {
        return false;
    }
    *depth = 1;
    let generation = tls!("current_thread_attach_event_generation", u64);
    *generation = (*generation).wrapping_add(1);
    true
}

#[cfg(target_arch = "x86_64")]
unsafe fn registers(cpu: *const u64) -> [u64; 21] {
    let [ip, r15, r14, r13, r12, r11, r10, r9, r8, di, si, bp, sp, bx, dx, cx, ax] =
        *cpu.cast::<[u64; 17]>();
    [
        r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, 0x33, 0, sp, 0x2b,
    ]
}

#[cfg(target_arch = "aarch64")]
unsafe fn registers(cpu: *const u64) -> [u64; 34] {
    // pc, sp, nzcv, x0..x28, fp, lr -> x0..x30, sp, pc, pstate.
    let mut regs = [0; 34];
    ptr::copy_nonoverlapping(cpu.add(3), regs.as_mut_ptr().cast(), 31);
    regs[31] = *cpu.add(1);
    regs[32] = *cpu;
    regs[33] = *cpu.add(2) & !15;
    regs
}

#[no_mangle]
unsafe extern "C" fn convert_gum_cpu_context_to_pt_regs(cpu: *const u64, out: *mut u64) {
    ptr::write(out.cast(), registers(cpu));
}

unsafe extern "C" fn dispatch<const KIND: u32>(ctx: *mut Invocation, entry: Target) {
    if KIND != OVERRIDE && !enter() {
        return;
    }
    let cpu = (*ctx).cpu;
    let mut regs = registers(cpu);
    let active = tls!("bpftime_frida_active", Active);
    (*active).cpu = if KIND == LEAVE { ptr::null() } else { cpu };
    let ip = tls!("current_thread_attach_func_ip", usize);
    let saved = *ip;
    let (mut cb, addr) = probe::route(&*entry, KIND);
    while !cb.is_null() {
        // A callback can detach any link, including itself. Reload from TLS.
        (*active).next = (*cb).next.load(Acquire);
        *ip = addr;
        ((*cb).invoke)(cb, regs.as_mut_ptr().cast());
        cb = (*active).next;
    }
    *ip = saved;
    (*active).cpu = ptr::null();
    if KIND != OVERRIDE {
        *tls!("current_thread_attach_callback_depth", u32) = 0;
    }
}

unsafe extern "C" fn set_result(data: Ptr, _: u64, value: u64) {
    *data.cast::<Option<u64>>() = Some(value);
}

unsafe extern "C" fn override_handler() -> Ptr {
    let ctx = gum_interceptor_get_current_invocation();
    if enter() {
        let entry = gum_invocation_context_get_replacement_data(ctx);
        let mut result: Option<u64> = None;
        let slot = tls!("curr_thread_override_return_callback", Override);
        let saved = slot.replace(Override {
            set: Some(set_result),
            data: (&raw mut result).cast(),
        });
        dispatch::<OVERRIDE>(ctx.cast(), entry);
        slot.write(saved);
        *tls!("current_thread_attach_callback_depth", u32) = 0;
        if let Some(value) = result {
            return value as Ptr;
        }
    }
    let original: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr =
        transmute((*ctx.cast::<Invocation>()).function);
    let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|i| gum_invocation_context_get_nth_argument(ctx, i));

    original(a, b, c, d, e)
}

#[no_mangle]
unsafe extern "C" fn frida_init(m: State, fuzzy: bool) {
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
    let active = tls!("bpftime_frida_active", Active);
    if (*active).next == cb {
        (*active).next = (*cb).next.load(Acquire);
    }
    ((*cb).destroy)(cb);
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
unsafe extern "C" fn frida_destroy(m: State) {
    clear(m);
    let tracer = ptr::replace(&raw mut (*m).tracer, null_mut());
    if !tracer.is_null() {
        _frida_g_object_unref(tracer);
    }
    _frida_g_object_unref((*m).gum);
}
