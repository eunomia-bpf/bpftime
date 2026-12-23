// SPDX-License-Identifier: MIT
use super::*;
use bpftime_runtime::{return_if, some_or_return};
use core::mem::transmute;
use core::ptr;

const LEAVE: u32 = 1;
const ENOMEM: i32 = -12;

#[repr(C)]
pub(super) struct Invocation {
    function: Ptr,
    cpu: *const u64,
}

// GumReplaceOptions has 40 bytes of instrumentation before replacement_data on LP64.
#[repr(C)]
struct Options([u64; 5], Target);

#[repr(C)]
#[derive(Default)]
struct ReturnAddresses {
    len: u32,
    items: [u64; 16],
}

type Listener = unsafe extern "C" fn(&Invocation, Target);
unsafe extern "C" {
    fn gum_init_embedded();
    fn gum_interceptor_obtain() -> Ptr;
    fn gum_backtracer_make_fuzzy() -> Ptr;
    fn gum_backtracer_make_accurate() -> Ptr;
    fn gum_backtracer_generate(tracer: Ptr, cpu: *const u64, array: &mut ReturnAddresses);
    fn gum_invocation_context_get_replacement_data(ctx: NonNull<Invocation>) -> Target;
    fn gum_interceptor_begin_transaction(gum: Ptr);
    fn gum_interceptor_end_transaction(gum: Ptr);
    fn gum_interceptor_replace(gum: Ptr, at: Ptr, hook: Ptr, out: *mut Ptr, opt: &Options) -> i32;
    fn gum_interceptor_revert(gum: Ptr, addr: Ptr);
    fn gum_make_call_listener(on: Option<Listener>, off: Listener, data: Target, drop: Ptr) -> Ptr;
    fn gum_make_probe_listener(enter: Listener, data: Target, destroy: Ptr) -> Ptr;
    fn gum_interceptor_attach(gum: Ptr, addr: Ptr, listener: Ptr, options: Ptr) -> i32;
    fn gum_interceptor_detach(gum: Ptr, listener: Ptr);
    #[cfg_attr(target_os = "macos", link_name = "g_try_malloc0")]
    safe fn _frida_g_try_malloc0(size: usize) -> Option<NonNull<core::ffi::c_void>>;
    #[cfg_attr(target_os = "macos", link_name = "g_free")]
    pub(super) fn _frida_g_free(data: Ptr);
    #[cfg_attr(target_os = "macos", link_name = "g_object_unref")]
    pub(super) fn _frida_g_object_unref(object: Ptr);
}

use bpftime_attach_base::enter;
use bpftime_runtime::{bpftime_callback_state, Callbacks, Override};

pub(super) unsafe extern "C" fn stack(m: Ptr, frames: *mut u64, cap: usize) -> i32 {
    return_if!(frames.is_null() || cap == 0, 0);
    let frames = unsafe { core::slice::from_raw_parts_mut(frames, cap) };
    (unsafe { (*m.cast::<Manager>()).stack(frames) }) as i32
}

impl Manager {
    pub fn stack(&self, frames: &mut [u64]) -> usize {
        return_if!(self.tracer.is_null() || frames.is_empty(), 0);
        let mut array = ReturnAddresses::default();
        let state = some_or_return!(unsafe { bpftime_callback_state().as_ref() }, 0);
        let cpu = state.cpu_context;
        return_if!(cpu.is_null(), 0);
        unsafe { gum_backtracer_generate(self.tracer, cpu, &mut array) };
        let n = frames.len().min(array.len as usize).min(array.items.len());
        frames[..n].copy_from_slice(&array.items[..n]);
        n
    }
}

type Cpu = [u64; if cfg!(target_arch = "x86_64") { 17 } else { 34 }];
type Regs = [u64; if cfg!(target_arch = "x86_64") { 21 } else { 34 }];

#[cfg(target_arch = "x86_64")]
fn registers(cpu: &Cpu) -> Regs {
    let [ip, r15, r14, r13, r12, r11, r10, r9, r8, di, si, bp, sp, bx, dx, cx, ax] = *cpu;
    [
        r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, 0x33, 0, sp, 0x2b,
    ]
}

#[cfg(target_arch = "aarch64")]
fn registers(cpu: &Cpu) -> Regs {
    // pc, sp, nzcv, x0..x28, fp, lr -> x0..x30, sp, pc, pstate.
    let mut regs = [0; 34];
    regs[..31].copy_from_slice(&cpu[3..]);
    regs[31..].copy_from_slice(&[cpu[1], cpu[0], cpu[2] & !15]);
    regs
}

unsafe extern "C" fn dispatch<const KIND: u32>(ctx: &Invocation, entry: Target) {
    if let Some(state) = unsafe { enter() } {
        unsafe { invoke(ctx.cpu, entry, KIND, state) };
        unsafe { (*state).depth = 0 };
    }
}

unsafe fn invoke(cpu: *const u64, entry: Target, kind: u32, state: *mut Callbacks) {
    let mut regs = registers(unsafe { &*cpu.cast() });
    let regs_ptr = (&raw mut regs).cast();
    unsafe { (*state).cpu_context = if kind == LEAVE { ptr::null() } else { cpu } };
    let saved = unsafe { (*state).ip };
    let addr = if kind == OVERRIDE {
        0
    } else {
        (unsafe { (*entry).function }) as usize
    };
    let mut cb = unsafe { (*entry).head(kind) }.load(Acquire);
    while let Some(link) = unsafe { cb.as_ref() } {
        // A callback can detach any link, including itself. Reload from TLS.
        unsafe { (*state).next_callback = link.next.load(Acquire).cast() };
        unsafe { (*state).ip = addr };
        let mut value = 0;
        let replace = link.kind == 3;
        let status = unsafe { (link.run)(link.data, regs_ptr, size_of::<Regs>(), &mut value) };
        if replace && status >= 0 {
            if let &Override { set: Some(f), data } = unsafe { &(*state).override_cb } {
                unsafe { f(data, 0, value) }
            }
        }
        cb = unsafe { (*state).next_callback.cast() };
    }
    unsafe { (*state).ip = saved };
    unsafe { (*state).cpu_context = ptr::null() };
}

fn result_slot(result: &mut Option<u64>) -> Override {
    Override {
        set: Some(set_result),
        data: core::ptr::from_mut(result).cast(),
    }
}

unsafe extern "C" fn set_result(data: Ptr, _: u64, value: u64) {
    unsafe { *data.cast::<Option<u64>>() = Some(value) };
}

unsafe extern "C" fn override_handler() -> Ptr {
    let ctx = some_or_return!(
        unsafe { gum_interceptor_get_current_invocation() },
        null_mut()
    );
    if let Some(state) = unsafe { enter() } {
        let entry = unsafe { gum_invocation_context_get_replacement_data(ctx) };
        let mut result = None;
        let slot = unsafe { &raw mut (*state).override_cb };
        let saved = unsafe { slot.replace(result_slot(&mut result)) };
        unsafe { invoke(ctx.as_ref().cpu, entry, OVERRIDE, state) };
        unsafe { slot.write(saved) };
        unsafe { (*state).depth = 0 };
        if let Some(value) = result {
            return value as Ptr;
        }
    }
    let original: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr =
        unsafe { transmute(ctx.as_ref().function) };
    let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|i| unsafe { nth(ctx, i) });
    unsafe { original(a, b, c, d, e) }
}

impl Manager {
    pub fn new(fuzzy: bool) -> Self {
        // Gum owns the interceptor and backtracer until we release both in Drop.
        unsafe {
            gum_init_embedded();
            Self {
                gum: gum_interceptor_obtain(),
                tracer: if fuzzy {
                    gum_backtracer_make_fuzzy()
                } else {
                    gum_backtracer_make_accurate()
                },
                next_id: 0,
                targets: [null_mut(); 127],
                links: [null_mut(); 127],
            }
        }
    }
}

pub(super) fn alloc<T>() -> Result<NonNull<T>, i32> {
    const {
        assert!(align_of::<T>() <= 16);
    }
    _frida_g_try_malloc0(size_of::<T>())
        .map(NonNull::cast)
        .ok_or(ENOMEM)
}

pub(super) unsafe fn arm(gum: Ptr, slot: &mut Target, addr: Ptr, kind: u32) -> Result<Target, i32> {
    let entry = if slot.is_null() {
        let entry = alloc::<Entry>()?.as_ptr();
        unsafe { (*entry).function = addr };
        entry
    } else {
        *slot
    };
    unsafe { gum_interceptor_begin_transaction(gum) };
    let err = if kind == OVERRIDE {
        let options = Options([0; 5], entry);
        let hook = override_handler as Ptr;
        let status = unsafe { gum_interceptor_replace(gum, addr, hook, null_mut(), &options) };
        unsafe { (*entry).replaced = status == 0 };
        status
    } else {
        let listener = if kind == LEAVE {
            unsafe { gum_make_call_listener(None, dispatch::<LEAVE>, entry, null_mut()) }
        } else {
            unsafe { gum_make_probe_listener(dispatch::<0>, entry, null_mut()) }
        };
        if listener.is_null() {
            ENOMEM
        } else {
            let status = unsafe { gum_interceptor_attach(gum, addr, listener, null_mut()) };
            if status < 0 {
                unsafe { _frida_g_object_unref(listener) };
            } else {
                unsafe { (*entry).listeners[usize::from(kind == LEAVE)] = listener };
            }
            status
        }
    };
    unsafe { gum_interceptor_end_transaction(gum) };
    if err == 0 {
        *slot = entry;
        return Ok(entry);
    }
    if slot.is_null() {
        unsafe { _frida_g_free(entry.cast()) };
    }
    Err(if matches!(err, ENOMEM | -17) {
        err
    } else {
        -22
    })
}

pub(super) unsafe fn release(cb: Node) {
    // A callback can detach the next link while dispatch is iterating, so move
    // that dispatch cursor off the freed node. Only update the cursor while
    // this thread is actively inside dispatch (depth != 0).
    let state = bpftime_callback_state();
    if !state.is_null() && unsafe { (*state).depth != 0 && (*state).next_callback == cb.cast() } {
        unsafe { (*state).next_callback = (*cb).next.load(Acquire).cast() };
    }
    unsafe { _frida_g_free(cb.cast()) };
}

pub(super) unsafe fn disarm(gum: Ptr, entry: Target) {
    for listener in unsafe { (*entry).listeners.into_iter() }.filter(|p| !p.is_null()) {
        unsafe { gum_interceptor_detach(gum, listener) };
        unsafe { _frida_g_object_unref(listener) };
    }
    if unsafe { (*entry).replaced } {
        unsafe { gum_interceptor_revert(gum, (*entry).function) };
    }
    unsafe { _frida_g_free(entry.cast()) };
}

impl Drop for Manager {
    fn drop(&mut self) {
        // The owner has quiesced callbacks. Detach all targets before freeing links.
        for entry in &mut self.targets {
            while let Some(e) = unsafe { entry.as_ref() } {
                let target = core::mem::replace(entry, e.next);
                unsafe { disarm(self.gum, target) };
            }
        }
        for link in &mut self.links {
            while let Some(cb) = unsafe { link.as_ref() } {
                let node = core::mem::replace(link, cb.by_id);
                unsafe { release(node) };
            }
        }
        if !self.tracer.is_null() {
            unsafe { _frida_g_object_unref(self.tracer) };
        }
        unsafe { _frida_g_object_unref(self.gum) };
    }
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
        let hit = unsafe { &mut *data.cast::<Hit>() };
        hit.ip = unsafe { (*hit.state).ip };
        hit.has_cpu = !unsafe { (*hit.state).cpu_context.is_null() };
        unsafe { *out = 42 };
        hit.status
    }
    let mut result = None;
    let (mut state, mut e): (Callbacks, Entry) = unsafe { core::mem::zeroed() };
    state.ip = 123;
    state.override_cb = result_slot(&mut result);
    let mut hit = Hit {
        state: &raw mut state,
        ip: 0,
        has_cpu: false,
        status,
    };
    let cpu = [0u64; 34];
    e.function = cpu.as_ptr().cast_mut().cast();
    let kind = kind(ty).unwrap();
    let mut link = Link {
        next: AtomicPtr::default(),
        by_id: null_mut(),
        owner: &raw mut e,
        id: 1,
        kind,
        run,
        data: (&raw mut hit).cast(),
    };
    e.head(kind).store(&raw mut link, Release);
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
