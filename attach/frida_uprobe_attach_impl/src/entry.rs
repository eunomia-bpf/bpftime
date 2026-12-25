// SPDX-License-Identifier: MIT
use super::*;
use bpftime_attach_common::register_helpers;
use bpftime_runtime::{bpftime_callback_state, enter_callback, some_or_return, Override, Register};
use core::{mem, ptr};

const ENTRY: i32 = UPROBE_TYPES[0];
const LEAVE: i32 = UPROBE_TYPES[1];
const ENOMEM: i32 = -12;

#[repr(C)]
struct Invocation {
    function: Ptr,
    cpu: NonNull<Cpu>,
}

// GumReplaceOptions has 40 bytes of instrumentation before replacement_data on LP64.
#[repr(C)]
struct Options([u64; 5], Handle);

#[repr(C)]
#[derive(Default)]
struct ReturnAddresses {
    len: u32,
    items: [u64; 16],
}

type Context = NonNull<Invocation>;
pub(super) type Handle = NonNull<core::ffi::c_void>;
#[repr(transparent)]
pub(super) struct Object(pub Handle);
impl Drop for Object {
    fn drop(&mut self) {
        unsafe { _frida_g_object_unref(self.0) };
    }
}

type OnCall = unsafe extern "C" fn(&Invocation, Handle);
unsafe extern "C" {
    safe fn gum_interceptor_get_current_invocation() -> Option<Context>;
    #[link_name = "gum_invocation_context_get_nth_argument"]
    fn nth(ctx: Context, n: u32) -> Ptr;
    fn gum_invocation_context_get_return_value(ctx: Context) -> Ptr;
    safe fn gum_init_embedded();
    safe fn gum_interceptor_obtain() -> Object;
    safe fn gum_backtracer_make_fuzzy() -> Option<Object>;
    safe fn gum_backtracer_make_accurate() -> Option<Object>;
    fn gum_backtracer_generate(tracer: Handle, cpu: *const u64, array: &mut ReturnAddresses);
    fn gum_invocation_context_get_replacement_data(ctx: Context) -> Handle;
    #[link_name = "gum_interceptor_replace"]
    fn replace(gum: Handle, at: Ptr, hook: Ptr, out: *mut Ptr, opt: &Options) -> i32;
    fn gum_interceptor_revert(gum: Handle, addr: Ptr);
    #[link_name = "gum_make_call_listener"]
    fn call_listener(on: Option<OnCall>, off: OnCall, data: Handle, drop: Ptr) -> Option<Object>;
    fn gum_make_probe_listener(enter: OnCall, data: Handle, destroy: Ptr) -> Option<Object>;
    fn gum_interceptor_attach(gum: Handle, addr: Ptr, listener: Handle, options: Ptr) -> i32;
    pub(super) fn gum_interceptor_flush(gum: Handle) -> i32;
    fn gum_interceptor_detach(gum: Handle, listener: Handle);
    #[cfg_attr(target_os = "macos", link_name = "g_object_unref")]
    fn _frida_g_object_unref(object: Handle);
}

unsafe extern "C" fn helper<const ID: u32>(_: u64, arg: u64, out: u64, _: u64, _: u64) -> u64 {
    let Some(ctx) = gum_interceptor_get_current_invocation() else {
        let unsupported = if cfg!(target_os = "macos") { -102 } else { -95 };
        return if ID == 183 { -22 } else { unsupported } as u64;
    };
    // The caller supplies the output slot.
    unsafe {
        let (dst, value) = match ID {
            183 => (out, nth(ctx, arg as u32)),
            184 => (arg, gum_invocation_context_get_return_value(ctx)),
            _ => return gum_invocation_context_get_return_value(ctx) as u64,
        };
        (dst as *mut u64).write_unaligned(value as u64);
    }
    0
}
pub(super) unsafe extern "C" fn helpers(_: Ptr, reg: Register, ctx: Ptr) -> i32 {
    unsafe { register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>]) }
}

pub(super) unsafe extern "C" fn stack(m: Ptr, frames: *mut u64, cap: usize) -> i32 {
    return_if!(frames.is_null() || cap == 0, 0);
    unsafe { (*m.cast::<Manager>()).stack(core::slice::from_raw_parts_mut(frames, cap)) as i32 }
}

impl Manager {
    pub fn new(fuzzy: bool) -> Self {
        gum_init_embedded();
        let make = [gum_backtracer_make_accurate, gum_backtracer_make_fuzzy];
        Self {
            gum: gum_interceptor_obtain(),
            tracer: make[usize::from(fuzzy)](),
            points: Points::new(),
        }
    }

    pub fn stack(&self, frames: &mut [u64]) -> usize {
        let tracer = some_or_return!(&self.tracer, 0);
        return_if!(frames.is_empty(), 0);
        let mut array = ReturnAddresses::default();
        let cpu = some_or_return!(unsafe { bpftime_callback_state().as_ref() }, 0).cpu_context;
        return_if!(cpu.is_null(), 0);
        unsafe { gum_backtracer_generate(tracer.0, cpu, &mut array) };
        let n = frames.len().min(array.len as usize).min(array.items.len());
        frames[..n].copy_from_slice(&array.items[..n]);
        n
    }
}

type Cpu = [u64; if cfg!(target_arch = "x86_64") { 17 } else { 34 }];

#[cfg(target_arch = "x86_64")]
fn registers(cpu: &Cpu) -> [u64; 21] {
    let [ip, r15, r14, r13, r12, r11, r10, r9, r8, di, si, bp, sp, bx, dx, cx, ax] = *cpu;
    [
        r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx, si, di, 0, ip, 0x33, 0, sp, 0x2b,
    ]
}

#[cfg(target_arch = "aarch64")]
fn registers(cpu: &Cpu) -> [u64; 34] {
    // pc, sp, nzcv, x0..x28, fp, lr -> x0..x30, sp, pc, pstate.
    let mut regs = [0; 34];
    regs[..31].copy_from_slice(&cpu[3..]);
    regs[31..].copy_from_slice(&[cpu[1], cpu[0], cpu[2] & !15]);
    regs
}

unsafe extern "C" fn dispatch<const KIND: i32>(ctx: &Invocation, entry: Handle) {
    unsafe { invoke(ctx, entry, KIND, Override::default()) };
}
unsafe fn invoke(ctx: &Invocation, entry: Handle, phase: i32, cb: Override) {
    unsafe {
        let state = some_or_return!(enter_callback());
        let cpu = ctx.cpu.as_ref();
        if phase != LEAVE {
            (*state).cpu_context = cpu.as_ptr();
        }
        let addr = ctx.function as usize;
        let ip = if phase == OVERRIDE { 0 } else { addr };
        let d = entry.cast::<Dispatch>().as_ref();
        d.invoke(state, || registers(cpu), phase, ip, cb);
        (*state).cpu_context = ptr::null();
        (*state).depth = 0;
    }
}
unsafe extern "C" fn override_handler() -> Ptr {
    let ctx = some_or_return!(gum_interceptor_get_current_invocation(), null_mut());
    let mut result = None;
    let cb = Override::capture(&mut result);
    unsafe {
        let entry = gum_invocation_context_get_replacement_data(ctx);
        invoke(ctx.as_ref(), entry, OVERRIDE, cb);
        if let Some(v) = result {
            return v as Ptr;
        }
        let original: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr =
            mem::transmute(ctx.as_ref().function);
        let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|i| nth(ctx, i));
        original(a, b, c, d, e)
    }
}

impl Hooks {
    pub(super) fn arm(&mut self, gum: Handle, d: &Dispatch, pc: Ptr, ty: i32) -> i32 {
        let data = NonNull::from(d).cast();
        let check = |s| {
            if matches!(s, 0 | ENOMEM | -17) {
                s
            } else {
                -22
            }
        };
        unsafe {
            if ty >= OVERRIDE {
                let hook = override_handler as Ptr;
                let rc = replace(gum, pc, hook, null_mut(), &Options([0; 5], data));
                self.replacement = NonNull::new(pc).filter(|_| rc == 0);
                return check(rc);
            }
            let leave = ty == LEAVE;
            let listener = if leave {
                call_listener(None, dispatch::<LEAVE>, data, null_mut())
            } else {
                gum_make_probe_listener(dispatch::<ENTRY>, data, null_mut())
            };
            let listener = some_or_return!(listener, ENOMEM);
            let rc = gum_interceptor_attach(gum, pc, listener.0, null_mut());
            self.listeners[usize::from(leave)] = (rc == 0).then_some(listener);
            check(rc)
        }
    }

    pub(super) fn disarm(&mut self, gum: Handle, kind: Option<i32>) {
        unsafe {
            for (ty, slot) in UPROBE_TYPES.into_iter().zip(&mut self.listeners) {
                if let Some(listener) = slot.take_if(|_| kind.is_none_or(|k| k == ty)) {
                    gum_interceptor_detach(gum, listener.0);
                }
            }
            if let Some(pc) = self.replacement.take_if(|_| kind.is_none()) {
                gum_interceptor_revert(gum, pc.as_ptr());
            }
        }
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
