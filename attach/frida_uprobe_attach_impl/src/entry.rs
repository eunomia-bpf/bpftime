// SPDX-License-Identifier: MIT
use super::*;
use bpftime_attach_base::{enter, register_helpers};
use bpftime_runtime::{bpftime_callback_state, some_or_return, Override, Register};
use core::{mem, ptr};

const LEAVE: i32 = 7;
const ENOMEM: i32 = -12;

#[repr(C)]
struct Invocation {
    function: Ptr,
    cpu: NonNull<Cpu>,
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

type Context = NonNull<Invocation>;
pub(super) type Handle = NonNull<core::ffi::c_void>;
#[repr(transparent)]
pub(super) struct Object(pub Handle);
impl Drop for Object {
    fn drop(&mut self) {
        unsafe { _frida_g_object_unref(self.0) };
    }
}

type OnCall = unsafe extern "C" fn(&Invocation, Target);
unsafe extern "C" {
    #[link_name = "gum_interceptor_get_current_invocation"]
    safe fn current() -> Option<Context>;
    #[link_name = "gum_invocation_context_get_nth_argument"]
    fn nth(ctx: Context, n: u32) -> Ptr;
    #[link_name = "gum_invocation_context_get_return_value"]
    fn retval(ctx: Context) -> Ptr;
    fn gum_init_embedded();
    fn gum_interceptor_obtain() -> Object;
    fn gum_backtracer_make_fuzzy() -> Option<Object>;
    fn gum_backtracer_make_accurate() -> Option<Object>;
    fn gum_backtracer_generate(tracer: Handle, cpu: *const u64, array: &mut ReturnAddresses);
    fn gum_invocation_context_get_replacement_data(ctx: Context) -> Target;
    #[link_name = "gum_interceptor_replace"]
    fn replace(gum: Handle, at: Ptr, hook: Ptr, out: *mut Ptr, opt: &Options) -> i32;
    fn gum_interceptor_revert(gum: Handle, addr: Ptr);
    #[link_name = "gum_make_call_listener"]
    fn call_listener(on: Option<OnCall>, off: OnCall, data: Target, drop: Ptr) -> Option<Object>;
    fn gum_make_probe_listener(enter: OnCall, data: Target, destroy: Ptr) -> Option<Object>;
    fn gum_interceptor_attach(gum: Handle, addr: Ptr, listener: Handle, options: Ptr) -> i32;
    pub(super) fn gum_interceptor_flush(gum: Handle) -> i32;
    fn gum_interceptor_detach(gum: Handle, listener: Handle);
    #[cfg_attr(target_os = "macos", link_name = "g_object_unref")]
    fn _frida_g_object_unref(object: Handle);
}

unsafe extern "C" fn helper<const ID: u32>(_: u64, arg: u64, out: u64, _: u64, _: u64) -> u64 {
    let Some(ctx) = current() else {
        let unsupported = if cfg!(target_os = "macos") { -102 } else { -95 };
        return if ID == 183 { -22 } else { unsupported } as u64;
    };
    // The caller supplies the output slot.
    unsafe {
        let (dst, value) = match ID {
            183 => (out, nth(ctx, arg as u32)),
            184 => (arg, retval(ctx)),
            _ => return retval(ctx) as u64,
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

unsafe extern "C" fn dispatch<const KIND: i32>(ctx: &Invocation, entry: Target) {
    unsafe { invoke(ctx, entry, KIND, Override::default()) };
}
unsafe fn invoke(ctx: &Invocation, entry: Target, phase: i32, cb: Override) {
    unsafe {
        let Some(state) = enter() else { return };
        let cpu = ctx.cpu.as_ref();
        if phase != LEAVE {
            (*state).cpu_context = cpu.as_ptr();
        }
        let addr = ctx.function as usize;
        let ip = mem::replace(&mut (*state).ip, if phase == OVERRIDE { 0 } else { addr });
        let d = entry.cast::<Dispatch>().as_ref();
        d.invoke(state, || registers(cpu), &[phase], [OVERRIDE, TYPES[3]], cb);
        (*state).ip = ip;
        (*state).cpu_context = ptr::null();
        (*state).depth = 0;
    }
}
unsafe extern "C" fn set_result(data: Ptr, _: u64, value: u64) {
    unsafe { data.cast::<Option<u64>>().write(Some(value)) };
}

unsafe extern "C" fn override_handler() -> Ptr {
    let ctx = some_or_return!(current(), null_mut());
    let mut result: Option<u64> = None;
    let cb = Override {
        set: Some(set_result),
        data: ptr::from_mut(&mut result).cast(),
    };
    unsafe {
        let entry = gum_invocation_context_get_replacement_data(ctx);
        invoke(ctx.as_ref(), entry, OVERRIDE, cb);
    }
    if let Some(v) = result {
        return v as Ptr;
    }
    unsafe {
        let original: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr =
            mem::transmute(ctx.as_ref().function);
        let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|i| nth(ctx, i));
        original(a, b, c, d, e)
    }
}

impl Manager {
    pub fn new(fuzzy: bool) -> Self {
        unsafe {
            gum_init_embedded();
            Self {
                gum: gum_interceptor_obtain(),
                tracer: if fuzzy {
                    gum_backtracer_make_fuzzy()
                } else {
                    gum_backtracer_make_accurate()
                },
                points: Points::default(),
            }
        }
    }
}

impl Hooks {
    pub(super) fn arm(&mut self, gum: Handle, entry: Target, addr: Ptr, kind: i32) -> i32 {
        let check = |status| match status {
            0 | ENOMEM | -17 => status,
            _ => -22,
        };
        unsafe {
            if kind >= OVERRIDE {
                let options = Options([0; 5], entry);
                let hook = override_handler as Ptr;
                let rc = check(replace(gum, addr, hook, null_mut(), &options));
                return_if!(rc != 0, rc);
                self.replacement = addr;
            } else {
                let slot = &mut self.listeners[usize::from(kind == LEAVE)];
                let listener = if kind == LEAVE {
                    call_listener(None, dispatch::<LEAVE>, entry, null_mut())
                } else {
                    gum_make_probe_listener(dispatch::<6>, entry, null_mut())
                };
                let listener = some_or_return!(listener, ENOMEM);
                let rc = check(gum_interceptor_attach(gum, addr, listener.0, null_mut()));
                return_if!(rc != 0, rc);
                *slot = Some(listener);
            }
        }
        0
    }
    pub(super) fn disarm(&mut self, gum: Handle, kind: Option<i32>) {
        unsafe {
            for (ty, slot) in TYPES.into_iter().zip(&mut self.listeners) {
                if let Some(listener) = slot.take_if(|_| kind.is_none_or(|k| k == ty)) {
                    gum_interceptor_detach(gum, listener.0);
                }
            }
            if kind.is_none() && !self.replacement.is_null() {
                gum_interceptor_revert(gum, mem::take(&mut self.replacement));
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
