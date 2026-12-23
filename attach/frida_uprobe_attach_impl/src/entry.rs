// SPDX-License-Identifier: MIT
use super::*;
use bpftime_attach_base::{enter, register_helpers};
use bpftime_runtime::{bpftime_callback_state, some_or_return, Callbacks, Override, Register};
use core::{mem, ptr};

const LEAVE: u32 = 1;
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
    fn gum_interceptor_begin_transaction(gum: Handle);
    fn gum_interceptor_end_transaction(gum: Handle);
    #[link_name = "gum_interceptor_replace"]
    fn replace(gum: Handle, at: Ptr, hook: Ptr, out: *mut Ptr, opt: &Options) -> i32;
    fn gum_interceptor_revert(gum: Handle, addr: Ptr);
    #[link_name = "gum_make_call_listener"]
    fn call_listener(on: Option<OnCall>, off: OnCall, data: Target, drop: Ptr) -> Option<Object>;
    fn gum_make_probe_listener(enter: OnCall, data: Target, destroy: Ptr) -> Option<Object>;
    fn gum_interceptor_attach(gum: Handle, addr: Ptr, listener: Handle, options: Ptr) -> i32;
    fn gum_interceptor_detach(gum: Handle, listener: Handle);
    #[cfg_attr(target_os = "macos", link_name = "g_try_malloc0")]
    safe fn _frida_g_try_malloc0(size: usize) -> Option<Handle>;
    #[cfg_attr(target_os = "macos", link_name = "g_free")]
    fn _frida_g_free(data: Ptr);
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

unsafe extern "C" fn dispatch<const KIND: u32>(ctx: &Invocation, entry: Target) {
    unsafe {
        if let Some(mut state) = enter().and_then(NonNull::new) {
            invoke(ctx.cpu.as_ref(), entry, KIND, state);
            state.as_mut().depth = 0;
        }
    }
}

// A callback can detach any link, including itself and the last entry.
// End all borrows before calling out and reload the cursor from TLS afterwards.
unsafe fn invoke(cpu: &Cpu, entry: Target, kind: u32, mut state: NonNull<Callbacks>) {
    let mut regs = registers(cpu);
    let regs = (&raw mut regs).cast();
    let (entry, tls) = unsafe { (entry.as_ref(), state.as_mut()) };
    let cpu = cpu.as_ptr();
    tls.cpu_context = if kind == LEAVE { ptr::null() } else { cpu };
    let saved = tls.ip;
    let addr = entry.function as usize;
    let addr = if kind == OVERRIDE { 0 } else { addr };
    let mut cb = entry.head(kind).load(Acquire);
    while let Some(link) = unsafe { cb.as_ref() } {
        let tls = unsafe { state.as_mut() };
        tls.next_callback = link.next.load(Acquire).cast();
        tls.ip = addr;
        let mut value = 0;
        let replace = link.kind == 3;
        let status = unsafe { (link.run)(link.data, regs, size_of::<Regs>(), &mut value) };
        if replace && status >= 0 {
            if let Override { set: Some(f), data } = unsafe { state.as_ref() }.override_cb {
                unsafe { f(data, 0, value) }
            }
        }
        cb = unsafe { state.as_ref() }.next_callback.cast();
    }
    let tls = unsafe { state.as_mut() };
    tls.ip = saved;
    tls.cpu_context = ptr::null();
}

fn result_slot(result: &mut Option<u64>) -> Override {
    Override {
        set: Some(set_result),
        data: ptr::from_mut(result).cast(),
    }
}

unsafe extern "C" fn set_result(data: Ptr, _: u64, value: u64) {
    unsafe { data.cast::<Option<u64>>().write(Some(value)) };
}

unsafe extern "C" fn override_handler() -> Ptr {
    let ctx = some_or_return!(current(), null_mut());
    if let Some(mut state) = unsafe { enter() }.and_then(NonNull::new) {
        let mut result = None;
        // Scope the override to this invocation.
        unsafe {
            let entry = gum_invocation_context_get_replacement_data(ctx);
            let saved = mem::replace(&mut state.as_mut().override_cb, result_slot(&mut result));
            invoke(ctx.as_ref().cpu.as_ref(), entry, OVERRIDE, state);
            let tls = state.as_mut();
            tls.override_cb = saved;
            tls.depth = 0;
        }
        if let Some(value) = result {
            return value as Ptr;
        }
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
                next_id: 0,
                targets: [const { None }; 127],
                links: [const { None }; 127],
            }
        }
    }
}

// Each bucket owns its nodes. The atomic dispatch chains only borrow them.
#[repr(transparent)]
pub(super) struct Owned<T>(pub NonNull<T>);
impl<T> Owned<T> {
    pub(super) fn new(value: T) -> Result<Self, i32> {
        const { assert!(align_of::<T>() <= 16) };
        let p = _frida_g_try_malloc0(size_of::<T>()).ok_or(ENOMEM)?.cast();
        unsafe { p.write(value) };
        Ok(Self(p))
    }
}
impl<T> core::ops::Deref for Owned<T> {
    type Target = T;
    fn deref(&self) -> &T {
        unsafe { self.0.as_ref() }
    }
}
impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        unsafe {
            self.0.drop_in_place();
            _frida_g_free(self.0.as_ptr().cast());
        }
    }
}

struct GumTransaction(Handle);
impl Drop for GumTransaction {
    fn drop(&mut self) {
        unsafe { gum_interceptor_end_transaction(self.0) };
    }
}

pub(super) unsafe fn arm(gum: Handle, entry: Target, addr: Ptr, kind: u32) -> Result<(), i32> {
    unsafe { gum_interceptor_begin_transaction(gum) };
    let _tx = GumTransaction(gum);
    let check = |status| match status {
        0 => Ok(()),
        ENOMEM | -17 => Err(status),
        _ => Err(-22),
    };
    // Dispatch may still read the other fields.
    unsafe {
        if kind == OVERRIDE {
            let options = Options([0; 5], entry);
            let hook = override_handler as Ptr;
            check(replace(gum, addr, hook, null_mut(), &options))?;
            (*entry.as_ptr()).replaced = true;
        } else {
            let listener = if kind == LEAVE {
                call_listener(None, dispatch::<LEAVE>, entry, null_mut())
            } else {
                gum_make_probe_listener(dispatch::<0>, entry, null_mut())
            }
            .ok_or(ENOMEM)?;
            check(gum_interceptor_attach(gum, addr, listener.0, null_mut()))?;
            (*entry.as_ptr()).listeners[kind as usize] = Some(listener);
        }
    }
    Ok(())
}

impl Owned<Link> {
    pub(super) fn release(self) {
        // Only advance the active dispatch cursor.
        if let Some(state) = unsafe { bpftime_callback_state().as_mut() } {
            if state.depth != 0 && state.next_callback == self.0.as_ptr().cast() {
                state.next_callback = self.next.load(Acquire).cast();
            }
        }
    }
}
impl Owned<Entry> {
    pub(super) fn disarm(mut self, gum: Handle) {
        let e = unsafe { self.0.as_mut() };
        for listener in mem::take(&mut e.listeners).into_iter().flatten() {
            unsafe { gum_interceptor_detach(gum, listener.0) };
        }
        if e.replaced {
            unsafe { gum_interceptor_revert(gum, e.function) };
        }
    }
}

impl Drop for Manager {
    fn drop(&mut self) {
        // Callbacks are quiescent. Disarm all targets before freeing links.
        for slot in &mut self.targets {
            while let Some(mut e) = slot.take() {
                *slot = unsafe { e.0.as_mut() }.next.take();
                e.disarm(self.gum.0);
            }
        }
        for slot in &mut self.links {
            while let Some(mut cb) = slot.take() {
                *slot = unsafe { cb.0.as_mut() }.by_id.take();
                cb.release();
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

// Drive dispatch directly so the workspace tests also cover hosts without
// the native interceptor or a JIT.
#[cfg(test)]
fn dispatch_once(ty: i32, status: i32) -> (bool, Option<u64>) {
    struct Hit(NonNull<Callbacks>, usize, bool, i32);
    unsafe extern "C" fn run(data: Ptr, _: Ptr, _: usize, out: *mut u64) -> i32 {
        unsafe {
            let Hit(state, ip, has_cpu, status) = &mut *data.cast::<Hit>();
            *ip = state.as_ref().ip;
            *has_cpu = !state.as_ref().cpu_context.is_null();
            *out = 42;
            *status
        }
    }
    let mut result = None;
    let mut state: Callbacks = unsafe { mem::zeroed() };
    let mut e = Entry::default();
    state.ip = 123;
    state.override_cb = result_slot(&mut result);
    let mut hit = Hit(NonNull::from(&mut state), 0, false, status);
    let cpu = core::array::from_fn(|_| 0);
    e.function = cpu.as_ptr().cast_mut().cast();
    let kind = kind(ty).unwrap();
    let mut link = Link::new(NonNull::from(&mut e), 1, kind, run, (&raw mut hit).cast());
    e.head(kind).store(&raw mut link, Release);
    unsafe { invoke(&cpu, link.owner, kind.min(OVERRIDE), hit.0) };
    assert_eq!(state.ip, 123);
    assert!(state.cpu_context.is_null());
    let addr = e.function as usize;
    assert_eq!(hit.1, if kind < OVERRIDE { addr } else { 0 });
    (hit.2, result)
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
