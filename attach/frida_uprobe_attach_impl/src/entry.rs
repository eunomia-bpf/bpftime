// SPDX-License-Identifier: MIT
use super::*;
use core::mem::transmute;

#[repr(C)]
struct Invocation<'a>(usize, &'a Cpu);

#[repr(C)]
struct ReturnAddresses(u32, [u64; 16]);

pub(super) type Handle = NonNull<core::ffi::c_void>;
#[repr(transparent)]
pub(super) struct Object(pub Handle);
impl Drop for Object {
    fn drop(&mut self) {
        unsafe { _frida_g_object_unref(self.0) };
    }
}

#[derive(Default)]
pub(super) struct Hooks {
    listeners: [Option<Object>; 2],
    replacement: Option<Handle>,
}

type OnCall = extern "C" fn(&Invocation<'_>, &Dispatch);
type Orig = unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr;
type Opt = Option<Handle>;
type Cb = Option<OnCall>;
type Out<'a> = Option<&'a mut Ptr>;
// Zero-argument Gum queries and singletons cannot dereference caller pointers.
unsafe extern "C" {
    safe fn gum_interceptor_get_current_invocation() -> Option<Handle>;
    safe fn gum_init_embedded();
    safe fn gum_interceptor_obtain() -> Object;
    safe fn gum_backtracer_make_fuzzy() -> Option<Object>;
    safe fn gum_backtracer_make_accurate() -> Option<Object>;
}
extern "C" {
    #[link_name = "gum_invocation_context_get_nth_argument"]
    fn nth(ctx: Handle, n: u32) -> Ptr;
    fn gum_invocation_context_get_return_value(ctx: Handle) -> Ptr;
    fn gum_backtracer_generate(tracer: Handle, cpu: &Cpu, array: &mut ReturnAddresses);
    #[link_name = "gum_invocation_context_get_replacement_data"]
    fn replacement_data(ctx: Handle) -> Ptr;
    #[link_name = "gum_interceptor_replace"]
    fn replace(gum: Handle, at: Ptr, hook: Ptr, out: Out<'_>, opt: &[Opt; 6]) -> i32;
    fn gum_interceptor_revert(gum: Handle, addr: Ptr);
    fn gum_make_call_listener(on: Cb, off: OnCall, data: Handle, free: Cb) -> Option<Object>;
    fn gum_make_probe_listener(enter: OnCall, data: Handle, destroy: Cb) -> Option<Object>;
    fn gum_interceptor_attach(gum: Handle, addr: Ptr, listener: Handle, opt: Opt) -> i32;
    fn gum_interceptor_flush(gum: Handle) -> i32;
    fn gum_interceptor_detach(gum: Handle, listener: Handle);
    #[cfg_attr(target_os = "macos", link_name = "g_object_unref")]
    fn _frida_g_object_unref(object: Handle);
    #[cfg(target_os = "linux")]
    fn gum_memory_query_region(address: Ptr, range: &mut [u64; 2], prot: &mut i32) -> i32;
    #[cfg(target_os = "linux")]
    fn gum_interceptor_replace_fast(gum: Handle, at: Ptr, to: Ptr, out: Out<'_>, opt: Opt) -> i32;
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    fn gum_module_registry_obtain() -> Ptr;
}

// Replace Frida's 8 KiB-stack + sscanf /proc/self/maps scan so 16 KiB pthread stacks survive.
#[cfg(target_os = "linux")]
extern "C" fn query_region(addr: u64, range: &mut [u64; 2], prot: &mut i32) -> i32 {
    let mut found = 0;
    maps::headers::<256>(maps::reader(), |lo, hi, perms, _| {
        if (lo..hi).contains(&addr) {
            (*range, *prot, found) = ([lo, hi - lo], maps::prot(perms), 1);
        }
        addr < hi
    });
    found
}

pub(super) fn uprobe(arg: Option<u32>) -> Option<u64> {
    let ctx = gum_interceptor_get_current_invocation()?;
    Some(match arg {
        Some(n) if n >= if cfg!(target_arch = "x86_64") { 6 } else { 8 } => return None,
        Some(n) => unsafe { nth(ctx, n) },
        None => unsafe { gum_invocation_context_get_return_value(ctx) },
    } as u64)
}

impl Manager {
    pub fn new(fuzzy: bool) -> Self {
        gum_init_embedded();
        let gum = gum_interceptor_obtain();
        #[cfg(target_os = "linux")]
        {
            // Probe PROCMAP_QUERY before late attachment can leak ENOTTY.
            unsafe { gum_memory_query_region(Self::new as Ptr, &mut [0; 2], &mut 0) };
            #[cfg(target_arch = "aarch64")]
            let _ = unsafe { gum_module_registry_obtain() };
            // Benign if already installed (GUM_REPLACE_ALREADY_REPLACED = -3) on re-init.
            let (target, hook) = (gum_memory_query_region as Ptr, query_region as Ptr);
            unsafe { gum_interceptor_replace_fast(gum.0, target, hook, None, None) };
        }
        Self {
            gum,
            tracer: if fuzzy {
                gum_backtracer_make_fuzzy()
            } else {
                gum_backtracer_make_accurate()
            },
            points: Points::new(),
        }
    }

    pub(super) fn clear(&self, g: &mut AttachGuard, addr: Option<usize>) -> Result<(), i32> {
        let gum = self.gum.0;
        let rc = unsafe { self.points.clear(g, addr, |h| _ = h.disarm(gum, None)) };
        if addr.is_none() && unsafe { gum_interceptor_flush(gum) } != 0 {
            unsafe { self.points.reclaim(g) };
        }
        rc
    }

    pub fn stack(&self, frames: &mut [u64]) -> usize {
        let tracer = some_or_return!(self.tracer.as_ref().filter(|_| !frames.is_empty()), 0);
        with_callback_context::<Cpu, _>(|cpu| {
            let mut out = ReturnAddresses(0, [0; 16]);
            unsafe { gum_backtracer_generate(tracer.0, cpu, &mut out) };
            let n = frames.len().min(out.0 as usize).min(out.1.len());
            frames[..n].copy_from_slice(&out.1[..n]);
            n
        })
        .unwrap_or(0)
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

extern "C" fn dispatch<const KIND: i32>(&Invocation(ip, cpu): &Invocation<'_>, d: &Dispatch) {
    if KIND == LEAVE {
        d.invoke_scoped(&(), |_| registers(cpu), LEAVE, ip, false);
    } else {
        d.invoke_scoped(cpu, registers, ENTRY, ip, false);
    }
}

extern "C" fn override_handler() -> Ptr {
    let ctx = some_or_return!(gum_interceptor_get_current_invocation(), null_mut());
    let inv = unsafe { ctx.cast::<Invocation<'_>>().as_ref() };
    let disp = unsafe { replacement_data(ctx).cast::<Dispatch>().as_ref() };
    let disp = some_or_return!(disp, null_mut());
    if let Some(val) = disp.invoke_scoped(inv.1, registers, OVERRIDE, 0, true).1 {
        return val as Ptr;
    }
    let [arg0, arg1, arg2, arg3, arg4] = [0, 1, 2, 3, 4].map(|idx| unsafe { nth(ctx, idx) });
    unsafe { transmute::<usize, Orig>(inv.0)(arg0, arg1, arg2, arg3, arg4) }
}

impl Hooks {
    pub(super) fn arm(&mut self, gum: Handle, d: &Dispatch, pc: Ptr, ty: i32) -> i32 {
        let data = NonNull::from(d).cast();
        let rc = if ty >= OVERRIDE {
            // GumReplaceOptions has 40 bytes of instrumentation before replacement_data on LP64.
            let mut opt = [None; 6];
            opt[5] = Some(data);
            let rc = unsafe { replace(gum, pc, override_handler as Ptr, None, &opt) };
            self.replacement = NonNull::new(pc).filter(|_| rc == 0);
            rc
        } else {
            let leave = ty == LEAVE;
            let listener = if leave {
                unsafe { gum_make_call_listener(None, dispatch::<LEAVE>, data, None) }
            } else {
                unsafe { gum_make_probe_listener(dispatch::<ENTRY>, data, None) }
            };
            let listener = some_or_return!(listener, -12);
            let rc = unsafe { gum_interceptor_attach(gum, pc, listener.0, None) };
            self.listeners[usize::from(leave)] = (rc == 0).then_some(listener);
            rc
        };
        return_if!(matches!(rc, 0 | -12 | -17), rc);
        -22
    }

    pub(super) fn disarm(&mut self, gum: Handle, kind: Option<i32>) -> i32 {
        for (ty, slot) in UPROBE_TYPES.into_iter().zip(&mut self.listeners) {
            if let Some(listener) = slot.take_if(|_| kind.is_none_or(|k| k == ty)) {
                unsafe { gum_interceptor_detach(gum, listener.0) };
            }
        }
        if let Some(pc) = self.replacement.take_if(|_| kind.is_none()) {
            unsafe { gum_interceptor_revert(gum, pc.as_ptr()) };
        }
        0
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
