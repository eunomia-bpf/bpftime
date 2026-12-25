// SPDX-License-Identifier: MIT
use super::*;
use bpftime_runtime::{bpftime_callback_state, enter_callback, some_or_return, Override, Register};

const EOPNOTSUPP: i32 = if cfg!(target_os = "macos") { -102 } else { -95 };

#[repr(C)]
struct Invocation(Ptr, NonNull<Cpu>);

// GumInterceptorOptions is 40 bytes on LP64, with relocation_policy at offset 8.
// GumReplaceOptions appends replacement_data; GumAttachOptions adds ignorability.
#[repr(C)]
struct Options([u32; 10], Ptr, u64);
const _: () = assert!(mem::size_of::<Options>() == 56);

#[repr(C)]
struct ReturnAddresses(u32, [u64; 16]);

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
    #[cfg(target_os = "linux")]
    pub(super) fn gum_memory_query_protection(address: Ptr, protection: &mut i32) -> i32;
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    pub(super) safe fn gum_module_registry_obtain() -> Ptr;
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
    fn gum_interceptor_replace(g: Handle, p: Ptr, h: Ptr, o: *mut Ptr, opt: &Options) -> i32;
    fn gum_interceptor_revert(gum: Handle, addr: Ptr);
    fn gum_make_call_listener(on: Ptr, off: OnCall, d: Handle, drop: Ptr) -> Option<Object>;
    fn gum_make_probe_listener(enter: OnCall, data: Handle, destroy: Ptr) -> Option<Object>;
    fn gum_interceptor_attach(gum: Handle, addr: Ptr, listener: Handle, options: &Options) -> i32;
    pub(super) fn gum_interceptor_flush(gum: Handle) -> i32;
    fn gum_interceptor_detach(gum: Handle, listener: Handle);
    #[cfg_attr(target_os = "macos", link_name = "g_object_unref")]
    fn _frida_g_object_unref(object: Handle);
}

/// # Safety
/// For IDs 183 and 184, the output register argument must point to a writable `u64`.
unsafe extern "C" fn helper<const ID: u32>(_: u64, arg: u64, out: u64, _: u64, _: u64) -> u64 {
    let miss = if ID == 183 { -22 } else { EOPNOTSUPP } as u64;
    let ctx = some_or_return!(gum_interceptor_get_current_invocation(), miss);
    // The caller supplies the output slot.
    unsafe {
        let (dst, val) = match ID {
            183 => (out, nth(ctx, arg as u32)),
            184 => (arg, gum_invocation_context_get_return_value(ctx)),
            _ => return gum_invocation_context_get_return_value(ctx) as u64,
        };
        (dst as *mut u64).write_unaligned(val as u64);
    }
    0
}
/// # Safety
/// `reg` and `ctx` must satisfy `bpftime_attach_common::register_helpers`.
pub(super) unsafe extern "C" fn helpers(_: Ptr, reg: Register, ctx: Ptr) -> i32 {
    unsafe { common::register_helpers(reg, ctx, [helper::<183>, helper::<184>, helper::<186>]) }
}

impl Manager {
    pub fn new(fuzzy: bool) -> Self {
        gum_init_embedded();
        let t = [gum_backtracer_make_accurate, gum_backtracer_make_fuzzy][usize::from(fuzzy)]();
        Self(t, gum_interceptor_obtain(), Points::new())
    }

    pub fn stack(&self, frames: &mut [u64]) -> usize {
        let tracer = some_or_return!(&self.0, 0);
        let mut out = ReturnAddresses(0, [0; 16]);
        unsafe {
            let cpu = some_or_return!(bpftime_callback_state().as_ref(), 0).cpu_context;
            return_if!(frames.is_empty() || cpu.is_null(), 0);
            gum_backtracer_generate(tracer.0, cpu, &mut out);
        }
        let n = frames.len().min(out.0 as usize).min(16);
        frames[..n].copy_from_slice(&out.1[..n]);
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

fn invoke(cpu: &Cpu, d: &Dispatch, phase: i32, ip: usize, out: Option<&mut Option<u64>>) {
    let state = some_or_return!(enter_callback());
    let cb = out.map_or_else(Override::default, Override::capture);
    unsafe {
        (*state).cpu_context = if phase == LEAVE { null() } else { cpu.as_ptr() };
        d.invoke(state, || registers(cpu), phase, ip, cb);
        ((*state).cpu_context, (*state).depth) = (null(), 0);
    }
}

/// # Safety
/// Called by Frida with a live `Invocation` and `Dispatch` handle.
unsafe extern "C" fn dispatch<const KIND: i32>(ctx: &Invocation, entry: Handle) {
    let (cpu, d) = unsafe { (ctx.1.as_ref(), entry.cast::<Dispatch>().as_ref()) };
    invoke(cpu, d, KIND, ctx.0 as usize, None);
}

/// # Safety
/// Called by Frida as an interceptor replacement handler.
unsafe extern "C" fn override_handler() -> Ptr {
    let ctx = some_or_return!(gum_interceptor_get_current_invocation(), null_mut());
    let mut result = None;
    unsafe {
        let inv = ctx.as_ref();
        let d = gum_invocation_context_get_replacement_data(ctx).cast();
        invoke(inv.1.as_ref(), d.as_ref(), OVERRIDE, 0, Some(&mut result));
        return_if!(result.is_some(), result.unwrap_or(0) as Ptr);
        let orig: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr) -> Ptr = mem::transmute(inv.0);
        let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|i| nth(ctx, i));
        orig(a, b, c, d, e)
    }
}

// Allow forced relocation only when an endbr64-prefixed function reaches ret
// and fills Frida's 5-byte near detour window with NOP/INT3 alignment padding.
#[cfg(target_arch = "x86_64")]
pub fn padded_ret(bytes: &[u8]) -> Option<()> {
    let body = bytes.strip_prefix(&[0xf3, 0x0f, 0x1e, 0xfa])?;
    let mut pos = body.get(..5)?.iter().rposition(|&byte| byte == 0xc3)? + 1;
    while pos < 5 {
        let rest = &body[pos..];
        let pre = rest.iter().position(|byte| !matches!(byte, 0x66 | 0x2e))?;
        pos += match rest[pre] {
            0x90 => pre + 1,
            0xcc if pre == 0 => 1,
            0x0f if rest.get(pre + 1) == Some(&0x1f) => common::modrm_end(rest, pre + 2)?,
            _ => return None,
        };
    }
    Some(())
}

/// # Safety
/// `gum` must be a live interceptor handle, `pc` a readable function entry
/// address, and `hook` a valid listener (`Ok`) or replacement `Dispatch` (`Err`).
unsafe fn apply(gum: Handle, pc: Ptr, hook: Result<Handle, Handle>) -> i32 {
    let mut opt = Options([0; 10], hook.err().map_or(null_mut(), NonNull::as_ptr), 0);
    unsafe {
        let call = |o: &Options| match hook {
            Ok(l) => gum_interceptor_attach(gum, pc, l, o),
            Err(_) => gum_interceptor_replace(gum, pc, override_handler as Ptr, null_mut(), o),
        };
        let mut rc = call(&opt);
        #[cfg(target_arch = "x86_64")]
        if rc == -2 {
            let b = core::slice::from_raw_parts(pc.cast(), (4096 - (pc as usize & 4095)).min(24));
            if padded_ret(b).is_some() {
                opt.0[2] = 3; // GUM_RELOCATION_FORCED
                rc = call(&opt);
            }
        }
        matches!(rc, 0 | -12 | -17).then_some(rc).unwrap_or(-22)
    }
}

impl Hooks {
    /// # Safety
    /// `gum` must be a live interceptor handle and `pc` a valid code address.
    pub(super) unsafe fn arm(&mut self, gum: Handle, d: &Dispatch, pc: Ptr, ty: i32) -> i32 {
        let data = NonNull::from(d).cast();
        unsafe {
            if ty >= OVERRIDE {
                let rc = apply(gum, pc, Err(data));
                self.1 = NonNull::new(pc).filter(|_| rc == 0);
                return rc;
            }
            let l = match ty {
                LEAVE => gum_make_call_listener(null_mut(), dispatch::<LEAVE>, data, null_mut()),
                _ => gum_make_probe_listener(dispatch::<{ UPROBE_TYPES[0] }>, data, null_mut()),
            };
            let l = some_or_return!(l, -12);
            let rc = apply(gum, pc, Ok(l.0));
            self.0[usize::from(ty == LEAVE)] = (rc == 0).then_some(l);
            rc
        }
    }

    pub(super) fn disarm(&mut self, gum: Handle, kind: Option<i32>) -> i32 {
        for (ty, slot) in UPROBE_TYPES.into_iter().zip(&mut self.0) {
            if let Some(l) = slot.take_if(|_| kind.is_none_or(|k| k == ty)) {
                unsafe { gum_interceptor_detach(gum, l.0) };
            }
        }
        if let Some(pc) = self.1.take_if(|_| kind.is_none()) {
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
