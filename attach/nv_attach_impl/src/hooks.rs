//! CUDA registration notifications and process-wide replacement trampolines.
use crate::{device, elf, gdr::symbol, ptx, runtime, Addr, OnDrop, Str};
use bpftime_attach_common::{elf::MAGIC, linux::DlHandle};
use bpftime_runtime::return_if;
use std::ffi::CStr;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering::*};

type Callback = unsafe extern "C" fn(usize, usize);
extern "C" {
    fn gum_init_embedded();
    fn gum_interceptor_obtain() -> usize;
    fn gum_interceptor_begin_transaction(gum: usize);
    fn gum_interceptor_end_transaction(gum: usize);
    fn gum_module_find_global_export_by_name(name: Str) -> usize;
    fn gum_make_call_listener(
        on: Callback,
        off: Option<Callback>,
        data: usize,
        destroy: Addr,
    ) -> usize;
    fn gum_interceptor_attach(gum: usize, target: usize, listener: usize, options: Addr) -> i32;
    fn gum_interceptor_detach(gum: usize, listener: usize);
    fn gum_interceptor_replace(
        gum: usize,
        target: usize,
        hook: usize,
        orig: &mut usize,
        opts: Addr,
    ) -> i32;
    fn gum_invocation_context_get_nth_argument(ic: usize, n: u32) -> usize;
    fn gum_invocation_context_get_return_value(ic: usize) -> usize;
    fn gum_invocation_context_get_listener_invocation_data(ic: usize, len: usize)
        -> *mut Arguments;
    fn _frida_g_object_unref(object: usize);
    fn cudaStreamIsCapturing(stream: usize, status: &mut i32) -> i32;
}

const UNKNOWN: i32 = 999;
static ORIGINAL: [AtomicUsize; 11] = [const { AtomicUsize::new(0) }; 11];
// Derive the original ABI from the replacement, including the argument
// prefixes that differ between graph operations.
macro_rules! replacement {
    ($api:ident => $name:ident $args:tt, $($rest:tt)*) => {
        extern "C" { pub fn $api $args -> i32; }
        replacement!($name $args, $($rest)*);
    };
    ($name:ident $(<$($i:ident),+>)? ($($arg:ident: $ty:ty),* $(,)?), $call:ident = $slot:expr, $body:block) => {
        #[allow(unsafe_code)]
        extern "C" fn $name $(<$(const $i: usize),+>)? ($($arg: $ty),*) -> i32 {
            let p = ORIGINAL[$slot].load(Acquire);
            return_if!(p == 0, UNKNOWN);
            let $call: extern "C" fn($($ty),*) -> i32 = unsafe { std::mem::transmute(p) };
            $body
        }
    };
}

type GetName = unsafe extern "C" fn(&mut Str, usize) -> i32;
pub(crate) struct Hooks {
    pub function_name: Option<GetName>,
    pub kernel_name: Option<GetName>,
    gum: usize,
    listeners: Vec<usize>,
    _cuda: Option<DlHandle>,
}

#[allow(unsafe_code)]
impl Hooks {
    pub(crate) fn install() -> Option<Self> {
        let notifications = [
            c"__cudaRegisterFatBinary",
            c"__cudaRegisterFunction",
            c"__cudaRegisterVar",
            c"__cudaRegisterFatBinaryEnd",
            c"cudaMemcpyToSymbol",
            c"cudaMemcpyToSymbolAsync",
            c"cuModuleLoadData",
            c"cuModuleLoadDataEx",
            c"cuModuleGetFunction",
            c"cuModuleUnload",
        ];
        let replacements = [
            (c"cudaLaunchKernel", launch::<0> as *const ()),
            (c"cudaLaunchKernel_ptsz", launch::<1> as _),
            (c"cuLaunchKernel", driver as _),
            (c"cuGraphAddKernelNode", add::<3, 0> as _),
            (c"cuGraphAddKernelNode_v2", add::<4, 1> as _),
            (c"cuGraphExecKernelNodeSetParams", exec::<5, 0> as _),
            (c"cuGraphExecKernelNodeSetParams_v2", exec::<6, 1> as _),
            (c"cuGraphKernelNodeSetParams", set::<7, 0> as _),
            (c"cuGraphKernelNodeSetParams_v2", set::<8, 1> as _),
            (c"cudaMemcpyFromSymbol", from_symbol as _),
            (c"cudaMemcpyFromSymbolAsync", from_async as _),
        ];
        // The interceptor owns each listener until detach. Resolve exports
        // and install replacements in one transaction on this same handle.
        // Keep global exports available through detach, including rollback.
        let cuda = unsafe { DlHandle::open(c"libcuda.so.1", 0x102) };
        unsafe { gum_init_embedded() };
        let gum = unsafe { gum_interceptor_obtain() };
        return_if!(gum == 0, None);
        let get = |name| unsafe { symbol(null_mut(), name) };
        let mut hooks = Self {
            function_name: get(c"cuFuncGetName"),
            kernel_name: get(c"cuKernelGetName"),
            gum,
            listeners: vec![],
            _cuda: cuda,
        };
        let export = |n: &CStr| unsafe { gum_module_find_global_export_by_name(n.as_ptr()) };
        unsafe { gum_interceptor_begin_transaction(gum) };
        let _tx = OnDrop(|| unsafe { gum_interceptor_end_transaction(gum) });
        for (i, name) in notifications.iter().enumerate() {
            let addr = if i == 0 {
                unsafe { symbol(-1isize as Addr, name) }.unwrap_or(0)
            } else {
                export(name)
            };
            if addr == 0 {
                continue;
            }
            let on_leave: Option<Callback> = (i == 0 || i >= 6).then_some(leave);
            let l = unsafe { gum_make_call_listener(enter, on_leave, i, null_mut()) };
            return_if!(l == 0, None);
            hooks.listeners.push(l);
            return_if!(
                unsafe { gum_interceptor_attach(gum, addr, l, null_mut()) } != 0,
                None
            );
        }
        for ((name, func), slot) in replacements.into_iter().zip(&ORIGINAL) {
            let (addr, mut orig) = (export(name), 0);
            if slot.load(Acquire) == 0 && addr != 0 {
                let f = func as usize;
                if unsafe { gum_interceptor_replace(gum, addr, f, &mut orig, null_mut()) } == 0 {
                    slot.store(orig, Release);
                }
            }
        }
        Some(hooks)
    }
}

#[allow(unsafe_code)]
impl Drop for Hooks {
    fn drop(&mut self) {
        unsafe { gum_interceptor_begin_transaction(self.gum) };
        for &l in &self.listeners {
            unsafe { gum_interceptor_detach(self.gum, l) };
        }
        unsafe { gum_interceptor_end_transaction(self.gum) };
        for &l in &self.listeners {
            unsafe { _frida_g_object_unref(l) };
        }
        unsafe { _frida_g_object_unref(self.gum) };
    }
}

type Arguments = [usize; 3];

#[allow(unsafe_code)]
fn invocation(ic: usize) -> *mut Arguments {
    unsafe { gum_invocation_context_get_listener_invocation_data(ic, size_of::<Arguments>()) }
}

#[allow(unsafe_code)]
extern "C" fn enter(ic: usize, kind: usize) {
    let arg = |i| unsafe { gum_invocation_context_get_nth_argument(ic, i) };
    match kind {
        1 | 2 if arg(3) != 0 => runtime::write(|r| {
            r.register(
                arg(0),
                arg(1),
                unsafe { CStr::from_ptr(arg(3) as Str) },
                kind == 2,
            );
        }),
        3 => runtime::write(|r| r.end_registration(arg(0))),
        4 | 5 => {
            let stream = (kind == 5).then(|| arg(5));
            copy_symbol(
                arg(0),
                (arg(1) as u64, true),
                arg(2),
                arg(3),
                arg(4) as i32,
                stream,
            );
        }
        _ => {
            let p = invocation(ic);
            return_if!(p.is_null());
            let image = if matches!(kind, 0 | 9) { 0 } else { arg(1) };
            let name = if kind == 8 { arg(2) } else { 0 };
            unsafe { p.write([arg(0), image, name]) };
        }
    }
}

#[allow(unsafe_code)]
extern "C" fn leave(ic: usize, kind: usize) {
    // Frida keeps the three words from enter alive through this callback.
    let (result, p) = (
        unsafe { gum_invocation_context_get_return_value(ic) },
        invocation(ic),
    );
    return_if!(p.is_null());
    let [out, image, name] = unsafe { p.read() };
    return_if!(out == 0);
    // CUDA owns the image until return. Never read past its mapping.
    // CUDA may concatenate multiple fat binaries. Bound the walk to the
    // readable mapping containing the wrapper's data.
    runtime::write(|r| {
        let fatbin = |addr| {
            // SAFETY: `need = 1` bounds the slice to the image's own VMA, kept live by CUDA until return.
            unsafe { elf::with_mapped(addr, 1, elf::MAX_FATBIN, |b| ptx::extract(elf::fatbin(b))) }
                .unwrap_or_default()
        };
        let ptr = out as *const usize;
        if kind == 0 {
            let data = unsafe { ptr.add(1).read_unaligned() };
            return_if!(result == 0 || data == 0);
            return r.begin_registration(result, fatbin(data));
        }
        return_if!(result as i32 != 0);
        return_if!(kind == 9, r.driver_unload(out));
        return_if!(image == 0 || (kind == 8 && name == 0));
        let handle = unsafe { ptr.read_unaligned() };
        if kind == 8 {
            return r.driver_function(image, handle, unsafe { CStr::from_ptr(name as Str) });
        }
        const CUBIN: u32 = u32::from_le_bytes(*MAGIC);
        let sources = match unsafe { (image as *const u32).read_unaligned() } {
            elf::FATBIN_MAGIC => fatbin(image),
            CUBIN => ptx::Sources::new(),
            _ => {
                let text = unsafe { CStr::from_ptr(image as Str) }.to_bytes();
                return_if!(ptx::find(text, b".version").is_none());
                ptx::Sources::from([("module.ptx".into(), text.into())])
            }
        };
        r.driver_load(handle, sources);
    });
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Dim {
    x: u32,
    y: u32,
    z: u32,
}

replacement!(launch<I>(func: usize, g: Dim, b: Dim, args: usize, shared: usize, stream: usize), original = I, {
    runtime::read_symbol(func, |r, symbol| {
        let capture = device::output(|p| unsafe { cudaStreamIsCapturing(stream, p) });
        return_if!(capture.is_some_and(|s| s != 0), None);
        let f = r.host(func, symbol)?;
        device::ensure_context();
        let rc = unsafe { cuLaunchKernel(f, g.x, g.y, g.z, b.x, b.y, b.z, shared as u32, stream, args, 0) };
        (rc == 0).then(|| r.launched(stream, rc))
    }).unwrap_or_else(|| original(func, g, b, args, shared, stream))
});
replacement!(cuLaunchKernel => driver(
    function: usize, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32,
    shared: u32, stream: usize, args: usize, extra: usize,
), original = 2, {
    let call = |p| original(p, gx, gy, gz, bx, by, bz, shared, stream, args, extra);
    runtime::read_symbol(0, |r, _| {
        let target = r.driver(function, 0)?;
        (target != function).then(|| r.launched(stream, call(target)))
    }).unwrap_or_else(|| call(function))
});

// The two node layouts share an identical prefix. Only v2 has kern and ctx.
#[repr(C)]
#[derive(Clone, Copy)]
struct Node<const E: usize> {
    func: usize,
    dims: [u32; 7],
    params: usize,
    extra: usize,
    kern: [usize; E],
    ctx: [usize; E],
}

macro_rules! graph_hook {
    ($name:ident, $($arg:ident),+) => {
        replacement!($name<I, N>($($arg: usize,)+ p: *const Node<N>), f = I, {
            let call = |q| f($($arg,)+ q);
            return_if!(p.is_null(), call(p));
            runtime::read_symbol(0, |r, _| {
                let mut node = unsafe { *p };
                node.func = r.driver(node.func, node.kern.first_mut().map_or(0, std::mem::take))?;
                Some(call(&node))
            }).unwrap_or_else(|| call(p))
        });
    };
}
graph_hook!(add, out, g, deps, n);
graph_hook!(exec, g, node);
graph_hook!(set, node);

#[allow(unsafe_code)]
fn copy_symbol(
    sym: usize,
    (other, write): (u64, bool),
    count: usize,
    off: usize,
    kind: i32,
    stream: Option<usize>,
) -> Option<i32> {
    runtime::write(|r| {
        if !r.session.loaded {
            r.bootstrap(elf::Images::scan());
        }
    });
    runtime::read_symbol(sym, |r, name| {
        let (base, len) = r.global(sym, name)?;
        let n = count.min(len.saturating_sub(off));
        return_if!(n == 0, Some(UNKNOWN));
        let ok = unsafe { device::copy(base + off as u64, other, n, write, kind, stream) } == 0;
        Some(if ok { 0 } else { UNKNOWN })
    })
}

replacement!(
    from_symbol(dst: usize, sym: usize, n: usize, off: usize, kind: i32),
    f = 9,
    {
        copy_symbol(sym, (dst as u64, false), n, off, kind, None)
            .unwrap_or_else(|| f(dst, sym, n, off, kind))
    }
);
replacement!(
    from_async(dst: usize, sym: usize, n: usize, off: usize, kind: i32, stream: usize),
    f = 10,
    {
        copy_symbol(sym, (dst as u64, false), n, off, kind, Some(stream))
            .unwrap_or_else(|| f(dst, sym, n, off, kind, stream))
    }
);
