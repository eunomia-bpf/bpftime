//! CUDA registration notifications and process-wide replacement trampolines.
use crate::{device, elf, passes::symbol, ptx, runtime, Addr, OnDrop, Str};
use bpftime_attach_common::{elf::MAGIC, linux::DlHandle, maps};
use bpftime_runtime::{return_if, some_or_return};
use std::{
    ffi::CStr,
    ptr::null_mut,
    sync::atomic::{AtomicUsize, Ordering::*},
};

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
        original: &mut usize,
        options: Addr,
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
    ($name:ident $(<$i:ident>)? ($($arg:ident: $ty:ty),* $(,)?), $call:ident = $slot:expr, $body:block) => {
        #[allow(unsafe_code)]
        unsafe extern "C" fn $name $(<const $i: usize>)? ($($arg: $ty),*) -> i32 {
            let p = ORIGINAL[$slot].load(Acquire);
            if p == 0 { return UNKNOWN; }
            let $call: unsafe extern "C" fn($($ty),*) -> i32 = unsafe { std::mem::transmute(p) };
            $body
        }
    };
}
type GetName = unsafe extern "C" fn(&mut Str, usize) -> i32;
pub struct Hooks {
    pub function_name: Option<GetName>,
    pub kernel_name: Option<GetName>,
    gum: usize,
    listeners: Vec<usize>,
    _cuda: Option<DlHandle>,
}

#[allow(unsafe_code)]
impl Hooks {
    pub fn install() -> Option<Self> {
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
            (c"cuGraphAddKernelNode", add::<3> as _),
            (c"cuGraphAddKernelNode_v2", add::<4> as _),
            (c"cuGraphExecKernelNodeSetParams", exec::<5> as _),
            (c"cuGraphExecKernelNodeSetParams_v2", exec::<6> as _),
            (c"cuGraphKernelNodeSetParams", set::<7> as _),
            (c"cuGraphKernelNodeSetParams_v2", set::<8> as _),
            (c"cudaMemcpyFromSymbol", from_symbol as _),
            (c"cudaMemcpyFromSymbolAsync", from_async as _),
        ];
        // The interceptor owns each listener until detach. Resolve exports
        // and install replacements in one transaction on this same handle.
        unsafe {
            // Keep global exports available through detach, including rollback.
            let cuda = DlHandle::open(c"libcuda.so.1", 0x102);
            gum_init_embedded();
            let gum = gum_interceptor_obtain();
            return_if!(gum == 0, None);
            let mut hooks = Self {
                function_name: symbol(null_mut(), c"cuFuncGetName"),
                kernel_name: symbol(null_mut(), c"cuKernelGetName"),
                gum,
                listeners: vec![],
                _cuda: cuda,
            };
            let export = |name: &CStr| gum_module_find_global_export_by_name(name.as_ptr());
            gum_interceptor_begin_transaction(gum);
            let _transaction = OnDrop(|| gum_interceptor_end_transaction(gum));
            for (i, name) in notifications.iter().enumerate() {
                let addr = if i == 0 {
                    symbol(-1isize as Addr, name).unwrap_or(0)
                } else {
                    export(name)
                };
                if addr == 0 {
                    continue;
                }
                let on_leave: Option<Callback> = (i == 0 || i >= 6).then_some(leave);
                let listener = gum_make_call_listener(enter, on_leave, i, null_mut());
                return_if!(listener == 0, None);
                hooks.listeners.push(listener);
                let rc = gum_interceptor_attach(gum, addr, listener, null_mut());
                return_if!(rc != 0, None);
            }
            let slots = replacements.into_iter().zip(&ORIGINAL);
            for ((name, func), slot) in slots.filter(|(_, slot)| slot.load(Acquire) == 0) {
                let addr = export(name);
                if addr == 0 {
                    continue;
                }
                let mut original = 0;
                let rc =
                    gum_interceptor_replace(gum, addr, func as usize, &mut original, null_mut());
                if rc == 0 {
                    slot.store(original, Release);
                }
            }
            Some(hooks)
        }
    }
}

#[allow(unsafe_code)]
impl Drop for Hooks {
    fn drop(&mut self) {
        unsafe {
            gum_interceptor_begin_transaction(self.gum);
            for &listener in &self.listeners {
                gum_interceptor_detach(self.gum, listener);
            }
            gum_interceptor_end_transaction(self.gum);
            for &listener in &self.listeners {
                _frida_g_object_unref(listener);
            }
            _frida_g_object_unref(self.gum);
        }
    }
}

fn readable_mapping_end(data: &[u8], addr: usize) -> Option<usize> {
    let (v, _) = maps::find(data, addr)?;
    (v.perms[0] == b'r').then_some(v.hi as usize)
}

#[test]
fn readable_mapping_with_non_utf8_path() {
    let line = b"1000-2000 r--p 00000000 00:01 42 /tmp/\xff";
    assert_eq!(readable_mapping_end(line, 0x1800), Some(0x2000));
}

type Arguments = [usize; 3];

#[allow(unsafe_code)]
unsafe fn invocation(ic: usize) -> *mut Arguments {
    unsafe { gum_invocation_context_get_listener_invocation_data(ic, size_of::<Arguments>()) }
}

#[allow(unsafe_code)]
unsafe extern "C" fn enter(ic: usize, kind: usize) {
    let arg = |i| unsafe { gum_invocation_context_get_nth_argument(ic, i) };
    match kind {
        1 | 2 if arg(3) != 0 => runtime::write(|r| {
            let name = unsafe { CStr::from_ptr(arg(3) as Str) };
            r.register(arg(0), arg(1), name, kind == 2)
        }),
        3 => runtime::write(|r| r.end_registration(arg(0))),
        4 | 5 => {
            let stream = (kind == 5).then(|| arg(5));
            let src = arg(1) as u64;
            let kind = arg(4) as i32;
            with_symbol(arg(0), arg(2), arg(3), |dst, n| unsafe {
                device::copy(dst, src, n, true, kind, stream)
            });
        }
        _ => unsafe {
            let p = invocation(ic);
            return_if!(p.is_null());
            let image = if matches!(kind, 0 | 9) { 0 } else { arg(1) };
            let name = if kind == 8 { arg(2) } else { 0 };
            p.write([arg(0), image, name]);
        },
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn leave(ic: usize, kind: usize) {
    // Frida keeps the three words from enter alive through this callback.
    let result = unsafe { gum_invocation_context_get_return_value(ic) };
    let p = unsafe { invocation(ic) };
    return_if!(p.is_null());
    let [out, image, name] = unsafe { p.read() };
    return_if!(out == 0);
    // CUDA owns the image until return. Never read past its mapping.
    // CUDA may concatenate multiple fat binaries. Bound the walk to the
    // readable mapping containing the wrapper's data.
    runtime::write(|r| {
        let fatbin = |addr| {
            let data = std::fs::read("/proc/self/maps").unwrap_or_default();
            let end = some_or_return!(readable_mapping_end(&data, addr), ptx::Sources::new());
            let len = (end - addr).min(elf::MAX_FATBIN);
            let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
            ptx::extract(elf::fatbin(bytes))
        };
        let ptr = out as *const usize;
        if kind == 0 {
            return_if!(result == 0);
            let data = unsafe { ptr.add(1).read_unaligned() };
            return_if!(data == 0);
            return r.begin_registration(result, fatbin(data));
        }
        return_if!(result as i32 != 0);
        return_if!(kind == 9, r.driver_unload(out));
        return_if!(image == 0);
        let handle = unsafe { ptr.read_unaligned() };
        if kind == 8 {
            return_if!(name == 0);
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
    let launched = runtime::read_symbol(func, |r, symbol| {
        let capture = device::output(|p| unsafe { cudaStreamIsCapturing(stream, p) });
        return_if!(capture.is_some_and(|status| status != 0), None);
        let f = r.host(func, symbol)?;
        device::ensure_context();
        let rc = unsafe {
            cuLaunchKernel(f, g.x, g.y, g.z, b.x, b.y, b.z, shared as u32, stream, args, 0)
        };
        (rc == 0).then(|| unsafe { r.launched(stream, rc) })
    });
    launched.unwrap_or_else(|| unsafe { original(func, g, b, args, shared, stream) })
});
replacement!(cuLaunchKernel => driver(
    function: usize,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    stream: usize,
    args: usize,
    extra: usize,
), original = 2, {
    let call = |p| unsafe { original(p, gx, gy, gz, bx, by, bz, shared, stream, args, extra) };
    runtime::read(|r| {
        let target = unsafe { r.driver(function, 0) }?;
        (target != function).then(|| unsafe { r.launched(stream, call(target)) })
    }).unwrap_or_else(|| call(function))
});

// The two node layouts share an identical prefix. Only v2 has kern and ctx.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Node {
    func: usize,
    dims: [u32; 7],
    params: usize,
    extra: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Extended {
    base: Node,
    kern: usize,
    ctx: usize,
}

macro_rules! graph_hook {
    ($name:ident, $v2:literal, $($arg:ident),+) => {
        replacement!($name<I>($($arg: usize,)+ p: *const Node), f = I, {
            let call = |q| unsafe { f($($arg,)+ q) };
            if p.is_null() { return call(p); }
            runtime::read(|r| {
                let mut node = unsafe {
                    if I == $v2 { p.cast::<Extended>().read() }
                    else { Extended { base: *p, ..Default::default() } }
                };
                node.base.func = unsafe { r.driver(node.base.func, node.kern) }?;
                node.kern = 0;
                Some(call(&node.base))
            }).unwrap_or_else(|| call(p))
        });
    };
}
graph_hook!(add, 4, out, g, deps, n);
graph_hook!(exec, 6, g, node);
graph_hook!(set, 8, node);

fn with_symbol(
    symbol: usize,
    count: usize,
    offset: usize,
    copy: impl FnOnce(u64, usize) -> i32,
) -> Option<i32> {
    runtime::Runtime::retry_bootstrap();
    runtime::read_symbol(symbol, |r, name| {
        let (base, len) = r.global(symbol, name)?;
        let n = count.min(len.saturating_sub(offset));
        return_if!(n == 0, Some(UNKNOWN));
        let rc = copy(base + offset as u64, n);
        Some(if rc == 0 { 0 } else { UNKNOWN })
    })
}

macro_rules! from_symbol_hook {
    ($name:ident, $slot:literal, $stream:expr $(, $arg:ident)?) => {
        replacement!($name(dst: usize, sym: usize, n: usize, off: usize, kind: i32 $(, $arg: usize)?), f = $slot, {
            with_symbol(sym, n, off, |src, n| unsafe {
                device::copy(src, dst as u64, n, false, kind, $stream)
            }).unwrap_or_else(|| unsafe { f(dst, sym, n, off, kind $(, $arg)?) })
        });
    };
}
from_symbol_hook!(from_symbol, 9, None);
from_symbol_hook!(from_async, 10, Some(stream), stream);
