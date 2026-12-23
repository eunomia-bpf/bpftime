//! CUDA registration notifications and process-wide replacement trampolines.
use crate::{
    device, elf,
    passes::{dlopen, symbol, Library},
    ptx,
    runtime::{self, cuLaunchKernel},
    Addr, Str,
};
use bpftime_attach_common::{elf::MAGIC, maps};
use bpftime_runtime::return_if;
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
    fn gum_make_call_listener(on: Callback, off: Option<Callback>, i: usize, d: Addr) -> usize;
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
    fn gum_invocation_context_get_listener_invocation_data(
        ic: usize,
        len: usize,
    ) -> *mut [usize; 3];
    fn _frida_g_object_unref(object: usize);
    fn cudaStreamIsCapturing(stream: usize, status: &mut i32) -> i32;
    fn cuMemcpyDtoD_v2(dst: u64, src: u64, n: usize) -> i32;
    fn cuMemcpyDtoDAsync_v2(dst: u64, src: u64, n: usize, stream: usize) -> i32;
}
const UNKNOWN: i32 = 999;
static ORIGINAL: [AtomicUsize; 11] = [const { AtomicUsize::new(0) }; 11];
// Derive the original ABI from the replacement, including the argument
// prefixes that differ between graph operations.
macro_rules! replacement {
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
    _cuda: Option<Library>,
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
            let handle = dlopen(c"libcuda.so.1".as_ptr(), 0x102);
            let cuda = (handle != 0).then(|| Library(handle));
            gum_init_embedded();
            let gum = gum_interceptor_obtain();
            return_if!(gum == 0, None);
            let mut hooks = Self {
                function_name: symbol(0, c"cuFuncGetName"),
                kernel_name: symbol(0, c"cuKernelGetName"),
                gum,
                listeners: vec![],
                _cuda: cuda,
            };
            let export = |name: &CStr| gum_module_find_global_export_by_name(name.as_ptr());
            gum_interceptor_begin_transaction(gum);
            let attached = notifications.iter().enumerate().all(|(i, name)| {
                let addr = if i == 0 {
                    symbol(usize::MAX, name).unwrap_or(0)
                } else {
                    export(name)
                };
                return_if!(addr == 0, true);
                let on_leave: Option<Callback> = (i == 0 || i >= 6).then_some(leave);
                let listener = gum_make_call_listener(enter, on_leave, i, null_mut());
                return_if!(listener == 0, false);
                hooks.listeners.push(listener);
                gum_interceptor_attach(gum, addr, listener, null_mut()) == 0
            });
            if attached {
                for ((name, func), slot) in replacements.into_iter().zip(&ORIGINAL) {
                    if slot.load(Acquire) != 0 {
                        continue;
                    }
                    let addr = export(name);
                    if addr == 0 {
                        continue;
                    }
                    let mut original = 0;
                    if gum_interceptor_replace(gum, addr, func as usize, &mut original, null_mut())
                        == 0
                    {
                        slot.store(original, Release);
                    }
                }
            }
            gum_interceptor_end_transaction(gum);
            attached.then_some(hooks)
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

// CUDA may concatenate multiple fat binaries. Bound the walk to the
// readable mapping containing the wrapper's data.
fn fatbin_len(addr: usize) -> usize {
    std::fs::read("/proc/self/maps")
        .ok()
        .and_then(|data| readable_mapping_end(&data, addr))
        .map_or(0, |end| (end - addr).min(elf::MAX_FATBIN))
}
#[allow(unsafe_code)]
unsafe extern "C" fn enter(ic: usize, kind: usize) {
    let arg = |i| unsafe { gum_invocation_context_get_nth_argument(ic, i) };
    match kind {
        1 | 2 if arg(3) != 0 => runtime::write(|r| {
            r.register(
                arg(0),
                arg(1),
                unsafe { CStr::from_ptr(arg(3) as Str) },
                kind == 2,
            )
        }),
        3 => runtime::write(|r| r.end_registration(arg(0))),
        4 | 5 => {
            let stream = (kind == 5).then(|| arg(5));
            let _ = unsafe { copy(arg(0), arg(1), arg(2), arg(3), arg(4) as i32, stream, true) };
        }
        _ => {
            let data = unsafe {
                gum_invocation_context_get_listener_invocation_data(ic, size_of::<[usize; 3]>())
            };
            if !data.is_null() {
                unsafe {
                    data.write([
                        arg(0),
                        if kind == 0 || kind == 9 { 0 } else { arg(1) },
                        if kind == 8 { arg(2) } else { 0 },
                    ])
                };
            }
        }
    }
}
#[allow(unsafe_code)]
unsafe extern "C" fn leave(ic: usize, kind: usize) {
    let result = unsafe { gum_invocation_context_get_return_value(ic) };
    let data =
        unsafe { gum_invocation_context_get_listener_invocation_data(ic, size_of::<[usize; 3]>()) };
    return_if!(data.is_null());
    let [out, image, name] = unsafe { data.read() };
    return_if!(out == 0);
    // CUDA owns the image until return. Never read past its mapping.
    let fatbin = |addr| match fatbin_len(addr) {
        0 => ptx::Sources::new(),
        len => ptx::extract(elf::fatbin(unsafe {
            std::slice::from_raw_parts(addr as *const u8, len)
        })),
    };
    runtime::write(|r| {
        match kind {
            0 => {
                if result != 0 {
                    let data = unsafe { (out as *const usize).add(1).read_unaligned() };
                    if data != 0 {
                        r.begin_registration(result, fatbin(data));
                    }
                }
                return;
            }
            _ if result as i32 != 0 => return,
            9 => return r.driver_unload(out),
            _ if image == 0 => return,
            _ => (),
        }
        let handle = unsafe { (out as *const usize).read_unaligned() };
        if kind == 8 {
            if name != 0 {
                r.driver_function(image, handle, unsafe { CStr::from_ptr(name as Str) });
            }
            return;
        }
        const CUBIN: u32 = u32::from_le_bytes(*MAGIC);
        let sources = match unsafe { (image as *const u32).read_unaligned() } {
            0xba55ed50 => fatbin(image),
            CUBIN => ptx::Sources::new(),
            _ => {
                let text = unsafe { CStr::from_ptr(image as Str) }.to_bytes();
                return_if!(!text.windows(b".version".len()).any(|w| w == b".version"));
                ptx::Sources::from([("module.ptx".into(), text.into())])
            }
        };
        r.driver_load(handle, sources);
    });
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Dim(u32, u32, u32);
replacement!(launch<I>(func: usize, g: Dim, b: Dim, args: usize, shared: usize, stream: usize), original = I, {
    let launched = runtime::read_symbol(func, |r, symbol| {
        let mut capture = 0;
        if unsafe { cudaStreamIsCapturing(stream, &mut capture) } == 0 && capture != 0 {
            return None;
        }
        let f = r.host(func, symbol)?;
        device::ensure_context();
        let Dim(gx, gy, gz) = g;
        let Dim(bx, by, bz) = b;
        let rc = unsafe { cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared as u32, stream, args, 0) };
        (rc == 0).then(|| unsafe { r.launched(stream, rc) })
    });
    launched.unwrap_or_else(|| unsafe { original(func, g, b, args, shared, stream) })
});
replacement!(
    driver(
        f: usize,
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
    ),
    original = 2,
    {
        let call = |p| unsafe { original(p, gx, gy, gz, bx, by, bz, shared, stream, args, extra) };
        runtime::read(|r| {
            let target = unsafe { r.driver(f, 0) }?;
            (target != f).then(|| unsafe { r.launched(stream, call(target)) })
        })
        .unwrap_or_else(|| call(f))
    }
);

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
                let mut node = if I == $v2 { unsafe { p.cast::<Extended>().read() } }
                    else { Extended { base: unsafe { *p }, ..Default::default() } };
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

#[allow(unsafe_code)]
unsafe fn copy(
    symbol: usize,
    other: usize,
    count: usize,
    offset: usize,
    kind: i32,
    stream: Option<usize>,
    write: bool,
) -> Option<i32> {
    runtime::Runtime::retry_bootstrap();
    runtime::read_symbol(symbol, |r, name| {
        let (base, len) = r.global(symbol, name)?;
        let n = count.min(len.saturating_sub(offset));
        return_if!(n == 0, Some(UNKNOWN));
        let ptr = base + offset as u64;
        let (dst, src) = if write {
            (ptr, other as u64)
        } else {
            (other as u64, ptr)
        };
        let rc = match (kind, write, stream) {
            (3, _, Some(s)) => unsafe { cuMemcpyDtoDAsync_v2(dst, src, n, s) },
            (3, _, None) => unsafe { cuMemcpyDtoD_v2(dst, src, n) },
            (1 | 4, true, Some(s)) => unsafe { device::cuMemcpyHtoDAsync_v2(dst, src as _, n, s) },
            (1 | 4, true, None) => unsafe { device::cuMemcpyHtoD_v2(dst, src as _, n) },
            (2 | 4, false, Some(s)) => unsafe { device::cuMemcpyDtoHAsync_v2(dst as _, src, n, s) },
            (2 | 4, false, None) => unsafe { device::cuMemcpyDtoH_v2(dst as _, src, n) },
            _ => UNKNOWN,
        };
        Some(if rc == 0 { 0 } else { UNKNOWN })
    })
}
replacement!(
    from_symbol(dst: usize, sym: usize, n: usize, off: usize, kind: i32),
    f = 9,
    {
        unsafe { copy(sym, dst, n, off, kind, None, false) }
            .unwrap_or_else(|| unsafe { f(dst, sym, n, off, kind) })
    }
);
replacement!(
    from_async(dst: usize, sym: usize, n: usize, off: usize, kind: i32, stream: usize),
    f = 10,
    {
        unsafe { copy(sym, dst, n, off, kind, Some(stream), false) }
            .unwrap_or_else(|| unsafe { f(dst, sym, n, off, kind, stream) })
    }
);
