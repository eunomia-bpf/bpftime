//! CUDA registration notifications and process-wide replacement trampolines.
use crate::{
    device, elf,
    passes::{dlopen, dlsym},
    ptx,
    runtime::{self, cuLaunchKernel},
    Addr, Str,
};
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
        enter: Callback,
        leave: Option<Callback>,
        data: usize,
        destroy: Addr,
    ) -> usize;
    fn gum_interceptor_attach(gum: usize, target: usize, listener: usize, options: Addr) -> i32;
    fn gum_interceptor_detach(gum: usize, listener: usize);
    fn gum_interceptor_replace(
        gum: usize,
        target: usize,
        hook: usize,
        original: *mut usize,
        options: Addr,
    ) -> i32;
    fn gum_invocation_context_get_nth_argument(ic: usize, n: u32) -> usize;
    fn gum_invocation_context_get_return_value(ic: usize) -> usize;
    fn gum_invocation_context_get_listener_invocation_data(
        ic: usize,
        len: usize,
    ) -> *mut [usize; 3];
    fn _frida_g_object_unref(object: usize);
    fn cudaStreamIsCapturing(stream: usize, status: *mut i32) -> i32;
    fn cuMemcpyDtoD_v2(dst: u64, src: u64, n: usize) -> i32;
    fn cuMemcpyDtoDAsync_v2(dst: u64, src: u64, n: usize, stream: usize) -> i32;
}
const UNKNOWN: i32 = 999;
static ORIGINAL: [AtomicUsize; 11] = [const { AtomicUsize::new(0) }; 11];
macro_rules! original {
    ($slot:expr,$ty:ty) => {{
        let p = ORIGINAL[$slot].load(Acquire);
        if p == 0 {
            return UNKNOWN;
        }
        std::mem::transmute::<usize, $ty>(p)
    }};
}
type GetName = unsafe extern "C" fn(*mut Str, usize) -> i32;
unsafe fn get_name_symbol(name: &CStr) -> Option<GetName> {
    let addr = dlsym(0, name.as_ptr());
    (addr != 0).then(|| std::mem::transmute::<usize, GetName>(addr))
}
pub struct Hooks {
    pub function_name: Option<GetName>,
    pub kernel_name: Option<GetName>,
    gum: usize,
    listeners: Vec<usize>,
}
impl Hooks {
    pub unsafe fn install() -> Option<Self> {
        dlopen(c"libcuda.so.1".as_ptr(), 0x102);
        gum_init_embedded();
        let gum = gum_interceptor_obtain();
        if gum == 0 {
            return None;
        }
        let mut hooks = Self {
            function_name: get_name_symbol(c"cuFuncGetName"),
            kernel_name: get_name_symbol(c"cuKernelGetName"),
            gum,
            listeners: vec![],
        };
        gum_interceptor_begin_transaction(gum);
        let ok = hooks.attach();
        gum_interceptor_end_transaction(gum);
        ok.then_some(hooks)
    }
    unsafe fn attach(&mut self) -> bool {
        for (i, name) in [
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
        ]
        .iter()
        .enumerate()
        {
            let addr = if i == 0 {
                dlsym(usize::MAX, name.as_ptr())
            } else {
                gum_module_find_global_export_by_name(name.as_ptr())
            };
            if addr == 0 {
                continue;
            }
            let listener = gum_make_call_listener(
                enter,
                if i == 0 || i >= 6 { Some(leave) } else { None },
                i,
                null_mut(),
            );
            if listener == 0 {
                return false;
            }
            self.listeners.push(listener);
            if gum_interceptor_attach(self.gum, addr, listener, null_mut()) != 0 {
                return false;
            }
        }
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
        for ((name, func), slot) in replacements.into_iter().zip(&ORIGINAL) {
            if slot.load(Acquire) != 0 {
                continue;
            }
            let addr = gum_module_find_global_export_by_name(name.as_ptr());
            if addr == 0 {
                continue;
            }
            let mut original = 0;
            if gum_interceptor_replace(self.gum, addr, func as usize, &mut original, null_mut())
                == 0
            {
                slot.store(original, Release);
            }
        }
        true
    }
}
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

fn readable_mapping_end(line: &[u8], addr: usize) -> Option<usize> {
    let mut fields = line.split(|&b| b == b' ');
    let (lo, hi) = str::from_utf8(fields.next()?).ok()?.split_once('-')?;
    let perms = str::from_utf8(fields.next()?).ok()?;
    let hi = usize::from_str_radix(hi, 16).ok()?;
    (perms.starts_with('r') && usize::from_str_radix(lo, 16).ok()? <= addr && addr < hi)
        .then_some(hi)
}

#[test]
fn readable_mapping_with_non_utf8_path() {
    let line = b"1000-2000 r--p 00000000 00:01 42 /tmp/\xff";
    assert_eq!(readable_mapping_end(line, 0x1800), Some(0x2000));
}

// CUDA may concatenate multiple fat binaries. Bound the walk to the
// readable mapping containing the wrapper's data.
unsafe fn fatbin(addr: usize) -> ptx::Sources {
    let end = std::fs::read("/proc/self/maps").ok().and_then(|maps| {
        maps.split(|&b| b == b'\n')
            .find_map(|line| readable_mapping_end(line, addr))
    });
    let Some(end) = end else {
        return Default::default();
    };
    let bytes = std::slice::from_raw_parts(addr as *const u8, (end - addr).min(512 << 20));
    ptx::extract(&bytes[..elf::fatbin_size(bytes)])
}
unsafe extern "C" fn enter(ic: usize, kind: usize) {
    let arg = |i| gum_invocation_context_get_nth_argument(ic, i);
    match kind {
        1 | 2 if arg(3) != 0 => {
            runtime::write(|r| r.register(arg(0), arg(1), CStr::from_ptr(arg(3) as Str), kind == 2))
        }
        3 => runtime::write(|r| r.end_registration(arg(0))),
        4 | 5 => {
            let _ = copy(
                arg(0),
                arg(1),
                arg(2),
                arg(3),
                arg(4) as i32,
                (kind == 5).then(|| arg(5)),
                true,
            );
        }
        _ => {
            let data =
                gum_invocation_context_get_listener_invocation_data(ic, size_of::<[usize; 3]>());
            if !data.is_null() {
                data.write([
                    arg(0),
                    if kind == 0 || kind == 9 { 0 } else { arg(1) },
                    if kind == 8 { arg(2) } else { 0 },
                ]);
            }
        }
    }
}
unsafe extern "C" fn leave(ic: usize, kind: usize) {
    let result = gum_invocation_context_get_return_value(ic);
    let data = gum_invocation_context_get_listener_invocation_data(ic, size_of::<[usize; 3]>());
    if data.is_null() {
        return;
    }
    let [out, image, name] = data.read();
    if out == 0 {
        return;
    }
    runtime::write(|r| {
        if kind == 0 {
            if result != 0 {
                let data = (out as *const usize).add(1).read_unaligned();
                if data != 0 {
                    r.begin_registration(result, fatbin(data));
                }
            }
            return;
        }
        if result as i32 != 0 {
            return;
        }
        if kind == 9 {
            r.driver_unload(out);
            return;
        }
        if image == 0 {
            return;
        }
        let handle = (out as *const usize).read_unaligned();
        if kind == 8 {
            if name != 0 {
                r.driver_function(image, handle, CStr::from_ptr(name as Str));
            }
            return;
        }
        let sources = match (image as *const u32).read_unaligned() {
            0xba55ed50 => fatbin(image),
            0x464c457f => ptx::Sources::new(), // native cubin
            _ => {
                let text = CStr::from_ptr(image as Str).to_bytes();
                if !text.windows(b".version".len()).any(|w| w == b".version") {
                    return;
                }
                ptx::Sources::from([("module.ptx".into(), text.into())])
            }
        };
        r.driver_load(handle, sources);
    });
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Dim(u32, u32, u32);
type Launch = unsafe extern "C" fn(usize, Dim, Dim, usize, usize, usize) -> i32;
unsafe extern "C" fn launch<const I: usize>(
    func: usize,
    g: Dim,
    b: Dim,
    args: usize,
    shared: usize,
    stream: usize,
) -> i32 {
    let original = original!(I, Launch);
    let launched = runtime::read_symbol(func, |r, symbol| {
        let mut capture = 0;
        if cudaStreamIsCapturing(stream, &mut capture) == 0 && capture != 0 {
            return None;
        }
        let f = r.host(func, symbol)?;
        device::ensure_context();
        if cuLaunchKernel(
            f,
            g.0,
            g.1,
            g.2,
            b.0,
            b.1,
            b.2,
            shared as u32,
            stream,
            args,
            0,
        ) != 0
        {
            return None;
        }
        r.record(stream);
        Some(0)
    });
    launched.unwrap_or_else(|| original(func, g, b, args, shared, stream))
}
type Driver =
    unsafe extern "C" fn(usize, u32, u32, u32, u32, u32, u32, u32, usize, usize, usize) -> i32;
unsafe extern "C" fn driver(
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
) -> i32 {
    let original = original!(2, Driver);
    let call = |p| original(p, gx, gy, gz, bx, by, bz, shared, stream, args, extra);
    runtime::read(|r| {
        let target = r.driver(f, 0)?;
        if target == f {
            return None;
        }
        let rc = call(target);
        if rc == 0 {
            r.record(stream)
        }
        Some(rc)
    })
    .unwrap_or_else(|| call(f))
}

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
unsafe fn graph(p: *const Node, v2: bool, call: impl Fn(*const Node) -> i32) -> i32 {
    if p.is_null() {
        return call(p);
    }
    runtime::read(|r| {
        let mut node = if v2 {
            p.cast::<Extended>().read()
        } else {
            Extended {
                base: *p,
                ..Default::default()
            }
        };
        node.base.func = r.driver(node.base.func, node.kern)?;
        node.kern = 0;
        Some(call(&node.base))
    })
    .unwrap_or_else(|| call(p))
}
unsafe extern "C" fn add<const I: usize>(
    out: usize,
    g: usize,
    deps: usize,
    n: usize,
    p: *const Node,
) -> i32 {
    let f = original!(
        I,
        unsafe extern "C" fn(usize, usize, usize, usize, *const Node) -> i32
    );
    graph(p, I == 4, |q| f(out, g, deps, n, q))
}
unsafe extern "C" fn exec<const I: usize>(g: usize, node: usize, p: *const Node) -> i32 {
    let f = original!(I, unsafe extern "C" fn(usize, usize, *const Node) -> i32);
    graph(p, I == 6, |q| f(g, node, q))
}
unsafe extern "C" fn set<const I: usize>(node: usize, p: *const Node) -> i32 {
    let f = original!(I, unsafe extern "C" fn(usize, *const Node) -> i32);
    graph(p, I == 8, |q| f(node, q))
}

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
        if n == 0 {
            return Some(UNKNOWN);
        }
        let ptr = base + offset as u64;
        let (dst, src) = if write {
            (ptr, other as u64)
        } else {
            (other as u64, ptr)
        };
        let rc = match (kind, write, stream) {
            (3, _, Some(s)) => cuMemcpyDtoDAsync_v2(dst, src, n, s),
            (3, _, None) => cuMemcpyDtoD_v2(dst, src, n),
            (1 | 4, true, Some(s)) => device::cuMemcpyHtoDAsync_v2(dst, src as _, n, s),
            (1 | 4, true, None) => device::cuMemcpyHtoD_v2(dst, src as _, n),
            (2 | 4, false, Some(s)) => device::cuMemcpyDtoHAsync_v2(dst as _, src, n, s),
            (2 | 4, false, None) => device::cuMemcpyDtoH_v2(dst as _, src, n),
            _ => UNKNOWN,
        };
        Some(if rc == 0 { 0 } else { UNKNOWN })
    })
}
unsafe extern "C" fn from_symbol(dst: usize, sym: usize, n: usize, off: usize, kind: i32) -> i32 {
    let f = original!(
        9,
        unsafe extern "C" fn(usize, usize, usize, usize, i32) -> i32
    );
    copy(sym, dst, n, off, kind, None, false).unwrap_or_else(|| f(dst, sym, n, off, kind))
}
unsafe extern "C" fn from_async(
    dst: usize,
    sym: usize,
    n: usize,
    off: usize,
    kind: i32,
    stream: usize,
) -> i32 {
    let f = original!(
        10,
        unsafe extern "C" fn(usize, usize, usize, usize, i32, usize) -> i32
    );
    copy(sym, dst, n, off, kind, Some(stream), false)
        .unwrap_or_else(|| f(dst, sym, n, off, kind, stream))
}
