//! CUDA registration notifications and process-wide launch/graph hooks via verihook.
use crate::{device, elf, gdr::symbol, ptx, runtime, Addr, Str};
use bpftime_attach_common::elf::MAGIC;
use bpftime_runtime::return_if;
use std::ffi::CStr;

const UNKNOWN: i32 = 999;
type GetName = unsafe extern "C" fn(&mut Str, usize) -> i32;

extern "C" {
    fn cudaStreamIsCapturing(stream: usize, status: &mut i32) -> i32;
    pub fn cuLaunchKernel(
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
    ) -> i32;
}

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

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod imp {
    use super::GetName;
    pub(crate) struct Hooks {
        pub function_name: Option<GetName>,
        pub kernel_name: Option<GetName>,
    }
    impl Hooks {
        pub(crate) fn install() -> Option<Self> {
            None
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[allow(unsafe_code)]
mod imp {
    use super::*;
    use bpftime_attach_common::{elf as host, linux::DlHandle};
    use std::{cell::RefCell, ptr::null_mut};
    use verihook::{Context, Handler, Hook, HookConfig, IH_LIVE};

    type Spec = (&'static CStr, u8, bool);
    // Kinds 0..10 are required registration/copy notifications; 10..20 are optional launch/graph hooks.
    const SPECS: [Spec; 21] = [
        (c"__cudaRegisterFatBinary", 0, true),
        (c"__cudaRegisterFunction", 1, false),
        (c"__cudaRegisterVar", 2, false),
        (c"__cudaRegisterFatBinaryEnd", 3, false),
        (c"cudaMemcpyToSymbol", 4, false),
        (c"cudaMemcpyToSymbolAsync", 5, false),
        (c"cuModuleLoadData", 6, true),
        (c"cuModuleLoadDataEx", 7, true),
        (c"cuModuleGetFunction", 8, true),
        (c"cuModuleUnload", 9, true),
        (c"cudaLaunchKernel", 10, false),
        (c"cudaLaunchKernel_ptsz", 10, false),
        (c"cuLaunchKernel", 11, false),
        (c"cuGraphAddKernelNode", 12, false),
        (c"cuGraphAddKernelNode_v2", 13, false),
        (c"cuGraphExecKernelNodeSetParams", 14, false),
        (c"cuGraphExecKernelNodeSetParams_v2", 15, false),
        (c"cuGraphKernelNodeSetParams", 16, false),
        (c"cuGraphKernelNodeSetParams_v2", 17, false),
        (c"cudaMemcpyFromSymbol", 18, false),
        (c"cudaMemcpyFromSymbolAsync", 19, false),
    ];

    thread_local! {
        static ARGS: RefCell<Vec<[usize; 3]>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) struct Hooks {
        pub function_name: Option<GetName>,
        pub kernel_name: Option<GetName>,
        hooks: Vec<Hook<NvHook, Spec>>,
        _cuda: Option<DlHandle>,
    }

    struct NvHook;

    // Read the i-th integer/pointer ABI argument across register and stack slots.
    // On x86-64 [rsp] holds the return address so stack args start at sp+8; on aarch64 at sp+0.
    pub(super) fn arg(c: &Context, i: usize) -> usize {
        const REGS: usize = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
        const BASE: usize = if cfg!(target_arch = "x86_64") { 8 } else { 0 };
        if i < REGS {
            return c.args[i] as usize;
        }
        unsafe { ((c.sp as usize + BASE + (i - REGS) * 8) as *const usize).read() }
    }

    fn export(name: &CStr) -> usize {
        if let Some(addr) = unsafe { symbol::<usize>(null_mut(), name) } {
            return addr;
        }
        // Fall back to already-loaded RTLD_LOCAL objects (e.g. Python CUDA extensions).
        extern "C" fn scan(m: &host::Module, _: usize, data: Addr) -> i32 {
            let (name, found) = unsafe { &mut *data.cast::<(&CStr, usize)>() };
            let p = unsafe { m.name.as_ref().map(|_| CStr::from_ptr(m.name)) }
                .filter(|p| !p.is_empty());
            // RTLD_LAZY (1) | RTLD_NOLOAD (4) borrows an already-loaded object.
            let lib = p.and_then(|p| unsafe { DlHandle::open(p, 5) });
            let Some(addr) = lib.and_then(|l| unsafe { symbol::<usize>(l.as_raw(), name) }) else {
                return 0;
            };
            *found = addr;
            1
        }
        let mut state = (name, 0usize);
        unsafe { host::dl_iterate_phdr(scan, (&raw mut state).cast()) };
        state.1
    }

    impl Hooks {
        pub(crate) fn install() -> Option<Self> {
            // Keep global exports available through detach, including rollback.
            let cuda = unsafe { DlHandle::open(c"libcuda.so.1", 0x102) };
            let get = |name| unsafe { symbol(null_mut(), name) };
            let mut hooks = Self {
                function_name: get(c"cuFuncGetName"),
                kernel_name: get(c"cuKernelGetName"),
                hooks: Vec::new(),
                _cuda: cuda,
            };
            for spec in &SPECS {
                let addr = if spec.1 == 0 {
                    unsafe { symbol(-1isize as Addr, spec.0) }.unwrap_or(0)
                } else {
                    export(spec.0)
                };
                if addr == 0 {
                    continue;
                }
                let cfg = HookConfig {
                    entry: true,
                    leave: spec.2,
                    replace: false,
                    flags: IH_LIVE,
                };
                match unsafe { Hook::attach(addr, spec, cfg) } {
                    Ok(h) => hooks.hooks.push(h),
                    Err((partial, rc)) => {
                        hooks.hooks.extend(partial);
                        // Duplicate target aliases (e.g. _ptsz) return -EEXIST (-17).
                        return_if!(spec.1 < 10 && rc != -17, None);
                    }
                }
            }
            Some(hooks)
        }
    }

    impl Drop for Hooks {
        fn drop(&mut self) {
            for h in self.hooks.drain(..) {
                // Leave trampolines mapped: CUDA threads may still hold an active entry/return frame.
                let _ = h.detach();
            }
        }
    }

    fn launch_driver(f: usize, d: [u32; 7], st: usize, a: usize, ex: usize) -> i32 {
        // Under verihook ENTRY_GUARD, calling cuLaunchKernel skips on_entry and runs the original.
        unsafe { cuLaunchKernel(f, d[0], d[1], d[2], d[3], d[4], d[5], d[6], st, a, ex) }
    }

    fn redirect_graph<const E: usize>(c: &Context, p_arg: usize) -> Option<i32> {
        type F4<const N: usize> = extern "C" fn(usize, usize, usize, usize, *const Node<N>) -> i32;
        type F2<const N: usize> = extern "C" fn(usize, usize, *const Node<N>) -> i32;
        type F1<const N: usize> = extern "C" fn(usize, *const Node<N>) -> i32;
        let p = arg(c, p_arg) as *const Node<E>;
        return_if!(p.is_null(), None);
        runtime::read_symbol(0, |r, _| {
            let mut node = unsafe { *p };
            node.func = r.driver(node.func, node.kern.first_mut().map_or(0, std::mem::take))?;
            let (ip, q, a) = (c.ip as usize, &node as *const Node<E>, |i| arg(c, i));
            // Under verihook ENTRY_GUARD, calling `c.ip` jumps straight to the original function.
            Some(match p_arg {
                4 => {
                    (unsafe { std::mem::transmute::<usize, F4<E>>(ip) })(a(0), a(1), a(2), a(3), q)
                }
                2 => (unsafe { std::mem::transmute::<usize, F2<E>>(ip) })(a(0), a(1), q),
                _ => (unsafe { std::mem::transmute::<usize, F1<E>>(ip) })(a(0), q),
            })
        })
    }

    fn dispatch_entry(c: &Context, kind: u8) -> Option<i32> {
        let a = |i| arg(c, i);
        match kind {
            1 | 2 if a(3) != 0 => {
                let s = unsafe { CStr::from_ptr(a(3) as Str) };
                runtime::write(|r| r.register(a(0), a(1), s, kind == 2));
            }
            3 => runtime::write(|r| {
                r.session.registrations.remove(&a(0));
            }),
            4 | 5 | 18 | 19 => {
                let w = kind < 18;
                let (sym, other) = if w { (a(0), a(1)) } else { (a(1), a(0)) };
                let s = (kind & 1 == 1).then(|| a(5));
                let rc = copy_symbol(sym, (other as u64, w), a(2), a(3), a(4) as i32, s);
                return_if!(!w, rc);
            }
            0 | 6..=9 => {
                let img = if matches!(kind, 0 | 9) { 0 } else { a(1) };
                let nm = if kind == 8 { a(2) } else { 0 };
                ARGS.with(|s| s.borrow_mut().push([a(0), img, nm]));
            }
            10 => {
                let (func, g, b, st) = (a(0), a(1) as u64, a(3) as u64, a(7));
                let d = [
                    g as u32,
                    (g >> 32) as u32,
                    a(2) as u32,
                    b as u32,
                    (b >> 32) as u32,
                    a(4) as u32,
                    a(6) as u32,
                ];
                return runtime::read_symbol(func, |r, sym| {
                    let cap = device::output(|p| unsafe { cudaStreamIsCapturing(st, p) });
                    return_if!(cap.is_some_and(|s| s != 0), None);
                    let f = r.host(func, sym)?;
                    device::ensure_context();
                    let rc = launch_driver(f, d, st, a(5), 0);
                    (rc == 0).then(|| r.launched(st, rc))
                });
            }
            11 => {
                let (func, st, d) = (a(0), a(8), core::array::from_fn(|i| a(i + 1) as u32));
                return runtime::read_symbol(0, |r, _| {
                    let t = r.driver(func, 0)?;
                    (t != func).then(|| r.launched(st, launch_driver(t, d, st, a(9), a(10))))
                });
            }
            12 | 14 | 16 => return redirect_graph::<0>(c, [4, 2, 1][(kind - 12) as usize / 2]),
            13 | 15 | 17 => return redirect_graph::<1>(c, [4, 2, 1][(kind - 13) as usize / 2]),
            _ => {}
        }
        None
    }

    impl Handler<Spec> for NvHook {
        fn on_entry(c: &mut Context, spec: &'static Spec) {
            if let Some(rc) = dispatch_entry(c, spec.1) {
                c.set_override(rc as u64);
            }
        }

        fn on_leave(c: &mut Context, spec: &'static Spec) {
            let Some([out, image, name]) = ARGS.with(|s| s.borrow_mut().pop()) else {
                return;
            };
            return_if!(out == 0);
            let (kind, result) = (spec.1, c.retval as usize);
            // CUDA owns the image until return. Never read past its mapping.
            // CUDA may concatenate multiple fat binaries. Bound the walk to the
            // readable mapping containing the wrapper's data.
            runtime::write(|r| {
                let fatbin = |addr| {
                    // SAFETY: `need = 1` bounds the slice to the image's own VMA, kept live by CUDA until return.
                    unsafe {
                        elf::with_mapped(addr, 1, elf::MAX_FATBIN, |b| ptx::extract(elf::fatbin(b)))
                    }
                    .unwrap_or_default()
                };
                let ptr = out as *const usize;
                if kind == 0 {
                    let data = unsafe { ptr.add(1).read_unaligned() };
                    return_if!(result == 0 || data == 0);
                    r.session.registrations.entry(result).or_default().0 = Some(fatbin(data));
                    return;
                }
                return_if!(result as i32 != 0);
                return_if!(kind == 9, r.driver_unload(out));
                return_if!(image == 0 || (kind == 8 && name == 0));
                let handle = unsafe { ptr.read_unaligned() };
                if kind == 8 {
                    return r
                        .driver_function(image, handle, unsafe { CStr::from_ptr(name as Str) });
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
    }
}

pub(crate) use imp::Hooks;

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

#[cfg(test)]
#[path = "tests/hooks.rs"]
mod tests;
