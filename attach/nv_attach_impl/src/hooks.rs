//! CUDA registration notifications and process-wide launch/graph hooks via verihook.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod imp {
    pub(crate) struct Hooks;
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
pub(super) mod imp {
    use crate::{device, elf, ffi, ptx, runtime, Str};
    use bpftime_attach_common::{elf::MAGIC, linux::DlHandle};
    use bpftime_runtime::{return_if, some_or_return};
    use std::{cell::RefCell, ffi::CStr, ptr::null_mut};
    use verihook::{Context, Handler, Hook, HookConfig, IH_LIVE};

    // The two node layouts share an identical prefix. Only v2 has kern and ctx.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct Node<const E: usize> {
        pub(super) func: usize,
        pub(super) dims: [u32; 7],
        pub(super) params: usize,
        pub(super) extra: usize,
        pub(super) kern: [usize; E],
        pub(super) ctx: [usize; E],
    }

    const UNKNOWN: i32 = 999;
    type GetName = unsafe extern "C" fn(&mut Str, usize) -> i32;
    type Spec = (&'static CStr, u8);
    // Kinds 0..10 are required registration/copy notifications; 10..20 are optional launch/graph hooks.
    const SPECS: [Spec; 21] = [
        (c"__cudaRegisterFatBinary", 0),
        (c"__cudaRegisterFunction", 1),
        (c"__cudaRegisterVar", 2),
        (c"__cudaRegisterFatBinaryEnd", 3),
        (c"cudaMemcpyToSymbol", 4),
        (c"cudaMemcpyToSymbolAsync", 5),
        (c"cuModuleLoadData", 6),
        (c"cuModuleLoadDataEx", 6),
        (c"cuModuleGetFunction", 7),
        (c"cuModuleUnload", 8),
        (c"cudaLaunchKernel", 10),
        (c"cudaLaunchKernel_ptsz", 10),
        (c"cuLaunchKernel", 11),
        (c"cuGraphAddKernelNode", 12),
        (c"cuGraphAddKernelNode_v2", 13),
        (c"cuGraphExecKernelNodeSetParams", 14),
        (c"cuGraphExecKernelNodeSetParams_v2", 15),
        (c"cuGraphKernelNodeSetParams", 16),
        (c"cuGraphKernelNodeSetParams_v2", 17),
        (c"cudaMemcpyFromSymbol", 18),
        (c"cudaMemcpyFromSymbolAsync", 19),
    ];

    thread_local! {
        static ARGS: RefCell<Vec<[usize; 3]>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) struct Hooks {
        function_name: Option<GetName>,
        kernel_name: Option<GetName>,
        hooks: Vec<Hook<NvHook, Spec>>,
        _cuda: Option<DlHandle>,
    }

    struct NvHook;

    // Read the i-th integer/pointer ABI argument across register and stack slots.
    // On x86-64 [rsp] holds the return address so stack args start at sp+8; on aarch64 at sp+0.
    pub(super) fn arg(ctx: &Context, idx: usize) -> usize {
        const REGS: usize = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
        const BASE: usize = if cfg!(target_arch = "x86_64") { 8 } else { 0 };
        if idx < REGS {
            return ctx.args[idx] as usize;
        }
        let addr = (ctx.sp as usize)
            .checked_add(BASE)
            .and_then(|base| base.checked_add((idx - REGS).checked_mul(8)?));
        unsafe { (some_or_return!(addr, 0) as *const usize).read_unaligned() }
    }

    fn mapped_word(addr: usize, idx: usize) -> Option<usize> {
        let pos = addr.checked_add(idx * size_of::<usize>())?;
        let read = |buf: &[u8]| buf.first_chunk().copied().map(usize::from_ne_bytes);
        unsafe { elf::with_mapped(pos, size_of::<usize>(), size_of::<usize>(), read) }?
    }

    fn mapped_cstr(addr: usize) -> Option<std::ffi::CString> {
        let parse = |buf: &[u8]| CStr::from_bytes_until_nul(buf).ok().map(CStr::to_owned);
        unsafe { elf::with_mapped(addr, 1, 65536, parse) }?
    }

    impl Hooks {
        pub(crate) fn install() -> Option<Self> {
            // Keep global exports available through detach, including rollback.
            let cuda = unsafe { DlHandle::open(c"libcuda.so.1", 0x102) };
            let get = |name| unsafe { ffi::symbol(null_mut(), name) };
            let mut hooks = Self {
                function_name: get(c"cuFuncGetName"),
                kernel_name: get(c"cuKernelGetName"),
                hooks: Vec::new(),
                _cuda: cuda,
            };
            for spec in &SPECS {
                let addr = ffi::lookup_export(spec.0, spec.1 == 0);
                if addr == 0 {
                    continue;
                }
                let cfg = HookConfig {
                    entry: true,
                    leave: matches!(spec.1, 0 | 6..=8),
                    flags: IH_LIVE,
                    ..HookConfig::default()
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
            // Leave trampolines mapped: CUDA threads may still hold an active entry/return frame.
            self.hooks.drain(..).for_each(|h| _ = h.detach());
        }
    }

    fn driver(r: &runtime::Runtime, func: usize, kern: usize) -> Option<usize> {
        if let Some((_, target)) = r.session.driver_functions.get(&func) {
            return *target;
        }
        return_if!(!r.session.loaded, None);
        let (get, arg) = match (func, kern) {
            (0, 0) => return None,
            (0, k) => (r.hooks.kernel_name?, k),
            (f, _) => (r.hooks.function_name?, f),
        };
        // CUDA lends the queried name for the lifetime of the function.
        let name = ffi::output(|p| unsafe { get(p, arg) }).filter(|p| !p.is_null())?;
        let bytes = unsafe { CStr::from_ptr(name) }.to_bytes();
        r.session.functions.get(bytes).copied()
    }

    fn launch(r: &runtime::Runtime, f: usize, d: [u32; 7], st: usize, a: usize, ex: usize) -> i32 {
        // Under verihook ENTRY_GUARD, calling cuLaunchKernel skips on_entry and runs the original.
        let rc =
            unsafe { ffi::cuLaunchKernel(f, d[0], d[1], d[2], d[3], d[4], d[5], d[6], st, a, ex) };
        if rc == 0 {
            if let Some(ev) = unsafe { ffi::Event::record(st) } {
                r.session.events.lock().unwrap().insert(st, ev);
            }
        }
        rc
    }

    fn redirect_graph<const E: usize>(c: &Context, p_arg: usize) -> Option<i32> {
        type F4 = unsafe extern "C" fn(usize, usize, usize, usize, *const ()) -> i32;
        type F2 = unsafe extern "C" fn(usize, usize, *const ()) -> i32;
        type F1 = unsafe extern "C" fn(usize, *const ()) -> i32;
        let p = arg(c, p_arg) as *const Node<E>;
        return_if!(p.is_null(), None);
        runtime::read_symbol(0, |r, _| {
            let mut node = unsafe { *p };
            let kern = node.kern.first_mut().map_or(0, std::mem::take);
            node.func = driver(r, node.func, kern)?;
            let (ip, q, a) = (c.ip as usize, (&raw const node).cast::<()>(), |i| arg(c, i));
            // Under verihook ENTRY_GUARD, calling `c.ip` jumps straight to the original function.
            Some(match p_arg {
                4 => unsafe { std::mem::transmute::<usize, F4>(ip)(a(0), a(1), a(2), a(3), q) },
                2 => unsafe { std::mem::transmute::<usize, F2>(ip)(a(0), a(1), q) },
                _ => unsafe { std::mem::transmute::<usize, F1>(ip)(a(0), q) },
            })
        })
    }

    fn dispatch_entry(c: &Context, kind: u8) -> Option<i32> {
        let a = |i| arg(c, i);
        match kind {
            1 | 2 if a(3) != 0 => {
                if let Some(name) = mapped_cstr(a(3)) {
                    runtime::write(|r| r.register(a(0), a(1), &name, kind == 2));
                }
            }
            3 => runtime::write(|r| _ = r.session.registrations.remove(&a(0))),
            4 | 5 | 18 | 19 => {
                let (w, off, k) = (kind < 18, a(3), a(4) as i32);
                let (sym, other) = if w { (a(0), a(1)) } else { (a(1), a(0)) };
                let s = (kind & 1 == 1).then(|| a(5));
                runtime::write(|r| {
                    if !r.session.loaded {
                        r.bootstrap(elf::Images::scan())
                    }
                });
                let rc = runtime::read_symbol(sym, |r, name| {
                    let (base, len) = r.global(sym, name)?;
                    let dst = base.checked_add(off as u64)?;
                    let cnt = a(2).min(len.saturating_sub(off));
                    let ok =
                        cnt != 0 && unsafe { device::copy(dst, other as u64, cnt, w, k, s) } == 0;
                    Some(if ok { 0 } else { UNKNOWN })
                });
                return_if!(!w, rc);
            }
            0 | 6..=8 => ARGS.with(|s| s.borrow_mut().push([a(0), a(1), a(2)])),
            10 => {
                let (func, g, b, st) = (a(0), a(1), a(3), a(7));
                let d = [g, g >> 32, a(2), b, b >> 32, a(4), a(6)].map(|v| v as u32);
                return runtime::read_symbol(func, |r, sym| {
                    let cap = ffi::output(|p| unsafe { ffi::cudaStreamIsCapturing(st, p) });
                    return_if!(cap.is_some_and(|s| s != 0), None);
                    let f = r.host(func, sym)?;
                    device::ensure_context();
                    let rc = launch(r, f, d, st, a(5), 0);
                    (rc == 0).then_some(rc)
                });
            }
            11 => {
                let (func, st, d) = (a(0), a(8), core::array::from_fn(|i| a(i + 1) as u32));
                return runtime::read_symbol(0, |r, _| {
                    let t = driver(r, func, 0)?;
                    (t != func).then(|| launch(r, t, d, st, a(9), a(10)))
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
            let [out, image, name] = some_or_return!(ARGS.with(|s| s.borrow_mut().pop()));
            return_if!(out == 0);
            let (kind, result) = (spec.1, c.retval as usize);
            // CUDA owns the image until return. Never read past its mapping.
            // CUDA may concatenate multiple fat binaries. Bound the walk to the
            // readable mapping containing the wrapper's data.
            runtime::write(|r| {
                let pull = |raw: &[u8]| ptx::extract(elf::fatbin(raw));
                if kind == 0 {
                    let data = some_or_return!(mapped_word(out, 1));
                    return_if!(result == 0 || data == 0);
                    // SAFETY: `need = 1` bounds the slice to the image's own VMA,
                    // kept live by CUDA until return.
                    let src = unsafe { elf::with_mapped(data, 1, elf::MAX_FATBIN, pull) };
                    r.session.registrations.entry(result).or_default().0 =
                        Some(src.unwrap_or_default());
                    return;
                }
                return_if!(result as i32 != 0);
                return_if!(kind == 8, r.driver_unload(out));
                return_if!(image == 0 || (kind == 7 && name == 0));
                let handle = some_or_return!(mapped_word(out, 0));
                if kind == 7 {
                    return r.driver_function(image, handle, &some_or_return!(mapped_cstr(name)));
                }
                const FATBIN: &[u8; 4] = &elf::FATBIN_MAGIC.to_le_bytes();
                let parse = |bytes: &[u8]| match bytes.first_chunk::<4>() {
                    Some(FATBIN) => Some(pull(bytes)),
                    Some(MAGIC) => Some(ptx::Sources::new()),
                    _ => {
                        let text = CStr::from_bytes_until_nul(bytes).ok()?.to_bytes();
                        ptx::find(text, b".version")?;
                        Some(ptx::Sources::from([("module.ptx".into(), text.into())]))
                    }
                };
                let src = unsafe { elf::with_mapped(image, 1, elf::MAX_FATBIN, parse) }.flatten();
                r.driver_load(handle, some_or_return!(src));
            });
        }
    }
}

pub(crate) use imp::Hooks;

#[cfg(test)]
#[path = "tests/hooks.rs"]
mod tests;
