#![forbid(unsafe_code)]
//! CUDA registration notifications and process-wide launch/graph hooks via verihook.
// Stub backend on unsupported platforms where inline CUDA hooks are unavailable.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod imp {
    #[derive(Default)]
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
pub(crate) mod imp {
    use crate::ffi::{
        self,
        hook::{self, arg},
        Buf, Bytes,
    };
    use crate::{device, elf, runtime};
    use bpftime_attach_common::elf::MAGIC;
    use bpftime_runtime::{return_if, some_or_return};
    use core::ffi::CStr;
    use verihook::{Context, Handler, Hook};

    // The two node layouts share an identical prefix. Only v2 has kern and ctx.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Node<const E: usize> {
        pub(crate) func: usize,
        pub(crate) dims: [u32; 7],
        pub(crate) params: usize,
        pub(crate) extra: usize,
        pub(crate) kern: [usize; E],
        pub(crate) ctx: [usize; E],
    }

    type Spec = (&'static CStr, u8);
    // Kinds 0..10 are required registration/copy hooks; 10..20 are optional launch/graph hooks.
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

    #[derive(Default)]
    pub(crate) struct Hooks(Buf<Hook<NvHook, Spec>>);
    struct NvHook;

    impl Hooks {
        pub(crate) fn install() -> Option<Self> {
            hook::attach_all(&SPECS).map(Self)
        }
    }

    impl Drop for Hooks {
        fn drop(&mut self) {
            // Leave trampolines mapped: CUDA threads may still hold an active entry/return frame.
            for item in self.0.iter_mut() {
                let _ = item.detach();
            }
        }
    }

    // Resolve patched replacement for a driver-loaded CUfunction or CUkernel.
    fn driver(
        rt: &runtime::Runtime,
        func: usize,
        query: impl FnOnce() -> Option<&'static [u8]>,
    ) -> Option<usize> {
        if let Some((_, target)) = rt.session.driver_functions.get(&func) {
            return *target;
        }
        rt.session
            .functions
            .get(rt.session.loaded.then(query).flatten()?)
            .copied()
    }

    // Intercept CUDA graph kernel-node creation/updates and redirect to patched functions.
    fn redirect_graph<const E: usize>(ctx: &Context, param_arg: usize) -> Option<i32> {
        runtime::read_symbol(0, |rt, _| {
            hook::redirect_graph_call::<Node<E>>(ctx, param_arg, |node, query| {
                let kern = node.kern.first_mut().map_or(0, core::mem::take);
                let found = driver(rt, node.func, || query(node.func, kern));
                found.is_some_and(|target| {
                    node.func = target;
                    true
                })
            })
        })
    }

    fn dispatch_entry(ctx: &Context, kind: u8) -> Option<i32> {
        match kind {
            1 | 2 => {
                let name = elf::read_cstr(arg(ctx, 3), 65536)?;
                runtime::write(|rt| rt.register(arg(ctx, 0), arg(ctx, 1), &name, kind == 2));
            }
            3 => runtime::write(|rt| _ = rt.session.registrations.remove(&arg(ctx, 0))),
            4 | 5 | 18 | 19 => {
                let (write, sym) = (kind < 18, arg(ctx, usize::from(kind >= 18)));
                runtime::write(|rt| {
                    if !rt.session.loaded {
                        rt.bootstrap(elf::Images::scan());
                    }
                });
                let rc = runtime::read_symbol(sym, |rt, name| {
                    rt.global(sym, name)
                        .map(|(base, len)| hook::symbol_copy(ctx, kind, base, len))
                });
                return_if!(!write, rc);
            }
            0 | 6..=8 => {
                let _ = ffi::tls_push([arg(ctx, 0), arg(ctx, 1), arg(ctx, 2)]);
            }
            10 | 11 => {
                let (is_drv, func) = (kind == 11, arg(ctx, 0));
                return runtime::read_symbol(if is_drv { 0 } else { func }, |rt, sym| {
                    let (rc, stream, ev) = hook::relaunch(ctx, is_drv, |query| {
                        if is_drv {
                            driver(rt, func, || query(func, 0)).filter(|&dst| dst != func)
                        } else {
                            let found = rt.host(func, sym);
                            if found.is_some() {
                                device::ensure_context();
                            }
                            found
                        }
                    })?;
                    if let Some(event) = ev {
                        let _ = rt
                            .session
                            .events
                            .try_lock(|events| events.insert(stream, event));
                    }
                    (is_drv || rc == 0).then_some(rc)
                });
            }
            12 | 14 | 16 => {
                return redirect_graph::<0>(
                    ctx,
                    match kind {
                        12 => 4,
                        14 => 2,
                        _ => 1,
                    },
                );
            }
            13 | 15 | 17 => {
                return redirect_graph::<1>(
                    ctx,
                    match kind {
                        13 => 4,
                        15 => 2,
                        _ => 1,
                    },
                );
            }
            _ => {}
        }
        None
    }

    impl Handler<Spec> for NvHook {
        fn on_entry(ctx: &mut Context, spec: &'static Spec) {
            if let Some(rc) = dispatch_entry(ctx, spec.1) {
                ctx.set_override(rc as u64);
            }
        }

        fn on_leave(ctx: &mut Context, spec: &'static Spec) {
            let [out, image, name] = some_or_return!(ffi::tls_pop());
            return_if!(out == 0);
            let (kind, result) = (spec.1, ctx.retval as usize);
            runtime::write(|rt| {
                if kind == 0 {
                    let data = some_or_return!(elf::read_word(out, 1));
                    return_if!(result == 0 || data == 0);
                    let fatbin = elf::read_fatbin(data, elf::MAX_FATBIN);
                    if let Some(entry) = rt.session.registrations.get_mut(&result) {
                        entry.0 = fatbin;
                    } else {
                        let _ = rt.session.registrations.insert(result, (fatbin, 0..0));
                    }
                    return;
                }
                return_if!(result as i32 != 0);
                return_if!(kind == 8, rt.driver_unload(out));
                return_if!(image == 0 || (kind == 7 && name == 0));
                let handle = some_or_return!(elf::read_word(out, 0));
                if kind == 7 {
                    let sym = some_or_return!(elf::read_cstr(name, 65536));
                    let mods = some_or_return!(rt.session.driver_modules.get(&image));
                    let dst = mods.iter().find_map(|m| m.function(&sym));
                    let _ = rt.session.driver_functions.insert(handle, (image, dst));
                    return;
                }
                let magic = some_or_return!(elf::read_exact(image, 4));
                let empty_dyn = |rt: &mut runtime::Runtime| {
                    rt.driver_unload(handle);
                    let _ = rt.session.driver_modules.insert(handle, Buf::new());
                };
                let (mode, payload) = if magic.as_ref() == elf::FATBIN_MAGIC.to_le_bytes() {
                    if ffi::cuobjdump_disabled() {
                        return empty_dyn(rt);
                    }
                    let bin = some_or_return!(elf::read_fatbin(image, elf::MAX_FATBIN));
                    (runtime::MODE_FATBIN_DYNAMIC, bin)
                } else if magic.as_ref() == MAGIC {
                    return empty_dyn(rt);
                } else {
                    let text = elf::read_cstr(image, elf::MAX_FATBIN)
                        .filter(|text| text.to_bytes().windows(8).any(|word| word == b".version"));
                    let payload =
                        some_or_return!(Bytes::from_slice(some_or_return!(text).to_bytes()));
                    (runtime::MODE_PTX, payload)
                };
                // Driver handles own their patched copies, including module globals.
                // Never reuse a module across independent dynamic loads.
                // Keep an empty entry even on failure to suppress static fallback.
                rt.driver_unload(handle);
                let mods = rt.load_modules(mode, &payload).unwrap_or_else(Buf::new);
                let _ = rt.session.driver_modules.insert(handle, mods);
            });
        }
    }
}

pub(crate) use imp::Hooks;
