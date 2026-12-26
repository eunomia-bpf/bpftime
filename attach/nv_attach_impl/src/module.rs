#![allow(unsafe_code)]
//! Loaded CUDA modules and their exported functions and globals.
use crate::{device::output, ffi::*, hooks::cuLaunchKernel, log, maps::Info};
use bpftime_runtime::return_if;
use std::{ffi::CStr, mem::size_of_val};

// CPU tests use synthetic handles and do not link the driver.
release_handle!(#[cfg(any(not(test), native))] pub(crate) Module: usize, cuModuleUnload);

pub(crate) fn handle(call: impl FnOnce(&mut usize) -> i32) -> Option<usize> {
    output(call).filter(|&h| h != 0)
}

impl Module {
    // Only compiler-produced cubins reach this loader. The driver copies
    // both globals synchronously while the slices are still borrowed.
    pub(crate) fn load(image: &[u8], mailbox: usize, maps: &[Info]) -> Option<Self> {
        return_if!(image.is_empty(), None);
        // Copy only the extent exported by the loaded module.
        let load = handle(|p| unsafe { cuModuleLoadData(p, image.as_ptr()) });
        let Some(raw) = load else {
            log(4, "Cannot load patched CUDA module");
            return None;
        };
        let module = Self { raw };
        if mailbox != 0 {
            let copy = |name: &CStr, src, len| {
                let (ptr, bytes) = module.global(name)?;
                return_if!(bytes > len, None);
                (unsafe { cuMemcpyHtoD_v2(ptr, src, bytes) } == 0).then_some(())
            };
            let data = mailbox.to_ne_bytes();
            copy(c"constData", data.as_ptr(), data.len())?;
            copy(c"map_info", maps.as_ptr().cast(), size_of_val(maps))?;
        }
        Some(module)
    }

    pub(crate) fn launch_direct(&self, name: &CStr, dims: &[i32; 7]) -> bool {
        let Some(f) = self.function(name) else {
            return false;
        };
        let [n, gx, gy, gz, bx, by, bz] = dims.map(|i| i as u32);
        (0..n).all(|_| {
            (unsafe { cuLaunchKernel(f, gx, gy, gz, bx, by, bz, 0, 0, 0, 0) }) == 0
                && cuCtxSynchronize() == 0
        })
    }

    pub(crate) fn function(&self, name: &CStr) -> Option<usize> {
        handle(|p| unsafe { cuModuleGetFunction(p, self.raw, name.as_ptr()) })
    }

    pub(crate) fn global(&self, name: &CStr) -> Option<(u64, usize)> {
        output(|(base, len)| unsafe { cuModuleGetGlobal_v2(base, len, self.raw, name.as_ptr()) })
    }
}
