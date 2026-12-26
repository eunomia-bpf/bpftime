#![allow(unsafe_code)]
//! Optional GDRCopy read path. Each device view owns its mapping exclusively,
//! needing no separate slot table, reader lock, or teardown sequence.
use crate::{device::output, maps::Data, Addr};
use bpftime_attach_common::linux::{dlsym, DlHandle};
use bpftime_runtime::{return_if, some_or_return};
use std::{ffi::CStr, sync::OnceLock};

// SAFETY: caller ensures exported symbol matches ABI `T` and keeps `lib` loaded.
pub(crate) unsafe fn symbol<T: Copy>(lib: Addr, name: &CStr) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<Addr>()) }
    let ptr = unsafe { dlsym(lib, name.as_ptr()) };
    (!ptr.is_null()).then(|| unsafe { std::mem::transmute_copy(&ptr) })
}

// Matches `gdr_info_t` (48 bytes): `[va, mapped_size, ..]`.
#[repr(C)]
#[derive(Default)]
struct GdrInfo([u64; 6]);
const _: () = assert!(size_of::<GdrInfo>() == 48);

struct Api {
    _lib: DlHandle,
    open: extern "C" fn() -> usize,
    close: unsafe extern "C" fn(usize) -> i32,
    pin: unsafe extern "C" fn(usize, u64, usize, u64, u32, &mut usize) -> i32,
    pin_v2: Option<unsafe extern "C" fn(usize, u64, usize, u32, &mut usize) -> i32>,
    unpin: unsafe extern "C" fn(usize, usize) -> i32,
    map: unsafe extern "C" fn(usize, usize, &mut usize, usize) -> i32,
    unmap: unsafe extern "C" fn(usize, usize, usize, usize) -> i32,
    info: unsafe extern "C" fn(usize, usize, &mut GdrInfo) -> i32,
    copy: unsafe extern "C" fn(usize, Data, usize, usize) -> i32,
}

// Zero-initialized `.bss` cache for the optional `libgdrapi` shared library.
static API: OnceLock<Option<Api>> = OnceLock::new();
fn api() -> Option<&'static Api> {
    API.get_or_init(|| {
        [c"libgdrapi.so", c"libgdrapi.so.2"]
            .into_iter()
            .find_map(|path| {
                let lib = unsafe { DlHandle::open(path, 1) }?;
                let raw = lib.as_raw();
                // SAFETY: libgdrapi exports match `gdrapi.h` while `_lib` stays loaded.
                Some(Api {
                    open: unsafe { symbol(raw, c"gdr_open") }?,
                    close: unsafe { symbol(raw, c"gdr_close") }?,
                    pin: unsafe { symbol(raw, c"gdr_pin_buffer") }?,
                    pin_v2: unsafe { symbol(raw, c"gdr_pin_buffer_v2") },
                    unpin: unsafe { symbol(raw, c"gdr_unpin_buffer") }?,
                    map: unsafe { symbol(raw, c"gdr_map") }?,
                    unmap: unsafe { symbol(raw, c"gdr_unmap") }?,
                    info: unsafe { symbol(raw, c"gdr_get_info") }?,
                    copy: unsafe { symbol(raw, c"gdr_copy_from_mapping") }?,
                    _lib: lib,
                })
            })
    })
    .as_ref()
}

struct Region {
    api: &'static Api,
    ctx: usize,
    handle: usize,
    bar: usize,
    len: usize,
    offset: usize,
}

// Unmap BAR, unpin device memory, then close the GDRCopy context in reverse order.
impl Drop for Region {
    fn drop(&mut self) {
        unsafe {
            if self.bar != 0 {
                (self.api.unmap)(self.ctx, self.handle, self.bar, self.len);
            }
            if self.handle != 0 {
                (self.api.unpin)(self.ctx, self.handle);
            }
            (self.api.close)(self.ctx);
        }
    }
}

#[derive(Default)]
pub(crate) struct Mapping(Option<Option<Region>>);
impl Mapping {
    // Lazily pin and map `base..base+total`, then copy `dst.len()` bytes from `offset` into `dst`.
    pub(crate) fn copy(&mut self, base: u64, total: usize, offset: usize, dst: &mut [u8]) -> bool {
        let region = some_or_return!(
            self.0.get_or_insert_with(|| {
                let api = api()?;
                let ctx = (api.open)();
                return_if!(ctx == 0, None);
                let mut region = Region {
                    api,
                    ctx,
                    handle: 0,
                    bar: 0,
                    len: total,
                    offset: 0,
                };
                region.handle = api
                    .pin_v2
                    .and_then(|pin| output(|out| unsafe { pin(ctx, base, total, 0, out) }))
                    .or_else(|| output(|out| unsafe { (api.pin)(ctx, base, total, 0, 0, out) }))?;
                let mapped = unsafe { (api.map)(ctx, region.handle, &mut region.bar, total) };
                return_if!(mapped != 0 || region.bar == 0, None);
                let info = output(|info| unsafe { (api.info)(ctx, region.handle, info) })?;
                region.offset = base.checked_sub(info.0[0])? as usize;
                (region.offset.checked_add(total)? <= info.0[1] as usize).then_some(region)
            }),
            false
        );
        offset <= region.len
            && dst.len() <= region.len - offset
            && unsafe {
                (region.api.copy)(
                    region.handle,
                    dst.as_mut_ptr(),
                    region.bar + region.offset + offset,
                    dst.len(),
                ) == 0
            }
    }
}
