#![allow(unsafe_code)]
//! Optional GDRCopy read path. A device view owns its mapping exclusively,
//! including while copying, so it needs no second reader or teardown protocol.
use crate::{
    device::output,
    passes::{load_library, Library},
};
use bpftime_runtime::{return_if, some_or_return};
use std::{
    cell::UnsafeCell,
    sync::{
        atomic::{AtomicBool, Ordering::*},
        OnceLock,
    },
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Handle(usize);
#[repr(C)]
#[derive(Default)]
struct Info {
    va: u64,
    mapped_size: u64,
    page_size: u32,
    cycles: u64,
    cycles_per_ms: u32,
    flags: u32,
    kind: u32,
}
type PinV2 = unsafe extern "C" fn(usize, u64, usize, u32, &mut Handle) -> i32;
struct Api {
    _lib: Library,
    open: extern "C" fn() -> usize,
    close: unsafe extern "C" fn(usize) -> i32,
    pin: unsafe extern "C" fn(usize, u64, usize, u64, u32, &mut Handle) -> i32,
    pin_v2: Option<PinV2>,
    unpin: unsafe extern "C" fn(usize, Handle) -> i32,
    map: unsafe extern "C" fn(usize, Handle, &mut usize, usize) -> i32,
    unmap: unsafe extern "C" fn(usize, Handle, usize, usize) -> i32,
    info: unsafe extern "C" fn(usize, Handle, &mut Info) -> i32,
    copy: unsafe extern "C" fn(Handle, *mut u8, usize, usize) -> i32,
}
fn api() -> Option<&'static Api> {
    static STARTED: AtomicBool = AtomicBool::new(false);
    static API: OnceLock<Option<Api>> = OnceLock::new();
    if !STARTED.load(Acquire) && !STARTED.swap(true, AcqRel) {
        let loaded = [c"libgdrapi.so", c"libgdrapi.so.2"]
            .iter()
            .find_map(|name| {
                load_library!(name, 1, Api {
                    open: c"gdr_open",
                    close: c"gdr_close",
                    pin: c"gdr_pin_buffer",
                    pin_v2: c"gdr_pin_buffer_v2" optional,
                    unpin: c"gdr_unpin_buffer",
                    map: c"gdr_map",
                    unmap: c"gdr_unmap",
                    info: c"gdr_get_info",
                    copy: c"gdr_copy_from_mapping",
                })
            });
        let _ = API.set(loaded);
    }
    API.get()?.as_ref()
}

struct Context(&'static Api, usize);
impl Drop for Context {
    fn drop(&mut self) {
        unsafe { (self.0.close)(self.1) };
    }
}
struct Region {
    context: Context,
    handle: Handle,
    bar: usize,
    len: usize,
    offset: usize,
}
impl Drop for Region {
    fn drop(&mut self) {
        let Context(api, ctx) = self.context;
        unsafe {
            if self.bar != 0 {
                (api.unmap)(ctx, self.handle, self.bar, self.len);
            }
            (api.unpin)(ctx, self.handle);
        }
    }
}
impl Region {
    unsafe fn open(base: u64, len: usize) -> Option<Self> {
        let api = api()?;
        let ctx = (api.open)();
        return_if!(ctx == 0, None);
        let context = Context(api, ctx);
        // The context closes on pin failure. Region owns the successful pin.
        let handle = unsafe {
            let mut h = Handle::default();
            let pinned = api
                .pin_v2
                .is_some_and(|pin| pin(ctx, base, len, 0, &mut h) == 0);
            return_if!(
                !pinned && (api.pin)(ctx, base, len, 0, 0, &mut h) != 0,
                None
            );
            h
        };
        let mut r = Self {
            context,
            handle,
            bar: 0,
            len,
            offset: 0,
        };
        let info = unsafe {
            let rc = (api.map)(ctx, handle, &mut r.bar, len);
            return_if!(rc != 0 || r.bar == 0, None);
            output(|info| (api.info)(ctx, handle, info))?
        };
        r.offset = base.checked_sub(info.va)? as usize;
        (r.offset.checked_add(len)? <= info.mapped_size as usize).then_some(r)
    }
}

// Keep the original 256 mapping budget separate from the much larger fd table.
struct Slot(AtomicBool, UnsafeCell<Option<Region>>);
// SAFETY: one owner from successful claim until Drop releases the slot.
unsafe impl Sync for Slot {}
static SLOTS: [Slot; 256] = [const { Slot(AtomicBool::new(false), UnsafeCell::new(None)) }; 256];

#[derive(Default)]
pub struct Mapping(u16);
impl Mapping {
    pub const EMPTY: Self = Self(0);
    pub unsafe fn copy(
        &mut self,
        base: u64,
        len: usize,
        off: usize,
        dst: *mut u8,
        n: usize,
    ) -> bool {
        if self.0 == 0 {
            let index = SLOTS.iter().position(|s| !s.0.swap(true, Acquire));
            let i = some_or_return!(index, false);
            let slot = &SLOTS[i];
            self.0 = i as u16 + 1;
            unsafe { *slot.1.get() = Region::open(base, len) };
        }
        let slot = &SLOTS[self.0 as usize - 1];
        let r = some_or_return!(unsafe { &*slot.1.get() }, false);
        let Context(api, _) = r.context;
        off <= r.len
            && n <= r.len - off
            && unsafe { (api.copy)(r.handle, dst, r.bar + r.offset + off, n) } == 0
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        return_if!(self.0 == 0);
        let slot = &SLOTS[self.0 as usize - 1];
        unsafe { *slot.1.get() = None };
        slot.0.store(false, Release);
    }
}
