#![allow(unsafe_code)]
//! Optional GDRCopy read path. A device view owns its mapping exclusively,
//! including while copying, so it needs no second reader or teardown protocol.
use crate::{
    device::output,
    maps::{Data, Map},
    passes::load_library,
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
load_library!(Api {
    open: extern "C" fn() -> usize => c"gdr_open",
    close: unsafe extern "C" fn(usize) -> i32 => c"gdr_close",
    pin: unsafe extern "C" fn(usize, u64, usize, u64, u32, &mut Handle) -> i32 => c"gdr_pin_buffer",
    pin_v2: Option<PinV2> => c"gdr_pin_buffer_v2" optional,
    unpin: unsafe extern "C" fn(usize, Handle) -> i32 => c"gdr_unpin_buffer",
    map: unsafe extern "C" fn(usize, Handle, &mut usize, usize) -> i32 => c"gdr_map",
    unmap: unsafe extern "C" fn(usize, Handle, usize, usize) -> i32 => c"gdr_unmap",
    info: unsafe extern "C" fn(usize, Handle, &mut Info) -> i32 => c"gdr_get_info",
    copy: unsafe extern "C" fn(Handle, *mut u8, usize, usize) -> i32 => c"gdr_copy_from_mapping",
});

fn api() -> Option<&'static Api> {
    static STARTED: AtomicBool = AtomicBool::new(false);
    static API: OnceLock<Option<Api>> = OnceLock::new();
    if !STARTED.load(Acquire) && !STARTED.swap(true, AcqRel) {
        let loaded = Api::open(c"libgdrapi.so", 1).or_else(|| Api::open(c"libgdrapi.so.2", 1));
        let _ = API.set(loaded);
    }
    API.get()?.as_ref()
}

struct Region {
    api: &'static Api,
    ctx: usize,
    handle: Option<Handle>,
    bar: usize,
    len: usize,
    offset: usize,
}

impl Drop for Region {
    fn drop(&mut self) {
        let api = self.api;
        if let Some(handle) = self.handle {
            if self.bar != 0 {
                unsafe { (api.unmap)(self.ctx, handle, self.bar, self.len) };
            }
            unsafe { (api.unpin)(self.ctx, handle) };
        }
        unsafe { (api.close)(self.ctx) };
    }
}

impl Region {
    unsafe fn open(base: u64, len: usize) -> Option<Self> {
        let api = api()?;
        let ctx = (api.open)();
        return_if!(ctx == 0, None);
        let mut r = Self {
            api,
            ctx,
            len,
            handle: None,
            bar: 0,
            offset: 0,
        };
        // The context closes on pin failure. Region owns the successful pin.
        let handle = unsafe {
            api.pin_v2
                .and_then(|pin| output(|h| pin(ctx, base, len, 0, h)))
                .or_else(|| output(|h| (api.pin)(ctx, base, len, 0, 0, h)))?
        };
        r.handle = Some(handle);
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
struct Slot {
    claimed: AtomicBool,
    region: UnsafeCell<Option<Region>>,
}
// SAFETY: one owner from successful claim until Drop releases the slot.
unsafe impl Sync for Slot {}
static SLOTS: [Slot; 256] = [const {
    Slot {
        claimed: AtomicBool::new(false),
        region: UnsafeCell::new(None),
    }
}; 256];

#[derive(Default)]
pub struct Mapping {
    index: u16,
}

impl Mapping {
    pub unsafe fn copy(&mut self, map: &Map, base: u64, off: usize, dst: Data) -> bool {
        let n = map.stride;
        if self.index == 0 {
            let index = SLOTS.iter().position(|s| !s.claimed.swap(true, Acquire));
            let i = some_or_return!(index, false);
            let slot = &SLOTS[i];
            self.index = i as u16 + 1;
            unsafe { *slot.region.get() = Region::open(base, n * map.entries) };
        }
        let slot = &SLOTS[self.index as usize - 1];
        let r = some_or_return!(unsafe { &*slot.region.get() }, false);
        let handle = some_or_return!(r.handle, false);
        off <= r.len
            && n <= r.len - off
            && unsafe { (r.api.copy)(handle, dst, r.bar + r.offset + off, n) } == 0
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        return_if!(self.index == 0);
        let slot = &SLOTS[self.index as usize - 1];
        unsafe { *slot.region.get() = None };
        slot.claimed.store(false, Release);
    }
}
