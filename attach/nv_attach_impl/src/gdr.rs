//! Optional GDRCopy read path. A device view owns its mapping exclusively,
//! including while copying, so it needs no second reader or teardown protocol.
use std::{
    cell::UnsafeCell,
    ffi::{c_char, CStr},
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
type PinV2 = unsafe extern "C" fn(usize, u64, usize, u32, *mut Handle) -> i32;
struct Api {
    open: unsafe extern "C" fn() -> usize,
    close: unsafe extern "C" fn(usize) -> i32,
    pin: unsafe extern "C" fn(usize, u64, usize, u64, u32, *mut Handle) -> i32,
    pin_v2: Option<PinV2>,
    unpin: unsafe extern "C" fn(usize, Handle) -> i32,
    map: unsafe extern "C" fn(usize, Handle, *mut usize, usize) -> i32,
    unmap: unsafe extern "C" fn(usize, Handle, usize, usize) -> i32,
    info: unsafe extern "C" fn(usize, Handle, *mut Info) -> i32,
    copy: unsafe extern "C" fn(Handle, *mut u8, usize, usize) -> i32,
}
unsafe fn api() -> Option<&'static Api> {
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> usize;
        fn dlclose(lib: usize) -> i32;
        fn dlsym(lib: usize, name: *const c_char) -> usize;
    }
    unsafe fn symbol<T: Copy>(lib: usize, name: &CStr) -> Option<T> {
        let p = dlsym(lib, name.as_ptr());
        (p != 0).then(|| std::mem::transmute_copy(&p))
    }
    static STARTED: AtomicBool = AtomicBool::new(false);
    static API: OnceLock<Option<Api>> = OnceLock::new();
    if !STARTED.load(Acquire) && !STARTED.swap(true, AcqRel) {
        let loaded = [c"libgdrapi.so", c"libgdrapi.so.2"]
            .iter()
            .find_map(|name| {
                let lib = dlopen(name.as_ptr(), 1);
                if lib == 0 {
                    return None;
                }
                let result = (|| {
                    Some(Api {
                        open: symbol(lib, c"gdr_open")?,
                        close: symbol(lib, c"gdr_close")?,
                        pin: symbol(lib, c"gdr_pin_buffer")?,
                        pin_v2: symbol(lib, c"gdr_pin_buffer_v2"),
                        unpin: symbol(lib, c"gdr_unpin_buffer")?,
                        map: symbol(lib, c"gdr_map")?,
                        unmap: symbol(lib, c"gdr_unmap")?,
                        info: symbol(lib, c"gdr_get_info")?,
                        copy: symbol(lib, c"gdr_copy_from_mapping")?,
                    })
                })();
                if result.is_none() {
                    dlclose(lib);
                }
                result
            });
        let _ = API.set(loaded);
    }
    API.get()?.as_ref()
}

struct Region {
    api: &'static Api,
    ctx: usize,
    handle: Handle,
    bar: usize,
    len: usize,
    offset: usize,
}
impl Drop for Region {
    fn drop(&mut self) {
        unsafe {
            if self.bar != 0 {
                (self.api.unmap)(self.ctx, self.handle, self.bar, self.len);
            }
            (self.api.unpin)(self.ctx, self.handle);
            (self.api.close)(self.ctx);
        }
    }
}
impl Region {
    unsafe fn open(base: u64, len: usize) -> Option<Self> {
        let api = api()?;
        let ctx = (api.open)();
        if ctx == 0 {
            return None;
        }
        let mut handle = Handle::default();
        if !api
            .pin_v2
            .is_some_and(|pin| pin(ctx, base, len, 0, &mut handle) == 0)
            && (api.pin)(ctx, base, len, 0, 0, &mut handle) != 0
        {
            (api.close)(ctx);
            return None;
        }
        let mut r = Self {
            api,
            ctx,
            handle,
            bar: 0,
            len,
            offset: 0,
        };
        let mut info = Info::default();
        if (api.map)(ctx, handle, &mut r.bar, len) != 0
            || r.bar == 0
            || (api.info)(ctx, handle, &mut info) != 0
        {
            return None;
        }
        r.offset = base.checked_sub(info.va)? as usize;
        (r.offset.checked_add(len)? <= info.mapped_size as usize).then_some(r)
    }
}

// Keep the original 256 mapping budget separate from the much larger fd table.
struct Slot(AtomicBool, UnsafeCell<Option<Region>>);
// SAFETY: one owner from successful claim until clear() releases the slot.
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
            let Some((i, slot)) = SLOTS
                .iter()
                .enumerate()
                .find(|(_, s)| !s.0.swap(true, Acquire))
            else {
                return false;
            };
            self.0 = i as u16 + 1;
            *slot.1.get() = Region::open(base, len);
        }
        let slot = &SLOTS[self.0 as usize - 1];
        let Some(r) = &*slot.1.get() else {
            return false;
        };
        off <= r.len
            && n <= r.len - off
            && (r.api.copy)(r.handle, dst, r.bar + r.offset + off, n) == 0
    }
    pub fn clear(&mut self) {
        if self.0 != 0 {
            let slot = &SLOTS[self.0 as usize - 1];
            unsafe {
                *slot.1.get() = None;
            }
            slot.0.store(false, Release);
            self.0 = 0;
        }
    }
}
