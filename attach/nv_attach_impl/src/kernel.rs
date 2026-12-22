//! Kernel-shared arrays use the same slab header across processes. Only the
//! opening process owns the descriptor, mmap and device registration.
use super::device;
use std::{
    ffi::c_void,
    mem::size_of_val,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    ptr,
    sync::Mutex,
};

extern "C" {
    fn bpf_map_get_fd_by_id(id: u32) -> i32;
    fn bpf_obj_get_info_by_fd(fd: i32, info: *mut u32, len: *mut u32) -> i32;
    fn bpf_map_lookup_elem(fd: i32, key: *const u8, value: *mut u8) -> i32;
    fn bpf_map_update_elem(fd: i32, key: *const u8, value: *const u8, flags: u64) -> i32;
    fn bpf_map_delete_elem(fd: i32, key: *const u8) -> i32;
    fn getpagesize() -> i32;
    pub fn mmap(
        p: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        off: i64,
    ) -> *mut c_void;
    fn munmap(p: *mut c_void, len: usize) -> i32;
    fn cuMemHostRegister_v2(base: usize, len: usize, flags: u32) -> i32;
    fn cuMemHostUnregister(base: usize) -> i32;
}

struct View {
    token: u64,
    fd: OwnedFd,
    base: usize,
    bytes: usize,
    registered: bool,
}
impl Drop for View {
    fn drop(&mut self) {
        unsafe {
            if self.registered {
                cuMemHostUnregister(self.base);
            }
            if self.base != 0 {
                munmap(self.base as _, self.bytes);
            }
        }
    }
}
// A zero discriminant keeps the descriptor table in zero-fill storage.
#[repr(u8)]
enum Slot {
    Empty,
    Open(View),
}
static VIEWS: [Mutex<Slot>; device::SLOTS] = [const { Mutex::new(Slot::Empty) }; device::SLOTS];

#[repr(C)]
pub struct Array {
    pub kind: u32,
    pub creator: i32,
    pub offset: usize,
    pub size: u32,
    pub count: u32,
    pub slot: u32,
    pub id: u32,
    pub external: bool,
    pub token: u64,
}
impl Array {
    // Keep the writable tail derived from the slab pointer. A shared
    // reference to the header grants no write access to the values.
    unsafe fn data(p: *mut Self) -> *mut u8 {
        p.cast::<u8>().add(8 + (*p).offset)
    }
    pub fn close(&self) {
        let mut view = VIEWS[self.slot as usize].lock().unwrap();
        if matches!(&*view,Slot::Open(v) if v.token==self.token) {
            *view = Slot::Empty;
        }
    }
    unsafe fn with_view<T>(&self, f: impl FnOnce(&mut View) -> T) -> Result<T, i32> {
        let mut slot = VIEWS[self.slot as usize].lock().unwrap();
        if let Slot::Open(v) = &mut *slot {
            if v.token == self.token {
                return Ok(f(v));
            }
        }
        *slot = Slot::Empty;
        let fd = bpf_map_get_fd_by_id(self.id);
        if fd < 0 {
            return Err(if fd == -1 {
                -std::io::Error::last_os_error().raw_os_error().unwrap_or(1)
            } else {
                fd
            });
        }
        let owned = OwnedFd::from_raw_fd(fd);
        // bpf_map_info through map_flags.
        let mut info = [0u32; 6];
        let mut len = size_of_val(&info) as u32;
        let rc = bpf_obj_get_info_by_fd(fd, info.as_mut_ptr(), &mut len);
        if rc < 0 {
            return Err(rc);
        }
        if info[3] != self.size || info[4] != self.count {
            return Err(-22);
        }
        let bytes = (self.size as usize)
            .next_multiple_of(8)
            .checked_mul(self.count as usize)
            .and_then(|n| n.checked_next_multiple_of(getpagesize() as usize))
            .ok_or(-7)?;
        // A read-only descriptor falls back to descriptor operations.
        let addr = mmap(ptr::null_mut(), bytes, 3, 1, fd, 0) as usize;
        let mut view = View {
            token: self.token,
            fd: owned,
            bytes,
            base: if addr == usize::MAX { 0 } else { addr },
            registered: false,
        };
        let result = f(&mut view);
        *slot = Slot::Open(view);
        Ok(result)
    }
    pub unsafe fn address(p: *mut Self) -> u64 {
        let array = &*p;
        let device_ptr = |base| {
            let mut ptr = 0;
            if device::cuMemHostGetDevicePointer_v2(&mut ptr, base, 0) == 0 {
                ptr
            } else {
                0
            }
        };
        if !array.external {
            return device_ptr(Self::data(p));
        }
        array
            .with_view(|v| {
                if v.base == 0 {
                    return 0;
                }
                if !v.registered {
                    if cuMemHostRegister_v2(v.base, v.bytes, 3) != 0 {
                        return 0;
                    }
                    v.registered = true;
                }
                device_ptr(v.base as _)
            })
            .unwrap_or(0)
    }
    pub unsafe fn access(p: *mut Self, key: *const u8, op: Op) -> Result<*mut u8, i32> {
        let array = &*p;
        let i = key.cast::<u32>().read_unaligned();
        if i >= array.count {
            return Err(-2);
        }
        let size = array.size as usize;
        let direct = |base: *mut u8, stride| {
            let p = base.add(i as usize * stride);
            match op {
                Op::Lookup => (),
                Op::Update(src, _) => ptr::copy(src, p, size),
                Op::Delete => p.write_bytes(0, size),
            }
            Ok(p)
        };
        if !array.external {
            return direct(Self::data(p), size);
        }
        array.with_view(|v| {
            if v.base != 0 {
                return direct(v.base as _, size);
            }
            let fd = v.fd.as_raw_fd();
            let rc = match op {
                Op::Lookup => bpf_map_lookup_elem(fd, key, Self::data(p)),
                Op::Update(src, flags) => bpf_map_update_elem(fd, key, src, flags),
                Op::Delete => bpf_map_delete_elem(fd, key),
            };
            if rc < 0 {
                Err(rc)
            } else {
                Ok(Self::data(p))
            }
        })?
    }
}
pub enum Op {
    Lookup,
    Update(*const u8, u64),
    Delete,
}
