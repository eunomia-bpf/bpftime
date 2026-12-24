#![allow(unsafe_code)]
//! Kernel-shared arrays use the same slab header across processes. Only the
//! opening process owns the descriptor, mmap and device registration.
use crate::{device, maps::*, Addr};
use bpftime_runtime::{return_if, DeviceOp as Op};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::{mem::size_of_val, ptr, sync::Mutex};

unsafe extern "C" {
    safe fn bpf_map_get_fd_by_id(id: u32) -> i32;
    fn bpf_obj_get_info_by_fd(fd: i32, info: &mut [u32; 6], len: &mut u32) -> i32;
    fn bpf_map_lookup_elem(fd: i32, key: &u32, value: Data) -> i32;
    fn bpf_map_update_elem(fd: i32, key: &u32, value: Key, flags: u64) -> i32;
    fn bpf_map_delete_elem(fd: i32, key: &u32) -> i32;
    safe fn getpagesize() -> i32;
    pub fn mmap(p: Addr, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> Addr;
    fn munmap(p: Addr, len: usize) -> i32;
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

impl Map {
    pub(crate) fn close(&self) {
        let mut view = VIEWS[self.slot].lock().unwrap();
        if matches!(&*view, Slot::Open(v) if v.token == self.token) {
            *view = Slot::Empty;
        }
    }

    fn with_view<T>(&self, f: impl FnOnce(&mut View) -> T) -> Result<T, i32> {
        let mut slot = VIEWS[self.slot].lock().unwrap();
        if let Slot::Open(v) = &mut *slot {
            return_if!(v.token == self.token, Ok(f(v)));
        }
        *slot = Slot::Empty;
        let fd = bpf_map_get_fd_by_id(self.kernel_id);
        let errno = || -std::io::Error::last_os_error().raw_os_error().unwrap_or(1);
        return_if!(fd == -1, Err(errno()));
        return_if!(fd < 0, Err(fd));
        // Own the newly opened fd before any fallible query.
        let mut info = [0u32; 6]; // bpf_map_info through map_flags
        let mut len = size_of_val(&info) as u32;
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        let rc = unsafe { bpf_obj_get_info_by_fd(fd, &mut info, &mut len) };
        return_if!(rc < 0, Err(rc));
        let expected = [4, self.stride as u32, self.entries as u32];
        return_if!(info[2..5] != expected, Err(-22));

        let stride = self.stride.next_multiple_of(8);
        let len = stride.checked_mul(self.entries).ok_or(-7)?;
        let page = getpagesize() as usize;
        let bytes = len.checked_next_multiple_of(page).ok_or(-7)?;

        // Read-only descriptors fall back to descriptor operations.
        let addr = unsafe { mmap(ptr::null_mut(), bytes, 3, 1, fd, 0) } as usize;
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

    pub(crate) fn address(&self, data: Data) -> u64 {
        return_if!(self.kernel_id == 0, device::device_pointer(data));
        self.with_view(|v| {
            v.registered = v.registered
                || (v.base != 0 && (unsafe { cuMemHostRegister_v2(v.base, v.bytes, 3) }) == 0);
            return_if!(!v.registered, 0);
            device::device_pointer(v.base as _)
        })
        .unwrap_or(0)
    }

    pub(crate) unsafe fn kernel_access(&self, data: Data, i: u32, op: Op) -> Result<Data, i32> {
        return_if!(i as usize >= self.entries, Err(-2));
        let direct = |base| Ok(unsafe { self.direct(&op, base, i as usize * self.stride) });
        return_if!(self.kernel_id == 0, direct(data));
        self.with_view(|v| {
            return_if!(v.base != 0, direct(v.base as _));
            let fd = v.fd.as_raw_fd();
            let rc = match op {
                Op::Lookup => unsafe { bpf_map_lookup_elem(fd, &i, data) },
                Op::Update(src, flags) => unsafe { bpf_map_update_elem(fd, &i, src, flags) },
                Op::Delete => unsafe { bpf_map_delete_elem(fd, &i) },
                Op::Next(_) => return Err(-22),
            };
            (rc >= 0).then_some(data).ok_or(rc)
        })?
    }

    pub(super) unsafe fn direct(&self, op: &Op, data: Data, off: usize) -> Data {
        let p = data.wrapping_add(off);
        match *op {
            Op::Update(src, _) => unsafe { ptr::copy(src, p, self.stride) },
            Op::Delete => unsafe { p.write_bytes(0, self.stride) },
            _ => (),
        }
        p
    }
}
