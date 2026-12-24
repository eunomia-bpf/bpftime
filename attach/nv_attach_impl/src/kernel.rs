#![allow(unsafe_code)]
//! Kernel-shared arrays use the same slab header across processes. Only the
//! opening process owns the descriptor, mmap and device registration.
use crate::{
    device,
    maps::{Data, Key},
    Addr,
};
use bpftime_runtime::return_if;
use std::{
    mem::size_of_val,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    ptr,
    sync::Mutex,
};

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

#[repr(C)]
pub(crate) struct Array {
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
    pub(crate) fn close(&self) {
        let mut view = VIEWS[self.slot as usize].lock().unwrap();
        if matches!(&*view, Slot::Open(v) if v.token == self.token) {
            *view = Slot::Empty;
        }
    }

    fn with_view<T>(&self, f: impl FnOnce(&mut View) -> T) -> Result<T, i32> {
        let mut slot = VIEWS[self.slot as usize].lock().unwrap();
        if let Slot::Open(v) = &mut *slot {
            return_if!(v.token == self.token, Ok(f(v)));
        }
        *slot = Slot::Empty;
        let fd = bpf_map_get_fd_by_id(self.id);
        let errno = || -std::io::Error::last_os_error().raw_os_error().unwrap_or(1);
        return_if!(fd == -1, Err(errno()));
        return_if!(fd < 0, Err(fd));
        // Own the newly opened fd before any fallible query.
        let mut info = [0u32; 6]; // bpf_map_info through map_flags
        let mut len = size_of_val(&info) as u32;
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        let rc = unsafe { bpf_obj_get_info_by_fd(fd, &mut info, &mut len) };
        return_if!(rc < 0, Err(rc));
        return_if!(info[2..5] != [4, self.size, self.count], Err(-22));

        let stride = (self.size as usize).next_multiple_of(8);
        let len = stride.checked_mul(self.count as usize).ok_or(-7)?;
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
        return_if!(!self.external, device::device_pointer(data));
        self.with_view(|v| {
            v.registered = v.registered
                || (v.base != 0 && (unsafe { cuMemHostRegister_v2(v.base, v.bytes, 3) }) == 0);
            return_if!(!v.registered, 0);
            device::device_pointer(v.base as _)
        })
        .unwrap_or(0)
    }

    pub(crate) unsafe fn access(&self, data: Data, i: u32, op: Op) -> Result<Data, i32> {
        return_if!(i >= self.count, Err(-2));
        let size = self.size as usize;
        let offset = i as usize * size;
        let direct = |base: Data| Ok(unsafe { op.direct(base.wrapping_add(offset), size) });
        return_if!(!self.external, direct(data));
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
}

pub(crate) enum Op {
    Lookup,
    Update(Key, u64),
    Delete,
    Next(Data),
}

impl Op {
    pub(crate) unsafe fn direct(&self, p: Data, size: usize) -> Data {
        match *self {
            Op::Update(src, _) => unsafe { ptr::copy(src, p, size) },
            Op::Delete => unsafe { p.write_bytes(0, size) },
            _ => (),
        }
        p
    }

    pub unsafe fn next(key: Key, out: Data, count: usize) -> Result<Data, i32> {
        return_if!(out.is_null(), Err(-22));
        let index = || unsafe { key.cast::<u32>().read_unaligned() as usize };
        let i = (!key.is_null()).then(index).filter(|&i| i < count);
        let next = i.map_or(0, |n| n + 1);
        return_if!(next != 0 && next == count, Err(-2));
        unsafe { out.cast::<u32>().write_unaligned(next as u32) };
        Ok(out)
    }
}
