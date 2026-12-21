// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(target_os = "linux")]
mod elf;
pub mod linux;
pub mod maps;
use core::ffi::CStr;
use linux::id;
pub type Addr = *mut core::ffi::c_void;
pub type Str = *const core::ffi::c_char;
pub type Path = [u8; 4096];
type Id = [u64; 3];

// Compact only a partial line, so the complete fixed-width maps header
// always fits in the first chunk, even after a short read.
#[inline(never)]
pub fn lines<const N: usize>(
    mut fill: impl FnMut(&mut [u8]) -> usize,
    mut visit: impl FnMut(&mut [u8]) -> bool,
) {
    let mut buf = [0; N];
    let mut used = 0;
    while let Some(rest) = buf.get_mut(used..) {
        let n = fill(rest);
        if n == 0 || n > rest.len() {
            break;
        }
        let end = used + n;
        let mut start = 0;
        for i in used..end {
            if buf.get(i) == Some(&b'\n') {
                if buf.get_mut(start..=i).is_some_and(&mut visit) {
                    return;
                }
                start = i + 1;
            }
        }
        if start == 0 && end == buf.len() {
            if visit(&mut buf) {
                return;
            }
            used = 0;
        } else if start <= end && end <= buf.len() {
            used = end - start;
            if start != 0 && used != 0 {
                buf.copy_within(start..end, 0);
            }
        }
    }
}

pub fn read_maps<const N: usize>(visit: impl FnMut(&mut [u8]) -> bool) {
    linux::with_file(c"/proc/self/maps", 0, |fd| {
        lines::<N>(|buf| linux::read(fd, buf), visit);
    });
}

// Retry an unusually long module name outside the loader lock. Most
// batches fit on the stack and need no mapping.
#[derive(Default)]
pub struct LongPath(*mut u8);
impl LongPath {
    pub fn get(&mut self) -> Option<&mut Path> {
        if self.0.is_null() {
            // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS.
            self.0 = unsafe { linux::map(4096, 3, 0x22, -1) };
        }
        unsafe { self.0.cast::<Path>().as_mut() }
    }
}
impl Drop for LongPath {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { linux::munmap(self.0, 4096) };
        }
    }
}

#[test]
fn maps_window_handles_short_reads_and_long_paths() {
    let mut input = [b'x'; 1610];
    for i in [4, 1545, 1609] {
        input[i] = b'\n';
    }
    let mut remaining = &input[..];
    let mut lengths = [0; 3];
    let mut line = 0;
    lines::<512>(
        |dst| {
            let n = dst.len().min(remaining.len()).min(123);
            dst[..n].copy_from_slice(&remaining[..n]);
            remaining = &remaining[n..];
            n
        },
        |part| {
            lengths[line] += part.len();
            line += usize::from(part.last() == Some(&b'\n'));
            false
        },
    );
    assert_eq!(lengths, [5, 1541, 64]);
}
