// SPDX-License-Identifier: MIT
#![no_std]
#![cfg(target_os = "linux")]
extern crate bpftime_runtime;
mod elf;
pub mod linux;
pub mod maps;
// Inline hooks supply their own resolver with the same C symbols.
#[cfg(feature = "uprobe")]
pub mod uprobe;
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
            if buf.get(i) == Some(&b'\n') || (start == 0 && i + 1 == N) {
                if buf.get_mut(start..=i).is_some_and(&mut visit) {
                    return;
                }
                start = i + 1;
            }
        }
        used = end - start;
        if start < end && end <= N && start != 0 {
            buf.copy_within(start..end, 0);
        }
    }
}

pub fn read_maps<const N: usize>(visit: impl FnMut(&mut [u8]) -> bool) {
    linux::with_file(c"/proc/self/maps", 0, |fd| {
        lines::<N>(|buf| linux::read(fd, buf), visit);
    });
}

pub use linux::LongPath;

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
