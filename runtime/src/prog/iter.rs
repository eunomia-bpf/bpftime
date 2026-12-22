// SPDX-License-Identifier: MIT
// A sweep owns this cursor and both buffers until the last invocation returns.
// The 8 MiB limit is local policy. Reserve one extra byte for formatting.
pub const CAP: usize = 8 << 20;
#[repr(C)]
pub struct Seq {
    pub out: *mut u8,
    pub used: usize,
    pub task: *mut u8,
    pub pid_offset: usize,
    pub tid: i32,
}
