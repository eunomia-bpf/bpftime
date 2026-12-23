// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::*;

use bpftime_attach_common::btf::{with_btf, Btf, VMLINUX};

fn layout(b: &Btf<'_>) -> Option<u64> {
    let task = b.structure(c"task_struct")?;
    let (thread, ty) = b.member(task, c"thread")?;
    let tp = if X86 {
        b.member(ty, c"fsbase")?.0
    } else {
        let (uw, inner) = b.member(ty, c"uw").unwrap_or((0, ty));
        uw + b.member(inner, c"tp_value")?.0
    };
    let fields = [
        b.member(task, c"stack")?.0,
        thread + tp,
        b.member(task, c"pid")?.0,
        b.member(task, c"tgid")?.0,
    ];
    fields.into_iter().rev().try_fold(0u64, |v, off| {
        (off <= 65528).then_some((v << 16) | off as u64)
    })
}

pub(super) fn task_offsets() -> Option<u64> {
    with_btf(VMLINUX, layout)?
}

#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn host_task_layout() {
    if open_cstr(VMLINUX, 0, 0).is_ok() {
        let offsets = task_offsets().unwrap();
        assert_ne!(offsets >> 32, 0);
        assert_ne!((offsets >> 16) as u16, 0);
    }
    assert!(Btf::parse(&[0x9f, 0xeb, 1, 0]).is_none());
}
