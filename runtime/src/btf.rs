// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Native LP64 layout shared by task helpers, iterators and CO-RE relocations.
use core::mem::offset_of;

record!(ThreadUw { tp_value: u64 }, Default);
record! { ThreadStruct { fsbase: u64, uw: ThreadUw }, Default }
record! { SignalStruct { reserved: u32, nr_threads: u32 }, Default }
record! { SchedEntity { sum_exec_runtime: u64 }, Default }
record! { TaskStruct {
    stack: usize, pid: u32, tgid: u32, thread: ThreadStruct, group_leader: usize,
    start_time: u64, comm: [u8; 16], __state: u32, flags: u32, nvcsw: u64, nivcsw: u64, se: SchedEntity, signal: usize,
}, Default }
pub const FSBASE: usize = offset_of!(TaskStruct, thread.fsbase);
pub const TP_VALUE: usize = offset_of!(TaskStruct, thread.uw.tp_value);
pub const ITER_TASK: u32 = 20;

pub static VMLINUX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vmlinux.btf"));

#[test]
fn task_layout() {
    let word = |at| u32::from_le_bytes(core::array::from_fn(|i| VMLINUX[at + i])) as usize;
    let strings = &VMLINUX[24 + word(16)..];
    let name = |at| {
        core::ffi::CStr::from_bytes_until_nul(&strings[word(at)..])
            .unwrap_or_default()
            .to_bytes()
    };
    let mut at = 24;
    for id in 1..=28 {
        let info = word(at + 4);
        let n = info & 65535;
        macro_rules! layout {
            ($ty:ty, $name:literal, $($field:ident),+) => {{
                assert_eq!(name(at), $name);
                assert_eq!(word(at + 8), size_of::<$ty>());
                let fields = [$( (stringify!($field), offset_of!($ty, $field)) ),+];
                assert_eq!(fields.len(), n);
                for (i, (key, off)) in fields.into_iter().enumerate() {
                    let pos = at + 12 * (i + 1);
                    assert_eq!((name(pos), word(pos + 8)), (key.as_bytes(), off * 8));
                }
            }};
        }
        match id {
            6 => layout!(ThreadUw, b"thread_uw", tp_value),
            7 => layout!(ThreadStruct, b"thread_struct", fsbase, uw),
            8 => layout!(SchedEntity, b"sched_entity", sum_exec_runtime),
            10 => layout! { TaskStruct, b"task_struct", stack, pid, tgid, thread, group_leader,
            start_time, comm, __state, flags, nvcsw, nivcsw, se, signal },
            28 => layout!(SignalStruct, b"signal_struct", nr_threads),
            _ => (),
        }
        if id == ITER_TASK {
            assert_eq!((name(at), info >> 24), (&b"bpf_iter_task"[..], 12));
        }
        at += 12
            + match info >> 24 {
                1 => 4,
                3 => 12,
                4 => 12 * n,
                13 => 8 * n,
                _ => 0,
            };
    }
}
