// SPDX-License-Identifier: MIT
//! Emit little-endian LP64 BTF at build time. Type IDs are one-based.

pub(crate) fn vmlinux(arch: &str) -> Vec<u8> {
    let (mut strings, mut words) = (vec![0], vec![0x1eb9f, 24, 0, 0, 0, 0]);
    let mut record = |name: &str, info: u32, value: u32, extra: &[u32]| {
        let off = if name.is_empty() {
            0
        } else {
            strings.len() as u32
        };
        if off != 0 {
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
        }
        words.extend([off, info, value]);
        words.extend_from_slice(extra);
    };
    record("u32", 1 << 24, 4, &[32]);
    record("u64", 1 << 24, 8, &[64]);
    record("char", 1 << 24, 1, &[8]);
    record("", 2 << 24, 0, &[]); // 4 void *
    record("", 3 << 24, 0, &[3, 1, 16]); // 5 char[16]
    macro_rules! structure {
        ($name:literal, $size:expr, $($member:ident: $ty:literal @ $offset:literal),* $(,)?) => {{
            let fields: &[(&str,u32,u32)] = &[$((stringify!($member), $ty, $offset)),*];
            record($name, 4 << 24 | fields.len() as u32, $size, &[]);
            for &(field, ty, offset) in fields { record(field, ty, offset * 8, &[]); }
        }}
    }
    structure!("thread_uw", 8, tp_value: 2 @ 0);
    structure!("thread_struct", 16, fsbase: 2 @ 0, uw: 6 @ 8);
    structure!("sched_entity", 8, sum_exec_runtime: 2 @ 0);
    record("", 2 << 24, 10, &[]); // 9 task_struct *
    structure!("task_struct", 104,
        stack: 4 @ 0, pid: 1 @ 8, tgid: 1 @ 12, thread: 7 @ 16, group_leader: 9 @ 32,
        start_time: 2 @ 40, comm: 5 @ 48, __state: 1 @ 64, flags: 1 @ 68, nvcsw: 2 @ 72, nivcsw: 2 @ 80, se: 8 @ 88, signal: 29 @ 96);
    structure!("vm_area_struct", 16, vm_file: 4 @ 0, vm_flags: 2 @ 8);
    structure!("seq_file", 0,);
    record("", 2 << 24, 12, &[]);
    structure!("bpf_iter_meta", 24, seq: 13 @ 0, session_id: 2 @ 8, seq_num: 2 @ 16);
    record("", 2 << 24, 14, &[]);
    structure!("bpf_iter__task", 16, meta: 15 @ 0, task: 9 @ 8);
    record("", 2 << 24, 16, &[]);
    record("int", 1 << 24, 4, &[1 << 24 | 32]);
    record("", 13 << 24 | 1, 18, &[0, 17]); // int (struct bpf_iter__task *)
    record("bpf_iter_task", 12 << 24 | 1, 19, &[]); // 20

    // Trace::phase supplies the same words for both syscall tracepoint ABIs.
    // CO-RE matches the struct name as well as the field path.
    record("long", 1 << 24, 8, &[1 << 24 | 64]); // 21
    record("", 3 << 24, 0, &[2, 1, 6]); // 22 u64[6]
    record("", 3 << 24, 0, &[2, 1, 0]); // 23 u64[]
    structure!("trace_event_raw_sys_enter", 64, id: 21 @ 8, args: 22 @ 16);
    structure!("trace_event_raw_sys_exit", 24, id: 21 @ 8, ret: 21 @ 16);
    structure!("syscall_trace_enter", 16, nr: 18 @ 8, args: 23 @ 16);
    structure!("syscall_trace_exit", 24, nr: 18 @ 8, ret: 21 @ 16);
    structure!("signal_struct", 8, nr_threads: 1 @ 4); // 28
    record("", 2 << 24, 28, &[]); // 29 signal_struct *
    if arch == "aarch64" {
        record("", 3 << 24, 0, &[2, 1, 31]); // 30 u64[31]
        structure!("pt_regs", 272, regs: 30 @ 0, sp: 2 @ 248, pc: 2 @ 256, pstate: 2 @ 264);
    } else {
        let names = match arch {
            "x86_64" => {
                "r15 r14 r13 r12 bp bx r11 r10 r9 r8 ax cx dx si di orig_ax ip cs flags sp ss"
            }
            "riscv64" => {
                "epc ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6"
            }
            _ => unreachable!(),
        };
        let n = names.split_whitespace().count() as u32;
        record("pt_regs", 4 << 24 | n, n * 8, &[]);
        for (i, name) in names.split_whitespace().enumerate() {
            record(name, 2, i as u32 * 64, &[]);
        }
    }
    (words[3], words[4], words[5]) = (
        (words.len() as u32 - 6) * 4,
        (words.len() as u32 - 6) * 4,
        strings.len() as u32,
    );
    let mut out: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    out.extend_from_slice(&strings);
    out
}
