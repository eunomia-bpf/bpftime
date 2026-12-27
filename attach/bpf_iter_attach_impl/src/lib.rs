// SPDX-License-Identifier: MIT
//! On-demand `SEC("iter/task")` backend (Linux `x86_64` / `aarch64` only).
//!
//! Decision: store immutable `bpf_iter` program and link metadata inside
//! kernel-sealed memfds instead of a 24 MiB userspace descriptor registry,
//! eliminating close/dup reuse races (fixes #1890, #1817).
//!
//! Design invariants:
//! - Single source file with zero macOS stub and zero locks.
//! - Crate enforces `#![forbid(unsafe_code)]`; minimal Linux syscall primitives
//!   live in `bpftime_attach_common::raw` and verified VM execution lives in
//!   `bpftime_runtime::IterProg`.
//! - Every execution boundary enforces safety preconditions before crossing FFI
//!   (direct-load verification inside `IterProg::prepare`, seal checks before
//!   `stat`/`mmap`).
#![no_std]
#![forbid(unsafe_code)]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use bpftime_attach_common::linux::{
    self, dup_cloexec, fcntl, getrandom, memfd_create, pidfd_send_signal, ppoll, pwrite, with_anon,
    with_sealed_map, OwnedFd,
};
use bpftime_perf_event::os::{copy, ids, number, proc_file, read, same_uid};
use bpftime_runtime::{
    btf::ITER_TASK, publish_prog, return_if, verify_iter, visit_clients, IterProg, TaskStruct, CAP,
};
use core::{
    ffi::CStr,
    sync::atomic::{AtomicU64, Ordering::*},
};

const PROGRAM: i32 = i32::MIN;
const MAX_CODE: usize = (1 << 20) * 8;
// Sealed memfd header: [0..8] process nonce, [8..12] selector target,
// [12..52] NUL-terminated program name, [52..56] 8-byte alignment pad.
const HDR: usize = 56;
// F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE.
const ALL_SEALS: isize = 0x0F;
static NONCE: AtomicU64 = AtomicU64::new(0);
static SESSION: AtomicU64 = AtomicU64::new(0);

fn nonce() -> u64 {
    let v = NONCE.load(Acquire);
    return_if!(v != 0, v);
    let mut b = [0u8; 8];
    let _ = getrandom(&mut b);
    let r = u64::from_ne_bytes(b) | 1;
    NONCE
        .compare_exchange(0, r, AcqRel, Acquire)
        .err()
        .unwrap_or(r)
}

fn pwrite_all(fd: i32, chunks: &[&[u8]]) -> Result<(), i32> {
    let mut off = 0;
    for &(mut data) in chunks {
        while !data.is_empty() {
            match pwrite(fd, data, off) {
                -4 => {}
                n @ 1.. => (data, off) = (&data[n as usize..], off + n as usize),
                n => return Err(if n == 0 { -5 } else { n as i32 }),
            }
        }
    }
    Ok(())
}

// Create an anonymous readable memfd containing the completed iterator output.
fn memfd_with_bytes(name: &CStr, data: &[u8]) -> Result<i32, i32> {
    let file = memfd_create(name, 1)?;
    // Fresh anonymous descriptor starts at offset zero; pwrite leaves it there.
    pwrite_all(file.as_raw(), &[data])?;
    Ok(file.into_raw())
}

// Write header + payload into a fresh memfd and seal against all mutations.
fn seal_blob(fd: i32, tag: i32, name: &[u8], payload: &[u8]) -> Result<(), i32> {
    let (mut hdr, n) = ([0u8; HDR], name.len().min(39));
    hdr[..8].copy_from_slice(&nonce().to_ne_bytes());
    hdr[8..12].copy_from_slice(&tag.to_ne_bytes());
    hdr[12..12 + n].copy_from_slice(&name[..n]);
    pwrite_all(fd, &[&hdr, payload])?;
    let rc = fcntl(fd, 1033, ALL_SEALS); // F_ADD_SEALS
    (rc >= 0).then_some(()).ok_or(rc as i32)
}

// Pin fd via F_DUPFD_CLOEXEC, verify seals before stat(), verify process nonce, and map read-only.
fn with_sealed_blob<T>(
    fd: i32,
    max_payload: usize,
    f: impl FnOnce(i32, &CStr, &[u8]) -> Result<T, i32>,
) -> Result<T, i32> {
    let pin = dup_cloexec(fd).map_err(|_| -38)?;
    with_sealed_map(&pin, HDR.saturating_add(max_payload), |blob| {
        return_if!(
            blob.len() <= HDR || blob[..8] != nonce().to_ne_bytes() || blob[51] != 0,
            Err(-38)
        );
        let tag = i32::from_ne_bytes([blob[8], blob[9], blob[10], blob[11]]);
        let name = CStr::from_bytes_until_nul(&blob[12..52]).map_err(|_| -38)?;
        f(tag, name, &blob[HDR..])
    })?
}

fn pidfd_alive(fd: i32) -> Result<(), i32> {
    // Retry EINTR once. ENOSYS is reserved for forwarding unsupported links.
    let probe = |f: fn(i32) -> isize| {
        let r = match f(fd) {
            -4 => f(fd),
            r => r,
        };
        if r == -38 {
            -95
        } else {
            r as i32
        }
    };
    // pidfd_send_signal(fd, 0) checks the original task even if fdinfo shows its old PID.
    let r = probe(|f| pidfd_send_signal(f, 0));
    return_if!(!matches!(r, 0 | -1), Err(r));
    // An unreaped zombie still accepts signal 0, and its pidfd is readable.
    let r = probe(|f| ppoll(f, 1));
    return_if!(r != 0, Err(if r < 0 { r } else { -3 }));
    Ok(())
}

// Copy caller-provided bytes through process_vm_readv so bad addresses fail with EFAULT.
fn from_caller(src: u64, dst: &mut [u8]) -> Result<(), i32> {
    (dst.is_empty() || copy(linux::pid(), src, dst))
        .then_some(())
        .ok_or(-14)
}

// Validate a private copy of caller bytecode, seal into fd, and publish to runtime.
pub fn load(fd: i32, btf: u32, code: u64, count: u32, name: &CStr) -> i32 {
    let n = count as usize;
    return_if!(btf != ITER_TASK, -38);
    return_if!(n == 0 || n > 1 << 20, -22);
    with_anon(n * 8, |bytes| {
        from_caller(code, bytes)?;
        let _prog = IterProg::prepare(fd, name, bytes)?;
        seal_blob(fd, PROGRAM, name.to_bytes(), bytes)?;
        Ok(publish_prog(fd, bytes, name))
    })
    .flatten()
    .unwrap_or_else(|e| e)
}

// Parse `/proc/<pid>/stat` comm (handling embedded spaces/parens) and kernel state bits.
fn stat(data: &[u8]) -> Option<(&[u8], u32)> {
    let l = data.iter().position(|&b| b == b'(')?;
    let r = data.iter().rposition(|&b| b == b')')?;
    let ch = *data.get(r + 2)?;
    let idx = b"SDTtXZPI".iter().position(|&c| c == ch);
    let st = idx.map_or(0, |i| [1, 2, 0x104, 8, 0x80, 0x80, 0x40, 0x402][i]);
    Some((data.get(l + 1..r)?, st))
}

fn field(line: &[u8], key: &[u8]) -> Option<u64> {
    number(line.strip_prefix(key)?.trim_ascii(), 10)
}

// Skip long records, including continuations that resemble field names.
fn scan(read: impl FnMut(&mut [u8]) -> usize, mut visit: impl FnMut(&[u8]) -> bool) {
    let mut start = true;
    bpftime_attach_common::lines::<1024>(read, |chunk| {
        let line = chunk.strip_suffix(b"\n");
        core::mem::replace(&mut start, line.is_some())
            && line.is_some_and(|s| s.len() <= 80 && visit(s))
    });
}

fn fields(file: Option<OwnedFd>, visit: impl FnMut(&[u8]) -> bool) {
    if let Some(f) = file {
        scan(|b| f.read(b), visit);
    }
}

// Populate the synthetic `TaskStruct` fields readable by `iter/task` programs.
fn snapshot(pid: i32, tid: i32) -> Option<TaskStruct> {
    let mut buf = [0; 512];
    let (comm, __state) = stat(read(pid, tid, c"stat", &mut buf))?;
    let (mut task, n) = (
        TaskStruct {
            pid: tid as u32,
            tgid: pid as u32,
            __state,
            ..Default::default()
        },
        comm.len().min(15),
    );
    task.comm[..n].copy_from_slice(&comm[..n]);
    fields(proc_file(pid, tid, c"status"), |line| {
        task.nvcsw = field(line, b"voluntary_ctxt_switches:").unwrap_or(task.nvcsw);
        task.nivcsw = field(line, b"nonvoluntary_ctxt_switches:").unwrap_or(task.nivcsw);
        false
    });
    let s = read(pid, tid, c"schedstat", &mut buf)
        .split(|&b| b == b' ')
        .next();
    task.se.sum_exec_runtime = s.and_then(|w| number(w, 10)).unwrap_or(0);
    Some(task)
}

// Resolve a pidfd to its target PID and verify the underlying task is still alive.
fn pidfd(fd: u32) -> Result<i32, i32> {
    let fd = i32::try_from(fd).map_err(|_| -9)?;
    let mut num = core::fmt::NumBuffer::new();
    let mut path = *b"/proc/self/fdinfo/\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
    let d = fd.format_into(&mut num).as_bytes();
    path[18..18 + d.len()].copy_from_slice(d);
    let file = OwnedFd::open(CStr::from_bytes_until_nul(&path).map_err(|_| -9)?, 0).ok_or(-9)?;
    let mut res = Err(-22);
    fields(Some(file), |line| {
        return_if!(!line.starts_with(b"Pid:"), false);
        let v = field(line, b"Pid:").unwrap_or(0);
        res = i32::try_from(v).ok().filter(|&p| p > 0).ok_or(-3);
        true
    });
    res.and_then(|pid| pidfd_alive(fd).map(|()| pid))
}

// Decode `bpf_iter_link_info.task` (`tid`, `pid`, or `pidfd`) from caller memory.
fn selector(ptr: u64, len: u32) -> Result<i32, i32> {
    return_if!(ptr == 0 && len != 0, Err(-14));
    return_if!((ptr != 0 && len == 0) || !len.is_multiple_of(4), Err(-22));
    let mut info = [[0u8; 4]; 4];
    let dst = info.as_flattened_mut().get_mut(..len as usize).ok_or(-14)?;
    from_caller(ptr, dst)?;
    let [tid, pid, pfd, pad] = info.map(u32::from_ne_bytes);
    let n = u8::from(tid != 0) + u8::from(pid != 0) + u8::from(pfd != 0);
    return_if!(
        pad != 0 || n > 1 || tid.max(pid) > i32::MAX as u32,
        Err(-22)
    );
    return_if!(pfd != 0, pidfd(pfd));
    Ok(pid as i32 - tid as i32)
}

// Seal a link memfd binding a validated iterator program to a task/process selector.
pub fn link(fd: i32, prog: i32, ptr: u64, len: u32) -> i32 {
    selector(ptr, len)
        .and_then(|target| {
            with_sealed_blob(prog, MAX_CODE, |t, name, code| {
                return_if!(t != PROGRAM || !code.len().is_multiple_of(8), Err(-38));
                verify_iter(code)?;
                seal_blob(fd, target, name.to_bytes(), code).map(|()| fd)
            })
        })
        .unwrap_or_else(|e| e)
}

// Positive targets select a thread group, negative targets a single TID.
// With no target, prefer registered processes, otherwise the caller's effective UID.
fn visit(target: i32, run: &mut impl FnMut(i32, i32)) {
    if target < 0 {
        return fields(proc_file(-target, 0, c"status"), |line| {
            field(line, b"Tgid:").filter(|&v| v > 0).is_some_and(|p| {
                run(p as i32, -target);
                true
            })
        });
    }
    let mut group = |pid| ids(pid, |tid| run(pid, tid));
    return_if!(target > 0, group(target));
    let u = linux::euid();
    ids(0, |pid| {
        if same_uid(pid, u) {
            group(pid)
        }
    });
}

// Execute a sealed link against selected tasks and return a readable anonymous memfd.
pub fn create(fd: i32, flags: u32) -> i32 {
    with_sealed_blob(fd, MAX_CODE, |target, name, code| {
        return_if!(target == PROGRAM || !code.len().is_multiple_of(8), Err(-38));
        return_if!(flags != 0, Err(-22));
        let prog = IterProg::prepare(fd, name, code)?;
        with_anon(CAP + 8, |out| {
            let (session, mut seq_num, mut used, mut rc) =
                (SESSION.fetch_add(1, Relaxed) + 1, 0u64, 0usize, 0i32);
            let mut run = |pid, tid| {
                return_if!(rc < 0);
                let mut task = (tid > 0).then(|| snapshot(pid, tid)).flatten();
                return_if!(tid > 0 && task.is_none());
                rc = prog.exec((session, seq_num), out, &mut used, task.as_mut());
                seq_num += 1;
            };
            if target != 0 || !visit_clients(|pid| ids(pid, |tid| run(pid, tid))) {
                visit(target, &mut run);
            }
            run(0, 0); // EOF, including empty selections.
            return_if!(rc < 0, Err(rc));
            memfd_with_bytes(c"iter/task", &out[..used])
        })?
    })
    .unwrap_or_else(|e| e)
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;
    use alloc::{vec, vec::Vec};
    use core::mem::offset_of;
    const PID: i16 = offset_of!(TaskStruct, pid) as i16;
    fn ins(op: u8, regs: u8, off: i16, imm: i32) -> u64 {
        op as u64 | (regs as u64) << 8 | (off as u16 as u64) << 16 | (imm as u64) << 32
    }

    #[test]
    fn proc_records() {
        assert_eq!(stat(b"12 (a ) b) T 1"), Some((&b"a ) b"[..], 0x104)));
        assert_eq!(stat(b"12 (x)"), None);
        for (ch, bits) in [(b'P', 64), (b'I', 0x402), (b'Z', 128), (b'?', 0)] {
            assert_eq!(stat(&[b'(', b')', b' ', ch]).unwrap().1, bits);
        }
        let (mut n, mut seen) = (0, 0);
        scan(
            |buf| {
                n += 1;
                if n <= 4 {
                    buf.fill(b'x');
                    return buf.len();
                }
                let bytes: &[u8] = match n {
                    5 => b"Pid: 1\nPid:\t12",
                    6 => b"3\nPid: 8",
                    _ => b"",
                };
                buf[..bytes.len()].copy_from_slice(bytes);
                bytes.len()
            },
            |line| {
                seen += field(line, b"Pid:").unwrap();
                false
            },
        );
        assert_eq!(seen, 123);
    }

    #[test]
    fn selector_requires_a_complete_bounded_copy() {
        let info = [0u32, 42, 0, 0];
        let addr = info.as_ptr() as u64;
        assert_eq!(selector(addr, 8), Ok(42));
        assert_eq!(selector(addr, 20), Err(-14));
        assert_eq!(selector(1, 12), Err(-14));
        assert_eq!(selector(0, 12), Err(-14));
        assert_eq!(selector(0, 0), Ok(0));
    }

    #[test]
    fn direct_reads_require_nonnull_task_and_stop_at_pointer_fields() {
        let chk = |v: &[u64]| {
            let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_ne_bytes()).collect();
            verify_iter(&bytes).is_ok()
        };
        let code = |pid: i16| {
            let mut v = vec![
                ins(0x79, 0x16, 8, 0),
                ins(0x79, 0x17, 0, 0),
                ins(0x79, 0x78, 0, 0),
                ins(0x15, 6, 3, 0),
                ins(0x61, 0x69, pid, 0),
                ins(0x63, 0x9a, -16, 0),
                ins(0xb7, 0, 0, 0),
                ins(0x95, 0, 0, 0),
            ];
            v[3] = ins(0x15, 6, v.len() as i16 - 6, 0);
            v
        };
        for op in [0x06, 0x0d, 0x86, 0x96, 0xe5, 0xf6] {
            assert!(!chk(&[ins(op, 0, 0, 0), ins(0x95, 0, 0, 0)]));
        }
        let mut v = code(PID);
        v.insert(4, ins(0xbf, 0x66, 0, 0));
        assert!(chk(&v));
        v[4] = ins(0xbf, 0x66, 32, 0); // MOVSX is not a pointer copy.
        assert!(!chk(&v));
        let mut v = code(PID);
        assert!(chk(&v));
        assert!(chk(&code(offset_of!(TaskStruct, comm) as i16 + 12)));
        assert!(!chk(&code(offset_of!(TaskStruct, comm) as i16 + 13)));
        assert!(!chk(&code(PID + 1)));
        v[4] = ins(0x79, 0x69, offset_of!(TaskStruct, group_leader) as i16, 0);
        assert!(!chk(&v));
        v[5] = ins(0x61, 0x99, 4, 0);
        assert!(!chk(&v));
        assert!(!chk(&code(254)));
        assert!(!chk(&[ins(0x79, 0x16, 8, 0), ins(0x61, 0x60, 4, 0)]));
    }
}
