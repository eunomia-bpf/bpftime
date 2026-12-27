// SPDX-License-Identifier: MIT
//! On-demand `SEC("iter/task")` backend (Linux `x86_64` / `aarch64` only).
//!
//! Decision: store immutable `bpf_iter` program and link metadata inside
//! kernel-sealed memfds instead of a 24 MiB userspace descriptor registry,
//! eliminating close/dup reuse races (fixes #1890, #1817).
//!
//! Design invariants:
//! - Single source file with zero macOS stub and zero locks.
//! - Crate enforces `#![deny(unsafe_code)]`; minimal Linux syscall primitives
//!   live in `bpftime_runtime::linux`, compiled standalone execution lives in
//!   `bpftime_runtime::StandaloneProg`, and scoped `#[allow(unsafe_code)]`
//!   covers only the iterator helper and execution FFI boundary.
//! - Every execution boundary enforces safety preconditions before crossing FFI
//!   (direct-load verification inside `prepare`, seal checks before `stat`/`mmap`).
#![no_std]
#![deny(unsafe_code)]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use bpftime_perf_event::os::{ids, number, proc_file, read, same_uid};
use bpftime_runtime::sys::abi::{F_ADD_SEALS, MFD_CLOEXEC, POLLIN};
use bpftime_runtime::sys::{EFAULT, EINVAL, ENOSPC, EOPNOTSUPP};
use bpftime_runtime::{btf::ITER_TASK, linux, maps, *};
use core::ffi::CStr;
use core::mem::offset_of;
use core::ptr::{from_mut, null, null_mut};
use core::sync::atomic::{AtomicU64, Ordering::*};

// The 8 MiB limit is local policy. Reserve one extra byte for formatting.
const CAP: usize = 8 << 20;
const EOVERFLOW: i64 = 75;
const PROGRAM: i32 = i32::MIN;
// Sealed memfd header: [0..8] process nonce, [8..12] selector target,
// [12..52] NUL-terminated program name, [52..56] 8-byte alignment pad.
const HDR: usize = 56;
const CTX_TAG: u64 = 1;
const META_TAG: u64 = 2;
const MAYBE_TASK_TAG: u64 = 4;
const TASK_TAG: u64 = 12;
const REACH_BIT: u64 = 1 << 63;

static NONCE: AtomicU64 = AtomicU64::new(0);
static SESSION: AtomicU64 = AtomicU64::new(0);

// A sweep owns this cursor and both buffers until the last invocation returns.
#[repr(C)]
struct Seq {
    out: *mut u8,
    used: usize,
    task: *mut TaskStruct,
    tid: i32,
}

struct Iter;
impl Attach for Iter {
    fn helpers(&self) -> HelperList {
        &[
            (126, c"bpf_seq_printf", seq_printf),
            (127, c"bpf_seq_write", seq_write),
            (191, c"bpf_copy_from_user_task", copy_task),
        ]
    }
}

#[allow(unsafe_code)]
fn with_seq(run: impl FnOnce(&mut Seq) -> i64) -> i64 {
    // A null cursor and an unavailable thread slot both mean no active sweep.
    // SAFETY: `iter_slot()` points to the active sweep's stack-local `Seq` on this thread.
    unsafe { iter_slot().cast::<Seq>().as_mut() }.map_or(-EOPNOTSUPP, run)
}

// The sweep owns the cursor. Only advance it after a complete transfer.
fn append(seq_addr: u64, write: impl FnOnce(*mut u8, usize) -> i64) -> i64 {
    with_seq(|state| {
        return_if!(seq_addr != from_mut(state) as u64, -EINVAL);
        let remaining = CAP.saturating_sub(state.used);
        let written = write(state.out.wrapping_add(state.used), remaining);
        return_if!(written <= 0, written);
        return_if!(written as usize > remaining, -EOVERFLOW);
        state.used += written as usize;
        0
    })
}

// The kernel checks the source even for unchecked builds.
#[allow(unsafe_code)]
extern "C" fn seq_write(seq_addr: u64, data: u64, len: u64, _: u64, _: u64) -> u64 {
    append(seq_addr, |dst, remaining| {
        return_if!(len == 0, 0);
        return_if!(len as usize > remaining, -EOVERFLOW);
        return_if!(!valid_buffer(data, len), -EINVAL);
        // SAFETY: `dst` covers `remaining >= len` writable bytes in the active sweep output buffer.
        let dest = unsafe { core::slice::from_raw_parts_mut(dst, len as usize) };
        let status = copy_into(dest, data as usize);
        return_if!(status != 0, status);
        len as i64
    }) as u64
}

#[allow(unsafe_code)]
extern "C" fn seq_printf(seq_addr: u64, fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    append(seq_addr, |out_ptr, remaining| {
        let valid = size != 0 && valid_buffer(fmt, size) && valid_args(len);
        return_if!(!valid, -EINVAL);
        // Snapshot format and arguments before parsing, even for a mutable source.
        let mut args = [0u8; 96];
        let arg_dst = some_or_return!(args.get_mut(..len as usize), -EINVAL);
        return_if!(len != 0 && copy_into(arg_dst, data as usize) != 0, -EFAULT);
        let (out_addr, cap, words) = (out_ptr as u64, remaining as u64 + 1, args.as_ptr() as u64);
        let run = |fmt_buf: &mut [u8]| {
            return_if!(copy_into(fmt_buf, fmt as usize) != 0, -EFAULT);
            return_if!(fmt_buf.last() != Some(&0), -EINVAL);
            let fmt_ptr = fmt_buf.as_ptr() as u64;
            // SAFETY: `out_addr` covers `cap` bytes (CAP + 8 total) and `fmt_buf`/`words` are local snapshots.
            let written = unsafe { snprintf(out_addr, cap, fmt_ptr, words, len) } as i64;
            written - i64::from(written > 0)
        };
        let (mut short_buf, buf_len) = ([0u8; 1024], size as usize);
        short_buf
            .get_mut(..buf_len)
            .map_or_else(|| status!(linux::with_anon(buf_len, run)), run)
    }) as u64
}

#[allow(unsafe_code)]
extern "C" fn copy_task(dst: u64, size: u64, src: u64, task_addr: u64, flags: u64) -> u64 {
    let byte_len = size as u32;
    let tid = with_seq(|state| {
        let bad = flags != 0 || task_addr == 0 || task_addr as usize != state.task as usize;
        return_if!(bad || !valid_buffer(dst, u64::from(byte_len)), -EINVAL);
        // SAFETY: `state.task` is non-null and points to the active sweep's live `TaskStruct`.
        let task_pid = unsafe { (*state.task).pid };
        return_if!(state.tid <= 0 || task_pid != state.tid as u32, -EINVAL);
        return_if!(byte_len == 0, 0);
        i64::from(state.tid)
    });
    return_if!(tid <= 0, tid as u64);
    // SAFETY: `valid_buffer` checked `dst..dst + byte_len` and `probe_read_task` uses checked VM I/O.
    unsafe { probe_read_task(tid as i32, dst as usize, src as usize, byte_len as usize) as u64 }
}

// Synthetic tasks have no kernel pointer graph. Only allow direct loads from
// known objects; CO-RE helper reads use the fault-safe runtime path.
fn populated(start: usize, end: usize) -> bool {
    const FIELDS: [(usize, usize); 7] = [
        (offset_of!(TaskStruct, pid), 4),
        (offset_of!(TaskStruct, tgid), 4),
        (offset_of!(TaskStruct, comm), 16),
        (offset_of!(TaskStruct, __state), 4),
        (offset_of!(TaskStruct, nvcsw), 8),
        (offset_of!(TaskStruct, nivcsw), 8),
        (offset_of!(TaskStruct, se.sum_exec_runtime), 8),
    ];
    let ok = |&(off, len): &(usize, usize)| start >= off && end <= off + len;
    FIELDS.iter().any(ok)
}

// Four bits per register. A forward join retains only facts common to both
// paths, including whether the EOF null check dominates a task load.
fn check_loads(code: &[u8], states: &mut [[u8; 8]]) -> bool {
    let join = |dest: &mut [u8; 8], from: u64| {
        return_if!(from == 0);
        let cur = u64::from_ne_bytes(*dest);
        *dest = (if cur == 0 { from } else { cur & from }).to_ne_bytes();
    };
    let (mut regs, mut payload) = (REACH_BIT | (CTX_TAG << 4), false);
    for (pc, word) in code.as_chunks::<8>().0.iter().enumerate() {
        let state = some_or_return!(states.get_mut(pc), false);
        if core::mem::take(&mut payload) {
            return_if!(*state != [0; 8] || word[0] != 0, false);
            continue;
        }
        join(state, regs);
        (regs, payload) = (u64::from_ne_bytes(*state), word[0] == 0x18);
        if regs == 0 {
            continue;
        }
        let (op, dst, src) = (word[0], (word[1] & 15) * 4, (word[1] >> 4) * 4);
        return_if!(dst > 40 || src > 40, false);
        let off = i16::from_le_bytes([word[2], word[3]]);
        let (src_tag, mut out_tag) = ((regs >> src) & 15, 0);
        let width = [4, 2, 1, 8][(op as usize >> 3) & 3];
        let mem_ok = matches!(op & 0xe0, 0x60 | 0x80);
        match op & 7 {
            1 if src == 40 => return_if!(!mem_ok || off < -512 || off > -width, false),
            1 => {
                let end = i32::from(off) + i32::from(width);
                return_if!(!mem_ok || off < 0, false);
                out_tag = match (src_tag, width, off) {
                    (CTX_TAG, 8, 0) => META_TAG,
                    (CTX_TAG, 8, 8) => MAYBE_TASK_TAG,
                    (CTX_TAG, _, _) if end <= 16 => 0,
                    (META_TAG, _, _) if end <= 24 => 0,
                    (TASK_TAG, _, _) if populated(off as usize, end as usize) => 0,
                    _ => return false,
                };
            }
            2 | 3 => {
                let bad = dst != 40 || off < -512 || off > -width || op & 0xe0 != 0x60;
                return_if!(bad, false);
                continue;
            }
            5 | 6 if op == 0x95 => {
                regs = 0;
                continue;
            }
            5 | 6 if op == 0x85 => {
                return_if!(src != 0, false);
                regs &= !0xffffff;
                continue;
            }
            5 | 6 => {
                // Only JA and conditional jumps use the signed 16-bit offset.
                // JMP32 JA (0x06) uses imm32 instead.
                let bad = off < 0 || (op != 0x05 && !matches!(op >> 4, 1..=7 | 10..=13));
                return_if!(bad, false);
                let branch = some_or_return!(states.get_mut(pc + 1 + off as usize), false);
                let mut taken = regs;
                if (regs >> dst) & 15 == MAYBE_TASK_TAG && word[4..] == [0; 4] {
                    regs |= u64::from(op == 0x15) * (TASK_TAG << dst);
                    taken |= u64::from(op == 0x55) * (TASK_TAG << dst);
                }
                join(branch, taken);
                regs *= u64::from(op != 5);
                continue;
            }
            _ if op == 0xbf && off == 0 => out_tag = src_tag,
            _ => {}
        }
        return_if!(dst == 40, false);
        regs = (regs & !(15 << dst)) | (out_tag << dst);
    }
    !payload
}

fn verify_iter(code: &[u8]) -> Result<(), i32> {
    let run = |buf: &mut [u8]| check_loads(code, buf.as_chunks_mut::<8>().0);
    linux::with_anon(code.len(), run)?.then_some(()).ok_or(-95)
}

fn nonce() -> u64 {
    let cached = NONCE.load(Acquire);
    return_if!(cached != 0, cached);
    let mut bytes = [0u8; 8];
    let _ = linux::getrandom(&mut bytes);
    let fresh = u64::from_ne_bytes(bytes) | 1;
    NONCE
        .compare_exchange(0, fresh, AcqRel, Acquire)
        .err()
        .unwrap_or(fresh)
}

fn pwrite_all(fd: i32, chunks: &[&[u8]]) -> Result<(), i32> {
    let mut off = 0;
    for &(mut data) in chunks {
        while !data.is_empty() {
            match linux::pwrite(fd, data, off) {
                -4 => {}
                n @ 1.. => (data, off) = (&data[n as usize..], off + n as usize),
                n => return Err(if n == 0 { -5 } else { n as i32 }),
            }
        }
    }
    Ok(())
}

// Write header + payload into a fresh memfd and seal against all mutations.
fn seal_blob(fd: i32, tag: i32, name: &[u8], payload: &[u8]) -> Result<i32, i32> {
    let (mut hdr, n) = ([0u8; HDR], name.len().min(39));
    hdr[..8].copy_from_slice(&nonce().to_ne_bytes());
    hdr[8..12].copy_from_slice(&tag.to_ne_bytes());
    hdr[12..12 + n].copy_from_slice(&name[..n]);
    pwrite_all(fd, &[&hdr, payload])?;
    // F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE.
    let rc = linux::fcntl(fd, F_ADD_SEALS as usize, 0x0F);
    (rc >= 0).then_some(fd).ok_or(rc as i32)
}

// Pin fd via F_DUPFD_CLOEXEC, verify seals before stat(), verify process nonce, and map read-only.
fn with_sealed_blob(
    fd: i32,
    prog: bool,
    callback: impl FnOnce(i32, &CStr, &[u8]) -> Result<i32, i32>,
) -> i32 {
    linux::with_sealed_map(fd, HDR + (1 << 20) * 8, |blob| {
        let bad = blob.len() <= HDR || !blob.len().is_multiple_of(8) || blob[51] != 0;
        return_if!(bad || blob[..8] != nonce().to_ne_bytes(), Err(-38));
        let tag = i32::from_ne_bytes([blob[8], blob[9], blob[10], blob[11]]);
        return_if!((tag == PROGRAM) != prog, Err(-38));
        let name = CStr::from_bytes_until_nul(&blob[12..52]).map_err(|_| -38)?;
        callback(tag, name, &blob[HDR..])
    })
    .flatten()
    .unwrap_or_else(|err| err)
}

// Validate a private copy of caller bytecode, seal into fd, and publish to runtime.
#[allow(unsafe_code)]
pub fn load(fd: i32, btf: u32, code: u64, count: u32, name: &CStr) -> i32 {
    return_if!(btf != ITER_TASK, -38);
    return_if!(count == 0 || count > 1 << 20, -22);
    linux::with_anon(count as usize * 8, |bytes| {
        return_if!(copy_into(bytes, code as usize) != 0, Err(-14));
        verify_iter(bytes)?;
        StandaloneProg::prepare(fd, name, bytes, &Iter)?;
        seal_blob(fd, PROGRAM, name.to_bytes(), bytes)?;
        let (ptr, insns, label) = (bytes.as_ptr(), bytes.len() / 8, name.as_ptr());
        // SAFETY: `bytes` holds `count` valid 8-byte instructions and `name` is NUL-terminated.
        Ok(unsafe { bpftime_publish_prog(fd, ptr, insns, label, 26, null(), 0) })
    })
    .flatten()
    .unwrap_or_else(|err| err)
}

// Parse `/proc/<pid>/stat` comm (handling embedded spaces/parens) and kernel state bits.
fn stat(data: &[u8]) -> Option<(&[u8], u32)> {
    let l = data.iter().position(|&b| b == b'(')?;
    let r = data.iter().rposition(|&b| b == b')')?;
    let ch = data.get(r + 2)?;
    let st = b"SDTtXZPI".iter().position(|c| c == ch);
    let bits = st.map_or(0, |i| [1, 2, 0x104, 8, 0x80, 0x80, 0x40, 0x402][i]);
    Some((data.get(l + 1..r)?, bits))
}

fn field(line: &[u8], key: &[u8]) -> Option<u64> {
    number(line.strip_prefix(key)?.trim_ascii(), 10)
}

// Skip long records, including continuations that resemble field names.
fn scan(read: impl FnMut(&mut [u8]) -> usize, mut visit: impl FnMut(&[u8]) -> bool) {
    let mut start = true;
    maps::lines::<1024>(read, |chunk| {
        let line = chunk.strip_suffix(b"\n");
        let ok = core::mem::replace(&mut start, line.is_some());
        ok && line.is_some_and(|s| s.len() <= 80 && visit(s))
    });
}

fn fields(file: Option<linux::OwnedFd>, visit: impl FnMut(&[u8]) -> bool) {
    let f = some_or_return!(file);
    scan(|b| f.read(b), visit);
}

// Populate the synthetic `TaskStruct` fields readable by `iter/task` programs.
fn snapshot(pid: i32, tid: i32) -> Option<TaskStruct> {
    let (mut buf, mut task) = ([0; 512], TaskStruct::default());
    let (comm, __state) = stat(read(pid, tid, c"stat", &mut buf))?;
    (task.pid, task.tgid, task.__state) = (tid as u32, pid as u32, __state);
    let comm_len = comm.len().min(15);
    task.comm[..comm_len].copy_from_slice(&comm[..comm_len]);
    fields(proc_file(pid, tid, c"status"), |line| {
        task.nvcsw = field(line, b"voluntary_ctxt_switches:").unwrap_or(task.nvcsw);
        task.nivcsw = field(line, b"nonvoluntary_ctxt_switches:").unwrap_or(task.nivcsw);
        false
    });
    let first = read(pid, tid, c"schedstat", &mut buf)
        .split(|&byte| byte == b' ')
        .next();
    task.se.sum_exec_runtime = first.and_then(|word| number(word, 10)).unwrap_or(0);
    Some(task)
}

// Resolve a pidfd to its target PID and verify the underlying task is still alive.
fn pidfd(fd: u32) -> Result<i32, i32> {
    let fd = i32::try_from(fd).map_err(|_| -9)?;
    let (mut num, mut path) = (core::fmt::NumBuffer::new(), [0; 32]);
    let d = fd.format_into(&mut num).as_bytes();
    maps::join(&mut path, &[b"/proc/self/fdinfo/", d]).ok_or(-9)?;
    let p = CStr::from_bytes_until_nul(&path).map_err(|_| -9)?;
    let mut res = Err(-22);
    fields(Some(linux::OwnedFd::open(p, 0).ok_or(-9)?), |line| {
        return_if!(!line.starts_with(b"Pid:"), false);
        let v = field(line, b"Pid:").unwrap_or(0);
        res = i32::try_from(v).ok().filter(|&p| p > 0).ok_or(-3);
        true
    });
    let pid = res?;
    // Retry EINTR once. ENOSYS is reserved for forwarding unsupported links.
    let probe = |call: fn(i32) -> isize| {
        let ret = call(fd);
        let ret = if ret == -4 { call(fd) } else { ret };
        return_if!(ret == -38, -95);
        ret as i32
    };
    // pidfd_send_signal(fd, 0) checks the original task even if fdinfo shows its old PID.
    let r = probe(|f| linux::pidfd_send_signal(f, 0));
    return_if!(!matches!(r, 0 | -1), Err(r));
    // An unreaped zombie still accepts signal 0, and its pidfd is readable.
    let r = probe(|f| linux::ppoll(f, POLLIN as i16));
    (r == 0).then_some(pid).ok_or(if r < 0 { r } else { -3 })
}

// Decode `bpf_iter_link_info.task` (`tid`, `pid`, or `pidfd`) from caller memory.
fn selector(ptr: u64, len: u32) -> Result<i32, i32> {
    return_if!(ptr == 0 && len != 0, Err(-14));
    return_if!((ptr != 0 && len == 0) || !len.is_multiple_of(4), Err(-22));
    let mut info = [[0u8; 4]; 4];
    let dst = info.as_flattened_mut().get_mut(..len as usize).ok_or(-14)?;
    return_if!(
        !dst.is_empty() && copy_into(dst, ptr as usize) != 0,
        Err(-14)
    );
    let [tid, pid, pfd, pad] = info.map(u32::from_ne_bytes);
    let n = u8::from(tid != 0) + u8::from(pid != 0) + u8::from(pfd != 0);
    let bad = pad != 0 || n > 1 || tid.max(pid) > i32::MAX as u32;
    return_if!(bad, Err(-22));
    return_if!(pfd != 0, pidfd(pfd));
    Ok(pid as i32 - tid as i32)
}

// Seal a link memfd binding a validated iterator program to a task/process selector.
pub fn link(fd: i32, prog: i32, ptr: u64, len: u32) -> i32 {
    let target = status!(selector(ptr, len));
    with_sealed_blob(prog, true, |_, name, code| {
        verify_iter(code)?;
        seal_blob(fd, target, name.to_bytes(), code)
    })
}

// Positive targets select a thread group, negative targets a single TID.
// With no target, prefer registered processes, otherwise the caller's effective UID.
#[allow(unsafe_code)]
fn visit(target: i32, run: &mut impl FnMut(i32, i32)) {
    let mut group = |pid| ids(pid, |tid| run(pid, tid));
    if target < 0 {
        fields(proc_file(-target, 0, c"status"), |line| {
            let tgid = some_or_return!(field(line, b"Tgid:").filter(|&val| val > 0), false);
            run(tgid as i32, -target);
            true
        });
    } else if target > 0 {
        group(target);
    } else {
        // SAFETY: `pid_slots(false)` returns a shared view of the registered agent PID table.
        let slots = unsafe { pid_slots(false) }.unwrap_or(&[]);
        let mut seen = false;
        for slot in slots {
            let pid = slot.load(Acquire);
            if pid > 0 {
                seen = true;
                group(pid);
            }
        }
        return_if!(seen);
        let euid = linux::euid();
        ids(0, |pid| {
            if same_uid(pid, euid) {
                group(pid);
            }
        });
    }
}

// Execute a sealed link against selected tasks and return a readable anonymous memfd.
#[allow(unsafe_code)]
pub fn create(fd: i32, flags: u32) -> i32 {
    with_sealed_blob(fd, false, |target, name, code| {
        return_if!(flags != 0, Err(-22));
        verify_iter(code)?;
        let prog = StandaloneProg::prepare(fd, name, code, &Iter)?;
        linux::with_anon(CAP + 8, |out| {
            #[repr(C)]
            struct Meta(*mut Seq, u64, u64);
            let session = SESSION.fetch_add(1, Relaxed) + 1;
            let (mut seq_num, mut used, mut rc) = (0u64, 0usize, 0i32);
            let mut run = |pid, tid| {
                return_if!(rc < 0);
                let mut task = if tid > 0 { snapshot(pid, tid) } else { None };
                return_if!(tid > 0 && task.is_none());
                let task_ptr = task.as_mut().map_or(null_mut(), from_mut);
                let mut seq = Seq {
                    out: out.as_mut_ptr(),
                    used,
                    task: task_ptr,
                    tid,
                };
                let mut meta = Meta(&raw mut seq, session, seq_num);
                let mut ctx: [*mut u8; 2] = [(&raw mut meta).cast(), task_ptr.cast()];
                // SAFETY: `prog` passed `verify_iter` and `seq`/`meta`/`ctx` stay live during `exec`.
                let ran = unsafe { with_iter_slot((&raw mut seq).cast(), || prog.exec(&mut ctx)) };
                rc = ran.unwrap_or(-ENOSPC as i32);
                (used, seq_num) = (seq.used, seq_num + 1);
            };
            visit(target, &mut run);
            run(0, 0); // EOF, including empty selections.
            return_if!(rc < 0, Err(rc));
            let file = linux::memfd_create(c"iter/task", MFD_CLOEXEC as usize)?;
            // Fresh anonymous descriptor starts at offset zero; pwrite leaves it there.
            pwrite_all(file.as_raw(), &[&out[..used]])?;
            Ok(file.into_raw())
        })?
    })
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

    #[test]
    #[allow(unsafe_code)]
    fn iter_helpers_require_the_active_record() {
        let write_seq = |seq_addr, data, len| seq_write(seq_addr, data, len, 0, 0);
        let mut task = TaskStruct {
            pid: bpftime_runtime::sys::os::getpid() as u32,
            ..Default::default()
        };
        let mut buf = [0x55u8; 8];
        let dst = buf.as_mut_ptr() as u64;
        let mut seq_record = Seq {
            out: buf.as_mut_ptr(),
            used: 0,
            task: &raw mut task,
            tid: task.pid as i32,
        };
        let seq_addr = &raw mut seq_record as u64;
        assert_eq!(write_seq(seq_addr, 0, 0) as i64, -EOPNOTSUPP);
        let seq_ptr = (&raw mut seq_record).cast::<u8>();
        let ran = unsafe {
            with_iter_slot(seq_ptr, || {
                let data = b"abc".as_ptr() as u64;
                assert_eq!(write_seq(1, data, 3) as i64, -EINVAL);
                assert_eq!(write_seq(seq_addr, 0, 0), 0);
                assert_eq!(write_seq(seq_addr, 1, 3) as i64, -EFAULT);
                assert_eq!(seq_printf(seq_addr, 1, 4, 0, 0) as i64, -EFAULT);
                assert_eq!(write_seq(seq_addr, data, 3), 0);
                assert_eq!(write_seq(seq_addr, data, CAP as u64) as i64, -EOVERFLOW);
                assert_eq!(seq_record.used, 3);
                assert_eq!(&buf, b"abcUUUUU");
                let task_ptr = seq_record.task as u64;
                assert_eq!(copy_task(dst, 8, 1, task_ptr + 1, 0) as i64, -EINVAL);
                assert_eq!(copy_task(dst, 8, 1, task_ptr, 1) as i64, -EINVAL);
                let before = bpftime_runtime::host_errno();
                assert_eq!(copy_task(dst, 8, 1, task_ptr, 0) as i64, -EFAULT);
                assert_eq!(bpftime_runtime::host_errno(), before);
                assert_eq!(buf, [0; 8]);
            })
        };
        assert!(ran.is_some());
    }
}
