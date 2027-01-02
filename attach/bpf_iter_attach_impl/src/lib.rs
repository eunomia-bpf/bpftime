// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(clippy::expect_used))]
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
//!   covers only the three minimal FFI call boundaries.
//! - Every execution boundary enforces safety preconditions before crossing FFI
//!   (direct-load verification inside `prepare`, seal checks before `stat`/`mmap`).
#![no_std]
#![deny(unsafe_code)]
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use bpftime_runtime::sys::{abi, EFAULT, EINVAL, ENOSPC, EOPNOTSUPP, EOVERFLOW};
use bpftime_runtime::{btf::ITER_TASK, *};
use core::{ffi::CStr, mem::offset_of, ptr::from_mut, sync::atomic::*};

// The 8 MiB limit is local policy. Reserve formatting slack and aligned on-demand `pt_regs`.
const CAP: usize = 8 << 20;
const IS_ARM64: usize = cfg!(target_arch = "aarch64") as usize;
const PT_REGS_BYTES: usize = [168, 336][IS_ARM64];
const BPF_F_USER_STACK: u64 = 1 << 8;
const PROGRAM: i32 = i32::MIN;
// Sealed memfd header: [0..8] process nonce, [8..12] selector target,
// [12..52] NUL-terminated program name, [52..56] 8-byte alignment pad.
const HDR: usize = 56;
const CTX_TAG: u64 = 1;
const META_TAG: u64 = 2;
const TASK_TAG: u64 = 4;
const REGS_TAG: u64 = 8;
const NONNULL: u64 = 16;
static NONCE: AtomicU64 = AtomicU64::new(0);
static SESSION: AtomicU64 = AtomicU64::new(0);

struct Iter;
impl Attach for Iter {
    fn helpers(&self) -> HelperList {
        &[
            (126, c"bpf_seq_printf", seq_printf),
            (127, c"bpf_seq_write", seq_write),
            (141, c"bpf_get_task_stack", get_task_stack),
            (175, c"bpf_task_pt_regs", task_pt_regs),
            (191, c"bpf_copy_from_user_task", copy_task),
        ]
    }
}

fn active_tid(task_addr: u64) -> Result<i32, i64> {
    with_active_iter(|_, (_, _, [active, active_tid])| {
        let (tid, ok) = (*active_tid as i32, task_addr != 0 && task_addr == *active);
        (ok && tid > 0).then_some(tid).ok_or(-EINVAL)
    })
    .unwrap_or(Err(-EOPNOTSUPP))
}
#[allow(unsafe_code)]
fn copy_to_bpf(tid: i32, dst: u64, src: usize, len: usize) -> i64 {
    return_if!(len == 0, 0);
    return_if!(!valid_buffer(dst, len as u64), -EINVAL);
    // SAFETY: `valid_buffer` verified `dst..dst + len`; `probe_read_task` uses checked VM I/O.
    unsafe { probe_read_task(tid, dst as usize, src, len) }
}
// A sweep owns this cursor and both buffers until the last invocation returns.
// A null cursor and an unavailable thread slot both mean no active sweep.
// The sweep owns the cursor. Only advance it after a complete transfer.
fn append(seq_addr: u64, write: impl FnOnce(&mut [u8], usize) -> i64) -> i64 {
    with_active_iter(|token, (out, used, _)| {
        return_if!(seq_addr != token, -EINVAL);
        let (remaining, limit) = (CAP.saturating_sub(**used), (CAP + 1).min(out.len()));
        let written = write(out.get_mut(**used..limit).unwrap_or_default(), remaining);
        return_if!(written <= 0, written);
        return_if!(written as usize > remaining, -EOVERFLOW);
        **used += written as usize;
        0
    })
    .unwrap_or(-EOPNOTSUPP)
}

// The kernel checks the source even for unchecked builds.
extern "C" fn seq_write(seq_addr: u64, data: u64, len: u64, _: u64, _: u64) -> u64 {
    append(seq_addr, |dst, remaining| {
        return_if!(len > remaining.min(dst.len()) as u64, -EOVERFLOW);
        return_if!(!valid_buffer(data, len), -EINVAL);
        let status = copy_into(&mut dst[..len as usize], data as usize);
        return_if!(status != 0, status);
        len as i64
    }) as u64
}

extern "C" fn seq_printf(seq_addr: u64, fmt: u64, size: u64, data: u64, len: u64) -> u64 {
    append(seq_addr, |dst, remaining| {
        let valid = size != 0 && valid_buffer(fmt, size) && valid_args(len);
        return_if!(!valid, -EINVAL);
        // Snapshot format and arguments before parsing, even for a mutable source.
        let (mut args, cap) = ([0u8; 96], (remaining + 1).min(dst.len()) as u64);
        let arg_dst = &mut args[..len as usize];
        return_if!(copy_into(arg_dst, data as usize) != 0, -EFAULT);
        let (out_addr, words) = (dst.as_mut_ptr() as u64, args.as_ptr() as u64);
        let run = |fmt_buf: &mut [u8]| {
            return_if!(copy_into(fmt_buf, fmt as usize) != 0, -EFAULT);
            return_if!(fmt_buf.last() != Some(&0), -EINVAL);
            // SAFETY: `out_addr` covers `cap` bytes of `dst`; `fmt_buf`/`words` are local.
            #[allow(unsafe_code)]
            let written = unsafe { snprintf(out_addr, cap, fmt_buf.as_ptr() as u64, words, len) };
            written as i64 - i64::from(written as i64 > 0)
        };
        status!(sys::os::with_scratch(size as usize, run))
    }) as u64
}

extern "C" fn copy_task(dst: u64, size: u64, src: u64, task_addr: u64, flags: u64) -> u64 {
    let tid = status!(active_tid(task_addr));
    return_if!(flags != 0, -EINVAL as u64);
    copy_to_bpf(tid, dst, src as usize, size as u32 as usize) as u64
}
// Read `/proc/<tid>/syscall` into `[nr, a0..a5, sp, pc]`; `None` when running or unreadable.
fn task_syscall(tid: i32) -> Option<[u64; 9]> {
    let mut buf = [0; 256];
    let raw = maps::proc_read(tid, 0, c"syscall", &mut buf);
    let mut parts = core::str::from_utf8(raw).ok()?.split_ascii_whitespace();
    let (head, mut vals, mut start) = (parts.next()?, [u64::MAX, 0, 0, 0, 0, 0, 0, 0, 0], 7);
    if head != "-1" {
        (vals[0], start) = (maps::number(head.as_bytes(), 10)?, 1);
    }
    for slot in &mut vals[start..] {
        *slot = maps::number(parts.next()?.strip_prefix("0x")?.as_bytes(), 16)?;
    }
    (parts.next().is_none() && vals[7] != 0 && vals[8] != 0).then_some(vals)
}
// Linux UAPI: `long bpf_get_task_stack(struct task_struct *task, void *buf, u32 size, u64 flags)`.
extern "C" fn get_task_stack(task_addr: u64, buf: u64, size: u64, flags: u64, _: u64) -> u64 {
    let (tid, byte_len) = (status!(active_tid(task_addr)), size as u32 as usize);
    let bad = !byte_len.is_multiple_of(8) || flags & !0x1ff != 0;
    return_if!(bad || !valid_buffer(buf, byte_len as u64), -EINVAL as u64);
    return_if!(flags & BPF_F_USER_STACK == 0, -EOPNOTSUPP as u64);
    return_if!(byte_len == 0, 0);
    let mut chunk = [0u8; 1024];
    let pc = (flags & 0xff == 0).then(|| task_syscall(tid)).flatten();
    chunk[..8].copy_from_slice(&pc.map_or(0, |vals| vals[8]).to_ne_bytes());
    for off in (0..byte_len).step_by(chunk.len()) {
        let step = chunk.len().min(byte_len - off);
        let rc = copy_to_bpf(0, buf + off as u64, chunk.as_ptr() as usize, step);
        return_if!(rc != 0, rc as u64);
        chunk[..8].fill(0);
    }
    u64::from(pc.is_some()) * 8
}
// Linux UAPI: `struct pt_regs *bpf_task_pt_regs(struct task_struct *task)`.
extern "C" fn task_pt_regs(task_addr: u64, _: u64, _: u64, _: u64, _: u64) -> u64 {
    let reg = some_or_return!(active_tid(task_addr).ok().and_then(task_syscall), 0);
    with_active_iter(|_, (out, _, _)| {
        let slot = some_or_return!(out.get_mut(CAP + 8..CAP + 8 + PT_REGS_BYTES), 0);
        slot.fill(0);
        let words = slot.as_chunks_mut::<8>().0;
        let map = [[14, 13, 12, 7, 9, 8, 19, 16], [0, 1, 2, 3, 4, 5, 31, 32]][IS_ARM64];
        let x86_extra = [(15, reg[0]), (17, 0x33), (20, 0x2b)];
        let arm_extra = [(34, reg[1]), (35, reg[0] as u32 as u64), (33, 0)];
        for idx in [0, 1, 2, 3, 4, 5, 6, 7] {
            words[map[idx]] = reg[idx + 1].to_ne_bytes();
        }
        for (idx, val) in [x86_extra, arm_extra][IS_ARM64] {
            words[idx] = val.to_ne_bytes();
        }
        slot.as_ptr() as u64
    })
    .unwrap_or(0)
}

// Synthetic tasks have no kernel pointer graph. Only allow direct loads from
// known objects; CO-RE helper reads use the fault-safe runtime path.
fn populated(off: i16, end: usize) -> bool {
    let has = |field_off, len| off as usize >= field_off && end <= field_off + len;
    has(offset_of!(TaskStruct, pid), 4)
        || has(offset_of!(TaskStruct, tgid), 4)
        || has(offset_of!(TaskStruct, comm), 16)
        || has(offset_of!(TaskStruct, __state), 4)
        || has(offset_of!(TaskStruct, nvcsw), 8)
        || has(offset_of!(TaskStruct, nivcsw), 8)
        || has(offset_of!(TaskStruct, se.sum_exec_runtime), 8)
}

// Five bits per register. A forward join retains only facts common to both
// paths, including whether null checks dominate `task` and `pt_regs` loads.
fn verify_iter(code: &[u8]) -> Result<(), i32> {
    let join = |dest: &mut [u8; 8], from: u64| {
        return_if!(from == 0);
        let cur = u64::from_ne_bytes(*dest);
        *dest = (if cur == 0 { from } else { cur & from }).to_ne_bytes();
    };
    linux::with_anon(code.len(), |buf| {
        let states = buf.as_chunks_mut::<8>().0;
        let (mut regs, mut payload) = ((1 << 63) | (CTX_TAG << 5), false);
        for (pc, word) in code.as_chunks::<8>().0.iter().enumerate() {
            let state = some_or_return!(states.get_mut(pc), Err(-95));
            if core::mem::take(&mut payload) {
                return_if!(*state != [0; 8] || word[0] != 0, Err(-95));
                continue;
            }
            join(state, regs);
            (regs, payload) = (u64::from_ne_bytes(*state), word[0] == 0x18);
            if regs == 0 {
                continue;
            }
            let (op, dst, src) = (word[0], (word[1] & 15) * 5, (word[1] >> 4) * 5);
            return_if!(dst > 50 || src > 50, Err(-95));
            let (off, imm) = (i16::from_le_bytes([word[2], word[3]]), &word[4..]);
            let (src_tag, width) = ((regs >> src) & 31, [4, 2, 1, 8][(op as usize >> 3) & 3]);
            let stack_ok = (-512..=-width).contains(&off);
            match op & 7 {
                2 | 3 => return_if!(dst != 50 || !stack_ok || op & 0xe0 != 0x60, Err(-95)),
                5 | 6 if op == 0x95 => regs = 0,
                5 | 6 if op == 0x85 => {
                    return_if!(src != 0, Err(-95));
                    regs = (regs & !0x3fff_ffff) | (u64::from(imm == [175, 0, 0, 0]) * REGS_TAG);
                }
                5 | 6 => {
                    // Only JA and conditional jumps use the signed 16-bit offset.
                    // JMP32 JA (0x06) uses imm32 instead.
                    let bad = off < 0 || (op != 0x05 && !matches!(op >> 4, 1..=7 | 10..=13));
                    return_if!(bad, Err(-95));
                    let branch = states.get_mut(pc + 1 + off as usize).ok_or(-95)?;
                    let (mut taken, dst_tag) = (regs, (regs >> dst) & 31);
                    if matches!(dst_tag, TASK_TAG | REGS_TAG) && imm == [0; 4] {
                        regs |= u64::from(op == 0x15) * (NONNULL << dst);
                        taken |= u64::from(op == 0x55) * (NONNULL << dst);
                    }
                    join(branch, taken);
                    regs *= u64::from(op != 5);
                }
                cls => {
                    return_if!(dst == 50, Err(-95));
                    let mut out_tag = u64::from(op == 0xbf && off == 0) * src_tag;
                    if cls == 1 {
                        let end = (i32::from(off) + i32::from(width)) as usize;
                        return_if!(!matches!(op & 0xe0, 0x60 | 0x80), Err(-95));
                        out_tag = match (src == 50, src_tag & 15, src_tag >= NONNULL, width, off) {
                            (true, _, _, _, _) if stack_ok => 0,
                            (false, CTX_TAG, _, 8, 0) => META_TAG,
                            (false, CTX_TAG, _, 8, 8) => TASK_TAG,
                            (false, CTX_TAG, _, _, 0..) if end <= 16 => 0,
                            (false, META_TAG, _, _, 0..) if end <= 24 => 0,
                            (false, TASK_TAG, true, _, 0..) if populated(off, end) => 0,
                            (false, REGS_TAG, true, _, 0..) if end <= PT_REGS_BYTES => 0,
                            _ => return Err(-95),
                        };
                    }
                    regs = (regs & !(31 << dst)) | (out_tag << dst);
                }
            }
        }
        (!payload).then_some(()).ok_or(-95)
    })?
}

fn nonce() -> u64 {
    let (cached, mut bytes) = (NONCE.load(Ordering::Acquire), [0u8; 8]);
    return_if!(cached != 0, cached);
    let _ = linux::getrandom(&mut bytes);
    let fresh = u64::from_ne_bytes(bytes) | 1;
    let prev = NONCE.compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire);
    prev.err().unwrap_or(fresh)
}

fn pwrite_all(fd: i32, mut data: &[u8], mut off: usize) -> Result<(), i32> {
    while !data.is_empty() {
        match linux::pwrite(fd, data, off) {
            -4 => {}
            written @ 1.. => {
                (data, off) = (
                    data.get(written as usize..).ok_or(-5)?,
                    off + written as usize,
                )
            }
            err => return Err(if err == 0 { -5 } else { err as i32 }),
        }
    }
    Ok(())
}

// Write header + payload into a fresh memfd and seal against all mutations.
fn seal_blob(fd: i32, tag: i32, name: &[u8], payload: &[u8]) -> Result<i32, i32> {
    let mut hdr = [0u8; HDR];
    hdr[..8].copy_from_slice(&nonce().to_ne_bytes());
    hdr[8..12].copy_from_slice(&tag.to_ne_bytes());
    for (dst, &byte) in hdr[12..51].iter_mut().zip(name) {
        *dst = byte;
    }
    pwrite_all(fd, &hdr, 0)?;
    pwrite_all(fd, payload, HDR)?;
    // F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE.
    let rc = linux::fcntl(fd, abi::F_ADD_SEALS as usize, 0x0F);
    (rc >= 0).then_some(fd).ok_or(rc as i32)
}

// Pin fd via F_DUPFD_CLOEXEC, verify seals before stat(), verify process nonce, and map read-only.
fn sealed(fd: i32, prog: bool, run: impl FnOnce(i32, &CStr, &[u8]) -> Result<i32, i32>) -> i32 {
    linux::with_sealed_map(fd, HDR + (1 << 20) * 8, |blob| {
        let bad = blob.len() <= HDR || !blob.len().is_multiple_of(8) || blob[51] != 0;
        return_if!(bad || blob[..8] != nonce().to_ne_bytes(), Err(-38));
        let tag = i32::from_ne_bytes([blob[8], blob[9], blob[10], blob[11]]);
        return_if!((tag == PROGRAM) != prog, Err(-38));
        let name = CStr::from_bytes_until_nul(&blob[12..52]).map_err(|_| -38)?;
        verify_iter(&blob[HDR..])?;
        run(tag, name, &blob[HDR..])
    })
    .flatten()
    .unwrap_or_else(|err| err)
}

// Validate a private copy of caller bytecode, seal into fd, and publish to runtime.
pub fn load(fd: i32, btf: u32, code: u64, count: u32, name: &CStr) -> i32 {
    return_if!(btf != ITER_TASK, -38);
    return_if!(count == 0 || count > 1 << 20, -22);
    linux::with_anon(count as usize * 8, |bytes| {
        return_if!(copy_into(bytes, code as usize) != 0, Err(-14));
        verify_iter(bytes)?;
        StandaloneProg::prepare(fd, name, bytes, &Iter)?;
        seal_blob(fd, PROGRAM, name.to_bytes(), bytes)?;
        Ok(publish_program(fd, bytes, name.to_bytes(), 26, &[]))
    })
    .flatten()
    .unwrap_or_else(|err| err)
}

// Parse `/proc/<pid>/stat` comm (handling embedded spaces/parens) and kernel state bits.
fn stat(data: &[u8]) -> Option<(&[u8], u32)> {
    let (comm, tail) = maps::proc_stat(data)?;
    let state = tail.get(1)?;
    let pos = b"SDTtXZPI".iter().position(|code| code == state);
    let bits = pos.map_or(0, |idx| [1, 2, 0x104, 8, 0x80, 0x80, 0x40, 0x402][idx]);
    Some((comm, bits))
}

// Skip long records, including continuations that resemble field names.
fn scan_fields<const N: usize>(
    read: impl FnMut(&mut [u8]) -> usize,
    keys: [&[u8]; N],
) -> [Option<u64>; N] {
    let (mut start, mut out) = (true, [None; N]);
    let parse = |raw: &[u8]| maps::number(raw.trim_ascii(), 10).unwrap_or(0);
    maps::lines::<1024>(read, |chunk| {
        let line = chunk.strip_suffix(b"\n");
        let ok = core::mem::replace(&mut start, line.is_some());
        let text = some_or_return!(line.filter(|slice| ok && slice.len() <= 80), false);
        for (slot, key) in out.iter_mut().zip(keys) {
            *slot = slot.or_else(|| text.strip_prefix(key).map(parse));
        }
        out.iter().all(Option::is_some)
    });
    out
}

// Populate the synthetic `TaskStruct` fields readable by `iter/task` programs.
fn snapshot(pid: i32, tid: i32) -> Option<TaskStruct> {
    let (mut buf, mut task) = ([0; 512], TaskStruct::default());
    let (comm, __state) = stat(maps::proc_read(pid, tid, c"stat", &mut buf))?;
    (task.pid, task.tgid, task.__state) = (tid as u32, pid as u32, __state);
    let comm_len = comm.len().min(15);
    task.comm[..comm_len].copy_from_slice(&comm[..comm_len]);
    let keys: [&[u8]; 2] = [b"voluntary_ctxt_switches:", b"nonvoluntary_ctxt_switches:"];
    let file = maps::proc_file(pid, tid, c"status");
    let [nvcsw, nivcsw] = scan_fields(|dst| file.as_ref().map_or(0, |fd| fd.read(dst)), keys);
    (task.nvcsw, task.nivcsw) = (nvcsw.unwrap_or(0), nivcsw.unwrap_or(0));
    let word = maps::proc_read(pid, tid, c"schedstat", &mut buf);
    task.se.sum_exec_runtime = maps::number(word.split(|&ch| ch == b' ').next()?, 10).unwrap_or(0);
    Some(task)
}

// Resolve a pidfd to its target PID and verify the underlying task is still alive.
fn pidfd(fd: u32) -> Result<i32, i32> {
    let fd = i32::try_from(fd).map_err(|_| -9)?;
    let (mut num, mut path) = (core::fmt::NumBuffer::new(), [0; 32]);
    let fd_bytes = fd.format_into(&mut num).as_bytes();
    maps::join(&mut path, &[b"/proc/self/fdinfo/", fd_bytes]).ok_or(-9)?;
    let fdinfo = CStr::from_bytes_until_nul(&path).map_err(|_| -9)?;
    let file = linux::OwnedFd::open(fdinfo, 0).ok_or(-9)?;
    let raw_pid = scan_fields(|dst| file.read(dst), [b"Pid:"])[0].ok_or(-22)?;
    return_if!(raw_pid == 0 || raw_pid > i32::MAX as u64, Err(-3));
    // Retry EINTR once. ENOSYS is reserved for forwarding unsupported links.
    let probe = |call: fn(i32) -> isize| {
        let mut ret = call(fd);
        if ret == -4 {
            ret = call(fd);
        }
        return_if!(ret == -38, -95);
        ret as i32
    };
    // pidfd_send_signal(fd, 0) checks the original task even if fdinfo shows its old PID.
    let sig_rc = probe(|raw_fd| linux::pidfd_send_signal(raw_fd, 0));
    return_if!(!matches!(sig_rc, 0 | -1), Err(sig_rc));
    // An unreaped zombie still accepts signal 0, and its pidfd is readable.
    let poll_rc = probe(|raw_fd| linux::ppoll(raw_fd, abi::POLLIN as i16));
    let err = if poll_rc >= 0 { -3 } else { poll_rc };
    (poll_rc == 0).then_some(raw_pid as i32).ok_or(err)
}

// Decode `bpf_iter_link_info.task` (`tid`, `pid`, or `pidfd`) from caller memory.
fn selector(ptr: u64, len: u32) -> Result<i32, i32> {
    return_if!(ptr == 0 && len != 0, Err(-14));
    return_if!((ptr != 0 && len == 0) || !len.is_multiple_of(4), Err(-22));
    let mut info = [[0u8; 4]; 4];
    let dst = info.as_flattened_mut().get_mut(..len as usize).ok_or(-14)?;
    return_if!(copy_into(dst, ptr as usize) != 0, Err(-14));
    let [tid, pid, pfd, pad] = info.map(u32::from_ne_bytes);
    let multi = u8::from(tid != 0) + u8::from(pid != 0) + u8::from(pfd != 0) > 1;
    return_if!(
        pad != 0 || multi || tid.max(pid) > i32::MAX as u32,
        Err(-22)
    );
    return_if!(pfd != 0, pidfd(pfd));
    Ok(pid as i32 - tid as i32)
}

// Seal a link memfd binding a validated iterator program to a task/process selector.
pub fn link(fd: i32, prog: i32, ptr: u64, len: u32) -> i32 {
    let target = status!(selector(ptr, len));
    let save = |_, name: &CStr, code: &[u8]| seal_blob(fd, target, name.to_bytes(), code);
    sealed(prog, true, save)
}

// Positive targets select a thread group, negative targets a single TID.
// With no target, prefer registered processes, otherwise the caller's effective UID.
fn visit(target: i32, run: &mut impl FnMut(i32, i32)) {
    let mut group = |pid| maps::proc_ids(pid, |tid| run(pid, tid));
    return_if!(target > 0, group(target));
    return_if!(target < 0, {
        let file = some_or_return!(maps::proc_file(-target, 0, c"status"));
        let tgid = scan_fields(|dst| file.read(dst), [b"Tgid:"])[0].unwrap_or(0);
        return_if!(tgid > 0, run(tgid as i32, -target));
    });
    let scan_slots = |slots: &[AtomicI32]| live_pids(slots).inspect(|&pid| group(pid)).count() > 0;
    return_if!(with_pid_slots(false, scan_slots) == Some(true));
    let euid = linux::euid();
    maps::proc_ids(0, |pid| maps::same_uid(pid, euid).then(|| group(pid)));
}

// Execute a sealed link against selected tasks and return a readable anonymous memfd.
pub fn create(fd: i32, flags: u32) -> i32 {
    sealed(fd, false, |target, name, code| {
        return_if!(flags != 0, Err(-22));
        let prog = StandaloneProg::prepare(fd, name, code, &Iter)?;
        linux::with_anon(CAP + 8 + PT_REGS_BYTES, |out| {
            let session = SESSION.fetch_add(1, Ordering::Relaxed) + 1;
            let (mut seq_num, mut used, mut rc) = (0, 0, 0);
            let mut run = |pid, tid| {
                return_if!(rc < 0);
                let mut task = (tid > 0).then(|| snapshot(pid, tid)).flatten();
                return_if!(tid > 0 && task.is_none());
                let task_addr = task.as_mut().map_or(0u64, |item| from_mut(item) as u64);
                let mut slot = (out as &mut [u8], &mut used, [task_addr, tid as u64]);
                #[allow(unsafe_code)]
                let ran = with_iter_buf(&mut slot, |token| {
                    let mut meta = [token, session, seq_num];
                    let mut ctx = [from_mut(&mut meta) as u64, task_addr];
                    // SAFETY: `prog` passed `verify_iter`; `meta`/`task`/`ctx` stay live in `exec`.
                    unsafe { prog.exec(&mut ctx) }
                });
                (rc, seq_num) = (ran.unwrap_or(-ENOSPC as i32), seq_num + 1);
            };
            visit(target, &mut run);
            run(0, 0); // EOF, including empty selections.
            return_if!(rc < 0, Err(rc));
            let file = linux::memfd_create(c"iter/task", abi::MFD_CLOEXEC as usize)?;
            // Fresh anonymous descriptor starts at offset zero; pwrite leaves it there.
            pwrite_all(file.as_raw(), out.get(..used).ok_or(-ENOSPC as i32)?, 0)?;
            Ok(file.into_raw())
        })?
    })
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    extern crate std;
    use super::*;
    use alloc::{vec, vec::Vec};
    const PID: i16 = offset_of!(TaskStruct, pid) as i16;
    const REGS_OFF: [i16; 2] = [[128, 152], [256, 248]][IS_ARM64];
    fn ins(op: u8, regs: u8, off: i16, imm: i32) -> u64 {
        op as u64 | (regs as u64) << 8 | (off as u16 as u64) << 16 | (imm as u64) << 32
    }
    fn encode(words: &[u64]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_ne_bytes()).collect()
    }
    fn chk(words: &[u64]) -> bool {
        verify_iter(&encode(words)).is_ok()
    }

    #[test]
    fn proc_records() {
        assert_eq!(stat(b"12 (a ) b) T 1"), Some((&b"a ) b"[..], 0x104)));
        assert_eq!(stat(b"12 (x)"), None);
        for (ch, bits) in [(b'P', 64), (b'I', 0x402), (b'Z', 128), (b'?', 0)] {
            assert_eq!(stat(&[b'(', b')', b' ', ch]).expect("stat").1, bits);
        }
        let mut calls = 0;
        let read = |buf: &mut [u8]| {
            calls += 1;
            if calls <= 4 {
                buf.fill(b'x');
                return buf.len();
            }
            let bytes: &[u8] = match calls {
                5 => b"Pid: 1\nPid:\t12",
                6 => b"3\nPid: 8",
                _ => b"",
            };
            buf[..bytes.len()].copy_from_slice(bytes);
            bytes.len()
        };
        assert_eq!(scan_fields(read, [b"Pid:"]), [Some(123)]);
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
        let code = |pid: i16| {
            let mut prog = vec![
                ins(0x79, 0x16, 8, 0),
                ins(0x79, 0x17, 0, 0),
                ins(0x79, 0x78, 0, 0),
                ins(0x15, 6, 3, 0),
                ins(0x61, 0x69, pid, 0),
                ins(0x63, 0x9a, -16, 0),
                ins(0xb7, 0, 0, 0),
                ins(0x95, 0, 0, 0),
            ];
            prog[3] = ins(0x15, 6, prog.len() as i16 - 6, 0);
            prog
        };
        for op in [0x06, 0x0d, 0x86, 0x96, 0xe5, 0xf6] {
            assert!(!chk(&[ins(op, 0, 0, 0), ins(0x95, 0, 0, 0)]));
        }
        let mut prog = code(PID);
        prog.insert(4, ins(0xbf, 0x66, 0, 0));
        assert!(chk(&prog));
        prog[4] = ins(0xbf, 0x66, 32, 0);
        assert!(!chk(&prog));
        let mut prog = code(PID);
        assert!(chk(&prog) && chk(&code(offset_of!(TaskStruct, comm) as i16 + 12)));
        assert!(!chk(&code(offset_of!(TaskStruct, comm) as i16 + 13)) && !chk(&code(PID + 1)));
        prog[4] = ins(0x79, 0x69, offset_of!(TaskStruct, group_leader) as i16, 0);
        assert!(!chk(&prog));
        prog[5] = ins(0x61, 0x99, 4, 0);
        assert!(!chk(&prog) && !chk(&code(254)));
        assert!(!chk(&[ins(0x79, 0x16, 8, 0), ins(0x61, 0x60, 4, 0)]));
        // `bpf_task_pt_regs` (#175): null check, bounds, no store, and safe tag join.
        let pt = |tail: &[u64]| {
            let head = [ins(0x79, 0x11, 8, 0), ins(0x85, 0, 0, 175)];
            chk(&[head.as_slice(), tail, &[ins(0x95, 0, 0, 0)]].concat())
        };
        let (max_ok, oob) = ((PT_REGS_BYTES - 8) as i16, PT_REGS_BYTES as i16);
        assert!(pt(&[ins(0x15, 0, 1, 0), ins(0x79, 0x06, max_ok, 0)]));
        assert!(!pt(&[ins(0x79, 0x06, REGS_OFF[0], 0)]));
        assert!(!pt(&[ins(0x15, 0, 1, 0), ins(0x79, 0x06, oob, 0)]));
        assert!(!pt(&[ins(0x15, 0, 1, 0), ins(0x7b, 0x60, 0, 0)]));
        let mut join = vec![ins(0x79, 0x16, 8, 0), ins(0x15, 6, 5, 0)];
        join.extend([ins(0xbf, 0x61, 0, 0), ins(0x85, 0, 0, 175)]);
        join.extend([ins(0x15, 0, 1, 0), ins(0xbf, 0x06, 0, 0)]);
        join.extend([ins(0x79, 0x67, 0, 0), ins(0x95, 0, 0, 0)]);
        assert!(!chk(&join));
    }

    #[test]
    fn iter_helpers_require_the_active_record() {
        let write_seq = |seq_addr, data, len| seq_write(seq_addr, data, len, 0, 0);
        let mut task = TaskStruct::default();
        let mut buf = [0x55u8; 8];
        let (dst, task_addr) = (buf.as_mut_ptr() as u64, from_mut(&mut task) as u64);
        let stack = |addr, len, flags| get_task_stack(addr, dst, len, flags, 0) as i64;
        assert_eq!(write_seq(1, 0, 0) as i64, -EOPNOTSUPP);
        assert_eq!(task_pt_regs(task_addr, 0, 0, 0, 0), 0);
        assert_eq!(stack(task_addr, 8, BPF_F_USER_STACK), -EOPNOTSUPP);
        let mut used = 0;
        let mut slot = (&mut buf[..], &mut used, [task_addr, linux::pid() as u64]);
        let ran = with_iter_buf(&mut slot, |seq_addr| {
            let data = b"abc".as_ptr() as u64;
            assert_eq!(write_seq(1, data, 3) as i64, -EINVAL);
            assert_eq!(write_seq(seq_addr, 0, 0), 0);
            assert_eq!(write_seq(seq_addr, 1, 3) as i64, -EFAULT);
            assert_eq!(seq_printf(seq_addr, 1, 4, 0, 0) as i64, -EFAULT);
            assert_eq!(write_seq(seq_addr, data, 3), 0);
            assert_eq!(write_seq(seq_addr, data, CAP as u64) as i64, -EOVERFLOW);
            assert_eq!(copy_task(dst, 8, 1, task_addr + 1, 0) as i64, -EINVAL);
            assert_eq!(copy_task(dst, 8, 1, task_addr, 1) as i64, -EINVAL);
            assert_eq!(stack(task_addr, 8, 0), -EOPNOTSUPP);
            assert_eq!(stack(task_addr, 0, BPF_F_USER_STACK), 0);
            assert_eq!(stack(task_addr, 4, BPF_F_USER_STACK), -EINVAL);
            assert_eq!(stack(task_addr, 8, BPF_F_USER_STACK | 0x200), -EINVAL);
            assert_eq!(task_pt_regs(task_addr + 1, 0, 0, 0, 0), 0);
            let before = bpftime_runtime::host_errno();
            assert_eq!(copy_task(dst, 8, 1, task_addr, 0) as i64, -EFAULT);
            assert_eq!(bpftime_runtime::host_errno(), before);
        });
        assert!(ran.is_some() && used == 3 && buf == [0; 8]);
    }

    #[test]
    fn offcpu_iter_samples_blocked_task_stack_and_pt_regs() {
        let tid_slot = AtomicI32::new(0);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                tid_slot.store(linux::tid(), Ordering::Release);
                std::thread::park();
            });
            let vals = (0..500).find_map(|_| {
                std::thread::sleep(std::time::Duration::from_millis(2));
                let tid = tid_slot.load(Ordering::Acquire);
                (tid > 0).then(|| task_syscall(tid)).flatten()
            });
            let (worker_tid, vals) = (tid_slot.load(Ordering::Acquire), vals.expect("sample"));
            // End-to-end `iter/task`: #175 direct IP + #113 SP + #141 leaf PC/zero-fill + #127.
            let mut prog = vec![ins(0x79, 0x16, 8, 0), ins(0x79, 0x17, 0, 0)];
            prog.extend([ins(0x79, 0x77, 0, 0), ins(0x15, 6, 24, 0)]);
            prog.extend([ins(0xbf, 0x61, 0, 0), ins(0x85, 0, 0, 175)]);
            prog.extend([ins(0x15, 0, 21, 0), ins(0x79, 0x01, REGS_OFF[0], 0)]);
            prog.extend([ins(0x7b, 0x1a, -32, 0), ins(0xbf, 0x03, 0, 0)]);
            prog.push(ins(0x07, 3, 0, REGS_OFF[1] as i32));
            let call_fp = |dst: &mut Vec<u64>, reg, off, len, id| {
                dst.extend([ins(0xbf, 0xa0 | reg, 0, 0), ins(0x07, reg, 0, off)]);
                dst.extend([ins(0xb7, reg + 1, 0, len), ins(0x85, 0, 0, id)]);
            };
            call_fp(&mut prog, 1, -24, 8, 113);
            prog.extend([ins(0x7a, 10, -8, -1), ins(0xbf, 0x61, 0, 0)]);
            prog.push(ins(0xb7, 4, 0, BPF_F_USER_STACK as i32));
            call_fp(&mut prog, 2, -16, 16, 141);
            prog.extend([ins(0x55, 0, 5, 8), ins(0xbf, 0x71, 0, 0)]);
            call_fp(&mut prog, 2, -32, 32, 127);
            prog.extend([ins(0xb7, 0, 0, 0), ins(0x95, 0, 0, 0)]);
            let flags = (abi::MFD_CLOEXEC | 2) as usize;
            let fd = linux::memfd_create(c"offcpu", flags).expect("memfd");
            seal_blob(fd.as_raw(), -worker_tid, b"offcpu", &encode(&prog)).expect("seal");
            let (stream_fd, mut raw) = (create(fd.as_raw(), 0), [0u8; 32]);
            worker.thread().unpark();
            assert_eq!(linux::read(stream_fd, &mut raw), 32);
            linux::close(stream_fd);
            let want = [vals[8], vals[7], vals[8], 0].map(u64::to_ne_bytes);
            assert_eq!(raw.as_chunks::<8>().0, want);
        });
    }
}
