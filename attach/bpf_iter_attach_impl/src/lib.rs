// SPDX-License-Identifier: MIT
//! On-demand `SEC("iter/task")` backend (Linux `x86_64` / `aarch64` only).
//!
//! Decision: store immutable `bpf_iter` program and link metadata inside
//! kernel-sealed memfds instead of a 24 MiB userspace descriptor registry,
//! eliminating close/dup reuse races (fixes #1890, #1817).
//!
//! Design invariants:
//! - Single source file with zero macOS stub and zero locks.
//! - Crate inherits workspace `unsafe_code = "deny"`; every unsafe syscall and
//!   runtime VM FFI call is confined to the private `mod raw` below.
//! - Every public function exposed by `mod raw` enforces safety preconditions
//!   before crossing FFI (verification before execution, seal checks before
//!   `stat`/`mmap`).
#![no_std]

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod imp {
    use bpftime_attach_common::linux::{self, MappedRegion, OwnedFd};
    use bpftime_perf_event::os::{copy, ids, number, proc_file, read, same_uid};
    use bpftime_runtime::{
        bpftime_publish_prog, btf::ITER_TASK, iter_exec, iter_prepare, iter_release, pid_slots,
        return_if, some_or_return, ProgState, Seq, TaskStruct, CAP,
    };
    use core::{
        ffi::CStr,
        mem::offset_of,
        ptr::null_mut,
        sync::atomic::{AtomicU64, Ordering::*},
    };

    const PROGRAM: i32 = i32::MIN;
    // Sealed memfd header: [0..8] process nonce, [8..12] selector target,
    // [12..52] NUL-terminated program name, [52..56] 8-byte alignment pad.
    const HDR: usize = 56;
    const MAX_BLOB: usize = HDR + (1 << 20) * 8;
    // F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE.
    const SEALS: isize = 0x0F;
    const CTX: u64 = 1;
    const META: u64 = 2;
    const MAYBE_TASK: u64 = 4;
    const TASK: u64 = 12;
    const REACH: u64 = 1 << 63;

    static SESSION: AtomicU64 = AtomicU64::new(0);
    static NONCE: AtomicU64 = AtomicU64::new(0);

    // Narrow private boundary for bpf_iter-specific Linux syscalls and runtime VM FFI.
    #[allow(unsafe_code)]
    mod raw {
        use super::*;
        use bpftime_attach_common::linux;
        use core::{ptr::null, slice};

        // Marker for plain scalar types safe to initialize from zeroed anonymous pages.
        pub trait Zeroable {}
        impl Zeroable for u8 {}
        impl Zeroable for u64 {}

        pub fn rand_u64() -> u64 {
            let mut b = [0u8; 8];
            let _ = unsafe { linux!(318, 278, b.as_mut_ptr(), 8, 0, 0, 0, 0) };
            u64::from_ne_bytes(b) | 1
        }
        pub fn uid() -> u32 {
            unsafe { linux!(102, 174, 0, 0, 0, 0, 0, 0) as u32 }
        }
        pub fn pwrite_all(fd: i32, mut data: &[u8], mut off: usize) -> Result<(), i32> {
            while !data.is_empty() {
                match unsafe { linux!(18, 68, fd, data.as_ptr(), data.len(), off, 0, 0) } {
                    -4 => {}
                    n @ 1.. => (data, off) = (&data[n as usize..], off + n as usize),
                    n => return Err(if n == 0 { -5 } else { n as i32 }),
                }
            }
            Ok(())
        }
        // Write header + bytecode into a fresh memfd and seal against all mutations.
        pub fn write_sealed(fd: i32, hdr: &[u8], code: &[u8]) -> Result<(), i32> {
            pwrite_all(fd, hdr, 0)?;
            pwrite_all(fd, code, hdr.len())?;
            let rc = unsafe { linux!(72, 25, fd, 1033, SEALS, 0, 0, 0) };
            (rc >= 0).then_some(()).ok_or(rc as i32)
        }
        // Create an anonymous readable memfd containing the completed iterator output.
        pub fn finish_output(out: &[u8]) -> Result<i32, i32> {
            let d = unsafe { linux!(319, 279, c"iter/task".as_ptr(), 1, 0, 0, 0, 0) } as i32;
            let file = unsafe { OwnedFd::from_raw(d) }.ok_or(d)?;
            // Fresh anonymous descriptor starts at offset zero; pwrite leaves it there.
            pwrite_all(file.as_raw(), out, 0)?;
            Ok(file.into_raw())
        }
        pub fn pidfd_alive(fd: i32) -> Result<(), i32> {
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
            let r = probe(|f| unsafe { linux!(424, 424, f, 0, 0, 0, 0, 0) });
            return_if!(!matches!(r, 0 | -1), Err(r));
            // An unreaped zombie still accepts signal 0, and its pidfd is readable.
            let r = probe(|f| {
                let mut p = [f, 1]; // struct pollfd { fd, events: POLLIN, revents: 0 }
                unsafe { linux!(271, 73, &raw mut p, 1, [0i64; 2].as_ptr(), 0, 0, 0) }
            });
            return_if!(r != 0, Err(if r < 0 { r } else { -3 }));
            Ok(())
        }
        // Pin fd via F_DUPFD_CLOEXEC, verify seals before stat(), and map read-only.
        pub fn with_sealed<T>(fd: i32, f: impl FnOnce(&[u8]) -> T) -> Result<T, i32> {
            let d = unsafe { linux!(72, 25, fd, 1030, 0, 0, 0, 0) } as i32;
            let pin = unsafe { OwnedFd::from_raw(d) }.ok_or(-38)?;
            // Check shrink/grow/write seals before stat so read-only mmap cannot SIGBUS or alias.
            let s = unsafe { linux!(72, 25, pin.as_raw(), 1034, 0, 0, 0, 0) };
            return_if!(s < 0 || (s & SEALS) != SEALS, Err(-38));
            let n = usize::try_from(linux::stat(pin.as_raw(), c"").ok_or(-38)?[6]).ok();
            let len = n
                .filter(|&n| n > HDR && n <= MAX_BLOB && n.is_multiple_of(8))
                .ok_or(-38)?;
            let mem = unsafe { MappedRegion::map(0, len, 1, 2, pin.as_raw()) }.ok_or(-12)?;
            Ok(f(unsafe { slice::from_raw_parts(mem.as_ptr(), len) }))
        }
        pub fn with_buf<T: Zeroable, R>(n: usize, f: impl FnOnce(&mut [T]) -> R) -> Result<R, i32> {
            let bytes = n.checked_mul(size_of::<T>()).ok_or(-12)?;
            let mem = MappedRegion::writable(bytes)?;
            // SAFETY: anonymous mmap is page-aligned, zero-filled, and exclusively owned here.
            Ok(f(unsafe {
                slice::from_raw_parts_mut(mem.as_ptr().cast(), n)
            }))
        }
        pub fn publish(fd: i32, code: &[u8], name: &CStr) -> i32 {
            unsafe {
                bpftime_publish_prog(
                    fd,
                    code.as_ptr(),
                    code.len() / 8,
                    name.as_ptr(),
                    26,
                    null(),
                    0,
                )
            }
        }
        pub fn visit_clients(mut f: impl FnMut(i32)) -> bool {
            let Some(slots) = (unsafe { pid_slots(false) }) else {
                return false;
            };
            let mut seen = false;
            for pid in slots.iter().map(|s| s.load(Acquire)).filter(|&p| p > 0) {
                seen = true;
                f(pid);
            }
            seen
        }
        pub struct Guard(*mut ProgState);
        impl Drop for Guard {
            fn drop(&mut self) {
                unsafe { iter_release(self.0) };
            }
        }
        impl Guard {
            // Verify direct loads before compiling so every Guard is provably safe to exec.
            pub fn prepare(fd: i32, name: &CStr, code: &[u8]) -> Result<Self, i32> {
                verify(code)?;
                unsafe { iter_prepare(fd, name, code) }.map(Self)
            }
            pub fn exec(
                &self,
                ids: (u64, u64),
                out: &mut [u8],
                used: &mut usize,
                tid: i32,
                task: Option<&mut TaskStruct>,
            ) -> i32 {
                return_if!(out.len() < CAP + 8 || *used > CAP, -22);
                #[repr(C)]
                struct Meta(*mut Seq, u64, u64);
                #[repr(C)]
                struct Context(*mut Meta, *mut u8);
                let tp = task.map_or(null_mut(), core::ptr::from_mut);
                let mut seq = Seq {
                    out: out.as_mut_ptr(),
                    used: *used,
                    task: tp,
                    tid,
                };
                let mut meta = Meta(&raw mut seq, ids.0, ids.1);
                let mut ctx = Context(&raw mut meta, tp.cast());
                let rc = unsafe { iter_exec(self.0, (&raw mut ctx).cast(), &raw mut seq) };
                *used = seq.used;
                rc
            }
        }
    }

    fn nonce() -> u64 {
        let v = NONCE.load(Acquire);
        return_if!(v != 0, v);
        let r = raw::rand_u64();
        NONCE
            .compare_exchange(0, r, AcqRel, Acquire)
            .err()
            .unwrap_or(r)
    }

    fn write_blob(fd: i32, target: i32, name: &[u8], code: &[u8]) -> Result<(), i32> {
        let (mut hdr, n) = ([0u8; HDR], name.len().min(39));
        hdr[..8].copy_from_slice(&nonce().to_ne_bytes());
        hdr[8..12].copy_from_slice(&target.to_ne_bytes());
        hdr[12..12 + n].copy_from_slice(&name[..n]);
        raw::write_sealed(fd, &hdr, code)
    }

    // Pin fd against close+reuse, verify kernel seals + process nonce, and dispatch blob.
    fn with_blob(
        fd: i32,
        want_prog: bool,
        f: impl FnOnce(i32, &CStr, &[u8]) -> Result<i32, i32>,
    ) -> Result<i32, i32> {
        return_if!(fd < 0, Err(-38));
        raw::with_sealed(fd, |blob| {
            return_if!(
                blob[..8] != nonce().to_ne_bytes() || blob[51] != 0,
                Err(-38)
            );
            let target = i32::from_ne_bytes([blob[8], blob[9], blob[10], blob[11]]);
            return_if!((target == PROGRAM) != want_prog, Err(-38));
            let name = CStr::from_bytes_until_nul(&blob[12..52]).map_err(|_| -38)?;
            f(target, name, &blob[HDR..])
        })?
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
        FIELDS.iter().any(|&(o, w)| start >= o && end <= o + w)
    }

    // Four bits per register. A forward join retains only facts common to both
    // paths, including whether the EOF null check dominates a task load.
    fn check_loads(code: &[u8], states: &mut [u64]) -> bool {
        let join = |dest: &mut u64, from| *dest = if *dest == 0 { from } else { *dest & from };
        let (mut regs, mut payload) = (REACH | (CTX << 4), false);
        for (pc, w) in code.as_chunks::<8>().0.iter().enumerate() {
            let state = some_or_return!(states.get_mut(pc), false);
            if core::mem::take(&mut payload) {
                return_if!(*state != 0 || w[0] != 0, false);
                continue;
            }
            if regs != 0 {
                join(state, regs);
            }
            (regs, payload) = (*state, w[0] == 0x18);
            if regs == 0 {
                continue;
            }
            let (op, d, s) = (w[0], (w[1] & 15) * 4, (w[1] >> 4) * 4);
            return_if!(d > 40 || s > 40, false);
            let (off, src, mut res) = (i16::from_le_bytes([w[2], w[3]]), (regs >> s) & 15, 0);
            let width = [4, 2, 1, 8][(op as usize >> 3) & 3];
            let mem_ok = matches!(op & 0xe0, 0x60 | 0x80);
            match op & 7 {
                1 if s == 40 => return_if!(!mem_ok || off < -512 || off > -width, false),
                1 => {
                    let end = i32::from(off) + i32::from(width);
                    return_if!(!mem_ok || off < 0, false);
                    res = match (src, width, off) {
                        (CTX, 8, 0) => META,
                        (CTX, 8, 8) => MAYBE_TASK,
                        (CTX, _, _) if end <= 16 => 0,
                        (META, _, _) if end <= 24 => 0,
                        (TASK, _, _) if populated(off as usize, end as usize) => 0,
                        _ => return false,
                    };
                }
                2 | 3 => {
                    let bad = d != 40 || off < -512 || off > -width || op & 0xe0 != 0x60;
                    return_if!(bad, false);
                    continue;
                }
                5 | 6 if op == 0x95 => {
                    regs = 0;
                    continue;
                }
                5 | 6 if op == 0x85 => {
                    return_if!(s != 0, false);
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
                    if (regs >> d) & 15 == MAYBE_TASK && w[4..] == [0; 4] {
                        regs |= u64::from(op == 0x15) * (TASK << d);
                        taken |= u64::from(op == 0x55) * (TASK << d);
                    }
                    join(branch, taken);
                    regs *= u64::from(op != 5);
                    continue;
                }
                _ if op == 0xbf && off == 0 => res = src,
                _ => {}
            }
            return_if!(d == 40, false);
            regs = (regs & !(15 << d)) | (res << d);
        }
        !payload
    }

    fn verify(code: &[u8]) -> Result<(), i32> {
        let ok = raw::with_buf::<u64, _>(code.len() / 8, |buf| check_loads(code, buf))?;
        ok.then_some(()).ok_or(-95)
    }

    // Copy caller-provided bytes through process_vm_readv so bad addresses fail with EFAULT.
    fn from_caller(src: u64, dst: &mut [u8]) -> Result<(), i32> {
        return_if!(dst.is_empty() || copy(linux::pid(), src, dst), Ok(()));
        Err(-14)
    }

    // Validate a private copy of caller bytecode, seal into fd, and publish to runtime.
    pub fn load(fd: i32, btf: u32, code: u64, count: u32, name: &CStr) -> i32 {
        let n = count as usize;
        (|| {
            return_if!(btf != ITER_TASK, Err(-38));
            return_if!(n == 0 || n > 1 << 20, Err(-22));
            raw::with_buf::<u8, _>(n * 8, |bytes| {
                from_caller(code, bytes)?;
                let _prog = raw::Guard::prepare(fd, name, bytes)?;
                write_blob(fd, PROGRAM, name.to_bytes(), bytes)?;
                Ok(raw::publish(fd, bytes, name))
            })?
        })()
        .unwrap_or_else(|e| e)
    }

    // Parse `/proc/<pid>/stat` comm (handling embedded spaces/parens) and kernel state bits.
    fn stat(data: &[u8]) -> Option<(&[u8], u32)> {
        let (l, r) = (
            data.iter().position(|&b| b == b'(')?,
            data.iter().rposition(|&b| b == b')')?,
        );
        let ch = *data.get(r + 2)?;
        let idx = b"SDTtXZPI".iter().position(|&c| c == ch);
        Some((
            data.get(l + 1..r)?,
            idx.map_or(0, |i| [1, 2, 0x104, 8, 0x80, 0x80, 0x40, 0x402][i]),
        ))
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
        if let Some(file) = file {
            scan(|b| file.read(b), visit);
        }
    }

    // Populate the synthetic `TaskStruct` fields readable by `iter/task` programs.
    fn snapshot(pid: i32, tid: i32) -> Option<TaskStruct> {
        let mut buf = [0; 512];
        let (comm, __state) = stat(read(pid, tid, c"stat", &mut buf))?;
        let mut task = TaskStruct {
            pid: tid as u32,
            tgid: pid as u32,
            __state,
            ..Default::default()
        };
        let n = comm.len().min(15);
        task.comm[..n].copy_from_slice(&comm[..n]);
        fields(proc_file(pid, tid, c"status"), |line| {
            task.nvcsw = field(line, b"voluntary_ctxt_switches:").unwrap_or(task.nvcsw);
            task.nivcsw = field(line, b"nonvoluntary_ctxt_switches:").unwrap_or(task.nivcsw);
            false
        });
        let sched = read(pid, tid, c"schedstat", &mut buf)
            .split(|&b| b == b' ')
            .next();
        task.se.sum_exec_runtime = sched.and_then(|s| number(s, 10)).unwrap_or(0);
        Some(task)
    }

    // Resolve a pidfd to its target PID and verify the underlying task is still alive.
    fn pidfd(fd: u32) -> Result<i32, i32> {
        let fd = i32::try_from(fd).map_err(|_| -9)?;
        let mut num = core::fmt::NumBuffer::new();
        let mut path = *b"/proc/self/fdinfo/\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
        let d = fd.format_into(&mut num).as_bytes();
        path[18..18 + d.len()].copy_from_slice(d);
        let file =
            OwnedFd::open(CStr::from_bytes_until_nul(&path).map_err(|_| -9)?, 0).ok_or(-9)?;
        let mut res = Err(-22);
        fields(Some(file), |line| {
            return_if!(!line.starts_with(b"Pid:"), false);
            let v = field(line, b"Pid:").unwrap_or(0);
            res = i32::try_from(v).ok().filter(|&p| p > 0).ok_or(-3);
            true
        });
        let pid = res?;
        raw::pidfd_alive(fd)?;
        Ok(pid)
    }

    // Decode `bpf_iter_link_info.task` (`tid`, `pid`, or `pidfd`) from caller memory.
    fn selector(ptr: u64, len: u32) -> Result<i32, i32> {
        return_if!(ptr == 0 && len != 0, Err(-14));
        return_if!((ptr != 0 && len == 0) || !len.is_multiple_of(4), Err(-22));
        let mut info = [[0u8; 4]; 4];
        from_caller(
            ptr,
            info.as_flattened_mut().get_mut(..len as usize).ok_or(-14)?,
        )?;
        let [tid, pid, pidfd_val, pad] = info.map(u32::from_ne_bytes);
        let n = u8::from(tid != 0) + u8::from(pid != 0) + u8::from(pidfd_val != 0);
        return_if!(
            pad != 0 || n > 1 || tid.max(pid) > i32::MAX as u32,
            Err(-22)
        );
        if pidfd_val != 0 {
            pidfd(pidfd_val)
        } else {
            Ok(pid as i32 - tid as i32)
        }
    }

    // Seal a link memfd binding a validated iterator program to a task/process selector.
    pub fn link(fd: i32, prog: i32, ptr: u64, len: u32) -> i32 {
        selector(ptr, len)
            .and_then(|target| {
                with_blob(prog, true, |_, name, code| {
                    verify(code)?;
                    write_blob(fd, target, name.to_bytes(), code).map(|()| fd)
                })
            })
            .unwrap_or_else(|e| e)
    }

    // Positive targets select a thread group, negative targets a single TID.
    // With no target, prefer registered processes, otherwise the caller's UID.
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
        let u = raw::uid();
        ids(0, |pid| {
            if same_uid(pid, u) {
                group(pid)
            }
        });
    }

    // Execute a sealed link against selected tasks and return a readable anonymous memfd.
    pub fn create(fd: i32, flags: u32) -> i32 {
        with_blob(fd, false, |target, name, code| {
            return_if!(flags != 0, Err(-22));
            let prog = raw::Guard::prepare(fd, name, code)?;
            raw::with_buf::<u8, _>(CAP + 8, |out| {
                let (session, mut seq_num, mut used, mut rc) =
                    (SESSION.fetch_add(1, Relaxed) + 1, 0u64, 0usize, 0i32);
                let mut run = |pid, tid| {
                    return_if!(rc < 0);
                    let mut task = (tid > 0).then(|| snapshot(pid, tid)).flatten();
                    return_if!(tid > 0 && task.is_none());
                    rc = prog.exec((session, seq_num), out, &mut used, tid, task.as_mut());
                    seq_num += 1;
                };
                if target != 0 || !raw::visit_clients(|pid| ids(pid, |tid| run(pid, tid))) {
                    visit(target, &mut run);
                }
                run(0, 0); // EOF, including empty selections.
                return_if!(rc < 0, Err(rc));
                raw::finish_output(&out[..used])
            })?
        })
        .unwrap_or_else(|e| e)
    }

    #[cfg(test)]
    mod tests {
        extern crate alloc;
        use super::*;
        use alloc::{vec, vec::Vec};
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
                check_loads(&bytes, &mut vec![0; v.len()])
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
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use imp::{create, link, load};
