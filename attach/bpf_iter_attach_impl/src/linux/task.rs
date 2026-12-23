// SPDX-License-Identifier: MIT
use super::*;
#[forbid(unsafe_code)]
pub(super) fn snapshot(pid: i32, tid: i32) -> Option<TaskStruct> {
    let mut buf = [0; 512];
    let (comm, state) = stat(read(pid, tid, c"stat", &mut buf))?;
    let mut task = TaskStruct {
        pid: tid as u32,
        tgid: pid as u32,
        __state: state,
        ..Default::default()
    };
    for (to, from) in task.comm.iter_mut().take(15).zip(comm) {
        *to = *from;
    }
    if let Some(file) = File::open(pid, tid, c"status") {
        fields(&file, |line| {
            if let Some(v) = field(line, b"voluntary_ctxt_switches:") {
                task.nvcsw = v;
            }
            if let Some(v) = field(line, b"nonvoluntary_ctxt_switches:") {
                task.nivcsw = v;
            }
            false
        })
    }
    task.se.sum_exec_runtime = read(pid, tid, c"schedstat", &mut buf)
        .split(|&b| b == b' ')
        .next()
        .and_then(|s| number(s, 10))
        .unwrap_or(0);
    Some(task)
}
#[forbid(unsafe_code)]
fn stat(data: &[u8]) -> Option<(&[u8], u32)> {
    let l = data.iter().position(|&b| b == b'(')?;
    let r = data.iter().rposition(|&b| b == b')')?;
    let state = match data.get(r + 2)? {
        b'S' => 1,
        b'D' => 2,
        b'T' => 0x104,
        b't' => 8,
        b'X' | b'Z' => 0x80,
        b'P' => 0x40,
        b'I' => 0x402,
        _ => 0,
    };
    Some((data.get(l + 1..r)?, state))
}
#[forbid(unsafe_code)]
fn field(line: &[u8], key: &[u8]) -> Option<u64> {
    number(line.strip_prefix(key)?.trim_ascii(), 10)
}
#[forbid(unsafe_code)]
fn fields(file: &File, visit: impl FnMut(&[u8]) -> bool) {
    scan(|b| file.read(b), visit)
}
// Skip long records, including continuations that resemble field names.
#[forbid(unsafe_code)]
fn scan(read: impl FnMut(&mut [u8]) -> usize, mut visit: impl FnMut(&[u8]) -> bool) {
    let mut start = true;
    bpftime_attach_common::lines::<1024>(read, |chunk| {
        let line = chunk.strip_suffix(b"\n");
        core::mem::replace(&mut start, line.is_some())
            && line.is_some_and(|s| s.len() <= 80 && visit(s))
    });
}
pub(super) fn pidfd(fd: u32) -> Result<i32, i32> {
    let fd = i32::try_from(fd).map_err(|_| -9)?;
    let mut path = [0u8; 64];
    extern "C" {
        fn snprintf(buf: *mut u8, n: usize, fmt: *const c_char, ...) -> i32;
    }
    let fmt = c"/proc/self/fdinfo/%d";
    unsafe { snprintf(path.as_mut_ptr(), path.len(), fmt.as_ptr(), fd) };
    let file = File::open_path(CStr::from_bytes_until_nul(&path).map_err(|_| -9)?).ok_or(-9)?;
    let mut result = Err(-22);
    fields(&file, |line| {
        if line.starts_with(b"Pid:") {
            result = field(line, b"Pid:")
                .and_then(|v| i32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or(-3);
            return true;
        }
        false
    });
    let pid = result?;
    // Retry EINTR once. ENOSYS is reserved for forwarding unsupported links.
    fn probe(mut call: impl FnMut() -> isize) -> i32 {
        let rc = match call() {
            -4 => call(),
            rc => rc,
        };
        if rc == -38 {
            -95
        } else {
            rc as i32
        }
    }
    // pidfd_send_signal(fd, 0, NULL, 0) checks the original task, even
    // when fdinfo still reports its old PID. EPERM alone doesn't imply exit.
    match probe(|| unsafe { linux!(424, 424, fd, 0, 0, 0, 0, 0) }) {
        0 | -1 => {}
        err => return Err(err),
    }
    // An unreaped zombie can still accept signal 0. Its pidfd is readable.
    #[repr(C)]
    struct PollFd(i32, i16, i16);
    let mut poll = PollFd(fd, 1, 0); // POLLIN
    let mut timeout = [0i64; 2];
    match probe(|| unsafe { linux!(271, 73, &raw mut poll, 1, timeout.as_mut_ptr(), 0, 0, 0) }) {
        0 => Ok(pid),
        err if err < 0 => Err(err),
        _ => Err(-3),
    }
}

// Positive targets select a thread group, negative targets a single TID.
// With no target, prefer registered processes, otherwise the caller's UID.
pub(super) unsafe fn visit(target: i32, run: &mut impl FnMut(i32, i32)) {
    if target < 0 {
        let tid = -target;
        if let Some(file) = File::open(tid, 0, c"status") {
            fields(&file, |line| {
                if let Some(pid) = field(line, b"Tgid:").filter(|&v| v > 0) {
                    run(pid as i32, tid);
                    return true;
                }
                false
            })
        }
        return;
    }
    let mut group = |pid| ids(pid, |tid| run(pid, tid));
    if target > 0 {
        return group(target);
    }

    let mut registered = false;
    if let Some(pids) = pid_slots(false) {
        for slot in pids {
            let pid = slot.load(Acquire);
            if pid > 0 {
                registered = true;
                group(pid)
            }
        }
    }
    if !registered {
        let uid = linux!(102, 174, 0, 0, 0, 0, 0, 0) as u32;
        ids(0, |pid| {
            if same_uid(pid, uid) {
                group(pid)
            }
        })
    }
}

#[test]
fn proc_records() {
    assert_eq!(stat(b"12 (a ) b) T 1"), Some((&b"a ) b"[..], 0x104)));
    assert_eq!(stat(b"12 (x)"), None);
    for (ch, bits) in [(b'P', 64), (b'I', 0x402), (b'Z', 128), (b'?', 0)] {
        assert_eq!(stat(&[b'(', b')', b' ', ch]).unwrap().1, bits);
    }
    let mut n = 0;
    let mut seen = 0;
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
