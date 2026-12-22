// SPDX-License-Identifier: MIT
use super::*;
use bpftime_attach_common::btf::{with_btf, Btf, VMLINUX};

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub size: usize,
    pub pid: usize,
    pub comm: usize,
    tgid: usize,
    state: usize,
    state_width: usize,
    vol: usize,
    invol: usize,
    runtime: usize,
}

impl Layout {
    pub const EMPTY: Self = Self {
        size: 0,
        pid: 0,
        tgid: 0,
        state: 0,
        state_width: 0,
        vol: 0,
        invol: 0,
        runtime: 0,
        comm: 0,
    };
    #[forbid(unsafe_code)]
    pub fn populated(&self, start: usize, end: usize) -> bool {
        end <= self.size
            && [
                (self.pid, 4),
                (self.tgid, 4),
                (self.comm, 16),
                (self.state, self.state_width),
                (self.vol, 8),
                (self.invol, 8),
                (self.runtime, 8),
            ]
            .into_iter()
            .any(|(off, width)| start >= off && end <= off + width)
    }
    pub unsafe fn resolve(id: u32) -> Result<Self, i32> {
        extern "C" {
            fn getenv(name: *const c_char) -> *const c_char;
        }
        if id == 0 {
            return Err(-38);
        }
        let path = getenv(c"BPFTIME_BTF_PATH".as_ptr());
        let path = if path.is_null() || *path == 0 {
            VMLINUX
        } else {
            CStr::from_ptr(path)
        };
        // Without a matching function ID leave other iterator kinds to the server.
        Self::resolve_path(path, id)
    }
    fn resolve_path(path: &CStr, id: u32) -> Result<Self, i32> {
        with_btf(path, |b| Self::from_btf(b, id)).unwrap_or(Err(-38))
    }
    #[forbid(unsafe_code)]
    fn from_btf(b: &Btf<'_>, id: u32) -> Result<Self, i32> {
        if b.function(c"bpf_iter_task") != Some(id as usize) {
            return Err(-38);
        }
        let task = b.structure(c"task_struct").ok_or(-95)?;
        Self::fields(b, task).ok_or(-95)
    }
    #[forbid(unsafe_code)]
    fn fields(b: &Btf<'_>, id: usize) -> Option<Self> {
        let size = b.size(id).filter(|&v| v <= 65536)?;
        let field = |base: usize, ty, name: &CStr, width: usize| {
            let (offset, member) = b.member(ty, name)?;
            let off = base.checked_add(offset)?;
            (b.size(member)? == width && off.checked_add(width)? <= size).then_some(off)
        };
        let (se, ty) = b.member(id, c"se")?;
        let (state, state_width) = field(0, id, c"__state", 4)
            .map(|o| (o, 4))
            .or_else(|| field(0, id, c"state", 8).map(|o| (o, 8)))?;
        Some(Self {
            size,
            pid: field(0, id, c"pid", 4)?,
            tgid: field(0, id, c"tgid", 4)?,
            comm: field(0, id, c"comm", 16)?,
            state,
            state_width,
            vol: field(0, id, c"nvcsw", 8)?,
            invol: field(0, id, c"nivcsw", 8)?,
            runtime: field(se, ty, c"sum_exec_runtime", 8)?,
        })
    }
    #[forbid(unsafe_code)]
    pub fn snapshot(&self, task: &mut [u8], pid: i32, tid: i32) -> bool {
        let mut buf = [0; 512];
        let Some((comm, state)) = stat(read(pid, tid, c"stat", &mut buf)) else {
            return false;
        };
        task.fill(0);
        // All offsets and widths were checked against the mapping in fields().
        let mut put = |off: usize, data: &[u8]| {
            if let Some(dst) = task.get_mut(off..off + data.len()) {
                dst.copy_from_slice(data)
            }
        };
        put(self.comm, comm.get(..15).unwrap_or(comm));
        put(self.pid, &tid.to_ne_bytes());
        put(self.tgid, &pid.to_ne_bytes());
        if self.state_width == 8 {
            put(self.state, &u64::from(state).to_ne_bytes());
        } else {
            put(self.state, &state.to_ne_bytes());
        }
        if let Some(file) = File::open(pid, tid, c"status") {
            fields(&file, |line| {
                if let Some(v) = field(line, b"voluntary_ctxt_switches:") {
                    put(self.vol, &v.to_ne_bytes())
                }
                if let Some(v) = field(line, b"nonvoluntary_ctxt_switches:") {
                    put(self.invol, &v.to_ne_bytes())
                }
            })
        }
        if let Some(v) = read(pid, tid, c"schedstat", &mut buf)
            .split(|&b| b == b' ')
            .next()
            .and_then(|s| number(s, 10))
        {
            put(self.runtime, &v.to_ne_bytes())
        }
        true
    }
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
// Keep only a prefix of the current line. Discard oversized lines in
// their entirety, never treating a continuation as the start of a key.
#[forbid(unsafe_code)]
fn fields(file: &File, visit: impl FnMut(&[u8])) {
    scan(|b| file.read(b), visit)
}
#[forbid(unsafe_code)]
fn scan(mut read: impl FnMut(&mut [u8]) -> usize, mut visit: impl FnMut(&[u8])) {
    let mut buf = [0; 1024];
    let mut line = [0; 80];
    let mut len = 0usize;
    loop {
        let n = read(&mut buf);
        if n == 0 {
            break;
        }
        for &b in buf.iter().take(n) {
            if b == b'\n' {
                if let Some(s) = line.get(..len) {
                    visit(s)
                }
                len = 0;
            } else if let Some(c) = line.get_mut(len) {
                *c = b;
                len += 1
            } else {
                len = line.len() + 1
            }
        }
    }
}
pub(super) fn pidfd(fd: u32) -> Result<i32, i32> {
    if fd > i32::MAX as u32 {
        return Err(-9);
    }
    let mut path = [0 as c_char; 64];
    extern "C" {
        fn snprintf(buf: *mut c_char, n: usize, fmt: *const c_char, ...) -> i32;
    }
    let len = path.len();
    unsafe {
        snprintf(path.as_mut_ptr(), len, c"/proc/self/fdinfo/%u".as_ptr(), fd);
    }
    let path = path.map(|c| c as u8);
    let file = File::open_path(CStr::from_bytes_until_nul(&path).map_err(|_| -9)?).ok_or(-9)?;
    let mut result = Err(-22);
    fields(&file, |line| {
        if line.starts_with(b"Pid:") {
            result = field(line, b"Pid:")
                .and_then(|v| i32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or(-3);
        }
    });
    result
}

// Positive targets select a thread group, negative targets a single TID.
// With no target, prefer registered processes, otherwise the caller's UID.
pub(super) unsafe fn visit(target: i32, run: &mut impl FnMut(i32, i32)) {
    if target < 0 {
        let tid = -target;
        if let Some(file) = File::open(tid, 0, c"status") {
            fields(&file, |line| {
                if let Some(pid) = field(line, b"Tgid:").filter(|&v| v > 0) {
                    run(pid as i32, tid)
                }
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
        let uid = raw(nr(102, 174), 0, 0, 0, 0, 0, 0) as u32;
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
        |line| seen += field(line, b"Pid:").unwrap(),
    );
    assert_eq!(seen, 123);
}

#[test]
fn missing_btf_leaves_iterator_dispatch_to_the_server() {
    assert!(matches!(Layout::resolve_path(c"/dev/null", 1), Err(-38)));
}
