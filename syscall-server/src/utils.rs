// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::*;
use bpftime_runtime::{
    linux::OwnedFd,
    maps::{decimal as parse_decimal, synthetic_tracepoint, tracefs_hash, TRACEPOINT_BASE},
};
use core::fmt::NumBuffer;
use core::sync::atomic::{AtomicI32, Ordering::*};

fn sample<'a>(fd: &Fd, buf: &'a mut [u8]) -> Result<&'a [u8], i64> {
    let mut len = 0;
    while len < buf.len() {
        let n = fd.read(&mut buf[len..]).ok_or(-5i64)?;
        return_if!(n == 0, Ok(&buf[..len]));
        len += n;
    }
    Ok(buf)
}

fn number(bytes: &[u8]) -> Option<u32> {
    let trimmed = bytes.trim_ascii_start();
    let digits = trimmed.split(|byte| !byte.is_ascii_digit()).next()?;
    parse_decimal(digits)?.try_into().ok()
}
pub(super) fn decimal(n: u32, digits: &mut NumBuffer<u32>) -> &[u8] {
    n.format_into(digits).as_bytes()
}
fn read_number(path: &CStr, prefix: &[u8]) -> Result<u32, i64> {
    let mut buf = [0; 32];
    let data = sample(&open_cstr(path, 0, 0)?, &mut buf)?;
    data.strip_prefix(prefix).and_then(number).ok_or(-5)
}
// Keep dispatch and synthetic files on the first successful sysfs value.
pub(super) struct Pmu(&'static CStr, i32, AtomicI32);
impl Pmu {
    const fn new(p: &'static CStr, f: i32) -> Self {
        Self(p, f, AtomicI32::new(-1))
    }
    fn prefix(&self) -> &'static [u8] {
        if self.0.to_bytes().ends_with(b"/retprobe") {
            b"config:"
        } else {
            &b""[..]
        }
    }
    pub(super) fn read(&self) -> i32 {
        let Self(name, fallback, cached) = self;
        let current = cached.load(Relaxed);
        return_if!(current >= 0, current);
        #[cfg(all(test, not(native_tests)))]
        let name = &pmu_tests::fixture(name);
        let value = stat(AT_FDCWD as i32, name, 0).map_or(*fallback, |_| {
            read_number(name, self.prefix()).map_or_else(|e| e as i32, |v| v as i32)
        });
        return_if!(value < 0, value);
        let r = cached.compare_exchange(-1, value, Relaxed, Relaxed);
        r.err().unwrap_or(value)
    }
}
pub(super) static UPROBE: Pmu = Pmu::new(c"/sys/bus/event_source/devices/uprobe/type", 9);
pub(super) static URET: Pmu = Pmu::new(c"/sys/bus/event_source/devices/uprobe/format/retprobe", 0);
pub(super) static KPROBE: Pmu = Pmu::new(c"/sys/bus/event_source/devices/kprobe/type", 8);
pub(super) static KRET: Pmu = Pmu::new(c"/sys/bus/event_source/devices/kprobe/format/retprobe", 0);
const PMUS: [&Pmu; 4] = [&UPROBE, &URET, &KPROBE, &KRET];

const TRACE: &[u8] = b"/sys/kernel/tracing/";
const DEBUG: &[u8] = b"/sys/kernel/debug/tracing/";
const BASE: u32 = TRACEPOINT_BASE as u32;
pub(super) const BPF_ENTRY: u32 = BASE + 2 * (SYS_BPF as u32 + 1);

pub(super) fn tracepoint_id(id: u32) -> u32 {
    // Resolve tracefs once at open. Dispatch uses the same syscall id on
    // hosts with and without a readable tracing filesystem.
    return_if!(!(1..BASE).contains(&id), id);
    for p in [
        c"/sys/kernel/tracing/events/syscalls/sys_enter_bpf/id",
        c"/sys/kernel/debug/tracing/events/syscalls/sys_enter_bpf/id",
    ] {
        return_if!(read_number(p, b"") == Ok(id), BPF_ENTRY);
    }
    id
}
pub(super) fn content(path: &CStr, writable: bool, out: &mut [u8]) -> Option<usize> {
    let p = path.to_bytes();
    if let Some(rel) = p.strip_prefix(TRACE).or_else(|| p.strip_prefix(DEBUG)) {
        if matches!(rel, b"kprobe_events" | b"uprobe_events") {
            return (!writable && matches!(open_cstr(path, 0, 0), Err(-1 | -2 | -13))).then_some(0);
        }
        let event = rel.strip_prefix(b"events/")?.strip_suffix(b"/id")?;
        return_if!(read_number(path, b"").is_ok_and(|n| n != 0), None);
        let id = synthetic_tracepoint(event).unwrap_or_else(|| tracefs_hash(&[TRACE, rel])) as u32;
        return join(out, &[decimal(id, &mut NumBuffer::new()), b"\n"]);
    }
    let entry = PMUS.into_iter().find(|e| e.0 == path)?;
    let n = u32::try_from(entry.read()).ok()?;
    join(out, &[entry.prefix(), decimal(n, &mut NumBuffer::new())])
}

pub(super) fn writable(flags: i32) -> bool {
    flags & (O_WRONLY | O_RDWR | O_CREAT | O_TRUNC) != 0
}

pub(super) const PROC_FD: &[u8] = b"/proc/self/fd/";
pub(super) fn redirect_at(fd: i32, path: &CStr, write: bool, out: &mut Path) -> Option<()> {
    let name = path.to_bytes();
    let direct = name.starts_with(b"/") || fd == AT_FDCWD as i32;
    return_if!(direct, redirect(path, write, out));
    let (fd, mut link, mut full) = (u32::try_from(fd).ok()?, [0; 64], [0; 4096]);
    join(&mut link, &[PROC_FD, decimal(fd, &mut NumBuffer::new())])?;
    let n = usize::try_from(linux::readlink(cstr(&link)?, &mut full)).ok()?;
    let dir = CStr::from_bytes_with_nul(full.get(..=n)?).ok()?;
    let bad = n == 0 || stat(AT_FDCWD as i32, dir, 0).ok().map(kind) != Some(S_IFDIR as u32);
    return_if!(bad, None);
    let sep: &[u8] = if full[n - 1] == b'/' { b"" } else { b"/" };
    join(&mut full[n..], &[sep, name])?;
    redirect(cstr(&full)?, write, out)
}

const FALLBACK: &[u8] = b"ffffffff81000000 T _stext\nffffffff81000100 T _text\nffffffff81001000 T startup_64\nffffffff81200000 T copy_from_user_nofault\nffffffff81200100 T nmi_uaccess_okay\nffffffff81200200 T finish_task_switch\nffffffff81200300 T __schedule\nffffffff81200400 T sched_switch\nffffffff81200500 T __x64_sys_getpid\nffffffff81200600 T prctl_set_seccomp\nffffffff81200700 T x86_fsbase_write_task\nffffffff81200800 T tls_set\nffffffff82000000 T _etext\n";
fn hidden(data: &[u8]) -> bool {
    data.split(|&b| b == b'\n').all(|line| {
        let space = line.iter().position(|&b| b == b' ');
        space.is_none_or(|i| line[..i].iter().all(|&b| b == b'0'))
    })
}
fn rewrite(data: &mut [u8], next: &mut u64) {
    const FS: u64 = 0xffffffff81200700;
    for line in data.split_mut(|b| *b == b'\n') {
        let Some((field, [b' ', tail @ ..])) = line.split_at_mut_checked(16) else {
            continue;
        };
        let mut addr = match tail.split(u8::is_ascii_whitespace).nth(1) {
            None => continue,
            Some(b"x86_fsbase_write_task") => FS,
            Some(b"tls_set") => FS + 256,
            _ => {
                // Skip the two fixed addresses together.
                let step = if *next == FS - 256 { 3 } else { 1 };
                core::mem::replace(next, next.wrapping_add(step * 256))
            }
        };
        for b in field.iter_mut().rev() {
            (*b, addr) = (b"0123456789abcdef"[(addr & 15) as usize], addr >> 4);
        }
    }
}
fn write(fd: &Fd, mut bytes: &[u8]) -> Option<()> {
    while !bytes.is_empty() {
        let n = retry(|| io(Io::Write(fd.0, bytes)));
        return_if!(n <= 0, None);
        bytes = bytes.get(n as usize..)?;
    }
    Some(())
}

// Rewrite complete lines in bounded chunks. A partial read must never
// publish a truncated symbol table.
fn symbols(src: &Fd, prefix: &[u8], dst: &Fd) -> Option<()> {
    let (mut next, mut buf, mut left) = (0xffffffff81010000, [0; 8192], prefix.len());
    buf.get_mut(..left)?.copy_from_slice(prefix);
    while left < buf.len() {
        let Some(n) = src.read(&mut buf[left..]) else {
            let rc = linux::ftruncate(dst.0 as i32, 0);
            return_if!(rc != 0 || io(Io::Rewind(dst.0)) != 0, None);
            return write(dst, FALLBACK);
        };
        let data = buf.get_mut(..left + n)?;
        let end = match n {
            0 => left,
            _ => data.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1),
        };
        let (lines, tail) = data.split_at_mut_checked(end)?;
        rewrite(lines, &mut next);
        write(dst, lines)?;
        return_if!(n == 0, Some(()));
        left = tail.len();
        data.copy_within(end.., 0);
    }
    None
}

extern "C" fn cleanup() {
    synth_dir(|path, owner, pid| {
        return_if!(*owner != pid, None);
        let path = cstr(path)?;
        if let Some(dir) = OwnedFd::open(path, O_DIRECTORY | O_NOFOLLOW) {
            dir.entries(|name| {
                let dir_fd = dir.as_raw().into();
                if name.to_bytes().starts_with(b"_") && io(Io::Unlink(dir_fd, name, 0)) != 0 {
                    io(Io::Unlink(dir_fd, name, AT_REMOVEDIR.into()));
                }
            });
        }
        io(Io::Unlink(AT_FDCWD as i64, path, AT_REMOVEDIR.into()));
        *owner = 0;
        Some(())
    });
}

pub(super) fn with_kernel() -> bool {
    let enabled = |val: Option<&[u8]>| matches!(val, Some(b"1" | b"true"));
    env(c"BPFTIME_RUN_WITH_KERNEL", enabled)
}

pub(super) fn redirect(path: &CStr, writable: bool, out: &mut Path) -> Option<()> {
    let (raw, mut data, mut sample_buf) = (path.to_bytes(), [0; 32], [0; 1024]);
    let path_bytes = if raw == b"/sys/kernel/btf/" {
        b"/sys/kernel/btf"
    } else {
        raw
    };
    // Explicit paths bypass synthetic file creation, including on overflow.
    let mut override_path = |key| env(key, |val| val.map(|dst| join(out, &[dst]).map(drop)));
    let btf_rest = path_bytes.strip_prefix(b"/sys/kernel/btf");
    let (bytes, source) = if path_bytes == b"/proc/kallsyms" {
        if let Some(res) = override_path(c"BPFTIME_KALLSYMS_PATH") {
            return res;
        }
        let fd = open_cstr(path, 0, 0).ok()?;
        let prefix = sample(&fd, &mut sample_buf).ok()?;
        return_if!(prefix.is_empty() || !hidden(prefix), None);
        (prefix, Some(fd))
    } else if btf_rest == Some(b"/vmlinux") {
        if let Some(res) = override_path(c"BPFTIME_BTF_PATH") {
            return res;
        }
        return_if!(with_kernel(), None);
        (btf::VMLINUX, None)
    } else if matches!(btf_rest, Some(b"" | [b'/', ..])) {
        // Isolate synthetic vmlinux from host split-BTF module files.
        return_if!(writable || with_kernel(), None);
        (&[][..], None)
    } else {
        let len = content(path, writable, &mut data)?;
        (data.get(..len)?, None)
    };
    synth_dir(|dir, owner, pid| {
        if *owner != pid {
            let (mut rng, mut pid_buf, mut rng_buf) = ([0; 4], NumBuffer::new(), NumBuffer::new());
            return_if!(linux::getrandom(&mut rng) != 4, None);
            let id = decimal(pid as u32, &mut pid_buf);
            let tag = decimal(u32::from_ne_bytes(rng), &mut rng_buf);
            let pfx = b"/bpftime-synthetic-fs-";
            let put = |tmp: Option<&[u8]>| join(dir, &[tmp.unwrap_or(b"/tmp"), pfx, id, b"-", tag]);
            env(c"TMPDIR", put)?;
            return_if!(io(Io::Mkdir(cstr(dir)?, 0o700)) != 0, None);
            if *owner == 0 {
                let _ = atexit(cleanup);
            }
            *owner = pid;
        }
        let base = cstr(dir)?.to_bytes();
        let end = join(out, &[base, b"/", path_bytes])?;
        for b in out[base.len() + 1..end].iter_mut().filter(|b| **b == b'/') {
            *b = b'_';
        }
        // Only a completed, read-only file is reusable. The directory itself
        // is the cache index, so there is no second table to invalidate.
        let name = cstr(out)?;
        if let Some(rest) = btf_rest.filter(|&rest| rest != b"/vmlinux") {
            return (rest != b"" || matches!(io(Io::Mkdir(name, 0o700)), 0 | -17)).then_some(());
        }
        let hit = stat(AT_FDCWD as i32, name, AT_SYMLINK_NOFOLLOW)
            .is_ok_and(|st| kind(st) == S_IFREG as u32);
        return_if!(hit, Some(()));
        let fl = i64::from(O_WRONLY | O_CREAT | O_EXCL);
        let fd = sys::open_cstr(name, fl, 0o600).ok()?;
        let ok = source.map_or_else(|| write(&fd, bytes), |src| symbols(&src, bytes, &fd));
        return_if!(ok.is_some() && io(Io::ReadOnly(fd.0)) == 0, Some(()));
        linux::unlink(name);
        None
    })
}

#[cfg(all(test, not(native_tests)))]
mod pmu_tests {
    extern crate std;
    use super::*;
    use std::{ffi::CString, fs, io::Write, os::unix::ffi::OsStrExt};

    pub(super) fn fixture(name: &CStr) -> CString {
        let key = name.to_str().expect("utf8").replace('/', "_");
        let path = std::env::temp_dir().join(std::format!("bpftime-{}{key}", std::process::id()));
        CString::new(path.as_os_str().as_bytes()).expect("cstr")
    }

    #[test]
    fn synthetic_pmus_match_dispatch() {
        for (pmu, (host, fallback)) in PMUS.into_iter().zip([(7, 9), (3, 0), (6, 8), (3, 0)]) {
            let Pmu(path, _, cached) = pmu;
            let file = fixture(path);
            let file = std::ffi::OsStr::from_bytes(file.to_bytes());
            let prefix = if fallback == 0 { "config:" } else { "" };
            let check = |value| {
                let mut out = [0xff; 4096];
                content(path, false, &mut out).expect("ok");
                let text = CStr::from_bytes_until_nul(&out).expect("ok");
                assert_eq!(text.to_bytes(), std::format!("{prefix}{value}").as_bytes());
                assert_eq!(pmu.read(), value);
            };
            writeln!(fs::File::create_new(file).expect("write"), "{prefix}{host}").expect("write");
            check(host);
            fs::remove_file(file).expect("rm");
            check(host);
            cached.store(-1, Relaxed);
            check(fallback);
            cached.store(-1, Relaxed);
        }
    }
}

#[test]
fn synthetic_kallsyms() {
    use std::{collections::HashSet, fmt::Write, string::String};
    let fallback = core::str::from_utf8(FALLBACK).expect("utf8");
    assert!(fallback.lines().count() >= 3 && fallback.contains(" T _stext"));
    for row in fallback.lines() {
        let mut fields = row.split_whitespace();
        let addr = fields.next().expect("addr");
        assert_ne!(u64::from_str_radix(addr, 16).expect("hex"), 0);
        assert!(fields.count() >= 2);
    }
    for name in [
        "_etext",
        "copy_from_user_nofault",
        "nmi_uaccess_okay",
        "finish_task_switch",
    ] {
        assert!(fallback.contains(name))
    }
    assert!(!hidden(FALLBACK));
    assert!(!hidden(
        b"0000000000000000 T _stext\nffffffffc0123456 t nf_conntrack_in\t[livepatch]\n"
    ));
    let mut text = String::new();
    for name in ["__sys_connect", "x86_fsbase_write_task", "tls_set"] {
        writeln!(text, "0000000000000000 T {name}").expect("write");
    }
    for i in 0..8000 {
        writeln!(text, "0000000000000000 T symbol_{i}").expect("write")
    }
    let mut bytes = text.into_bytes();
    assert!(hidden(&bytes));
    rewrite(&mut bytes, &mut 0xffffffff81010000);
    let text = String::from_utf8(bytes).expect("utf8");
    assert!(text.contains("__sys_connect"));
    assert!(text.contains("ffffffff81200700 T x86_fsbase_write_task"));
    assert!(text.contains("ffffffff81200800 T tls_set"));
    let unique: HashSet<_> = text.lines().map(|s| &s[..16]).collect();
    assert_eq!(unique.len(), 8003);
    assert!(!unique.contains("0000000000000000"));
}
