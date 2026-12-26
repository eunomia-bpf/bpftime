// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use bpftime_attach_common::linux::{OwnedFd, EEXIST, EINVAL, ENOENT};
use bpftime_runtime::return_if;
use core::ffi::CStr;

include!(concat!(env!("OUT_DIR"), "/syscalls.rs"));
const BASE: i32 = 0x40000000;
const PREFIX: [&str; 2] = ["syscalls/sys_enter_", "syscalls/sys_exit_"];
const EVENTS: [&str; 5] = [
    "raw_syscalls/sys_enter",
    "raw_syscalls/sys_exit",
    "sched/sched_process_fork",
    "sched/sched_process_exec",
    "sched/sched_process_exit",
];

// On Linux ARM, 0x10000 is O_DIRECT.
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_DIRECTORY: i32 = 0x4000;
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECTORY: i32 = 0x10000;

pub fn tracefs_available() -> bool {
    OwnedFd::open(c"/sys/kernel/tracing/events/syscalls", O_DIRECTORY).is_some()
}

pub fn read_id(path: &CStr, real: bool) -> Option<i32> {
    if !real {
        // lookup() always builds the canonical /sys/kernel/tracing path.
        let step = |h: u32, &b: &u8| (h ^ u32::from(b)).wrapping_mul(16777619);
        let hash = path.to_bytes().iter().fold(2166136261, step);
        return Some(1024 + (hash % 100_000_000) as i32);
    }
    let mut buf = [0; 16];
    let n = OwnedFd::open(path, 0)?.read(&mut buf);
    let text = core::str::from_utf8(buf.get(..n)?).ok()?;
    text.trim_ascii().parse().ok().filter(|&id| id >= 0)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Probe {
    pub nr: i32,
    pub enter: bool,
    pub event: u8,
    pub abi: u8,
}

pub(crate) const DEFAULT: Probe = Probe {
    nr: -1,
    enter: true,
    event: 0,
    abi: 0,
};

impl Probe {
    pub(super) fn word(self) -> usize {
        let [a, b, c, d] = self.nr.to_ne_bytes();
        usize::from_ne_bytes([a, b, c, d, self.enter as u8, self.event, self.abi, 0])
    }
    pub(super) fn from_word(word: usize) -> Self {
        let [a, b, c, d, enter, event, abi, _] = word.to_ne_bytes();
        Self {
            nr: i32::from_ne_bytes([a, b, c, d]),
            enter: enter != 0,
            event,
            abi,
        }
    }
}

fn number(name: &str) -> Option<i32> {
    CALLS.iter().find(|p| p.0 == name).map(|p| p.1)
}

pub fn synthetic(event: &str) -> i32 {
    for (i, prefix) in PREFIX.iter().enumerate() {
        return_if!(event == EVENTS[i], BASE + i as i32);
        if let Some(name) = event.strip_prefix(prefix) {
            return number(name).map_or(0, |nr| BASE + 2 * (nr + 1) + i as i32);
        }
    }
    0
}

fn lookup(id: i32) -> Option<Probe> {
    let real = tracefs_available();
    let matches = |prefix: &str, name: &str| -> Option<bool> {
        let mut path = [0; 128];
        let mut rest = path.as_mut_slice();
        for part in ["/sys/kernel/tracing/events/", prefix, name, "/id"] {
            rest.split_off_mut(..part.len())?
                .copy_from_slice(part.as_bytes());
        }
        Some(read_id(CStr::from_bytes_until_nul(&path).ok()?, real) == Some(id))
    };
    let mut probe = DEFAULT;
    for (i, name) in EVENTS.iter().enumerate() {
        if matches("", name)? {
            (probe.enter, probe.event) = (i != 1, i.saturating_sub(1) as u8);
            return Some(probe);
        }
    }
    for &(name, nr) in CALLS {
        let enter = matches(PREFIX[0], name)?;
        if enter || matches(PREFIX[1], name)? {
            (probe.nr, probe.enter) = (nr, enter);
            return Some(probe);
        }
    }
    None
}

pub fn parse(s: &str) -> Result<Probe, i32> {
    let mut probe = DEFAULT;
    let prefixes = ["__x64_sys_", "__arm64_sys_", "do_"];
    let (name, abi) = match s {
        "__sys_connect" => (Some("connect"), 3),
        "__sys_accept4" => (Some("accept4"), 4),
        "do_mmap" => (Some("mmap"), 1),
        "do_munmap" => (Some("munmap"), 2),
        _ => (prefixes.iter().find_map(|p| s.strip_prefix(p)), 0),
    };
    if let Some(name) = name {
        (probe.nr, probe.abi) = (number(name).ok_or(-ENOENT)?, abi);
        return Ok(probe);
    }
    return_if!(s.starts_with('+'), Err(-EINVAL));
    let id = s.parse::<i32>().map_err(|_| -EINVAL)?;
    return_if!(id < BASE, lookup(id).ok_or(-EEXIST));
    probe.nr = (id - BASE) / 2 - 1;
    let valid = probe.nr < 0 || CALLS.iter().any(|p| p.1 == probe.nr);
    return_if!(!valid, Err(-EINVAL));
    probe.enter = id & 1 == 0;
    Ok(probe)
}

#[test]
fn linux_open_flags() {
    assert_eq!(bpftime_attach_common::linux::O_CLOEXEC, 0x80000);
    let arm = cfg!(any(target_arch = "aarch64", target_arch = "arm"));
    assert_eq!(O_DIRECTORY, if arm { 0x4000 } else { 0x10000 });
}
