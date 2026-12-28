// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use bpftime_runtime::linux::{OwnedFd, EEXIST, EINVAL, ENOENT};
use bpftime_runtime::{maps, return_if, sys::abi::O_DIRECTORY};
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

pub fn tracefs_available() -> bool {
    OwnedFd::open(c"/sys/kernel/tracing/events/syscalls", O_DIRECTORY).is_some()
}

pub fn read_id(path: &CStr, real: bool) -> Option<i32> {
    if !real {
        // lookup() always builds the canonical /sys/kernel/tracing path.
        let step = |hash: u32, &byte: &u8| (hash ^ u32::from(byte)).wrapping_mul(16777619);
        let hash = path.to_bytes().iter().fold(2166136261, step);
        return Some(1024 + (hash % 100_000_000) as i32);
    }
    let mut buf = [0; 16];
    let len = OwnedFd::open(path, 0)?.read(&mut buf);
    let text = core::str::from_utf8(buf.get(..len)?).ok()?;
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
        let [b0, b1, b2, b3] = self.nr.to_ne_bytes();
        usize::from_ne_bytes([b0, b1, b2, b3, self.enter as u8, self.event, self.abi, 0])
    }
}

fn number(name: &str) -> Option<i32> {
    CALLS.iter().find(|pair| pair.0 == name).map(|pair| pair.1)
}

pub fn synthetic(event: &str) -> i32 {
    for (idx, prefix) in PREFIX.iter().enumerate() {
        return_if!(event == EVENTS[idx], BASE + idx as i32);
        if let Some(name) = event.strip_prefix(prefix) {
            return number(name).map_or(0, |nr| BASE + 2 * (nr + 1) + idx as i32);
        }
    }
    0
}

fn lookup(id: i32) -> Option<Probe> {
    const ROOT: &[u8] = b"/sys/kernel/tracing/events/";
    let real = tracefs_available();
    let hit = |prefix: &str, name: &str| {
        let mut path = [0; 128];
        let parts = [ROOT, prefix.as_bytes(), name.as_bytes(), b"/id"];
        maps::join(&mut path, &parts)?;
        (read_id(CStr::from_bytes_until_nul(&path).ok()?, real) == Some(id)).then_some(())
    };
    let mut probe = DEFAULT;
    if let Some(idx) = EVENTS.iter().position(|name| hit("", name).is_some()) {
        (probe.enter, probe.event) = (idx != 1, idx.saturating_sub(1) as u8);
        return Some(probe);
    }
    CALLS.iter().find_map(|&(name, nr)| {
        let enter = hit(PREFIX[0], name).is_some();
        (enter || hit(PREFIX[1], name).is_some()).then(|| {
            (probe.nr, probe.enter) = (nr, enter);
            probe
        })
    })
}

pub fn parse(spec: &str) -> Result<Probe, i32> {
    let mut probe = DEFAULT;
    let prefixes = ["__x64_sys_", "__arm64_sys_", "do_"];
    let (name, abi) = match spec {
        "__sys_connect" => (Some("connect"), 3),
        "__sys_accept4" => (Some("accept4"), 4),
        "do_mmap" => (Some("mmap"), 1),
        "do_munmap" => (Some("munmap"), 2),
        _ => (prefixes.iter().find_map(|pfx| spec.strip_prefix(pfx)), 0),
    };
    if let Some(name) = name {
        (probe.nr, probe.abi) = (number(name).ok_or(-ENOENT)?, abi);
        return Ok(probe);
    }
    return_if!(spec.starts_with('+'), Err(-EINVAL));
    let id = spec.parse::<i32>().map_err(|_| -EINVAL)?;
    return_if!(id < BASE, lookup(id).ok_or(-EEXIST));
    (probe.nr, probe.enter) = ((id - BASE) / 2 - 1, id & 1 == 0);
    let missing = probe.nr >= 0 && !CALLS.iter().any(|pair| pair.1 == probe.nr);
    return_if!(missing, Err(-EINVAL));
    Ok(probe)
}

#[test]
fn linux_open_flags() {
    assert_eq!(bpftime_runtime::linux::O_CLOEXEC, 0x80000);
    let arm = cfg!(any(target_arch = "aarch64", target_arch = "arm"));
    assert_eq!(O_DIRECTORY, if arm { 0x4000 } else { 0x10000 });
}
