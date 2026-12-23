// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::syscall_ffi::{read_id, tracefs_available};
use bpftime_attach_common::linux::{EEXIST, EINVAL, ENOENT};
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

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Probe {
    pub nr: i32,
    pub enter: bool,
    pub event: u8,
    pub abi: u8,
}

pub const DEFAULT: Probe = Probe {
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

pub fn bpftime_trace_parse(text: &str, out: Option<&mut Probe>) -> i32 {
    let Some(out) = out else {
        return synthetic(text);
    };
    let probe = parse(text);
    *out = probe.unwrap_or(DEFAULT);
    probe.err().unwrap_or(0)
}

pub fn synthetic(event: &str) -> i32 {
    for (i, prefix) in PREFIX.iter().enumerate() {
        if event == EVENTS[i] {
            return BASE + i as i32;
        }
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
            probe.enter = i != 1;
            probe.event = i.saturating_sub(1) as u8;
            return Some(probe);
        }
    }
    for &(name, nr) in CALLS {
        let enter = matches(PREFIX[0], name)?;
        if enter || matches(PREFIX[1], name)? {
            probe.nr = nr;
            probe.enter = enter;
            return Some(probe);
        }
    }
    None
}

pub fn parse(s: &str) -> Result<Probe, i32> {
    let mut probe = DEFAULT;
    let (name, abi) = match s {
        "__sys_connect" => ("connect", 3),
        "__sys_accept4" => ("accept4", 4),
        "do_mmap" => ("mmap", 1),
        "do_munmap" => ("munmap", 2),
        _ => {
            let prefixes = ["__x64_sys_", "__arm64_sys_", "do_"];
            let name = prefixes.iter().find_map(|p| s.strip_prefix(p));
            (name.unwrap_or(""), 0)
        }
    };
    if !name.is_empty() {
        probe.nr = number(name).ok_or(-ENOENT)?;
        probe.abi = abi;
        return Ok(probe);
    }
    if s.starts_with('+') {
        return Err(-EINVAL);
    }
    let id = s.parse::<i32>().map_err(|_| -EINVAL)?;
    if id < BASE {
        return lookup(id).ok_or(-EEXIST);
    }
    probe.nr = (id - BASE) / 2 - 1;
    if probe.nr >= 0 && !CALLS.iter().any(|p| p.1 == probe.nr) {
        return Err(-EINVAL);
    }
    probe.enter = id & 1 == 0;
    Ok(probe)
}
