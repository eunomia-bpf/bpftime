// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::syscall_ffi::{read_id, tracefs_available};
use core::ffi::CStr;

include!(concat!(env!("OUT_DIR"), "/syscalls.rs"));
const BASE: i32 = 0x40000000;
const ENTER: &str = "syscalls/sys_enter_";
const LEAVE: &str = "syscalls/sys_exit_";
const EVENTS: [&str; 5] = [
    "raw_syscalls/sys_enter",
    "raw_syscalls/sys_exit",
    "sched/sched_process_fork",
    "sched/sched_process_exec",
    "sched/sched_process_exit",
];

#[repr(C)]
#[derive(Clone, Copy)]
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

fn number(name: &str) -> Option<i32> {
    CALLS.iter().find(|p| p.0 == name).map(|p| p.1)
}

pub fn synthetic(event: &str) -> i32 {
    match event {
        "raw_syscalls/sys_enter" => BASE,
        "raw_syscalls/sys_exit" => BASE + 1,
        _ => event
            .strip_prefix(ENTER)
            .or_else(|| event.strip_prefix(LEAVE))
            .and_then(number)
            .map_or(0, |nr| {
                BASE + 2 * (nr + 1) + i32::from(event.starts_with(LEAVE))
            }),
    }
}

fn lookup(id: i32) -> Option<Probe> {
    let real = tracefs_available();
    let matches = |prefix: &str, name: &str| -> Option<bool> {
        let mut path = [0; 128];
        let mut rest = path.as_mut_slice();
        for part in ["/sys/kernel/tracing/events/", prefix, name, "/id"] {
            let (dst, tail) = rest.split_at_mut_checked(part.len())?;
            dst.copy_from_slice(part.as_bytes());
            rest = tail;
        }
        Some(read_id(CStr::from_bytes_until_nul(&path).ok()?, real) == Some(id))
    };
    for (i, name) in EVENTS.iter().enumerate() {
        if matches("", name)? {
            return Some(Probe {
                enter: i != 1,
                event: i.saturating_sub(1) as u8,
                ..DEFAULT
            });
        }
    }
    for &(name, nr) in CALLS {
        for (prefix, enter) in [(ENTER, true), (LEAVE, false)] {
            if matches(prefix, name)? {
                return Some(Probe {
                    nr,
                    enter,
                    ..DEFAULT
                });
            }
        }
    }
    None
}

pub fn parse(s: &str) -> Result<Probe, i32> {
    let (name, abi) = match s {
        "__sys_connect" => ("connect", 3),
        "__sys_accept4" => ("accept4", 4),
        "do_mmap" => ("mmap", 1),
        "do_munmap" => ("munmap", 2),
        _ => (
            ["__x64_sys_", "__arm64_sys_", "do_"]
                .iter()
                .find_map(|p| s.strip_prefix(p))
                .unwrap_or(""),
            0,
        ),
    };
    if !name.is_empty() {
        return Ok(Probe {
            nr: number(name).ok_or(-2)?,
            abi,
            ..DEFAULT
        });
    }
    if s.starts_with('+') {
        return Err(-22);
    }
    let id = s.parse::<i32>().map_err(|_| -22)?;
    if id < BASE {
        return lookup(id).ok_or(-17);
    }
    let nr = (id - BASE) / 2 - 1;
    if nr >= 0 && !CALLS.iter().any(|p| p.1 == nr) {
        return Err(-22);
    }
    Ok(Probe {
        nr,
        enter: id & 1 == 0,
        ..DEFAULT
    })
}
