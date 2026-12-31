// SPDX-License-Identifier: MIT
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![deny(unsafe_code)]
#![no_std]
#![cfg(target_os = "linux")]
pub use bpftime_attach_common::linux::Hook;
use bpftime_attach_common::{
    linux::{self, tid},
    syscall_entry, Addr,
};
use bpftime_runtime::linux::{errno_slot, syscalls, OwnedFd, EEXIST, EINVAL, ENOENT, EOPNOTSUPP};
use bpftime_runtime::maps::{
    self, synthetic_tracepoint, syscall_nr, tracefs_hash, TRACEPOINT_BASE as BASE,
};
use bpftime_runtime::sys::abi::{
    O_DIRECTORY, SYS_ACCEPT as ACCEPT, SYS_CLONE as CLONE, SYS_CLONE3 as CLONE3, SYS_EXIT as EXIT,
    SYS_EXIT_GROUP as EXIT_GROUP, SYS_FORK as FORK, SYS_VFORK as VFORK,
};
use bpftime_runtime::{
    has_backend, register_attach, return_if, with_attach_writer, with_callback, with_override,
    Attach, AttachGuard, Callback,
};
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, Ordering::*};

const PREFIX: [&str; 2] = ["syscalls/sys_enter_", "syscalls/sys_exit_"];
const EVENTS: [&str; 5] = [
    "raw_syscalls/sys_enter",
    "raw_syscalls/sys_exit",
    "sched/sched_process_fork",
    "sched/sched_process_exec",
    "sched/sched_process_exit",
];
const SYSCALLS: usize = 512;
const GLOBAL: usize = SYSCALLS * 2;
const FORK_EVENT: usize = GLOBAL + 2;
pub(crate) const EXEC_EVENT: usize = GLOBAL + 3;
pub(crate) const EXIT_EVENT: usize = GLOBAL + 4;
// Attach types and probe ABIs match the public headers. A tracepoint has
// no register ABI, so give it a distinct tag after the five kprobe ABIs.
const TRACEPOINT: i32 = 2;
const KPROBE: i32 = 8;
const KRETPROBE: i32 = 9;
const TRACE: u8 = 5;

pub fn tracefs_available() -> bool {
    OwnedFd::open(c"/sys/kernel/tracing/events/syscalls", O_DIRECTORY).is_some()
}

pub fn read_id(path: &CStr, real: bool) -> Option<i32> {
    // lookup() always builds the canonical /sys/kernel/tracing path.
    return_if!(!real, Some(tracefs_hash(&[path.to_bytes()])));
    let mut buf = [0; 16];
    let len = OwnedFd::open(path, 0)?.read(&mut buf);
    core::str::from_utf8(buf.get(..len)?)
        .ok()?
        .trim_ascii()
        .parse()
        .ok()
        .filter(|&id| id >= 0)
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

pub fn synthetic(event: &str) -> i32 {
    synthetic_tracepoint(event.as_bytes()).unwrap_or(0)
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
    syscalls().find_map(|(name, nr)| {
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
        (probe.nr, probe.abi) = (syscall_nr(name.as_bytes()).ok_or(-ENOENT)?, abi);
        return Ok(probe);
    }
    return_if!(spec.starts_with('+'), Err(-EINVAL));
    let id = spec.parse::<i32>().map_err(|_| -EINVAL)?;
    return_if!(id < BASE, lookup(id).ok_or(-EEXIST));
    (probe.nr, probe.enter) = ((id - BASE) / 2 - 1, id & 1 == 0);
    let missing = probe.nr >= 0 && !syscalls().any(|pair| pair.1 == probe.nr);
    return_if!(missing, Err(-EINVAL));
    Ok(probe)
}

impl Probe {
    pub(crate) fn word(self) -> usize {
        let [b0, b1, b2, b3] = self.nr.to_ne_bytes();
        usize::from_ne_bytes([b0, b1, b2, b3, self.enter as u8, self.event, self.abi, 0])
    }
    pub(crate) fn channel(word: usize, kind: i32) -> Result<(usize, u8), i32> {
        let [b0, b1, b2, b3, enter, event, abi, _] = word.to_ne_bytes();
        let nr = i32::from_ne_bytes([b0, b1, b2, b3]);
        let key = match (kind, event) {
            (TRACEPOINT | KPROBE | KRETPROBE, 0) => {
                return_if!(!(-1..SYSCALLS as i32).contains(&nr), Err(-EINVAL));
                let base = if nr == -1 { GLOBAL } else { nr as usize * 2 };
                base + usize::from(kind == KRETPROBE || (kind == TRACEPOINT && enter == 0))
            }
            (TRACEPOINT, 1..=3) => GLOBAL + 1 + event as usize,
            (TRACEPOINT, _) => return Err(-EINVAL),
            _ => return Err(-EOPNOTSUPP),
        };
        Ok((key, if kind == TRACEPOINT { TRACE } else { abi }))
    }
}

const CAPACITY: usize = 1024;
pub struct Trace(linux::SlotTable<{ EXIT_EVENT + 3 }, CAPACITY>);

// The trampoline can outlive the instance. Clearing ACTIVE on teardown
// leaves the last original syscall available for subsequent calls.
static ACTIVE: AtomicBool = AtomicBool::new(false);
static ORIGINAL: linux::AtomicHook = linux::AtomicHook::empty();

// A delayed syscall may still hold a dispatch head. Keep these bounded
// targets in .bss for the life of the process, just as for delayed trap returns.
static INSTANCE: Trace = Trace(linux::SlotTable::empty());
pub fn bpftime_trace_start() {
    ACTIVE.store(true, Release);
    INSTANCE.lifecycle(EXEC_EVENT);
}

fn alias(key: usize, abi: i32) -> Option<usize> {
    (abi == 4).then_some(EXIT_EVENT + 1 + (key & 1))
}

impl Attach for Trace {
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        parse(arg.to_str().unwrap_or("")).map(Probe::word)
    }
    fn attach(&self, wr: &mut AttachGuard, cb: Callback, ev: usize, ty: i32) -> Result<i32, i32> {
        let (key, abi) = Probe::channel(ev, ty)?;
        self.0.attach(wr, (key, abi.into()), cb, alias)
    }
    fn detach(&self, guard: &mut AttachGuard, id: i32) -> i32 {
        self.0.detach(guard, id, alias)
    }
    fn notify(&self, args: Option<&[u8]>, start: bool) {
        match (args, start) {
            (None, true) => bpftime_trace_start(),
            (None, false) => bpftime_trace_end(),
            _ => {}
        }
    }
}

pub fn bpftime_trace_register(ctx: Addr) -> i32 {
    // A linked device factory can already own kprobe and kretprobe.
    let len = if has_backend(ctx, 8) { 1 } else { 3 };
    register_attach(ctx, &[2, 8, 9][..len], &INSTANCE)
}

impl Trace {
    pub fn attach(&self, kind: i32, probe: Probe, cb: Callback) -> i32 {
        let run = |wr: &mut AttachGuard| Attach::attach(self, wr, cb, probe.word(), kind);
        with_attach_writer(run).map_or(-linux::EBUSY, |res| res.unwrap_or_else(|err| err))
    }
    pub fn detach(&self, id: i32) -> i32 {
        with_attach_writer(|wr| Attach::detach(self, wr, id)).unwrap_or(-linux::EBUSY)
    }
    fn visit(&self, key: usize, mut run: impl FnMut(Callback, u8)) {
        if let Some(disp) = self.0.get(key) {
            disp.visit(|ty, cb| _ = (key <= EXIT_EVENT || ty == 4).then(|| run(cb, ty as u8)));
        }
    }
}

// The owner keeps the trace alive through dispatch and detach.
syscall_entry! {
    #[allow(unsafe_code)]
    #[no_mangle]
    syscall_callback(call) {
        let original = || ORIGINAL.call(call);
        return_if!(!ACTIVE.load(Acquire), original());
        INSTANCE.dispatch(&call, original)
    }
}

pub fn bpftime_trace_end() {
    if ACTIVE.swap(false, AcqRel) {
        INSTANCE.lifecycle(EXIT_EVENT);
    }
}

// The preload hook may be installed before a session publishes its trace.
pub fn install_syscall_hook(hook: &mut Hook) {
    ORIGINAL.store(*hook);
    *hook = Some(syscall_callback);
}

pub fn trace() -> &'static Trace {
    &INSTANCE
}

#[cfg(test)]
#[allow(unsafe_code)]
#[path = "tests.rs"]
mod tests;

impl Trace {
    fn process(&self, key: usize, child: i32) {
        self.visit(key, |cb, _| {
            let tid = tid();
            let mut ctx = [0, tid, 0, 0, 0, 0, tid, 0, 0, 0, 0, child];
            let _ = cb.call(&mut ctx[..if key == FORK_EVENT { 12 } else { 2 }]);
        });
    }

    pub fn lifecycle(&self, key: usize) {
        if self.0.get(key).is_some() {
            let _ = with_callback((), |_| self.process(key, 0));
        }
    }

    // __sys_accept4 is also called by accept, with a zero flags argument.
    fn channels(key: usize) -> impl Iterator<Item = usize> {
        let phase = key & 1;
        let alias = (key as i64 / 2 == ACCEPT).then_some(EXIT_EVENT + 1 + phase);
        core::iter::once(key).chain(alias).chain([GLOBAL + phase])
    }
    fn phase(&self, key: usize, call: &[i64; 10], ret: Option<i64>) {
        for event in Self::channels(key) {
            self.visit(event, |cb, abi| {
                if abi != TRACE {
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    self.kprobe(cb, abi, call, ret);
                } else if let Some(value) = ret {
                    let _ = cb.call(&mut [0, call[0], value]);
                } else {
                    let [nr, a0, a1, a2, a3, a4, a5, ..] = *call;
                    let _ = cb.call(&mut [0, nr, a0, a1, a2, a3, a4, a5]);
                }
            });
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(never)]
    fn kprobe(&self, cb: Callback, abi: u8, call: &[i64; 10], ret: Option<i64>) {
        let [nr, a0, a1, a2, a3, a4, a5, ip, sp, bp] = *call;
        // bpftime_pt_regs.h word offsets: function arguments, syscall argument
        // four (r10 rather than cx on x86), and the return register.
        #[cfg(target_arch = "x86_64")]
        let (mut regs, [p1, p2, p3, p4, p5, p6, sys4, rv]) = {
            let mut buf = [0i64; 21];
            [buf[4], buf[16], buf[17], buf[19], buf[20]] = [bp, ip, 0x33, sp, 0x2b];
            if ret.is_some() || !matches!(abi, 1 | 2) {
                [buf[15], buf[10]] = [nr; 2];
            }
            (buf, [14, 13, 12, 11, 9, 8, 7, 10])
        };
        #[cfg(target_arch = "aarch64")]
        let (mut regs, [p1, p2, p3, p4, p5, p6, sys4, rv]) = {
            let mut buf = [0i64; 34];
            [buf[29], buf[31], buf[32]] = [bp, sp, ip];
            (buf, [0, 1, 2, 3, 4, 5, 3, 0])
        };
        if let Some(value) = ret {
            regs[rv] = value;
        } else if matches!(abi, 1 | 2) {
            [regs[p2], regs[p3], regs[p4], regs[p5], regs[p6]] = [a0, a1, a2, a3, a4];
        } else if matches!(abi, 3 | 4) {
            [regs[p1], regs[p2], regs[p3]] = [a0, a1, a2];
            if abi == 4 && nr != ACCEPT {
                regs[p4] = a3;
            }
        } else {
            let mut inner = regs.map(|_| 0);
            let dst = &mut inner;
            [dst[p1], dst[p2], dst[p3], dst[sys4], dst[p5], dst[p6]] = [a0, a1, a2, a3, a4, a5];
            regs[p1] = inner.as_mut_ptr() as i64;
        }
        let _ = cb.call(&mut regs);
    }

    pub fn dispatch(&self, call: &[i64; 10], original: impl FnOnce() -> i64) -> i64 {
        return_if!(!(0..SYSCALLS as i64).contains(&call[0]), original());
        let (nr, key) = (call[0], call[0] as usize * 2);
        let active = |chan| self.0.get(chan).is_some();
        let [enter, exit] = [0, 1].map(|idx| Self::channels(key + idx).any(active));
        let fork = [CLONE, CLONE3, FORK, VFORK].contains(&nr) && active(FORK_EVENT);
        let exiting = nr == EXIT || nr == EXIT_GROUP;
        let tracked = enter || exit || fork || exiting && active(EXIT_EVENT);
        // Sole host errno boundary, including overrides and returning exit calls (#1452).
        return_if!(!tracked, original());
        with_callback(original, |original| {
            let slot = errno_slot();
            let saved = slot.get();
            let run = |ch, ret| with_override(|| self.phase(ch, call, ret)).map(|val| val as i64);
            let ret = if exiting {
                self.process(EXIT_EVENT, 0);
                original()
            } else if let Some(value) = enter.then(|| run(key, None)).flatten() {
                value
            } else {
                let ret = original();
                if fork && ret > 0 {
                    self.process(FORK_EVENT, ret as i32);
                }
                exit.then(|| run(key + 1, Some(ret)))
                    .flatten()
                    .unwrap_or(ret)
            };
            slot.set(saved);
            ret
        })
        .unwrap_or_else(|orig| orig())
    }
}

#[test]
fn linux_open_flags() {
    assert_eq!(bpftime_runtime::linux::O_CLOEXEC, 0x80000);
    let arm = cfg!(any(target_arch = "aarch64", target_arch = "arm"));
    assert_eq!(O_DIRECTORY, if arm { 0x4000 } else { 0x10000 });
}
