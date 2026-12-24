// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use linux::{OwnedFd, EBUSY, O_CLOEXEC};

const EINTR: isize = -4;
const MAX: usize = 16384;
const REFRESH_PREFIX: &[u8] = b"refresh ";
static STARTED: AtomicBool = AtomicBool::new(false);
static LISTENER: AtomicI32 = AtomicI32::new(-1);
pub(super) static PENDING: AtomicBool = AtomicBool::new(false);
type Worker = extern "C" fn(Ptr) -> Ptr;
unsafe extern "C" {
    fn pthread_create(t: &mut usize, attr: Ptr, start: Worker, arg: Ptr) -> i32;
    fn pthread_detach(t: usize) -> i32;
    safe fn usleep(us: u32) -> i32;
    safe fn geteuid() -> u32;
    fn strnlen(p: Args, limit: usize) -> usize;
}
fn socket(server: bool) -> Option<OwnedFd> {
    let flags = 1 | O_CLOEXEC | if server { 0 } else { 0x800 };
    let fd = unsafe { OwnedFd::from_raw(linux!(41, 198, 1, flags, 0, 0, 0, 0) as i32) }?;
    // sockaddr_un, abstract address with no trailing NUL.
    let mut addr = [0u8; 32];
    addr[..2].copy_from_slice(&1u16.to_ne_bytes());
    let len = 3 + message(&mut addr[3..], "bpftime-agent-", getpid(), "").len();
    let raw = fd.as_raw();
    // The address lives through bind/connect and the returned socket owns raw.
    let p = addr.as_ptr();
    match server {
        true => unsafe {
            linux!(49, 200, raw, p, len, 0, 0, 0) == 0 && linux!(50, 201, raw, 8, 0, 0, 0, 0) == 0
        },
        false => unsafe { linux!(42, 203, raw, p, len, 0, 0, 0) == 0 },
    }
    .then_some(fd)
}
fn send(fd: &OwnedFd, mut data: &[u8]) -> bool {
    let fd = fd.as_raw();
    while !data.is_empty() {
        match unsafe { linux!(44, 206, fd, data.as_ptr(), data.len(), 0x4000, 0, 0) } {
            EINTR => continue, // MSG_NOSIGNAL
            n if n > 0 => data = &data[n as usize..],
            _ => return false,
        }
    }
    true
}
pub(super) unsafe fn forward_refresh(data: Args) -> bool {
    let data = if data.is_null() { c"".as_ptr() } else { data };
    let len = unsafe { strnlen(data, MAX) };
    return_if!(len > MAX - REFRESH_PREFIX.len(), false);
    let data = unsafe { core::slice::from_raw_parts(data.cast(), len) };
    socket(false).is_some_and(|fd| {
        let ok = send(&fd, REFRESH_PREFIX) && send(&fd, data);
        unsafe { linux!(48, 210, fd.as_raw(), 1, 0, 0, 0, 0) };
        ok
    })
}

fn reply<'a>(req: &[u8], buf: &'a mut [u8; 64]) -> &'a [u8] {
    if req == b"status" {
        let epoch = some_or_return!(read_agent_epoch(), b"epoch_seq=missing\n");
        return message(buf, "epoch_seq=", epoch, "\n");
    }
    let (args, prefix) = match req {
        b"detach" | b"try_detach" | b"try detach" => (None, "err detach "),
        _ if req.starts_with(REFRESH_PREFIX) && !req.contains(&0) => {
            (req.strip_prefix(REFRESH_PREFIX), "err refresh ")
        }
        _ => return b"unknown\n",
    };
    PENDING.store(true, SeqCst);
    // Only refresh has a deadline. Detach waits for ownership.
    let update = || update_session(args);
    let mut rc = update();
    let mut retries = 0..100;
    while rc == BUSY && !req.starts_with(b"try") && (args.is_none() || retries.next().is_some()) {
        usleep(10000);
        rc = update();
    }
    PENDING.store(false, SeqCst);
    return_if!(rc == 0, b"ok\n");
    let err = if rc == BUSY { -EBUSY } else { rc };
    message(buf, prefix, err, "\n")
}
fn serve(client: OwnedFd) {
    let fd = client.as_raw();
    let recv = |buf: &mut [u8], flags| unsafe {
        linux!(45, 207, fd, buf.as_mut_ptr(), buf.len(), flags, 0, 0)
    };
    let (mut cred, timeout) = ([0u32; 3], [1i64, 0]);
    let mut len = size_of_val(&cred) as u32;
    // SO_PEERCRED permits only root or the same effective uid.
    unsafe {
        return_if!(linux!(55, 209, fd, 1, 17, cred.as_mut_ptr(), &raw mut len, 0) != 0);
        return_if!(cred[1] != 0 && cred[1] != geteuid());
        for opt in [21, 20] {
            return_if!(linux!(54, 208, fd, 1, opt, timeout.as_ptr(), 16, 0) != 0);
        }
    }
    let mut req = [0u8; MAX + 1];
    let mut n = 0;
    while n <= MAX {
        match recv(&mut req[n..], 0) {
            EINTR => continue,
            0 => {
                let end = req[..n].iter().rposition(|b| !matches!(b, 0 | 10 | 13));
                send(
                    &client,
                    reply(&req[..end.map_or(0, |i| i + 1)], &mut [0; 64]),
                );
                return;
            }
            k if k > 0 => n += k as usize,
            _ => return,
        }
    }
    send(&client, b"err too_large\n");
    unsafe { linux!(48, 210, fd, 1, 0, 0, 0, 0) };
    for _ in 0..16 {
        return_if!(recv(&mut req, 0x40) <= 0);
    }
}
extern "C" fn worker(_: Ptr) -> Ptr {
    while let sock @ 0.. = LISTENER.load(SeqCst) {
        let fd = unsafe { linux!(288, 242, sock, 0, 0, O_CLOEXEC, 0, 0) };
        if let Some(client) = unsafe { OwnedFd::from_raw(fd as i32) } {
            serve(client);
        } else if fd != EINTR && LISTENER.load(SeqCst) >= 0 {
            usleep(10000);
        }
    }
    null_mut()
}
pub(super) fn stop_agent_ipc() {
    // Only the thread that takes the listener back owns it.
    drop(unsafe { OwnedFd::from_raw(LISTENER.swap(-1, SeqCst)) });
}
pub(super) fn start_agent_ipc() -> bool {
    let enabled =
        bpftime_agent_injected.load(SeqCst) || unsafe { (*agent_config()).enable_agent_ipc };
    return_if!(!enabled || STARTED.swap(true, SeqCst), false);
    if let Some(fd) = socket(true) {
        LISTENER.store(fd.into_raw(), SeqCst);
        let mut tid = 0;
        if unsafe { pthread_create(&mut tid, null_mut(), worker, null_mut()) } == 0 {
            unsafe { pthread_detach(tid) };
            return true;
        }
        stop_agent_ipc();
    }
    STARTED.store(false, Release);
    false
}

#[test]
fn bind_failure_allows_retry() {
    let _occupied = socket(true).unwrap();
    assert!(!start_agent_ipc());
    assert!(!STARTED.load(Acquire));
    assert_eq!(LISTENER.load(Acquire), -1);
}
