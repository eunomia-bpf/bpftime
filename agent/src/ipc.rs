// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use linux::{OwnedFd, EBUSY, O_CLOEXEC};

const EINTR: isize = -4;
const MAX: usize = 16384;
const REFRESH_PREFIX: &[u8] = b"refresh ";

// A failed start can retry. Shutdown permanently closes admission.
pub(super) const AVAILABLE: i32 = -1;
pub(super) const STOPPED: i32 = -2;

pub(super) static LISTENER: AtomicI32 = AtomicI32::new(AVAILABLE);
static COOKIE: AtomicU64 = AtomicU64::new(0);

type Worker = extern "C" fn(Ptr) -> Ptr;

unsafe extern "C" {
    fn pthread_create(t: &mut usize, attr: Ptr, start: Worker, arg: Ptr) -> i32;
    fn pthread_detach(t: usize) -> i32;
    fn pthread_atfork(before: Ptr, parent: Ptr, child: extern "C" fn()) -> i32;
    safe fn usleep(us: u32) -> i32;
}

pub(super) fn socket(server: bool) -> Option<OwnedFd> {
    // Block in accept4 while idle. Only the forwarding client uses SOCK_NONBLOCK.
    let flags = 1 | O_CLOEXEC | if server { 0 } else { 0x800 };
    let fd = unsafe { OwnedFd::from_raw(linux!(41, 198, 1, flags, 0, 0, 0, 0) as i32) }?;
    // sockaddr_un, abstract address with no trailing NUL.
    let mut addr = [0u8; 32];
    addr[..2].copy_from_slice(&1u16.to_ne_bytes());
    let len = 3 + message(&mut addr[3..], "bpftime-agent-", getpid(), "").len();
    // The address lives through bind/connect and the returned socket owns raw.
    if !server {
        let rc = unsafe { linux!(42, 203, fd.as_raw(), addr.as_ptr(), len, 0, 0, 0) };
        return (rc == 0).then_some(fd);
    }
    let rc = unsafe { linux!(49, 200, fd.as_raw(), addr.as_ptr(), len, 0, 0, 0) };
    return_if!(rc != 0, None);
    (unsafe { linux!(50, 201, fd.as_raw(), 8, 0, 0, 0, 0) } == 0).then_some(fd)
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

pub(super) fn forward_refresh(data: &[u8]) -> bool {
    return_if!(data.len() > MAX - REFRESH_PREFIX.len(), false);
    // Dropping this one-shot connection terminates the request.
    socket(false).is_some_and(|fd| send(&fd, REFRESH_PREFIX) && send(&fd, data))
}

fn reply<'a>(req: &[u8], buf: &'a mut [u8; 64]) -> &'a [u8] {
    let args = req.strip_prefix(REFRESH_PREFIX).filter(|s| !s.contains(&0));
    return_if!(args.is_none() && req != b"detach", b"unknown\n");
    // Only refresh has a deadline. Detach waits for ownership.
    let mut rc = update_session(args);
    let mut retries = 0..100;
    while rc == BUSY && (args.is_none() || retries.next().is_some()) {
        usleep(10000);
        rc = update_session(args);
    }
    return_if!(rc == 0, b"ok\n");
    let prefix = args.map_or("err detach ", |_| "err refresh ");
    message(buf, prefix, if rc == BUSY { -EBUSY } else { rc }, "\n")
}

fn serve(client: OwnedFd) {
    let fd = client.as_raw();
    let recv = |buf: &mut [u8], flags| unsafe {
        linux!(45, 207, fd, buf.as_mut_ptr(), buf.len(), flags, 0, 0)
    };

    // SO_PEERCRED permits only root or the same effective uid.
    let mut cred = [0u32; 3];
    let mut len = core::mem::size_of_val(&cred) as u32;
    let rc = unsafe { linux!(55, 209, fd, 1, 17, cred.as_mut_ptr(), &raw mut len, 0) };
    return_if!(rc != 0 || cred[1] != 0 && cred[1] != linux::euid());
    let timeout = [1i64, 0];
    for opt in [21, 20] {
        return_if!(unsafe { linux!(54, 208, fd, 1, opt, timeout.as_ptr(), 16, 0) } != 0);
    }

    let mut req = [0u8; MAX + 1];
    let mut n = 0;
    while n <= MAX {
        let k = recv(&mut req[n..], 0);
        if k == 0 {
            let end = req[..n].iter().rposition(|b| !matches!(b, 0 | 10 | 13));
            let request = &req[..end.map_or(0, |i| i + 1)];
            send(&client, reply(request, &mut [0; 64]));
            return;
        }
        return_if!(k < 0 && k != EINTR);
        n += k.max(0) as usize;
    }
    send(&client, b"err too_large\n");
    unsafe { linux!(48, 210, fd, 1, 0, 0, 0, 0) };
    for _ in 0..16 {
        return_if!(recv(&mut req, 0x40) <= 0);
    }
}

fn cookie(fd: i32) -> Option<u64> {
    let mut value = (0u64, 8u32);
    (unsafe { linux!(55, 209, fd, 1, 57, &raw mut value.0, &raw mut value.1, 0) } == 0)
        .then_some(value.0)
}

extern "C" fn worker(_: Ptr) -> Ptr {
    while let sock @ 0.. = LISTENER.load(Acquire) {
        return_if!(cookie(sock) != Some(COOKIE.load(Acquire)), null_mut());
        let fd = unsafe { linux!(288, 242, sock, 0, 0, O_CLOEXEC, 0, 0) };
        if let Some(client) = unsafe { OwnedFd::from_raw(fd as i32) } {
            serve(client);
        } else if fd != EINTR && LISTENER.load(Acquire) == sock {
            usleep(10000);
        }
    }
    null_mut()
}

pub(super) extern "C" fn stop_agent_ipc() {
    // Only the thread taking back the listener can close it.
    // A fork child closes only its own copy of the listener.
    let raw = LISTENER.swap(STOPPED, AcqRel);
    return_if!(cookie(raw) != Some(COOKIE.load(Acquire)));
    let _fd = unsafe { OwnedFd::from_raw(raw) };
    return_if!(child(getpid()));
    // Wake a blocked accept. Closing alone leaves the syscall's reference live.
    unsafe { linux!(48, 210, raw, 2, 0, 0, 0, 0) };
}

pub(super) fn start_agent_ipc() -> bool {
    let enabled =
        bpftime_agent_injected.load(Acquire) || unsafe { (*agent_config()).enable_agent_ipc };
    return_if!(LISTENER.load(Acquire) != AVAILABLE || !enabled, false);

    // Only the winner of bind can start a worker.
    let fd = some_or_return!(socket(true), false);
    COOKIE.store(some_or_return!(cookie(fd.as_raw()), false), Release);
    let rc = unsafe { pthread_atfork(null_mut(), null_mut(), stop_agent_ipc) };
    return_if!(rc != 0, false);

    // Shutdown may have won during bind. Only publish to an available slot.
    let transfer = |from, to| LISTENER.compare_exchange(from, to, AcqRel, Acquire);
    return_if!(transfer(AVAILABLE, fd.as_raw()).is_err(), false);
    let mut tid = 0;
    let rc = unsafe { pthread_create(&mut tid, null_mut(), worker, null_mut()) };
    // On failure the local fd closes on return, unless shutdown took it first.
    return_if!(rc != 0 && transfer(fd.as_raw(), AVAILABLE).is_ok(), false);
    fd.into_raw();
    return_if!(rc != 0, false);
    unsafe { pthread_detach(tid) };
    true
}
