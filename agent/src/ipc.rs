// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;
use linux::{OwnedFd, EBUSY, O_CLOEXEC};

const EINTR: isize = -4;
const MAX: usize = 16384;
const REFRESH_PREFIX: &[u8] = b"refresh ";

// A failed start can retry. Shutdown permanently closes admission.
const AVAILABLE: i32 = -1;
const STOPPED: i32 = -2;

static COOKIE: AtomicU64 = AtomicU64::new(0);
static LISTENER: AtomicI32 = AtomicI32::new(AVAILABLE);
pub(super) static PENDING: AtomicBool = AtomicBool::new(false);

type Worker = extern "C" fn(Ptr) -> Ptr;

unsafe extern "C" {
    fn pthread_create(t: &mut usize, attr: Ptr, start: Worker, arg: Ptr) -> i32;
    fn pthread_detach(t: usize) -> i32;
    fn pthread_atfork(before: Ptr, parent: Ptr, child: extern "C" fn()) -> i32;
    safe fn usleep(us: u32) -> i32;
    safe fn geteuid() -> u32;
}

fn message<'a>(buf: &'a mut [u8], prefix: &str, n: impl Into<i128>, suffix: &str) -> &'a [u8] {
    let mut digits = core::fmt::NumBuffer::new();
    let mut len = 0;
    for part in [prefix, n.into().format_into(&mut digits), suffix] {
        let dst = some_or_return!(buf.get_mut(len..len + part.len()), &[]);
        dst.copy_from_slice(part.as_bytes());
        len += part.len();
    }
    &buf[..len]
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
    if !server {
        let rc = unsafe { linux!(42, 203, raw, addr.as_ptr(), len, 0, 0, 0) };
        return (rc == 0).then_some(fd);
    }
    let rc = unsafe { linux!(49, 200, raw, addr.as_ptr(), len, 0, 0, 0) };
    return_if!(rc != 0, None);
    (unsafe { linux!(50, 201, raw, 8, 0, 0, 0, 0) } == 0).then_some(fd)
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
    let args = req.strip_prefix(REFRESH_PREFIX);
    let prefix = match req {
        b"detach" | b"try_detach" | b"try detach" => "err detach ",
        _ if args.is_some() && !req.contains(&0) => "err refresh ",
        _ => return b"unknown\n",
    };
    PENDING.store(true, SeqCst);
    // Only refresh has a deadline. Detach waits for ownership.
    let mut rc = update_session(args);
    let mut retries = 0..100;
    while rc == BUSY && !req.starts_with(b"try") && (args.is_none() || retries.next().is_some()) {
        usleep(10000);
        rc = update_session(args);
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

    // SO_PEERCRED permits only root or the same effective uid.
    let mut cred = [0u32; 3];
    let mut len = core::mem::size_of_val(&cred) as u32;
    let rc = unsafe { linux!(55, 209, fd, 1, 17, cred.as_mut_ptr(), &raw mut len, 0) };
    return_if!(rc != 0 || cred[1] != 0 && cred[1] != geteuid());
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

// SO_COOKIE distinguishes the listener from a host fd reusing its number.
fn cookie(fd: i32) -> Option<u64> {
    let mut id = 0u64;
    let mut n = size_of::<u64>() as u32;
    let rc = unsafe { linux!(55, 209, fd, 1, 57, &raw mut id, &raw mut n, 0) };
    (rc == 0 && id != 0).then_some(id)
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
    // Only the thread taking back the listener can close it. A fork child
    // must never shut down the shared socket in its parent.
    let fd = LISTENER.swap(STOPPED, AcqRel);
    return_if!(fd < 0 || cookie(fd) != Some(COOKIE.load(Acquire)));
    if !child(getpid()) {
        // Wake a blocked accept. Closing alone leaves the syscall's reference live.
        unsafe { linux!(48, 210, fd, 2, 0, 0, 0, 0) };
    }
    drop(unsafe { OwnedFd::from_raw(fd) });
}

pub(super) fn start_agent_ipc() -> bool {
    return_if!(LISTENER.load(Acquire) != AVAILABLE, false);
    let enabled =
        bpftime_agent_injected.load(Acquire) || unsafe { (*agent_config()).enable_agent_ipc };
    return_if!(!enabled, false);

    // Only the winner of bind can start a worker.
    let fd = some_or_return!(socket(true), false);
    let raw = fd.as_raw();
    let id = some_or_return!(cookie(raw), false);
    let register = || unsafe { pthread_atfork(null_mut(), null_mut(), stop_agent_ipc) };
    return_if!(COOKIE.load(Acquire) == 0 && register() != 0, false);
    COOKIE.store(id, Release);

    // Shutdown may have won during bind. Only publish to an available slot.
    let transfer = |from, to| LISTENER.compare_exchange(from, to, AcqRel, Acquire);
    return_if!(transfer(AVAILABLE, raw).is_err(), false);
    let mut tid = 0;
    let rc = unsafe { pthread_create(&mut tid, null_mut(), worker, null_mut()) };
    // On failure the local fd closes on return, unless shutdown took it first.
    return_if!(rc != 0 && transfer(raw, AVAILABLE).is_ok(), false);
    fd.into_raw();
    return_if!(rc != 0, false);
    unsafe { pthread_detach(tid) };
    true
}

#[test]
fn bind_failure_allows_retry() {
    let occupied = socket(true).unwrap();
    assert!(!start_agent_ipc());
    assert_eq!(COOKIE.load(Acquire), 0);
    assert_eq!(LISTENER.load(Acquire), AVAILABLE);
    drop(occupied);
    assert!(start_agent_ipc());
    stop_agent_ipc();
    assert!(!start_agent_ipc());
    assert_eq!(LISTENER.load(Acquire), STOPPED);
    assert!(socket(false).is_none());
}
