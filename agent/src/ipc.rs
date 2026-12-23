// SPDX-License-Identifier: MIT
use super::*;
use core::sync::atomic::AtomicI32;

const MAX: usize = 16384;
const EBUSY: i32 = 16;
const REFRESH_PREFIX: &[u8] = b"refresh ";
static LISTENER: AtomicI32 = AtomicI32::new(-1);
static LISTENER_PID: AtomicI32 = AtomicI32::new(0);
pub(super) static PENDING: AtomicBool = AtomicBool::new(false);
type Worker = unsafe extern "C" fn(Ptr) -> Ptr;
extern "C" {
    fn pthread_atfork(prepare: usize, parent: usize, child: extern "C" fn()) -> i32;
    fn pthread_create(t: &mut usize, attr: Ptr, start: Worker, arg: Ptr) -> i32;
    fn pthread_detach(t: usize) -> i32;
    fn usleep(us: u32) -> i32;
    fn geteuid() -> u32;
    fn strnlen(p: Args, limit: usize) -> usize;
}
fn close(fd: i32) {
    if fd >= 0 {
        unsafe { linux!(3, 57, fd, 0, 0, 0, 0, 0) };
    }
}
fn address(pid: i32, addr: &mut [u8; 32]) -> usize {
    // sockaddr_un, abstract address with no trailing NUL.
    addr[..2].copy_from_slice(&1u16.to_ne_bytes());
    let mut digits = NumBuffer::new();
    let name = ["bpftime-agent-", pid.format_into(&mut digits), ""];
    3 + message(&mut addr[3..], name).len()
}

// The host may have reused the descriptor. Even the fork child must check
// the parent's bound address before closing its inherited copy.
fn owns_listener(fd: i32, bound_pid: i32) -> bool {
    let mut expected = [0u8; 32];
    let n = address(bound_pid, &mut expected);
    let mut actual = [0u8; 32];
    let mut len = actual.len() as u32;
    let rc = unsafe { linux!(51, 204, fd, actual.as_mut_ptr(), &raw mut len, 0, 0, 0) };
    rc == 0 && len as usize == n && actual == expected
}

fn socket(server: bool, pid: i32) -> i32 {
    let flags = 1 | linux::O_CLOEXEC | if server { 0 } else { 0x800 };
    let fd = unsafe { linux!(41, 198, 1, flags, 0, 0, 0, 0) } as i32;
    if fd < 0 {
        return -1;
    }
    let mut addr = [0u8; 32];
    let len = address(pid, &mut addr);
    let rc = if server {
        LISTENER.store(fd, SeqCst);
        unsafe { linux!(49, 200, fd, addr.as_ptr(), len, 0, 0, 0) }
    } else {
        unsafe { linux!(42, 203, fd, addr.as_ptr(), len, 0, 0, 0) }
    };
    if rc == 0 && (!server || unsafe { linux!(50, 201, fd, 8, 0, 0, 0, 0) } == 0) {
        return fd;
    }
    if server {
        LISTENER.store(-1, SeqCst);
    }
    close(fd);
    -1
}
fn send(fd: i32, mut data: &[u8]) -> bool {
    while !data.is_empty() {
        match unsafe { linux!(44, 206, fd, data.as_ptr(), data.len(), 0x4000, 0, 0) } {
            -4 => continue, // EINTR, MSG_NOSIGNAL
            n if n > 0 => data = &data[n as usize..],
            _ => return false,
        }
    }
    true
}
pub(super) unsafe fn forward_refresh(data: Args) -> bool {
    if !data.is_null() && strnlen(data, MAX) > MAX - REFRESH_PREFIX.len() {
        return false;
    }
    let fd @ 0.. = socket(false, getpid()) else {
        return false;
    };
    let ok = send(fd, REFRESH_PREFIX) && send(fd, bytes(data));
    linux!(48, 210, fd, 1, 0, 0, 0, 0);
    close(fd);
    ok
}

fn reply<'a>(request: &CStr, buf: &'a mut [u8; 64]) -> &'a [u8] {
    let req = request.to_bytes();
    if req == b"status" {
        let mut digits = NumBuffer::new();
        return match read_agent_epoch() {
            Some(epoch) => message(buf, ["epoch_seq=", epoch.format_into(&mut digits), "\n"]),
            None => b"epoch_seq=missing\n",
        };
    }
    let (op, args, prefix) = match req {
        b"detach" | b"try_detach" | b"try detach" => (DETACH, null(), "err detach "),
        _ => match request.to_bytes_with_nul().strip_prefix(REFRESH_PREFIX) {
            Some(args) => (REFRESH, args.as_ptr().cast(), "err refresh "),
            None => return b"unknown\n",
        },
    };
    PENDING.store(true, SeqCst);
    // Detach uses the same retry budget for session contention and live callbacks.
    let update = || unsafe { update_session(op, args) };
    let mut rc = update();
    let mut retries = 0..100;
    while (rc == BUSY || op == DETACH && rc == -EBUSY)
        && !req.starts_with(b"try")
        && retries.next().is_some()
    {
        unsafe { usleep(10000) };
        rc = update();
    }
    PENDING.store(false, SeqCst);
    if rc == 0 {
        return b"ok\n";
    }
    let err = if rc == BUSY { -EBUSY } else { rc };
    message(buf, [prefix, err.format_into(&mut NumBuffer::new()), "\n"])
}
fn recv(fd: i32, buf: &mut [u8], flags: i32) -> isize {
    unsafe { linux!(45, 207, fd, buf.as_mut_ptr(), buf.len(), flags, 0, 0) }
}
fn serve(fd: i32) {
    let mut cred = [0u32; 3];
    let timeout = [1i64, 0];
    let mut len = core::mem::size_of_val(&cred) as u32;
    // SO_PEERCRED permits only root or the same effective uid.
    if unsafe { linux!(55, 209, fd, 1, 17, cred.as_mut_ptr(), &raw mut len, 0) } != 0
        || cred[1] != 0 && cred[1] != unsafe { geteuid() }
        || [21, 20]
            .iter()
            .any(|&opt| unsafe { linux!(54, 208, fd, 1, opt, timeout.as_ptr(), 16, 0) } != 0)
    {
        return;
    }
    let mut req = [0u8; MAX + 1];
    let mut n = 0;
    while n <= MAX {
        match recv(fd, &mut req[n..], 0) {
            -4 => continue,
            0 => {
                while n > 0 && matches!(req[n - 1], 0 | 10 | 13) {
                    n -= 1;
                }
                req[n] = 0;
                let request = CStr::from_bytes_with_nul(&req[..=n]).unwrap_or(c"");
                send(fd, reply(request, &mut [0; 64]));
                return;
            }
            k if k > 0 => n += k as usize,
            _ => return,
        }
    }
    send(fd, b"err too_large\n");
    unsafe { linux!(48, 210, fd, 1, 0, 0, 0, 0) };
    for _ in 0..16 {
        if recv(fd, &mut req, 0x40) <= 0 {
            break;
        }
    }
}
unsafe extern "C" fn worker(_: Ptr) -> Ptr {
    let bound_pid = LISTENER_PID.load(SeqCst);
    while let sock @ 0.. = LISTENER.load(SeqCst) {
        if getpid() != bound_pid || !owns_listener(sock, bound_pid) {
            break;
        }
        let fd = linux!(288, 242, sock, 0, 0, linux::O_CLOEXEC, 0, 0) as i32;
        if fd >= 0 {
            serve(fd);
            close(fd);
        } else if fd != -4 && LISTENER.load(SeqCst) >= 0 {
            usleep(10000);
        }
    }
    null_mut()
}
pub(super) extern "C" fn stop_agent_ipc() {
    let fd = LISTENER.swap(-1, SeqCst);
    if fd >= 0 && owns_listener(fd, LISTENER_PID.load(SeqCst)) {
        close(fd);
    }
}
pub(super) unsafe fn start_agent_ipc() -> bool {
    if !bpftime_agent_injected.load(SeqCst) && !(*agent_config()).enable_agent_ipc {
        return false;
    }
    // Claim startup once with the PID used for bind, independent of attachment.
    let pid = getpid();
    if LISTENER_PID
        .compare_exchange(0, pid, SeqCst, SeqCst)
        .is_err()
        || pthread_atfork(0, 0, stop_agent_ipc) != 0
        || socket(true, pid) < 0
    {
        return false;
    }
    let mut tid = 0;
    if pthread_create(&mut tid, null_mut(), worker, null_mut()) != 0 {
        stop_agent_ipc();
        return false;
    }
    pthread_detach(tid);
    true
}
