// SPDX-License-Identifier: MIT
use super::*;

const MAX: usize = 16384;
const REFRESH_PREFIX: &[u8] = b"refresh ";
const CLOEXEC: i32 = 0x80000;
static LISTENER: AtomicI32 = AtomicI32::new(-1);
pub(super) static PENDING: AtomicBool = AtomicBool::new(false);
type Worker = unsafe extern "C" fn(Ptr) -> Ptr;
extern "C" {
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
unsafe fn socket(server: bool) -> i32 {
    let flags = 1 | CLOEXEC | if server { 0 } else { 0x800 };
    let fd = linux!(41, 198, 1, flags, 0, 0, 0, 0) as i32;
    if fd < 0 {
        return -1;
    }
    // sockaddr_un, abstract address with no trailing NUL.
    let mut addr = [0u8; 32];
    addr[..2].copy_from_slice(&1u16.to_ne_bytes());
    let p = addr.as_mut_ptr();
    let len = 3 + snprintf(p.add(3), 29, c"bpftime-agent-%d".as_ptr(), getpid());
    let rc = if server {
        linux!(49, 200, fd, p, len, 0, 0, 0)
    } else {
        linux!(42, 203, fd, p, len, 0, 0, 0)
    };
    if rc == 0 && (!server || linux!(50, 201, fd, 8, 0, 0, 0, 0) == 0) {
        return fd;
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
    let fd = socket(false);
    if fd < 0 {
        return false;
    }
    let ok = send(fd, REFRESH_PREFIX) && send(fd, bytes(data));
    linux!(48, 210, fd, 1, 0, 0, 0, 0);
    close(fd);
    ok
}

fn reply<'a>(request: &CStr, buf: &'a mut [u8; 64]) -> &'a [u8] {
    let req = request.to_bytes();
    let p = buf.as_mut_ptr();
    if req == b"status" {
        let Some(epoch) = (unsafe { read_agent_epoch() }) else {
            return b"epoch_seq=missing\n";
        };
        let n = unsafe { snprintf(p, 64, c"epoch_seq=%llu\n".as_ptr(), epoch) };
        return buf.get(..n as usize).unwrap_or_default();
    }
    let (op, args, fmt) = match req {
        b"detach" | b"try_detach" | b"try detach" => (DETACH, null(), c"err detach %d\n"),
        _ if req.starts_with(REFRESH_PREFIX) => (
            REFRESH,
            request.as_ptr().wrapping_add(REFRESH_PREFIX.len()),
            c"err refresh %d\n",
        ),
        _ => return b"unknown\n",
    };
    PENDING.store(true, SeqCst);
    // Only refresh has a deadline. Detach waits for ownership.
    let update = || unsafe { update_session(op, args) };
    let mut rc = update();
    let mut retries = 0..100;
    while rc == BUSY && !req.starts_with(b"try") && (op == DETACH || retries.next().is_some()) {
        unsafe { usleep(10000) };
        rc = update();
    }
    PENDING.store(false, SeqCst);
    if rc == 0 {
        return b"ok\n";
    }
    let n = unsafe { snprintf(p, 64, fmt.as_ptr(), if rc == BUSY { -16 } else { rc }) };
    buf.get(..n as usize).unwrap_or_default()
}
fn recv(fd: i32, buf: &mut [u8], flags: i32) -> isize {
    let len = buf.len();
    unsafe { linux!(45, 207, fd, buf.as_mut_ptr(), len, flags, 0, 0) }
}
fn serve(fd: i32) {
    let mut cred = [0u32; 3];
    let timeout = [1i64, 0];
    let mut len = core::mem::size_of_val(&cred) as u32;
    // SO_PEERCRED permits only root or the same effective uid.
    let peer = cred.as_mut_ptr();
    if unsafe { linux!(55, 209, fd, 1, 17, peer, &raw mut len, 0) } != 0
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
    while let sock @ 0.. = LISTENER.load(SeqCst) {
        let fd = linux!(288, 242, sock, 0, 0, CLOEXEC, 0, 0) as i32;
        if fd >= 0 {
            serve(fd);
            close(fd);
        } else if fd != -4 && LISTENER.load(SeqCst) >= 0 {
            usleep(10000);
        }
    }
    null_mut()
}
pub(super) unsafe fn stop_agent_ipc() {
    close(LISTENER.swap(-1, SeqCst));
}
pub(super) unsafe fn start_agent_ipc() -> bool {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !bpftime_agent_injected.load(SeqCst) && !(*agent_config()).enable_agent_ipc
        || STARTED.swap(true, SeqCst)
    {
        return false;
    }
    let fd = socket(true);
    if fd < 0 {
        return false;
    }
    LISTENER.store(fd, SeqCst);
    let mut tid = 0;
    if pthread_create(&mut tid, null_mut(), worker, null_mut()) != 0 {
        stop_agent_ipc();
        return false;
    }
    pthread_detach(tid);
    true
}
