// SPDX-License-Identifier: MIT
use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

unsafe extern "C" {
    fn syscall(n: i64, ...) -> i64;
    fn dup2(fd: i32, to: i32) -> i32;
    fn dup3(fd: i32, to: i32, flags: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn __errno_location() -> *mut i32;
}

const BPF: i64 = if cfg!(target_arch = "x86_64") {
    321
} else {
    280
};

fn main() {
    const TOKEN_CREATE: i32 = 36;
    const PROG_LOAD: i32 = 5;

    // The native object must resolve get_current_pid_tgid in the consumer.
    let code = [0x0000_000e_0000_0085u64, 0x95];
    let mut attr = [0u64; 18];
    attr[0] = 1 | (code.len() as u64) << 32;
    attr[1] = code.as_ptr() as u64;
    attr[2] = c"GPL".as_ptr() as u64;
    unsafe {
        let errno = __errno_location();
        let probe = syscall(BPF, TOKEN_CREATE, 0u64, 0usize);
        let probe_error = *errno;
        let fd = syscall(BPF, PROG_LOAD, attr.as_mut_ptr(), size_of_val(&attr));
        let load_error = *errno;
        assert_eq!((probe, probe_error), (-1, 22));
        assert!(fd >= 0, "load failed with errno {load_error}");
        if let Some(host) = std::env::args_os().nth(1) {
            assert!(std::process::Command::new(host)
                .arg(fd.to_string())
                .env_remove("LD_PRELOAD")
                .status()
                .unwrap()
                .success());
        }
        drop(OwnedFd::from_raw_fd(fd as i32));
        assert_eq!(load_error, 0, "successful load retained the probe error");
    }
    check_dup();
}

fn check_dup() {
    const F_GETFD: i32 = 1;
    const F_GETFL: i32 = 3;
    const ENOSPC: i32 = 28;
    let map = |entries: u32| unsafe {
        let attr = [2u32, 4, 4, entries]; // Array of u32.
        let fd = syscall(BPF, 0, attr.as_ptr(), size_of_val(&attr)) as i32;
        assert!(fd >= 0);
        OwnedFd::from_raw_fd(fd)
    };
    let src = map(1);
    let fd = src.as_raw_fd();
    let null = File::options().write(true).open("/dev/null").unwrap();
    unsafe {
        // Outside the 128-slot table. A replacement with the read-only
        // map placeholder would also change the file status flags.
        assert_eq!(dup2(null.as_raw_fd(), 200), 200);
        let _target = OwnedFd::from_raw_fd(200);
        let flags = fcntl(200, F_GETFL);
        let check = |rc| {
            assert_eq!((rc, *__errno_location()), (-1, ENOSPC));
            assert_eq!(fcntl(200, F_GETFD), 0);
            assert_eq!(fcntl(200, F_GETFL), flags);
        };
        check(dup3(fd, 200, 0));
        check(dup2(fd, 200));

        let dst = map(2);
        let to = dst.as_raw_fd();
        let lookup = |fd: i32, key: u32| {
            let mut value = 0u32;
            let attr = [fd as u64, &raw const key as u64, &raw mut value as u64, 0];
            syscall(BPF, 1, attr.as_ptr(), size_of_val(&attr))
        };
        assert_eq!((dup3(fd, to, 1), *__errno_location()), (-1, 22));
        assert_eq!(lookup(to, 1), 0); // Only the original map has key 1.
        assert_eq!(dup2(fd, to), to);
        assert_eq!(lookup(to, 1), -1);
        assert_eq!(lookup(to, 0), 0);
        assert_eq!(dup3(fd, null.as_raw_fd(), 0), null.as_raw_fd());
        assert_eq!(lookup(null.as_raw_fd(), 0), 0);
    }
}
