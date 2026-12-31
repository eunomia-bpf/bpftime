// SPDX-License-Identifier: MIT
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#![allow(unsafe_code)]
use bpftime_runtime::{btf::ITER_TASK, TaskStruct};
use core::{mem::offset_of, ptr::null_mut};
type Ptr = *mut u8;
const HDR: usize = 56;
const SEALS: isize = 0x0F;
const PROGRAM: i32 = i32::MIN;
const PID: i16 = offset_of!(TaskStruct, pid) as i16;
use std::{
    env,
    fs::File,
    io::{self, Read},
    os::fd::{AsRawFd, FromRawFd},
    process::Command,
    vec,
    vec::Vec,
};

extern "C" {
    fn syscall(n: i64, ...) -> i64;
    fn waitid(kind: i32, pid: i32, info: *mut u64, options: i32) -> i32;
    fn fork() -> i32;
    fn pause() -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
    fn getpagesize() -> i32;
    fn mmap(p: Ptr, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> Ptr;
    fn munmap(p: Ptr, n: usize) -> i32;
    fn dup(fd: i32) -> i32;
    fn dup2(a: i32, b: i32) -> i32;
    fn dup3(a: i32, b: i32, f: i32) -> i32;
    fn fcntl(fd: i32, c: i32, ...) -> i32;
}
fn ins(op: u8, regs: u8, off: i16, imm: i32) -> u64 {
    op as u64 | (regs as u64) << 8 | (off as u16 as u64) << 16 | (imm as u64) << 32
}
const SYS_BPF: i64 = if cfg!(target_arch = "x86_64") {
    321
} else {
    280
};
fn bpf(cmd: i64, attr: &[u64]) -> Result<File, i32> {
    let (ptr, len) = (attr.as_ptr(), size_of_val(attr));
    let fd = unsafe { syscall(SYS_BPF, cmd, ptr, len, 0i64, 0i64, 0i64) };
    if fd < 0 {
        Err(io::Error::last_os_error().raw_os_error().expect("errno"))
    } else {
        Ok(unsafe { File::from_raw_fd(fd as i32) })
    }
}
fn load(id: i32, code: &[u64]) -> Result<File, i32> {
    let mut a = [0u64; 16];
    a[0] = 26 | (code.len() as u64) << 32;
    a[1] = code.as_ptr() as u64;
    a[2] = c"GPL".as_ptr() as u64;
    a[8] = 28 << 32;
    a[13] = (id as u64) << 32;
    bpf(5, &a)
}
fn link(prog: &File, info: [i32; 3]) -> Result<File, i32> {
    link_raw(prog, info.as_ptr() as u64, size_of_val(&info) as u64)
}
fn link_raw(prog: &File, ptr: u64, len: u64) -> Result<File, i32> {
    bpf(28, &[prog.as_raw_fd() as u64, 28, ptr, len])
}
fn stream(fd: i32) -> Result<Vec<u8>, i32> {
    let mut out = vec![];
    bpf(33, &[fd as u64])?.read_to_end(&mut out).expect("read");
    Ok(out)
}
fn code(pid: i16, addr: u64) -> Vec<u64> {
    let i = ins;
    // Emit seq_num (including EOF), direct pid, CO-RE pid and remote word.
    let mut v = vec![
        i(0x79, 0x16, 8, 0),
        i(0x79, 0x17, 0, 0),
        i(0x79, 0x78, 0, 0),
        i(0xbf, 0x81, 0, 0),
        i(0xbf, 0x72, 0, 0),
        i(0x07, 2, 0, 16),
        i(0xb7, 3, 0, 8),
        i(0x85, 0, 0, 127),
        i(0x15, 6, 0, 0),
        i(0x61, 0x69, pid, 0),
        i(0x63, 0x9a, -16, 0),
        i(0xbf, 0xa1, 0, 0),
        i(0x07, 1, 0, -12),
        i(0xb7, 2, 0, 4),
        i(0xbf, 0x63, 0, 0),
        i(0x07, 3, 0, pid as i32),
        i(0x85, 0, 0, 113),
        i(0xbf, 0xa1, 0, 0),
        i(0x07, 1, 0, -8),
        i(0xb7, 2, 0, 8),
        i(0x18, 3, 0, addr as i32),
        i(0, 0, 0, (addr >> 32) as i32),
        i(0xbf, 0x64, 0, 0),
        i(0xb7, 5, 0, 0),
        i(0x85, 0, 0, 191),
        i(0xbf, 0x81, 0, 0),
        i(0xbf, 0xa2, 0, 0),
        i(0x07, 2, 0, -16),
        i(0xb7, 3, 0, 16),
        i(0x85, 0, 0, 127),
        i(0xb7, 0, 0, 0),
        i(0x95, 0, 0, 0),
    ];
    v[8] = i(0x15, 6, v.len() as i16 - 11, 0);
    v
}
struct Child(i32);
impl Drop for Child {
    fn drop(&mut self) {
        unsafe {
            kill(self.0, 9);
            waitpid(self.0, null_mut(), 0);
        }
    }
}
fn fork_child() -> (Child, i32) {
    let pid = unsafe { fork() };
    if pid == 0 {
        loop {
            unsafe { pause() };
        }
    }
    assert!(pid > 0);
    (Child(pid), pid)
}

#[test]
fn pidfd_rejects_exited_and_reaped_tasks() {
    let (child, pid) = fork_child();
    let pidfd = unsafe { syscall(434, pid as i64, 0i64, 0i64, 0i64, 0i64, 0i64) };
    assert!(pidfd > 0);
    let pidfd = unsafe { File::from_raw_fd(pidfd as i32) };
    let call = |info: [i32; 3]| {
        bpftime_bpf_iter::link(-1, -1, info.as_ptr() as u64, size_of_val(&info) as u32)
    };
    // Alive pidfd passes selector() and reaches prog lookup (-ENOSYS for fd -1).
    assert_eq!(call([0, 0, pidfd.as_raw_fd()]), -38);
    assert_eq!(call([0, 0, -1]), -9);
    assert_eq!(
        call([0, 0, File::open("/dev/null").expect("open").as_raw_fd()]),
        -22
    );
    // Unreaped zombie must fail with -ESRCH even though signal 0 still succeeds.
    unsafe {
        assert_eq!(kill(pid, 9), 0);
        let mut info = [0u64; 16];
        assert_eq!(waitid(1, pid, info.as_mut_ptr(), 4 | 0x1000000), 0);
    }
    assert_eq!(call([0, 0, pidfd.as_raw_fd()]), -3);
    // Reaped task must still fail with -ESRCH even on Linux 5.4 where fdinfo keeps Pid:.
    drop(child);
    assert_eq!(call([0, 0, pidfd.as_raw_fd()]), -3);
}

#[test]
fn live() {
    let Some(server) = env::var_os("BPFTIME_ITER_SERVER") else {
        return;
    };
    let status = Command::new(env::current_exe().expect("exe"))
        .env_remove("BPFTIME_ITER_SERVER")
        .env("LD_PRELOAD", server)
        .env(
            "BPFTIME_GLOBAL_SHM_NAME",
            std::format!("bpftime-iter-test-{}", std::process::id()),
        )
        .args(["--exact", "sweep", "--ignored", "--nocapture"])
        .status()
        .expect("status");
    assert!(status.success());
}
#[test]
#[ignore = "invoked by live inside the syscall server"]
fn sweep() {
    let id = ITER_TASK as i32;
    assert_eq!(
        std::fs::read("/sys/kernel/btf/vmlinux").expect("BTF"),
        bpftime_runtime::btf::VMLINUX
    );
    let value = 0xcafebabedeadbeef_u64;
    let ptr = &raw const value as u64;
    let (child, pid) = fork_child();
    let records = code(PID, ptr);
    let printf = printf_code();
    let prog = load(id, &records).expect("load");
    let prog_fd = prog.as_raw_fd();
    // Both the child record and EOF format a string on the collector's VM stack.
    {
        let printf = load(id, &printf).expect("load");
        let l = link(&printf, [0, pid, 0]).expect("link");
        assert_eq!(stream(l.as_raw_fd()).expect("read"), b"H7H7");
    }
    for (target, flags) in [(1u64, 0u64), (0, 1)] {
        let attrs = [prog_fd as u64 | target << 32, 28 | flags << 32, 0, 0];
        assert_eq!(bpf(28, &attrs).expect_err("reject invalid link"), 22);
    }
    let pidfd = unsafe { syscall(434, pid as i64, 0i64, 0i64, 0i64, 0i64, 0i64) };
    assert!(pidfd > 0);
    let pidfd = unsafe { File::from_raw_fd(pidfd as i32) };
    for info in [[0, pid, 0], [pid, 0, 0], [0, 0, pidfd.as_raw_fd()]] {
        let l = link(&prog, info).expect("link");
        let out = stream(l.as_raw_fd()).expect("read");
        let ids = (pid as u64) * 0x100000001;
        assert_eq!(out, [0, ids, value, 1].map(u64::to_ne_bytes).concat());
    }
    for (ptr, len, err) in [(0, 12, 14), (1, 12, 14), (1, 0, 22), (1, 3, 22)] {
        assert_eq!(link_raw(&prog, ptr, len).expect_err("reject raw"), err);
    }
    for (info, err) in [([0, 0, -1], 9), ([0, 0, prog_fd], 22), ([1, 1, 0], 22)] {
        assert_eq!(link(&prog, info).expect_err("reject info"), err);
    }
    let mut chase = records.clone();
    chase[9] = ins(0x79, 0x69, offset_of!(TaskStruct, group_leader) as i16, 0);
    chase[10] = ins(0x61, 0x99, offset_of!(TaskStruct, tgid) as i16, 0);
    assert_eq!(load(id, &chase).expect_err("reject chase"), 95);
    // The last four bytes are mapped. Reading a twelve-byte selector
    // must fail without publishing the prefix as a whole-host target.
    unsafe {
        let page = getpagesize() as usize;
        let base = mmap(null_mut(), page * 2, 3, 0x22, -1, 0);
        assert_ne!(base as isize, -1);
        assert_eq!(munmap(base.add(page), page), 0);
        let ptr = base.add(page - 4) as u64;
        assert_eq!(link_raw(&prog, ptr, 12).expect_err("reject page fault"), 14);
        assert_eq!(munmap(base, page), 0);
        for cmd in [28i64, 33] {
            assert_eq!(syscall(SYS_BPF, cmd, 1u64, 8u64, 0i64, 0i64, 0i64), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(14));
        }
    }
    let other = id + 1;
    let map = load(other, &[ins(0xb7, 0, 0, 0), ins(0x95, 0, 0, 0)]).expect("load");
    let other_link = link_raw(&map, 0, 0).expect("link");
    assert!(stream(other_link.as_raw_fd()).is_err());
    drop(other_link);
    drop(map);
    let info = [0, pid, 0];
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..50 {
                    let l = link(&prog, info).expect("link");
                    assert_eq!(stream(l.as_raw_fd()).expect("read").len(), 32);
                }
            });
        }
    });
    // Wait for exit without reaping. Signal 0 alone can succeed for zombies.
    unsafe {
        assert_eq!(kill(pid, 9), 0);
        let mut info = [0u64; 16];
        assert_eq!(waitid(1, pid, info.as_mut_ptr(), 4 | 0x1000000), 0); // P_PID, WEXITED | WNOWAIT
    }
    assert_eq!(link(&prog, [0, 0, pidfd.as_raw_fd()]).err(), Some(3));
    drop(child);
    assert_eq!(link(&prog, [0, 0, pidfd.as_raw_fd()]).err(), Some(3));
    let me = std::process::id() as i32;
    let info = [0, me, 0];
    let l = link(&prog, info).expect("link");
    let lfd = l.as_raw_fd();
    let mut pair = (prog, l);
    // Reader and closer use the very same descriptors. Reopen with a
    // different program and target so a mixed snapshot is observable.
    let mut reuse = 0;
    for round in 0..8 {
        let gate = std::sync::Barrier::new(2);
        let fd = pair.1.as_raw_fd();
        pair = std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                gate.wait();
                // A racing request may miss a closed slot, observe the old
                // record format, or observe the replacement on reuse.
                for _ in 0..32 {
                    if let Ok(out) = stream(fd) {
                        if out != b"H7H7" {
                            assert!(out.len() >= 56);
                            assert_eq!(out.len() % 24, 8);
                            assert_eq!(&out[..8], &[0; 8]);
                        }
                    }
                }
            });
            gate.wait();
            drop(pair);
            let (next, target) = if round % 2 == 0 {
                (printf.as_slice(), [me, 0, 0])
            } else {
                (records.as_slice(), info)
            };
            let p = load(id, next).expect("load");
            let l = link(&p, target).expect("link");
            reuse += usize::from((p.as_raw_fd(), l.as_raw_fd()) == (prog_fd, lfd));
            if round % 2 == 0 {
                assert_eq!(stream(l.as_raw_fd()).expect("read"), b"H7H7")
            }
            reader.join().expect("join");
            (p, l)
        });
    }
    assert!(reuse > 0);
    drop(pair.0);
    assert!(stream(pair.1.as_raw_fd()).expect("read").len() >= 32);
    let null = || File::open("/dev/null").expect("open");
    let p2 = load(id, &printf).expect("load").try_clone().expect("clone");
    let (l, d2, d3) = (link(&p2, [me, 0, 0]).expect("link"), null(), null());
    let lfd = l.as_raw_fd();
    unsafe {
        assert_eq!((dup2(lfd, lfd), dup3(lfd, lfd, 0)), (lfd, -1));
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(22));
        assert_eq!(dup2(lfd, d2.as_raw_fd()), d2.as_raw_fd());
        assert_eq!(dup3(lfd, d3.as_raw_fd(), 0x80000), d3.as_raw_fd());
        let (d1, d4, d5) = (
            File::from_raw_fd(dup(lfd)),
            File::from_raw_fd(fcntl(lfd, 0, 64)),
            File::from_raw_fd(fcntl(lfd, 1030, 70_000)),
        );
        assert!(d5.as_raw_fd() >= 70_000);
        drop(l);
        for d in [&d1, &d2, &d3, &d4, &d5] {
            assert_eq!(stream(d.as_raw_fd()).expect("read"), b"H7H7");
        }
        assert_eq!(dup2(null().as_raw_fd(), d2.as_raw_fd()), d2.as_raw_fd());
        let dead = d1.as_raw_fd();
        drop(d1);
        let mut reused = Vec::new();
        while {
            reused.push(null());
            reused.last().expect("fd").as_raw_fd() != dead
        } {}
        assert!(stream(d2.as_raw_fd()).is_err() && stream(dead).is_err());
    }
    // Forged sealed memfd with leaked nonce and out-of-bounds context load
    // must be rejected at both BPF_ITER_CREATE and BPF_LINK_CREATE.
    let oob = [
        ins(0x79, 0x16, 16, 0),
        ins(0xb7, 0, 0, 0),
        ins(0x95, 0, 0, 0),
    ];
    assert_eq!(load(id, &oob).expect_err("reject oob"), 95);
    let forge = |target: i32| -> File {
        use std::os::unix::fs::FileExt;
        let mut blob = [0u8; HDR];
        p2.read_exact_at(&mut blob[..8], 0).expect("read");
        blob[8..12].copy_from_slice(&target.to_ne_bytes());
        let nr = if cfg!(target_arch = "x86_64") {
            319
        } else {
            279
        };
        let fd = unsafe { syscall(nr, c"forged".as_ptr(), 3i64, 0i64, 0i64, 0i64, 0i64) as i32 };
        assert!(fd >= 0);
        let f = unsafe { File::from_raw_fd(fd) };
        let mut bytes = blob.to_vec();
        bytes.extend(oob.iter().flat_map(|w| w.to_ne_bytes()));
        f.write_all_at(&bytes, 0).expect("write");
        assert_eq!(unsafe { fcntl(fd, 1033, SEALS as i32) }, 0);
        f
    };
    assert_eq!(stream(forge(me).as_raw_fd()).err(), Some(95));
    assert_eq!(link(&forge(PROGRAM), [0, me, 0]).err(), Some(95));
}

fn printf_code() -> [u64; 16] {
    let i = ins;
    [
        i(0x79, 0x11, 0, 0),
        i(0x79, 0x11, 0, 0),
        i(0x62, 10, -8, i32::from_ne_bytes(*b"H%s\0")),
        i(0x7a, 10, -24, b'7' as i32),
        i(0xbf, 0xa2, 0, 0),
        i(0x07, 2, 0, -24),
        i(0x7b, 0x2a, -16, 0),
        i(0xbf, 0xa2, 0, 0),
        i(0x07, 2, 0, -8),
        i(0xb7, 3, 0, 4),
        i(0xbf, 0xa4, 0, 0),
        i(0x07, 4, 0, -16),
        i(0xb7, 5, 0, 8),
        i(0x85, 0, 0, 126),
        i(0xb7, 0, 0, 0),
        i(0x95, 0, 0, 0),
    ]
}
