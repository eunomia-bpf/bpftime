// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use bpftime_attach_common::btf::{Btf, VMLINUX};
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
    fn getpid() -> i32;
    fn fork() -> i32;
    fn pause() -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
}
fn ins(op: u8, regs: u8, off: i16, imm: i32) -> u64 {
    op as u64 | (regs as u64) << 8 | (off as u16 as u64) << 16 | (imm as u64) << 32
}
fn bpf(cmd: i64, attr: &[u64]) -> Result<File, i32> {
    let fd = unsafe {
        syscall(
            nr(321, 280),
            cmd,
            attr.as_ptr(),
            size_of_val(attr),
            0i64,
            0i64,
            0i64,
        )
    };
    if fd < 0 {
        Err(io::Error::last_os_error().raw_os_error().unwrap())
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
fn link(prog: &File, ptr: u64, len: u64) -> Result<File, i32> {
    bpf(28, &[prog.as_raw_fd() as u64, 28, ptr, len])
}
fn stream(fd: i32) -> Result<Vec<u8>, i32> {
    let mut out = vec![];
    bpf(33, &[fd as u64])?.read_to_end(&mut out).unwrap();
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
#[test]
#[forbid(unsafe_code)]
fn direct_reads_require_nonnull_task_and_stop_at_pointer_fields() {
    let mut layout = Layout::EMPTY;
    layout.size = 256;
    layout.pid = 32;
    layout.comm = 64;
    let check = |v: &[u64]| {
        check::loads(
            &v.iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>(),
            &mut vec![0; v.len()],
            &layout,
        )
    };
    for op in [0x06, 0x0d, 0x86, 0x96, 0xe5, 0xf6] {
        assert!(!check(&[ins(op, 0, 0, 0), ins(0x95, 0, 0, 0)]));
    }
    let mut v = code(32, 0);
    v.insert(9, ins(0xbf, 0x66, 0, 0));
    assert!(check(&v));
    v[9] = ins(0xbf, 0x66, 32, 0); // MOVSX is not a pointer copy.
    assert!(!check(&v));
    let mut v = code(32, 0);
    assert!(check(&v));
    assert!(check(&code(76, 0))); // final four bytes of comm
    assert!(!check(&code(77, 0)));
    assert!(!check(&code(33, 0))); // straddles pid
    v[9] = ins(0x79, 0x69, 48, 0); // task->real_parent
    assert!(!check(&v)); // even without the second dereference
    v[10] = ins(0x61, 0x99, 4, 0);
    assert!(!check(&v));
    assert!(!check(&code(254, 0)));
    assert!(!check(&[ins(0x79, 0x16, 8, 0), ins(0x61, 0x60, 4, 0)]));
}

#[test]
#[forbid(unsafe_code)]
fn selector_requires_a_complete_bounded_copy() {
    let info = [0u32, 42, 0, 0];
    let addr = info.as_ptr() as u64;
    assert_eq!(selector(addr, 8), Ok(42));
    assert_eq!(selector(addr, 20), Err(-14));
    assert_eq!(selector(1, 12), Err(-14));
    assert_eq!(selector(0, 12), Err(-14));
    assert_eq!(selector(0, 0), Ok(0));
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

#[test]
fn live() {
    if env::var_os("BPFTIME_ITER_SERVER").is_none() {
        return;
    }
    let status = Command::new(env::current_exe().unwrap())
        .env_remove("BPFTIME_ITER_SERVER")
        .env("LD_PRELOAD", env::var_os("BPFTIME_ITER_SERVER").unwrap())
        .env(
            "BPFTIME_GLOBAL_SHM_NAME",
            std::format!("bpftime-iter-test-{}", std::process::id()),
        )
        .args(["--exact", "linux::tests::sweep", "--ignored", "--nocapture"])
        .status()
        .unwrap();
    assert!(status.success());
}
#[test]
#[ignore = "invoked by live inside the syscall server"]
fn sweep() {
    unsafe {
        let bytes = std::fs::read(VMLINUX.to_str().unwrap()).unwrap();
        let b = Btf::parse(&bytes).unwrap();
        let id = b.function(c"bpf_iter_task").unwrap() as i32;
        let layout = Layout::resolve(id as u32).unwrap();
        assert!(layout.size > 0);
        let tid = b.structure(c"task_struct").unwrap();
        assert_eq!(layout.pid, b.member(tid, c"pid").unwrap().0);
        let value = 0xcafebabedeadbeef_u64;
        let ptr = &raw const value as u64;
        let pid = fork();
        if pid == 0 {
            loop {
                pause();
            }
        }
        assert!(pid > 0);
        let child = Child(pid);
        let prog = load(id, &code(layout.pid as i16, ptr)).unwrap();
        // Both the child record and EOF format a string on the collector's VM stack.
        {
            let printf = load(id, &printf_code()).unwrap();
            let info = [0, pid, 0];
            let l = link(&printf, info.as_ptr() as u64, 12).unwrap();
            assert_eq!(stream(l.as_raw_fd()).unwrap(), b"H7H7");
        }
        for (target, flags) in [(1u64, 0u64), (0, 1)] {
            let attrs = [
                prog.as_raw_fd() as u64 | target << 32,
                28 | flags << 32,
                0,
                0,
            ];
            assert_eq!(bpf(28, &attrs).unwrap_err(), 22);
        }
        let pidfd = syscall(434, pid as i64, 0i64, 0i64, 0i64, 0i64, 0i64);
        assert!(pidfd > 0);
        let pidfd = File::from_raw_fd(pidfd as i32);
        for info in [[0, pid, 0], [pid, 0, 0], [0, 0, pidfd.as_raw_fd()]] {
            let l = link(&prog, info.as_ptr() as u64, 12).unwrap();
            let out = stream(l.as_raw_fd()).unwrap();
            let ids = (pid as u64) * 0x100000001;
            assert_eq!(out, [0, ids, value, 1].map(u64::to_ne_bytes).concat());
        }
        for (ptr, len, err) in [(0, 12, 14), (1, 12, 14), (1, 0, 22), (1, 3, 22)] {
            assert_eq!(link(&prog, ptr, len).unwrap_err(), err);
        }
        for (info, err) in [
            ([0, 0, -1], 9),
            ([0, 0, prog.as_raw_fd()], 22),
            ([1, 1, 0], 22),
        ] {
            assert_eq!(link(&prog, info.as_ptr() as u64, 12).unwrap_err(), err);
        }
        let mut chase = code(layout.pid as i16, ptr);
        let offset = |member| b.member(tid, member).unwrap().0 as i16;
        chase[9] = ins(0x79, 0x69, offset(c"real_parent"), 0);
        chase[10] = ins(0x61, 0x99, offset(c"tgid"), 0);
        assert_eq!(load(id, &chase).unwrap_err(), 95);
        // The last four bytes are mapped. Reading a twelve-byte selector
        // must fail without publishing the prefix as a whole-host target.
        extern "C" {
            fn getpagesize() -> i32;
            fn mmap(p: Ptr, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> Ptr;
            fn munmap(p: Ptr, n: usize) -> i32;
        }
        let page = getpagesize() as usize;
        let base = mmap(null_mut(), page * 2, 3, 0x22, -1, 0);
        assert_ne!(base as isize, -1);
        assert_eq!(munmap(base.add(page), page), 0);
        assert_eq!(link(&prog, base.add(page - 4) as u64, 12).unwrap_err(), 14);
        assert_eq!(munmap(base, page), 0);
        for cmd in [28i64, 33] {
            assert_eq!(syscall(nr(321, 280), cmd, 1u64, 8u64, 0i64, 0i64, 0i64), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(14));
        }
        let other = b.function(c"bpf_iter_bpf_map").unwrap() as i32;
        assert!(other > 0);
        let map = load(other, &[ins(0xb7, 0, 0, 0), ins(0x95, 0, 0, 0)]).unwrap();
        let other_link = link(&map, 0, 0).unwrap();
        assert!(stream(other_link.as_raw_fd()).is_err());
        drop(other_link);
        drop(map);
        let info = [0, pid, 0];
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        let l = link(&prog, info.as_ptr() as u64, 12).unwrap();
                        assert_eq!(stream(l.as_raw_fd()).unwrap().len(), 32);
                    }
                });
            }
        });
        drop(child);
        let dead = [0, 0, pidfd.as_raw_fd()];
        assert_eq!(link(&prog, dead.as_ptr() as u64, 12).unwrap_err(), 3);
        let info = [0, getpid(), 0];
        let l = link(&prog, info.as_ptr() as u64, 12).unwrap();
        let (pfd, lfd) = (prog.as_raw_fd(), l.as_raw_fd());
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
                let next = if round % 2 == 0 {
                    printf_code()
                } else {
                    code(layout.pid as i16, ptr)
                };
                let p = load(id, &next).unwrap();
                let tid = [getpid(), 0, 0];
                let target = if round % 2 == 0 { &tid } else { &info };
                let l = link(&p, target.as_ptr() as u64, 12).unwrap();
                reuse += usize::from((p.as_raw_fd(), l.as_raw_fd()) == (pfd, lfd));
                if round % 2 == 0 {
                    assert_eq!(stream(l.as_raw_fd()).unwrap(), b"H7H7")
                }
                reader.join().unwrap();
                (p, l)
            });
        }
        assert!(reuse > 0);
        drop(pair.0);
        assert!(stream(pair.1.as_raw_fd()).unwrap().len() >= 32);
    }
}

fn printf_code() -> Vec<u64> {
    let i = ins;
    vec![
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
