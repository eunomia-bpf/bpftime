// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
extern crate std;
use super::*;
const PID: i16 = offset_of!(TaskStruct, pid) as i16;
use std::{
    env,
    fs::File,
    io::{self, Read},
    os::fd::{AsRawFd, FromRawFd},
    process::Command,
    sync::{atomic::AtomicBool, Barrier},
    vec,
    vec::Vec,
};

extern "C" {
    fn syscall(n: i64, ...) -> i64;
    fn dup(fd: i32) -> i32;
    fn dup2(fd: i32, to: i32) -> i32;
    fn dup3(fd: i32, to: i32, flags: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32;
    fn waitid(kind: i32, pid: i32, info: *mut u64, options: i32) -> i32;
    fn fork() -> i32;
    fn pause() -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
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
fn link(prog: &File, info: [i32; 3]) -> Result<File, i32> {
    link_raw(prog, info.as_ptr() as u64, size_of_val(&info) as u64)
}
fn link_raw(prog: &File, ptr: u64, len: u64) -> Result<File, i32> {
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
fn direct_reads_require_nonnull_task_and_stop_at_pointer_fields() {
    let check = |v: &[u64]| {
        check::loads(
            &v.iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>(),
            &mut vec![0; v.len()],
        )
    };
    for op in [0x06, 0x0d, 0x86, 0x96, 0xe5, 0xf6] {
        assert!(!check(&[ins(op, 0, 0, 0), ins(0x95, 0, 0, 0)]));
    }
    let mut v = code(PID, 0);
    v.insert(9, ins(0xbf, 0x66, 0, 0));
    assert!(check(&v));
    v[9] = ins(0xbf, 0x66, 32, 0); // MOVSX is not a pointer copy.
    assert!(!check(&v));
    let mut v = code(PID, 0);
    assert!(check(&v));
    assert!(check(&code(offset_of!(TaskStruct, comm) as i16 + 12, 0))); // final four bytes of comm
    assert!(!check(&code(offset_of!(TaskStruct, comm) as i16 + 13, 0)));
    assert!(!check(&code(PID + 1, 0))); // straddles pid
    v[9] = ins(0x79, 0x69, offset_of!(TaskStruct, group_leader) as i16, 0);
    assert!(!check(&v)); // even without the second dereference
    v[10] = ins(0x61, 0x99, 4, 0);
    assert!(!check(&v));
    assert!(!check(&code(254, 0)));
    assert!(!check(&[ins(0x79, 0x16, 8, 0), ins(0x61, 0x60, 4, 0)]));
}

#[test]
fn selector_requires_a_complete_bounded_copy() {
    let info = [0u32, 42, 0, 0];
    let addr = info.as_ptr() as u64;
    assert_eq!(selector(addr, 8), Ok(42));
    assert_eq!(selector(addr, 20), Err(-14));
    assert_eq!(selector(1, 12), Err(-14));
    assert_eq!(selector(0, 12), Err(-14));
    assert_eq!(selector(0, 0), Ok(0));
}

#[test]
fn plain_dup_survives_continuous_replacement() {
    let plain = File::open("/dev/zero").unwrap();
    let dest = File::open("/dev/null").unwrap();
    let (src, dst) = (plain.as_raw_fd(), dest.as_raw_fd());
    let copy = || {
        assert_eq!(
            replace(src, dst, || unsafe { dup2(src, dst) }, || unreachable!()),
            dst
        );
        unsafe { dup(dst) }
    };
    let fd = duplicate(
        dst,
        copy,
        |fd| drop(unsafe { File::from_raw_fd(fd) }),
        |_, _| unreachable!(),
    );
    assert!(fd >= 0);
    assert_eq!(unsafe { File::from_raw_fd(fd) }.read(&mut [1]).unwrap(), 1);
}

fn publish_program(prog: i32) {
    let code = [ins(0xb7, 0, 0, 0), ins(0x95, 0, 0, 0)].map(u64::to_ne_bytes);
    let p = unsafe { iter_prepare(prog, c"race", code.as_flattened()) }.unwrap();
    Lease::new(p).unwrap().publish(prog, PROGRAM);
}

fn two_links() -> [File; 2] {
    let program = File::open("/dev/null").unwrap();
    let prog = program.as_raw_fd();
    publish_program(prog);
    let links = [1, 2].map(|pid| {
        let fd = unsafe { linux!(319, 279, c"iter/task".as_ptr(), 1, 0, 0, 0, 0) } as i32;
        assert!(fd >= 0);
        assert_eq!(super::link(fd, prog, [0, pid].as_ptr() as u64, 8), fd);
        unsafe { File::from_raw_fd(fd) }
    });
    close(prog);
    links
}

fn install(from: i32, to: i32) {
    let same = || {
        let inode = |fd| linux::stat(fd, c"").map(|st| st[1]);
        Some(inode(from)? == inode(to)?)
    };
    assert_eq!(replace(from, to, || unsafe { dup2(from, to) }, same), to);
}

#[test]
fn replacement_preserves_a_program_only_if_it_wins() {
    for (change_source, matched, expected) in [
        (false, Some(false), Some(PROGRAM)),
        (false, None, Some(PROGRAM)),
        (true, None, Some(PROGRAM)),
        (false, Some(true), Some(1)),
        (true, Some(true), None),
    ] {
        let links = two_links();
        let [src, dst] = links.each_ref().map(AsRawFd::as_raw_fd);
        let plain = File::open("/dev/null").unwrap();
        let fd = plain.as_raw_fd();
        let copy = || {
            // A match means dup2 ran after the program was installed.
            let copy = || unsafe { dup2(src, dst) };
            let early = (matched != Some(true)).then(copy);
            std::thread::scope(|s| {
                s.spawn(|| {
                    close(dst);
                    assert_eq!(unsafe { dup2(fd, dst) }, dst);
                    publish_program(dst);
                    if change_source {
                        install(fd, src);
                    }
                });
            });
            early.unwrap_or_else(copy)
        };
        assert_eq!(replace(src, dst, copy, || matched), dst);
        assert_eq!(Lease::get(dst).map(|(_, target)| target), expected);
        install(fd, dst);
        assert!(Lease::get(dst).is_none());
        close(src);
    }
}

#[test]
fn copied_link_survives_the_last_registered_close() {
    let [first, second] = two_links();
    let source = File::open("/dev/null").unwrap();
    let dest = File::open("/dev/null").unwrap();
    let (src, dst) = (source.as_raw_fd(), dest.as_raw_fd());
    let first = first.as_raw_fd();
    install(first, src);
    let copy = || {
        // The outer replacement pinned the first link. Only src owns the
        // second when the kernel copies it, and even src drops it before fstat.
        install(second.as_raw_fd(), src);
        close(second.as_raw_fd());
        drop(second);
        let rc = unsafe { dup2(src, dst) };
        install(first, src);
        rc
    };
    assert_eq!(replace(src, dst, copy, || unreachable!()), dst);
    let (link, target) = Lease::get(dst).unwrap();
    assert_eq!(target, 2);
    assert_eq!(link.refs(), 2); // Only dst and this lookup own the revived link.
    drop(link);
    close(dst);
    assert!(Lease::get(dst).is_none());
    drop(dest);
    [first, src].into_iter().for_each(close);
}

#[test]
fn replacement_preserves_the_copied_link() {
    use std::os::unix::fs::MetadataExt;
    let links = two_links();
    let [first, second] = links.each_ref().map(AsRawFd::as_raw_fd);
    let inodes = links.each_ref().map(|f| f.metadata().unwrap().ino());
    let source = File::open("/dev/null").unwrap();
    let src = source.as_raw_fd();
    const WORKERS: usize = 4;
    let start = Barrier::new(WORKERS + 1);
    let finished = AtomicBool::new(false);
    install(first, src);
    let drops = std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            while !finished.load(Acquire) {
                install(second, src);
                install(first, src);
            }
        });
        let workers = [(); WORKERS].map(|_| {
            scope.spawn(|| {
                let dest = File::open("/dev/null").unwrap();
                let dst = dest.as_raw_fd();
                let mut drops = 0;
                start.wait();
                for _ in 0..10_000 {
                    install(src, dst);
                    let inode = dest.metadata().unwrap().ino();
                    if let Some((_, target)) = Lease::get(dst) {
                        assert_eq!(inode, inodes[target as usize - 1]);
                    } else {
                        drops += 1;
                    }
                }
                close(dst);
                drops
            })
        });
        let results = workers.map(|w| w.join());
        finished.store(true, Release);
        results.into_iter().map(Result::unwrap).sum::<usize>()
    });
    [first, second, src].into_iter().for_each(close);
    assert_eq!(drops, 0);
}

#[test]
fn replacement_does_not_forward_a_stale_source() {
    let files = [(); 4].map(|_| File::open("/dev/null").unwrap());
    let [plain, src, dst, other] = files.each_ref().map(AsRawFd::as_raw_fd);
    let code = [ins(0xb7, 0, 0, 0), ins(0x95, 0, 0, 0)].map(u64::to_ne_bytes);
    let prog = unsafe { iter_prepare(src, c"race", code.as_flattened()) }.unwrap();
    Lease::new(prog).unwrap().publish(src, 1);
    let copy = || unsafe { dup2(src, dst) };
    // The plain copy wins over a link, then its source changes before comparison.
    let overlap = || {
        assert_eq!(replace(src, dst, copy, || Some(true)), dst);
        assert!(Lease::get(dst).is_some());
        let rc = unsafe { dup2(plain, dst) };
        let change = || unsafe { dup2(other, plain) };
        assert_eq!(replace(other, plain, change, || unreachable!()), plain);
        // The writer installed the plain file before its source changed.
        // A mismatch cannot justify the link still registered on dst.
        let copy = duplicate(
            dst,
            || unsafe { dup(dst) },
            |fd| drop(unsafe { File::from_raw_fd(fd) }),
            |_, _| Some(false),
        );
        assert!(copy >= 0);
        let file = unsafe { File::from_raw_fd(copy) };
        assert!(Lease::get(file.as_raw_fd()).is_none());
        rc
    };
    assert_eq!(replace(plain, dst, overlap, || Some(false)), dst);
    assert!(Lease::get(dst).is_none());

    assert_eq!(replace(src, dst, copy, || unreachable!()), dst);
    assert!(Lease::get(dst).is_some());

    // Replace src after it was pinned but before the kernel copies it.
    let overwrite = || {
        let rc = unsafe { dup2(plain, src) };
        // Also copy while the source writer has yet to publish its change.
        let pending = || unsafe { dup2(src, other) };
        assert_eq!(replace(src, other, pending, || unreachable!()), other);
        assert!(Lease::get(other).is_none());
        rc
    };
    let race = || {
        assert_eq!(replace(plain, src, overwrite, || unreachable!()), src);
        copy()
    };
    assert_eq!(replace(src, dst, race, || Some(true)), dst);
    assert!(Lease::get(dst).is_none());
}

#[test]
fn replacement_stops_on_mismatch_when_both_descriptors_change() {
    for matched in [Some(false), None] {
        let files = [(); 3].map(|_| File::open("/dev/null").unwrap());
        let [link, src, dst] = files.each_ref().map(AsRawFd::as_raw_fd);
        let code = [ins(0xb7, 0, 0, 0), ins(0x95, 0, 0, 0)].map(u64::to_ne_bytes);
        let prog = unsafe { iter_prepare(link, c"race", code.as_flattened()) }.unwrap();
        Lease::new(prog).unwrap().publish(link, 1);
        let race = || {
            let install = |to| unsafe { dup2(link, to) };
            assert_eq!(replace(link, dst, || install(dst), || Some(true)), dst);
            let rc = unsafe { dup2(src, dst) };
            assert_eq!(replace(link, src, || install(src), || unreachable!()), src);
            rc
        };
        let checks = core::cell::Cell::new(0);
        let compare = || {
            checks.set(checks.get() + 1);
            matched
        };
        assert_eq!(replace(src, dst, race, compare), dst);
        assert_eq!(checks.get(), 1);
        assert!(Lease::get(dst).is_none());
        [link, src, dst].into_iter().for_each(close);
    }
}

#[test]
fn replacement_revalidates_a_changed_source() {
    let files = [(); 4].map(|_| File::open("/dev/null").unwrap());
    let [first, second, src, dst] = files.each_ref().map(AsRawFd::as_raw_fd);
    let code = [ins(0xb7, 0, 0, 0), ins(0x95, 0, 0, 0)].map(u64::to_ne_bytes);
    let prog = unsafe { iter_prepare(first, c"race", code.as_flattened()) }.unwrap();
    Lease::new(prog).unwrap().publish(first, 1);
    Lease::get(first).unwrap().0.publish(second, 2);
    let install = |fd, to| {
        assert_eq!(
            replace(fd, to, || unsafe { dup2(fd, to) }, || unreachable!()),
            to
        );
    };
    for (matched, expected) in [(Some(true), Some(2)), (Some(false), None), (None, None)] {
        install(first, src);
        install(first, dst);
        let race = || {
            // Only the mismatch copies the old source before the other writer.
            let copy = || unsafe { dup2(src, dst) };
            let early = (matched == Some(false)).then(copy);
            std::thread::scope(|s| s.spawn(|| install(second, src)).join().unwrap());
            early.unwrap_or_else(copy)
        };
        let checks = core::cell::Cell::new(0);
        let compare = || {
            // Reinstall the same file during the first comparison, then let
            // the source stabilize without replaying the destination copy.
            if checks.replace(checks.get() + 1) == 0 {
                install(second, src);
            }
            matched
        };
        assert_eq!(replace(src, dst, race, compare), dst);
        assert_eq!(Lease::get(dst).map(|(_, target)| target), expected);
        assert_eq!(checks.get(), if matched == Some(true) { 2 } else { 1 });
    }
    [first, second, src, dst].into_iter().for_each(close);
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
    let Some(server) = env::var_os("BPFTIME_ITER_SERVER") else {
        return;
    };
    let status = Command::new(env::current_exe().unwrap())
        .env_remove("BPFTIME_ITER_SERVER")
        .env("LD_PRELOAD", server)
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
    let id = ITER_TASK as i32;
    assert_eq!(
        std::fs::read("/sys/kernel/btf/vmlinux").unwrap(),
        bpftime_runtime::btf::VMLINUX
    );
    let value = 0xcafebabedeadbeef_u64;
    let ptr = &raw const value as u64;
    let pid = unsafe { fork() };
    if pid == 0 {
        loop {
            unsafe { pause() };
        }
    }
    assert!(pid > 0);
    let child = Child(pid);
    let records = code(PID, ptr);
    let printf = printf_code();
    let prog = load(id, &records).unwrap();
    let prog_fd = prog.as_raw_fd();
    // Both the child record and EOF format a string on the collector's VM stack.
    {
        let printf = load(id, &printf).unwrap();
        let l = link(&printf, [0, pid, 0]).unwrap();
        let fd = l.as_raw_fd();
        assert_eq!(stream(fd).unwrap(), b"H7H7");
        let dest = File::open("/dev/null").unwrap();
        let to = dest.as_raw_fd();
        let plain = File::open("/dev/zero").unwrap();
        unsafe {
            assert_eq!(dup2(fd, to), to);
            assert_eq!(dup3(-1, to, 0), -1);
            assert_eq!(stream(to).unwrap(), b"H7H7");
            assert_eq!(dup2(plain.as_raw_fd(), to), to);
            assert!(stream(to).is_err());
            assert_eq!(dup3(fd, to, 0), to);
            assert_eq!(dup2(to, to), to);
        }
        // Replace the source while copying it. Each copy must agree with
        // its kernel backing: an empty memfd for a link, /dev/zero otherwise.
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..512 {
                    assert_eq!(unsafe { dup2(plain.as_raw_fd(), to) }, to);
                    assert_eq!(unsafe { dup3(fd, to, 0) }, to);
                }
            });
            for _ in 0..128 {
                assert_eq!(unsafe { dup2(fd, to) }, to);
                for copy in unsafe { [dup(to), fcntl(to, 0, 0), fcntl(to, 1030, 0)] } {
                    assert!(copy >= 0);
                    let mut file = unsafe { File::from_raw_fd(copy) };
                    assert_eq!(stream(copy).is_ok(), file.read(&mut [0]).unwrap() == 0);
                }
            }
        });
        let copies = unsafe { [dup(fd), fcntl(fd, 0, 0), fcntl(fd, 1030, 0)] };
        drop(l);
        drop(printf);
        assert!(stream(fd).is_err());
        for copy in copies {
            assert!(copy >= 0);
            assert_eq!(stream(copy).unwrap(), b"H7H7");
            drop(unsafe { File::from_raw_fd(copy) });
            assert!(stream(copy).is_err());
        }
        assert_eq!(stream(to).unwrap(), b"H7H7");
        drop(dest);
        assert!(stream(to).is_err());
    }
    for (target, flags) in [(1u64, 0u64), (0, 1)] {
        let attrs = [prog_fd as u64 | target << 32, 28 | flags << 32, 0, 0];
        assert_eq!(bpf(28, &attrs).unwrap_err(), 22);
    }
    let pidfd = unsafe { syscall(434, pid as i64, 0i64, 0i64, 0i64, 0i64, 0i64) };
    assert!(pidfd > 0);
    let pidfd = unsafe { File::from_raw_fd(pidfd as i32) };
    for info in [[0, pid, 0], [pid, 0, 0], [0, 0, pidfd.as_raw_fd()]] {
        let l = link(&prog, info).unwrap();
        let out = stream(l.as_raw_fd()).unwrap();
        let ids = (pid as u64) * 0x100000001;
        assert_eq!(out, [0, ids, value, 1].map(u64::to_ne_bytes).concat());
    }
    for (ptr, len, err) in [(0, 12, 14), (1, 12, 14), (1, 0, 22), (1, 3, 22)] {
        assert_eq!(link_raw(&prog, ptr, len).unwrap_err(), err);
    }
    for (info, err) in [([0, 0, -1], 9), ([0, 0, prog_fd], 22), ([1, 1, 0], 22)] {
        assert_eq!(link(&prog, info).unwrap_err(), err);
    }
    let mut chase = records.clone();
    chase[9] = ins(0x79, 0x69, offset_of!(TaskStruct, group_leader) as i16, 0);
    chase[10] = ins(0x61, 0x99, offset_of!(TaskStruct, tgid) as i16, 0);
    assert_eq!(load(id, &chase).unwrap_err(), 95);
    // The last four bytes are mapped. Reading a twelve-byte selector
    // must fail without publishing the prefix as a whole-host target.
    extern "C" {
        fn getpagesize() -> i32;
        fn mmap(p: Ptr, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> Ptr;
        fn munmap(p: Ptr, n: usize) -> i32;
    }
    unsafe {
        let page = getpagesize() as usize;
        let base = mmap(null_mut(), page * 2, 3, 0x22, -1, 0);
        assert_ne!(base as isize, -1);
        assert_eq!(munmap(base.add(page), page), 0);
        let ptr = base.add(page - 4) as u64;
        assert_eq!(link_raw(&prog, ptr, 12).unwrap_err(), 14);
        assert_eq!(munmap(base, page), 0);
        for cmd in [28i64, 33] {
            assert_eq!(syscall(SYS_BPF, cmd, 1u64, 8u64, 0i64, 0i64, 0i64), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(14));
        }
    }
    let other = id + 1;
    let map = load(other, &[ins(0xb7, 0, 0, 0), ins(0x95, 0, 0, 0)]).unwrap();
    let other_link = link_raw(&map, 0, 0).unwrap();
    assert!(stream(other_link.as_raw_fd()).is_err());
    drop(other_link);
    drop(map);
    let info = [0, pid, 0];
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..50 {
                    let l = link(&prog, info).unwrap();
                    assert_eq!(stream(l.as_raw_fd()).unwrap().len(), 32);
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
    assert_eq!(link(&prog, [0, 0, pidfd.as_raw_fd()]).unwrap_err(), 3);
    drop(child);
    assert_eq!(link(&prog, [0, 0, pidfd.as_raw_fd()]).unwrap_err(), 3);
    let me = std::process::id() as i32;
    let info = [0, me, 0];
    let l = link(&prog, info).unwrap();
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
            let p = load(id, next).unwrap();
            let l = link(&p, target).unwrap();
            reuse += usize::from((p.as_raw_fd(), l.as_raw_fd()) == (prog_fd, lfd));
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
