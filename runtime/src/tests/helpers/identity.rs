// SPDX-License-Identifier: MIT
use super::*;

fn identity() -> u64 {
    unsafe { bpftime_get_current_pid_tgid(0, 0, 0, 0, 0) }
}

#[cfg(target_os = "linux")]
const X86: bool = cfg!(target_arch = "x86_64");

unsafe fn native() -> u64 {
    #[cfg(target_os = "macos")]
    let tid = {
        extern "C" {
            fn pthread_threadid_np(t: usize, id: *mut u64) -> i32;
        }
        let mut id = 0;
        assert_eq!(pthread_threadid_np(0, &mut id), 0);
        id as u32
    };
    #[cfg(target_os = "linux")]
    let tid = {
        extern "C" {
            fn syscall(n: isize, ...) -> isize;
        }
        const GETTID: isize = if X86 { 186 } else { 178 };
        syscall(GETTID) as u32
    };
    (getpid() as u64) << 32 | tid as u64
}

#[cfg(target_os = "linux")]
#[test]
fn unsupported_clock_preserves_errno() {
    isolated(|| unsafe {
        assert_eq!(preserves_errno(33, || bpftime_rs_clock(12345)), 0);
    });
}

#[test]
fn identity_after_two_forks() {
    isolated(|| unsafe {
        assert_eq!(identity(), native());
        child(|| {
            let ok = identity() == native();
            child(|| identity() == native());
            ok
        });
        assert_eq!(identity(), native());
    })
}

#[test]
fn random_streams_reseed_without_touching_rand() {
    use std::io::{Read, Write};
    extern "C" {
        fn srand(seed: u32);
        fn rand() -> i32;
    }
    isolated(|| unsafe {
        let draw = || core::array::from_fn::<_, 8, _>(|_| bpftime_get_prandom_u32() as u32);
        srand(12345);
        let expected = [rand(), rand()];
        srand(12345);
        assert_eq!(rand(), expected[0]);
        let seed = draw();
        assert!(seed[0] != seed[1] || seed[1] != seed[2]);
        assert_eq!(rand(), expected[1]);
        let stream = || {
            let (mut rx, mut tx) = std::io::pipe().unwrap();
            child(|| {
                tx.write_all(draw().map(u32::to_ne_bytes).as_flattened())
                    .is_ok()
            });
            let mut bytes = [0; 32];
            rx.read_exact(&mut bytes).unwrap();
            bytes
        };
        assert_ne!(stream(), stream());
    })
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::{fs, os::unix::fs::MetadataExt, sync::Barrier};

    fn race(threads: usize, body: impl Fn() + Sync) {
        let start = Barrier::new(threads);
        thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    start.wait();
                    body();
                });
            }
        });
    }

    #[test]
    fn concurrent_comm_publication() {
        isolated(|| {
            let path = env::current_exe().unwrap();
            let expected = path.file_name().unwrap().as_encoded_bytes();
            let task = fs::read_to_string("/proc/self/comm").unwrap();
            let comm = || {
                let mut buf = [0u8; 256];
                assert_eq!(
                    unsafe { bpftime_get_current_comm(buf.as_mut_ptr() as u64, 256, 0, 0, 0) },
                    0
                );
                buf
            };
            #[cfg(map_fixtures)]
            {
                extern "C" {
                    fn allocation_count() -> u32;
                }
                let name = std::format!("bpftime-runtime-comm-reentry-probe-{}", process::id());
                if expected.starts_with(b"bpftime-runtime-comm-") {
                    let before = unsafe { allocation_count() };
                    let buf = comm();
                    assert_eq!(unsafe { allocation_count() }, before);
                    assert_eq!(
                        CStr::from_bytes_until_nul(&buf).unwrap().to_bytes(),
                        expected
                    );
                    return;
                }
                let exe = path.with_file_name(name);
                fs::hard_link(&path, &exe)
                    .or_else(|_| fs::copy(&path, &exe).map(drop))
                    .unwrap();
                let result = process::Command::new(&exe)
                    .args(["--exact", thread::current().name().unwrap()])
                    .output();
                fs::remove_file(exe).unwrap();
                let output = result.unwrap();
                assert!(output.status.success(), "{output:?}");
            }
            race(8, || {
                let mut published = false;
                for _ in 0..200 {
                    let buf = comm();
                    let name = CStr::from_bytes_until_nul(&buf).unwrap().to_bytes();
                    if name == expected {
                        published = true;
                    } else {
                        assert!(!published);
                        assert_eq!(name, task.trim_end().as_bytes());
                    }
                }
            });
            let parent = comm();
            assert_eq!(
                CStr::from_bytes_until_nul(&parent).unwrap().to_bytes(),
                expected
            );
            unsafe {
                child(|| comm() == parent);
            }
        })
    }

    #[test]
    fn translated_identity_is_cached_until_thread_start_or_fork() {
        isolated(|| unsafe {
            let root = env::temp_dir().join(std::format!("nspid-{}", getpid()));
            fs::create_dir(&root).unwrap();
            for dir in ["self", "thread-self"] {
                fs::create_dir(root.join(dir)).unwrap();
            }
            let write = |prefix: &str, id: u32| {
                fs::write(
                    root.join("self/status"),
                    std::format!("{prefix}NSpid:\t{}\t1\n", id + 1),
                )
                .unwrap();
                fs::write(
                    root.join("thread-self/status"),
                    std::format!("NSpid:\t{}\t2\n", id + 2),
                )
                .unwrap();
            };
            write(&std::format!("Groups:{}\n\n", " 12345".repeat(1024)), 40000);
            env::set_var("BPFTIME_HOST_PROCFS", &root);
            defaults();
            let first = (40001u64 << 32) | 40002;
            assert_eq!(identity(), first);
            write("", 50000);
            assert_eq!(identity(), first);
            let next = (50001u64 << 32) | 50002;
            assert_eq!(thread::spawn(identity).join().unwrap(), next);
            child(|| identity() == next);
            fs::remove_dir_all(&root).unwrap();
            child(|| identity() == native());
        })
    }

    // Classic BPF seccomp filters run only in a disposable child.

    type Insn = (u16, u8, u8, u32);
    unsafe fn filter<const N: usize>(code: [Insn; N]) -> bool {
        #[repr(C)]
        struct Program {
            len: u16,
            insns: *const [u32; 2],
        }
        extern "C" {
            fn prctl(op: i32, ...) -> i32;
        }
        let insns =
            code.map(|(op, jt, jf, k)| [op as u32 | (jt as u32) << 16 | (jf as u32) << 24, k]);
        let prog = Program {
            len: N as u16,
            insns: insns.as_ptr(),
        };
        prctl(38, 1usize, 0usize, 0usize, 0usize) == 0 && prctl(22, 2usize, &prog) == 0
    }

    unsafe fn deny([a, b, c]: [u32; 3], errno: u32) -> bool {
        let fail = (6, 0, 0, 0x50000 | errno);
        filter([
            (0x20, 0, 0, 0),
            (0x15, 0, 1, a),
            fail,
            (0x15, 0, 1, b),
            fail,
            (0x15, 0, 1, c),
            fail,
            (6, 0, 0, 0x7fff0000),
        ])
    }

    unsafe fn only_exit() -> bool {
        filter([
            (0x20, 0, 0, 0),
            (0x15, 2, 0, if X86 { 231 } else { 94 }),
            (0x15, 1, 0, if X86 { 60 } else { 93 }),
            (6, 0, 0, 0x80000000),
            (6, 0, 0, 0x7fff0000),
        ])
    }

    #[test]
    fn namespace_queries_and_syscall_free_caches() {
        isolated(|| unsafe {
            let st = fs::metadata("/proc/self/ns/pid").unwrap();
            let query = |dev, ino, size| {
                let mut out = [7u32, 9];
                let rc =
                    bpftime_get_ns_current_pid_tgid(dev, ino, out.as_mut_ptr() as u64, size, 0);
                (rc as i64, out)
            };
            let id = native();
            assert_eq!(
                query(st.dev(), st.ino(), 8),
                (0, [id as u32, (id >> 32) as u32])
            );
            assert_eq!(query(st.dev(), st.ino() + 1, 8), (-EINVAL, [0, 0]));
            assert_eq!(query(st.dev(), st.ino(), 7).0, -EINVAL);
            child(|| {
                let expected = identity();
                only_exit() && (0..10000).all(|_| identity() == expected)
            });
            child(|| {
                let miss = (-EINVAL, [0, 0]);
                // stat (x86 only), newfstatat, statx
                let stats = if X86 { [4, 262, 332] } else { [79, 79, 291] };
                deny(stats, 2)
                    && query(0, u64::MAX, 8) == miss
                    && only_exit()
                    && (0..1000).all(|i| query(0, if i % 2 == 0 { 1 } else { u64::MAX }, 8) == miss)
            });
        })
    }

    #[test]
    fn cgroup_cache_is_process_wide_and_resets_at_fork() {
        isolated(|| unsafe {
            let inode = fs::read_to_string("/proc/self/cgroup")
                .unwrap()
                .lines()
                .find_map(|line| line.strip_prefix("0::/"))
                .and_then(|p| fs::metadata(std::format!("/sys/fs/cgroup/{p}")).ok())
                .map_or(0, |s| s.ino());
            let id = || procfs::cgroup_id(0, 0, 0, 0, 0);
            race(16, || assert_eq!(id(), inode));
            assert_eq!(id(), inode);
            if inode == 0 {
                std::eprintln!("No positive cgroup v2 ID");
                return;
            }
            // EACCES for openat, read and newfstatat
            let calls = if X86 { [257, 0, 262] } else { [56, 63, 79] };
            let blocked = move || deny(calls, 13);
            assert!(
                thread::spawn(move || blocked() && (0..100).all(|_| id() == inode))
                    .join()
                    .unwrap()
            );
            child(|| blocked() && id() == 0);
            assert_eq!(id(), inode);
        })
    }
}

#[cfg(map_fixtures)]
#[test]
fn cold_and_cached_on_guarded_stack() {
    extern "C" {
        fn guarded_stack(run: unsafe extern "C" fn()) -> !;
    }
    unsafe extern "C" fn pid() {
        let expected = native();
        _exit(i32::from(identity() != expected || identity() != expected));
    }
    unsafe extern "C" fn comm() {
        let mut buf = [0u8; 16];
        let mut read = || bpftime_get_current_comm(buf.as_mut_ptr() as u64, 16, 0, 0, 0);
        _exit(i32::from(read() != 0 || read() != 0));
    }
    isolated(|| unsafe {
        for f in [pid as unsafe extern "C" fn(), comm] {
            let child = fork();
            if child == 0 {
                guarded_stack(f);
            }
            let status = wait(child);
            if status == 77 << 8 {
                std::eprintln!("SKIP: guarded-stack setup unavailable (exit 77)");
                return;
            }
            assert_eq!(status, 0);
        }
    });
}
