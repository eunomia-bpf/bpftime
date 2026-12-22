// SPDX-License-Identifier: MIT
#![cfg(target_arch = "x86_64")]
use super::*;
use std::os::unix::process::CommandExt;

fn helper(name: &str, preload: bool, arm: bool, args: &[&str]) -> String {
    unsafe extern "C" {
        safe fn geteuid() -> u32;
    }
    let lib = env::var("BPFTIME_TEST_LIB").unwrap();
    let path = std::path::Path::new(&lib).with_file_name(format!("bpftime-{name}-helper"));
    let shm = format!("preload-{}", getpid());
    let mut cmd = Command::new(path);
    for key in [
        "BPFTIME_RUN_WITH_KERNEL",
        "BPFTIME_LOG_OUTPUT",
        "SPDLOG_LEVEL",
        "LD_PRELOAD",
        "BPFTIME_GO_SECCOMP",
    ] {
        cmd.env_remove(key);
    }
    cmd.env("BPFTIME_GLOBAL_SHM_NAME", &shm).args(args);
    if preload {
        cmd.env("LD_PRELOAD", &lib);
    }
    if arm {
        cmd.env("BPFTIME_GO_SECCOMP", "1");
    }
    if name == "seccomp-fastpath-test" {
        cmd.env("BPFTIME_SHM_MEMORY_MB", "3");
        if geteuid() == 0 {
            cmd.gid(1001).uid(1001);
        }
    }
    let out = cmd.output().unwrap();
    let _ = fs::remove_file(format!("/dev/shm/{shm}"));
    assert!(out.status.success(), "{out:?}");
    String::from_utf8([out.stdout, out.stderr].concat()).unwrap()
}
#[test]
fn constructor() {
    let field = |s: &str, key: &str| {
        s.lines()
            .find_map(|l| l.strip_prefix(key)?.trim().parse::<i32>().ok())
    };
    for name in ["rootless-custom-start", "rootless-normal-start"] {
        let base = helper(name, false, false, &[]);
        let mode = field(&base, "Seccomp:").unwrap();
        let check = |s: String| {
            assert_eq!(field(&s, "Seccomp:"), Some(2), "{s}");
            if let Some(n) = field(&base, "Seccomp_filters:") {
                assert_eq!(field(&s, "Seccomp_filters:"), Some(n + 1))
            } else {
                assert_eq!(mode, 0)
            }
        };
        check(helper(name, true, true, &[]));
        if name == "rootless-custom-start" {
            let quiet = helper(name, true, false, &[]);
            assert_eq!(field(&quiet, "Seccomp:"), Some(mode));
            assert!(!quiet.contains("bpftime") && !quiet.contains("seccomp notification"));
        } else {
            check(helper(
                name,
                false,
                true,
                &["inject", &env::var("BPFTIME_TEST_LIB").unwrap()],
            ));
        }
    }
}

#[test]
fn seccomp_fastpath() {
    // Linux x86_64 statvfs layout, including the unused fields and padding.
    #[repr(C)]
    #[derive(Default)]
    struct Statvfs {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        _rest: [u64; 9],
    }
    unsafe extern "C" {
        fn statvfs(path: *const c_char, stat: *mut Statvfs) -> i32;
    }
    let mut stat = Statvfs::default();
    if unsafe { statvfs(c"/dev/shm".as_ptr(), &mut stat) } == 0
        && stat.f_bavail * stat.f_frsize < 8 * 1024 * 1024
    {
        std::eprintln!("Skipping seccomp_fastpath: less than 8 MiB available in /dev/shm");
        return;
    }

    for (args, checks) in [
        (
            &[][..],
            "seccomp_mode memlock_bound memlock_raise memlock_self_pid memlock_setrlimit
        memlock_foreign_pid memlock_alias memlock_physical_limit memlock_invalid_range
        memlock_bad_new memlock_bad_old nofile_raise_denied anon_mmap_munmap mremap brk_raw
        brk_malloc fcntl_getfl_setfl ioctl_fionread bpf_map_create fcntl_dupfd_cloexec_map
        fork_child_close_passthrough mmap_ringbuf_map ioctl_perf_event_enable",
        ),
        (&["--tracefs-write"][..], "tracefs_syscall_native_write"),
    ] {
        let out = helper("seccomp-fastpath-test", true, args.is_empty(), args);
        assert!(out.lines().any(|s| s == "SUMMARY failures=0"), "{out}");
        for key in checks.split_whitespace() {
            let want = format!("check={key}=0");
            assert!(
                out.lines()
                    .any(|l| l.split_whitespace().next() == Some(&want)),
                "{want}\n{out}"
            );
        }
    }
}
