// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::*;

#[test]
fn parser_parity() {
    for (line, sub) in [
        ("attach 123 --help", "attach"),
        ("trace --pid --help", "trace"),
        ("start -sh", "start"),
    ] {
        let args: Vec<_> = line.split_whitespace().map(OsString::from).collect();
        assert_eq!(parse(&args).unwrap().output, Some(usage(sub)), "{line}");
    }
    let help = parse(&["-i".into(), "--help".into()]).map(|o| o.output);
    assert_eq!(help.is_ok(), var_os("HOME").is_some());
    assert_eq!(default_install(OsString::new()), Path::new("/.bpftime"));
    for value in ["-00.5", "-00e1", "-01E-2"] {
        let args = ["trace", "--pidof", value].map(OsString::from);
        assert_eq!(parse(&args).unwrap().comm, value);
    }
    assert!(option("-00".as_ref()));
    assert_eq!(number("0b10".as_ref()), Ok(2));
    assert_eq!(number("0X10".as_ref()), Ok(16));
    assert!(number("+1".as_ref()).is_err());
    let args = ["load".into(), "--no-jit=true".into()];
    let opts = parse(&args).unwrap();
    assert_eq!(opts.vars, [("BPFTIME_DISABLE_JIT", "true".into())]);
    assert_eq!(opts.args, [OsStr::new("true")]);
}

#[test]
fn process_creation_errors() {
    use io::ErrorKind::*;
    for kind in [WouldBlock, OutOfMemory] {
        assert_eq!(spawn_error(&Command::new("test"), kind.into()), 1);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn inherited_launch_state() {
    // Isolate process-wide signal changes from parallel tests. Start this test
    // again with duplicate entries that a key/value environment cannot express.
    if env::args_os().next().unwrap() != "launch-state-child" {
        let mut cmd = Command::new(env::current_exe().unwrap());
        cmd.arg0("launch-state-child").args([
            "--exact",
            "tests::inherited_launch_state",
            "--nocapture",
        ]);
        let entries = [
            c"BPFTIME_TEST_DUP=first",
            c"BPFTIME_DISABLE_JIT=old",
            c"BPFTIME_TEST_DUP=second",
            c"BPFTIME_DISABLE_JIT=older",
        ];
        spawn_setup(&mut cmd, entries.map(CStr::to_owned).into(), false, 0);
        assert!(cmd.status().unwrap().success());
        return;
    }
    assert_eq!(var_os("BPFTIME_TEST_DUP").unwrap(), "first");
    extern "C" {
        fn sigprocmask(how: i32, set: *const usize, old: *mut usize) -> i32;
    }
    let mut mask = [0usize; 128 / size_of::<usize>()];
    mask[0] = 1 << (PIPE - 1);
    assert_eq!(
        unsafe { sigprocmask(0, mask.as_ptr(), std::ptr::null_mut()) },
        0
    );
    let parent = fs::read_to_string("/proc/thread-self/status").unwrap();
    let blocked = parent.lines().find(|s| s.starts_with("SigBlk:")).unwrap();
    for (ignore, expected) in [(true, 1u64), (false, 0)] {
        set_signal(PIPE, ignore, None).unwrap();
        let (mut cmd, keep_pipe) = child_command("/bin/cat".as_ref()).unwrap();
        cmd.args(["/proc/self/status", "/proc/self/environ"]);
        // Coverage startup can append its own variables after exec.
        let mut entries = inherited();
        entries.retain(|entry| entry.as_bytes().starts_with(b"BPFTIME_"));
        spawn_setup(
            &mut cmd,
            merge_env(entries, &[("BPFTIME_DISABLE_JIT", "true".into())]),
            keep_pipe,
            0,
        );
        let out = cmd.output().unwrap();
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.ends_with(
            "BPFTIME_TEST_DUP=first\0BPFTIME_DISABLE_JIT=true\0BPFTIME_TEST_DUP=second\0"
        ));
        let field = |name: &str| {
            let bits = text
                .lines()
                .find_map(|line| line.strip_prefix(name))
                .unwrap();
            u64::from_str_radix(bits.trim(), 16).unwrap()
        };
        assert_eq!(field("SigIgn:") >> (PIPE - 1) & 1, expected);
        assert!(text.lines().any(|line| line == blocked));
    }
}

#[test]
fn log_rotation_locks_the_new_generation() {
    use std::os::unix::fs::DirBuilderExt;
    let dir = env::temp_dir().join(format!("bpftime-cli-log-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o755).create(&dir).unwrap();
    let mode = dir.metadata().unwrap().mode() & 0o777;
    let path = dir.join("nested/child/log");
    let mut out = LogFile::EMPTY;
    let target = path.as_os_str().as_bytes();
    out.setup(target).unwrap();
    for parent in path.ancestors().skip(1).take(2) {
        assert_eq!(parent.metadata().unwrap().mode() & 0o777, mode);
    }
    fs::File::create(&path).unwrap().set_len(5 << 20).unwrap();

    out.write_file(b"rotated\n").unwrap();
    assert_eq!(path.with_extension("1").metadata().unwrap().len(), 5 << 20);
    assert_eq!(fs::read(&path).unwrap(), b"rotated\n");
    let mut other = LogFile::EMPTY;
    assert!(other.setup(target).is_none());
    drop(out);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn default_log_output() {
    let path = env::temp_dir().join(format!("bpftime-default-log-{}", std::process::id()));
    // A concurrent fork can keep the lock alive until exec.
    let mut file = LogFile::EMPTY;
    file.setup(path.as_os_str().as_bytes()).unwrap();
    for _ in 0..2 {
        file.write_file(b"fallback\n").unwrap();
    }
    assert_eq!(fs::read(&path).unwrap(), b"fallback\nfallback\n");
    fs::remove_file(&path).unwrap();
}

#[cfg(all(target_os = "linux", frida))]
#[test]
fn bootstrap_has_no_stdio_imports() {
    let raw = crate::frida::bootstrap_bytes();
    for s in [
        b"\0dprintf\0".as_slice(),
        b"\0printf\0",
        b"\0fprintf\0",
        b"\0puts\0",
        b"\0fputs\0",
        b"\0fwrite\0",
        b"\0putchar\0",
        b"\0write\0",
        b"\0writev\0",
        b"\0dlerror\0",
        b"\0exit\0",
        b"\0_exit\0",
        b"\0_Exit\0",
        b"\0abort\0",
        b"\0__assert_fail\0",
        b"\0__assert_rtn\0",
    ] {
        assert!(
            !raw.windows(s.len()).any(|w| w == s),
            "bootstrap.so must not reference {:?}",
            s
        );
    }
}

#[test]
fn rocm_feature_gate() {
    let dir = env::temp_dir().join(format!("bpftime-rocm-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let lib = dir.join(format!("libbpftime-agent{}", env::consts::DLL_SUFFIX));
    fs::write(lib, b"").unwrap();
    let d = dir.to_str().unwrap();
    let sh = r#"test "$BPFTIME_ROCM_ATTACH" = 1 && case "$ROCP_TOOL_LIBRARIES" in *libbpftime-agent*) ;; *) exit 2;; esac"#;
    let raw = ["-i", d, "start", "--rocm", "/bin/sh", "-c", sh];
    let res = run(parse(&raw.map(OsString::from)).unwrap(), true);
    fs::remove_dir_all(&dir).unwrap();
    let want = cfg!(feature = "rocm")
        .then_some(0)
        .ok_or_else(|| "--rocm needs BPFTIME_ENABLE_ROCM_ATTACH=ON".into());
    assert_eq!(res, want);
}
