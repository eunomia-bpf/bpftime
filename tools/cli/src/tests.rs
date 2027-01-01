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
        let out = parse(&args).expect("parse").output;
        assert_eq!(out, Some(usage(sub)), "{line}");
    }
    let help = parse(&["-i".into(), "--help".into()]).map(|o| o.output);
    assert_eq!(help.is_ok(), var_os("HOME").is_some());
    assert_eq!(default_install(OsString::new()), Path::new("/.bpftime"));
    for value in ["-00.5", "-00e1", "-01E-2"] {
        let args = ["trace", "--pidof", value].map(OsString::from);
        assert_eq!(parse(&args).expect("parse").comm, value);
    }
    assert!(option("-00".as_ref()));
    assert_eq!(number("0b10".as_ref()), Ok(2));
    assert_eq!(number("0X10".as_ref()), Ok(16));
    assert!(number("+1".as_ref()).is_err());
    let args = ["load".into(), "--no-jit=true".into()];
    let opts = parse(&args).expect("parse");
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
    if env::args_os().next().expect("argv0") != "launch-state-child" {
        let mut cmd = Command::new(env::current_exe().expect("exe"));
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
        assert!(cmd.status().expect("status").success());
        return;
    }
    assert_eq!(var_os("BPFTIME_TEST_DUP").expect("env"), "first");
    extern "C" {
        fn sigprocmask(how: i32, set: *const usize, old: *mut usize) -> i32;
    }
    let mut mask = [0usize; 128 / size_of::<usize>()];
    mask[0] = 1 << (PIPE - 1);
    assert_eq!(
        unsafe { sigprocmask(0, mask.as_ptr(), std::ptr::null_mut()) },
        0
    );
    let parent = fs::read_to_string("/proc/thread-self/status").expect("status");
    let blk = |line: &&str| line.starts_with("SigBlk:");
    let blocked = parent.lines().find(blk).expect("blk");
    for (ignore, expected) in [(true, 1u64), (false, 0)] {
        set_signal(PIPE, ignore, None).expect("sig");
        let (mut cmd, keep_pipe) = child_command("/bin/cat".as_ref()).expect("cmd");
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
        let out = cmd.output().expect("out");
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).expect("utf8");
        assert!(text.ends_with(
            "BPFTIME_TEST_DUP=first\0BPFTIME_DISABLE_JIT=true\0BPFTIME_TEST_DUP=second\0"
        ));
        let field = |name: &str| {
            let bits = text.lines().find_map(|l| l.strip_prefix(name));
            u64::from_str_radix(bits.expect("field").trim(), 16).expect("hex")
        };
        assert_eq!(field("SigIgn:") >> (PIPE - 1) & 1, expected);
        assert!(text.lines().any(|line| line == blocked));
    }
}

#[test]
fn log_rotation_locks_the_new_generation() {
    use std::os::unix::fs::DirBuilderExt;
    let dir = env::temp_dir().join(format!("bpftime-cli-log-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o755).create(&dir).expect("dir");
    let mode = dir.metadata().expect("stat").mode() & 0o777;
    let path = dir.join("nested/child/log");
    let mut out = LogFile::EMPTY;
    let target = path.as_os_str().as_bytes();
    out.setup(target).expect("setup");
    for parent in path.ancestors().skip(1).take(2) {
        assert_eq!(parent.metadata().expect("stat").mode() & 0o777, mode);
    }
    let log_file = fs::File::create(&path).expect("file");
    log_file.set_len(5 << 20).expect("len");

    out.write_file(b"rotated\n").expect("write");
    let rot_len = path.with_extension("1").metadata().expect("stat").len();
    assert_eq!(rot_len, 5 << 20);
    assert_eq!(fs::read(&path).expect("read"), b"rotated\n");
    let mut other = LogFile::EMPTY;
    assert!(other.setup(target).is_none());
    drop(out);
    fs::remove_dir_all(dir).expect("rm");
}

#[test]
fn default_log_output() {
    let path = env::temp_dir().join(format!("bpftime-default-log-{}", std::process::id()));
    // A concurrent fork can keep the lock alive until exec.
    let mut file = LogFile::EMPTY;
    file.setup(path.as_os_str().as_bytes()).expect("setup");
    for _ in 0..2 {
        file.write_file(b"fallback\n").expect("write");
    }
    assert_eq!(fs::read(&path).expect("read"), b"fallback\nfallback\n");
    fs::remove_file(&path).expect("rm");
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
    fs::create_dir_all(&dir).expect("mkdir");
    let lib = dir.join(format!("libbpftime-agent{}", env::consts::DLL_SUFFIX));
    fs::write(lib, b"").expect("write");
    let d = dir.to_str().expect("utf8");
    let sh = r#"test "$BPFTIME_ROCM_ATTACH" = 1 && case "$ROCP_TOOL_LIBRARIES" in *libbpftime-agent*) ;; *) exit 2;; esac"#;
    let raw = ["-i", d, "start", "--rocm", "/bin/sh", "-c", sh];
    let res = run(parse(&raw.map(OsString::from)).expect("parse"), true);
    fs::remove_dir_all(&dir).expect("rm");
    let want = cfg!(feature = "rocm")
        .then_some(0)
        .ok_or_else(|| "--rocm needs BPFTIME_ENABLE_ROCM_ATTACH=ON".into());
    assert_eq!(res, want);
}

#[cfg(target_os = "linux")]
#[test]
fn resolve_program_path_and_executable_bits() {
    use std::os::unix::fs::PermissionsExt;

    if env::args_os().next().as_deref() == Some(OsStr::new("resolve-child")) {
        let search = PathBuf::from(var_os("BPFTIME_TEST_RESOLVE_DIR").expect("search dir"));
        assert_eq!(
            resolve_program(OsStr::new("executable")),
            Some(search.join("executable"))
        );
        assert_eq!(resolve_program(OsStr::new("no-executable")), None);
        assert_eq!(resolve_program(OsStr::new("cwd-only")), None);
        assert_eq!(
            resolve_program(search.join("executable").as_os_str()),
            Some(search.join("executable"))
        );
        assert_eq!(
            resolve_program(search.join("no-executable").as_os_str()),
            None
        );
        assert_eq!(
            resolve_program(OsStr::new("./cwd-only")),
            Some(PathBuf::from("./cwd-only"))
        );
        return;
    }

    let base = env::temp_dir().join(format!("bpftime-resolve-{}", std::process::id()));
    let search = base.join("path");
    let cwd = base.join("cwd");
    fs::create_dir_all(&search).expect("path dir");
    fs::create_dir_all(&cwd).expect("cwd dir");
    for (name, mode) in [("executable", 0o755), ("no-executable", 0o644)] {
        let path = search.join(name);
        fs::write(&path, b"#!/bin/sh\nexit 0\n").expect("write PATH candidate");
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("mode");
    }
    let cwd_only = cwd.join("cwd-only");
    fs::write(&cwd_only, b"#!/bin/sh\nexit 0\n").expect("write CWD candidate");
    fs::set_permissions(&cwd_only, fs::Permissions::from_mode(0o755)).expect("mode");

    let status = Command::new(env::current_exe().expect("test executable"))
        .arg0("resolve-child")
        .args([
            "--exact",
            "tests::resolve_program_path_and_executable_bits",
            "--nocapture",
        ])
        .current_dir(&cwd)
        .env("PATH", &search)
        .env("BPFTIME_TEST_RESOLVE_DIR", &search)
        .env("BPFTIME_TEST_CWD_DIR", &cwd)
        .status()
        .expect("run resolver child");
    fs::remove_dir_all(&base).expect("cleanup");
    assert!(status.success());
}
