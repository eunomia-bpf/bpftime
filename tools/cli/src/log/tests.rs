// SPDX-License-Identifier: MIT
use super::*;

#[test]
fn log_rotation_locks_the_new_generation() {
    let dir = env::temp_dir().join(format!("bpftime-cli-log-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o755).create(&dir).unwrap();
    let mode = dir.metadata().unwrap().mode() & 0o777;
    let path = dir.join("nested/child/log");
    let mut out = Output {
        file: open(&path).unwrap(),
        path: path.clone(),
    };
    for parent in path.ancestors().skip(1).take(2) {
        assert_eq!(parent.metadata().unwrap().mode() & 0o777, mode);
    }
    out.file.set_len(5 << 20).unwrap();

    write(&mut out, "rotated\n").unwrap();
    assert_eq!(path.with_extension("1").metadata().unwrap().len(), 5 << 20);
    assert_eq!(fs::read(&path).unwrap(), b"rotated\n");
    assert!(open(&path).is_none());
    drop(out);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn levels() {
    let invalid = OsStr::from_bytes(b"off,other=\xff");
    assert!(!enabled(invalid, "stderr", "info"));
    for spec in [
        "ERROR",
        " err ",
        "info, stderr=ERROR",
        " STDERR = Err , info",
    ] {
        assert!(!enabled(spec, "stderr", "warning"));
        assert!(enabled(spec, "stderr", "error"));
    }
    for spec in ["warn", "WARNING", "info, bpftime_logger = Warn"] {
        assert!(!enabled(spec, "bpftime_logger", "info"));
        assert!(enabled(spec, "bpftime_logger", "warning"));
    }
    assert!(enabled("info, stderr=ERROR", "bpftime_logger", "info"));
}
