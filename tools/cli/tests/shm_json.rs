// SPDX-License-Identifier: MIT
#![cfg(feature = "cli")]

use std::{
    env, fs,
    os::unix::{ffi::OsStrExt, fs::symlink, fs::MetadataExt},
    path::Path,
    process::Command,
};

const EXE: &str = env!("CARGO_BIN_EXE_bpftime");

#[test]
fn snapshot_commands() -> std::io::Result<()> {
    let name = format!("bpftime-json-{}", std::process::id());
    let dir = env::temp_dir().join(&name);
    fs::create_dir(&dir)?;
    let alias = dir.join("bpftimetool");
    symlink(EXE, &alias)?;
    struct Cleanup<'a>(&'a str, &'a Path);
    impl Drop for Cleanup<'_> {
        fn drop(&mut self) {
            let _ = Command::new(EXE)
                .env("BPFTIME_GLOBAL_SHM_NAME", self.0)
                .args(["tool", "remove"])
                .status();
            let _ = fs::remove_dir_all(self.1);
        }
    }
    let _cleanup = Cleanup(&name, &dir);
    let run = |args: &[&str], code: i32| {
        let out = Command::new(&alias)
            .current_dir(&dir)
            .env("BPFTIME_GLOBAL_SHM_NAME", &name)
            .env("BPFTIME_SHM_MEMORY_MB", "4")
            .env("BPFTIME_MAX_FD_COUNT", "128")
            .args(args)
            .output()
            .expect("run");
        assert_eq!(out.status.code(), Some(code), "{args:?}: {out:?}");
    };
    // Verify `bpftime tool ...` dispatches identically to the `bpftimetool` argv[0] alias.
    assert_eq!(
        Command::new(EXE).args(["tool", "--help"]).status()?.code(),
        Some(0)
    );
    let snapshot = || {
        run(&["export", "./--help"], 0);
        fs::read_to_string(dir.join("--help")).expect("read")
    };
    let event = r#"{"type":"bpf_perf_event_handler","attr":{"type":1,"data_type":"software_perf_event_shared_ptr","cpu":0,"config":0,"sample_type":1},"enabled":true}"#;
    run(&["load", "3", event], 0);
    for fd in ["0", "1", "2"] {
        run(&["load", fd, event], 255);
    }
    run(&["remove", "extra"], 1);
    run(&["remove", "--help"], 0);
    let first = snapshot();
    let tag = "software_perf_event_shared_ptr";
    assert_eq!(first.matches("bpf_perf_event_handler").count(), 1);
    let compact: String = first.split_whitespace().collect();
    assert!(compact.starts_with(r#"{"3":{"#));
    assert!(compact.contains(r#""data_type":"software_perf_event_shared_ptr""#));
    for alias in ["software_perf_event_data", "software_perf_event"] {
        run(&["remove"], 0);
        run(&["load", "3", &event.replace(tag, alias)], 0);
        assert_eq!(snapshot(), first);
    }

    let program = r#"{"type":"bpf_prog_handler","name":"p","attr":{"type":1,"cnt":2,"insns":"B7000000000000009500000000000000","attach_fds":[3,3]}}"#;
    for bad in ["B", "B70", "zz", "1z", "-1", "+1", " 1"] {
        run(&["load", "20", &program.replace("B7", bad)], 255);
    }
    assert_eq!(snapshot(), first);
    let input = dir.join("input");
    let map = r#"{"type":"bpf_map_handler","name":"m","attr":{"map_type":2,"key_size":4,"value_size":8,"max_entries":131072}}"#;
    fs::write(&input, format!(r#"{{"4":{map},"20":{program}}}"#))?;
    run(&["import", "input"], 0);
    let original = snapshot();
    let compact: String = original.split_whitespace().collect();
    assert!(
        compact.contains(r#""5":{"attr":{"prog_fd":20,"target_fd":3},"type":"bpf_link_handler"}"#)
    );
    assert_eq!(original.matches("bpf_link_handler").count(), 1);
    assert!(compact.contains(r#""insns":"b7000000000000009500000000000000""#));

    run(&["load", "5", map], 255);
    assert_eq!(snapshot(), original);
    // Stage a program and map before the last allocation fails. Its legacy
    // link must never disturb the existing link to the same event.
    let batch = |last: &str| format!(r#"{{"39":{program},"40":{map},"41":{last}}}"#);
    // A leaked 1 MiB staging map per failure would exhaust this 4 MiB segment.
    let oversized = map.replace("131072", "524289");
    for bad in ["{}", &oversized, &oversized, &oversized] {
        fs::write(&input, batch(bad))?;
        run(&["import", "input"], 255);
        assert_eq!(snapshot(), original);
    }
    // Retry the same descriptors with a final definition that fits.
    fs::write(&input, batch(event))?;
    run(&["import", "input"], 0);
    let updated = snapshot();
    assert_eq!(updated.matches("bpf_link_handler").count(), 2);

    // Force the temporary file write to fail before rename.
    let target = dir.join("snapshot");
    fs::write(&target, "old")?;
    let before = target.metadata()?;
    let status = Command::new("/bin/sh")
        .args([
            "-c",
            r#"trap '' XFSZ && ulimit -f 0 && exec "$0" export "$1""#,
        ])
        .arg(&alias)
        .arg(&target)
        .env("BPFTIME_GLOBAL_SHM_NAME", &name)
        .status()?;
    assert_eq!(status.code(), Some(255));
    assert_eq!(target.metadata()?.ino(), before.ino());
    assert_eq!(fs::read_to_string(&target)?, "old");

    for (mask, mode) in [("077", 0o600), ("022", 0o644)] {
        let path = dir.join(mask);
        let status = Command::new("/bin/sh")
            .args(["-c", r#"umask "$0"; exec "$1" export "$2""#, mask])
            .arg(&alias)
            .arg(&path)
            .env("BPFTIME_GLOBAL_SHM_NAME", &name)
            .status()?;
        assert!(status.success());
        let before = path.metadata()?;
        assert_eq!(before.mode() & 0o777, mode);
        fs::write(&path, "old")?;
        let reader = fs::File::open(&path)?;
        run(&["export", mask], 0);
        assert_eq!(std::io::read_to_string(reader)?, "old");
        assert_eq!(fs::read_to_string(&path)?, updated);
        assert_ne!(path.metadata()?.ino(), before.ino());
        assert_eq!(path.metadata()?.mode() & 0o777, mode);
    }
    run(&["export", "."], 255);
    run(&["export", "missing/file"], 255);
    for entry in fs::read_dir(&dir)? {
        let name = entry?.file_name();
        assert!(!name.as_bytes().starts_with(b".bpftime-export-"));
    }
    let null = Path::new("/dev/null");
    let device = null.metadata()?;
    run(&["export", "/dev/null"], 0);
    assert_eq!(null.metadata()?.rdev(), device.rdev());
    assert_eq!(null.metadata()?.ino(), device.ino());

    // With no low descriptors occupied, the first legacy link belongs at 3.
    run(&["remove"], 0);
    let program = program.replace("[3,3]", "[30,30]");
    fs::write(&input, format!(r#"{{"20":{program},"30":{event}}}"#))?;
    run(&["import", "input"], 0);
    let compact: String = snapshot().split_whitespace().collect();
    assert!(
        compact.contains(r#""3":{"attr":{"prog_fd":20,"target_fd":30},"type":"bpf_link_handler"}"#)
    );
    Ok(())
}
