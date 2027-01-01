// SPDX-License-Identifier: MIT
// Static link-time symbol gate verifying `libbpftime_runtime` imports no stdio
// or process-termination symbols (which would corrupt or abort target processes).
use std::{env, fs, path::Path, process};

const BANNED: &[&str] = &[
    "dprintf",
    "printf",
    "fprintf",
    "vprintf",
    "vfprintf",
    "vdprintf",
    "puts",
    "fputs",
    "fwrite",
    "putchar",
    "write",
    "stderr",
    "stdout",
    "exit",
    "_exit",
    "_Exit",
    "abort",
    "__assert_fail",
    "__assert_rtn",
];

const PANIC_BANNED: &[&str] = &[
    "core::panicking",
    "std::panicking",
    "_ZN4core9panicking",
    "_ZN3std",
];

#[test]
fn runtime_artifacts_have_no_stdio_or_exit_imports() {
    let exe = env::current_exe().expect("exe");
    let artifacts: Vec<_> = exe
        .ancestors()
        .take(5)
        .flat_map(|p| {
            [
                p.to_path_buf(),
                p.join("deps"),
                p.join("build").join("bpftime_runtime"),
            ]
        })
        .filter_map(|d| fs::read_dir(d).ok())
        .flatten()
        .filter_map(Result::ok)
        .flat_map(|e| {
            let p = e.path();
            if p.is_dir() {
                fs::read_dir(p.join("out"))
                    .ok()
                    .into_iter()
                    .flatten()
                    .filter_map(Result::ok)
                    .map(|x| x.path())
                    .collect()
            } else {
                vec![p]
            }
        })
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n == "libbpftime_runtime.a"
                    || (n.starts_with("libbpftime_runtime-") && n.ends_with(".rlib"))
            })
        })
        .collect();
    assert!(
        !artifacts.is_empty(),
        "expected libbpftime_runtime archive/rlib near {}",
        exe.display()
    );
    for art in artifacts {
        check_archive(&art);
    }
}

fn check_archive(art: &Path) {
    let syms = String::from_utf8_lossy(
        &process::Command::new("nm")
            .args(["-u"])
            .arg(art)
            .output()
            .expect("ok")
            .stdout,
    )
    .into_owned();
    for banned in BANNED {
        assert!(
            !syms.lines().any(|l| l
                .split_whitespace()
                .last()
                .is_some_and(|s| s == *banned || s.starts_with(&format!("{banned}@")))),
            "{} must not import {banned}",
            art.display()
        );
    }
    for banned in PANIC_BANNED {
        assert!(
            !syms.lines().any(|l| l.contains(banned)),
            "{} must not import panic/std symbol {banned}",
            art.display()
        );
    }
}
