#![forbid(unsafe_code)]
//! Adapt PTX before computing its cache key. Preserve target modifiers and
//! leave the version alone on architectures that need no upgrade.
use crate::temp;
use bpftime_runtime::{return_if, some_or_return};

pub(crate) fn find(ptx: &[u8], directive: &[u8]) -> Option<usize> {
    ptx.windows(directive.len()).position(|w| w == directive)
}

fn replace(ptx: &mut Vec<u8>, directive: &[u8], value: &[u8]) -> Option<()> {
    let pos = find(ptx, directive)? + directive.len();
    let s = &ptx[pos..];
    let first = s.iter().position(|b| !matches!(b, b' ' | b'\t'))?;
    let token = s[first..].split(|c| b" \t\n\r,".contains(c)).next()?;
    if !token.is_empty() {
        ptx.splice(ptx.subslice_range(token)?, value.iter().copied());
    }
    Some(())
}

pub(crate) fn rewrite(mut ptx: Vec<u8>, sm: &[u8]) -> Vec<u8> {
    return_if!(sm.is_empty(), ptx);
    let suffix = sm.strip_prefix(b"sm_").unwrap_or_default();
    let digits = suffix.iter().take_while(|d| d.is_ascii_digit());
    let arch = digits.fold(0u32, |n, d| {
        n.saturating_mul(10).saturating_add((d - b'0') as u32)
    });
    let version = match arch {
        120.. => Some(b"8.7"),
        103.. => Some(b"8.8"),
        100.. => Some(b"8.5"),
        _ => None,
    };
    if let Some(v) = version {
        replace(&mut ptx, b".version", v);
    }
    replace(&mut ptx, b".target", sm);
    ptx
}

#[test]
fn keeps_modifiers_and_upgrades_version() {
    let input = b".version 8.1\n.target\tsm_61, texmode_independent\n";
    for (arch, ver) in [
        ("sm_86", "8.1"),
        ("sm_100a", "8.5"),
        ("sm_103", "8.8"),
        ("sm_120", "8.7"),
    ] {
        assert_eq!(
            rewrite(input.to_vec(), arch.as_bytes()),
            format!(".version {ver}\n.target\t{arch}, texmode_independent\n").as_bytes()
        );
    }
}

#[test]
fn rewrites_ptx_with_non_utf8_line_info() {
    let input = c".version 8.1\n.target sm_61\n.file 1 \"/tmp/caf\xe9.cu\"\n";
    assert_eq!(
        rewrite(input.to_bytes().to_vec(), b"sm_120"),
        b".version 8.7\n.target sm_120\n.file 1 \"/tmp/caf\xe9.cu\"\n"
    );
}

use std::sync::{Mutex, OnceLock};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};
pub(crate) type Sources = BTreeMap<String, Vec<u8>>;

static LATE_PTX: Mutex<(Option<PathBuf>, bool)> = Mutex::new((None, false));

pub fn set_late_ptx(dir: Option<&[u8]>, disable_cuobjdump: bool) {
    use std::os::unix::ffi::OsStrExt;
    let dir = dir
        .filter(|d| !d.is_empty())
        .map(|d| PathBuf::from(std::ffi::OsStr::from_bytes(d)));
    if let Ok(mut guard) = LATE_PTX.lock() {
        *guard = (dir, disable_cuobjdump);
    }
}

pub(crate) fn arch() -> String {
    if let Some(sm) = setting("BPFTIME_SM_ARCH") {
        return sm;
    }
    static DETECTED: OnceLock<String> = OnceLock::new();
    if let Some(sm) = DETECTED.get() {
        return sm.clone();
    }
    let Some(sm) = crate::device::compute_capability().filter(|&n| n != 0) else {
        return "sm_61".into();
    };
    DETECTED.get_or_init(|| format!("sm_{sm}")).clone()
}

pub(crate) fn setting(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.is_empty())
}

fn dir_entries(dir: &Path) -> impl Iterator<Item = fs::DirEntry> {
    fs::read_dir(dir).into_iter().flatten().flatten()
}

fn cuobjdump() -> std::path::PathBuf {
    use std::{os::unix::ffi::OsStrExt, path::PathBuf};
    if let Some(s) = setting("BPFTIME_CUOBJDUMP") {
        if !s.contains('/') || Path::new(&s).exists() {
            return s.into();
        }
    }
    let roots = "BPFTIME_CUDA_ROOT CUDA_HOME CUDA_PATH LLVMBPF_CUDA_PATH CUDAToolkit_ROOT";
    let local = dir_entries(Path::new("/usr/local"))
        .filter(|e| e.file_name() == "cuda" || e.file_name().as_bytes().starts_with(b"cuda-"));
    roots
        .split_whitespace()
        .filter_map(setting)
        .map(PathBuf::from)
        .chain(local.map(|e| e.path()))
        .map(|p| p.join("bin/cuobjdump"))
        .find(|p| p.is_file())
        .unwrap_or_else(|| "cuobjdump".into())
}

fn sources(dir: &Path) -> Sources {
    dir_entries(dir)
        .filter(|e| e.file_name().as_encoded_bytes().ends_with(b".ptx") && e.path().is_file())
        .filter_map(|f| Some((f.file_name().into_string().ok()?, fs::read(f.path()).ok()?)))
        .collect()
}

pub(crate) fn debug() -> bool {
    bpftime_runtime::log_level(false) <= 1
}

pub(crate) fn extract(bytes: &[u8]) -> Sources {
    let (in_proc_dir, in_proc_disable) =
        LATE_PTX.lock().map(|g| g.clone()).unwrap_or((None, false));
    let dir = in_proc_dir.or_else(|| setting("BPFTIME_CUDA_LATE_PTX_DIR").map(PathBuf::from));
    if let Some(path) = dir.as_deref().filter(|p| p.is_dir()) {
        return sources(path);
    }
    if bytes.is_empty()
        || in_proc_disable
        || setting("BPFTIME_CUDA_DISABLE_CUOBJDUMP").is_some_and(|s| s.starts_with('1'))
    {
        return Sources::new();
    }
    let dir = some_or_return!(temp(), Sources::new());
    let ok = fs::write(dir.join("temp.fatbin"), bytes).is_ok()
        && std::process::Command::new(cuobjdump())
            .args(["--extract-ptx", "all", "temp.fatbin"])
            .current_dir(&dir)
            .env_remove("LD_PRELOAD")
            .status()
            .is_ok_and(|s| s.success());
    let result = if ok {
        sources(&dir)
    } else {
        crate::log(4, "PTX extraction failed");
        Sources::new()
    };
    if !debug() {
        let _ = fs::remove_dir_all(dir);
    }
    result
}

// Pass input stays as in-memory UTF-8 text. Preserve non-UTF-8 PTX bytes
// through the character mapping, then recover them before compilation.
pub(crate) fn transform<T>(
    source: Vec<u8>,
    patch: impl FnOnce(String) -> Option<(String, T)>,
) -> Option<(Vec<u8>, T)> {
    match String::from_utf8(source) {
        Ok(text) => patch(text).map(|(out, changed)| (out.into_bytes(), changed)),
        Err(err) => {
            let (out, changed) = patch(err.into_bytes().into_iter().map(char::from).collect())?;
            let bytes = out
                .chars()
                .map(u8::try_from)
                .collect::<Result<_, _>>()
                .ok()?;
            Some((bytes, changed))
        }
    }
}

pub(crate) fn entries(ptx: &[u8]) -> impl Iterator<Item = &str> {
    let invalid = |c: &u8| !c.is_ascii_alphanumeric() && !b"_.$".contains(c);
    ptx.windows(6).enumerate().filter_map(move |(i, word)| {
        return_if!(word != b".entry", None);
        let tail = &ptx[i + 6..];
        let s = tail.trim_ascii_start();
        let name = s.split(invalid).next()?;
        return_if!(s.len() == tail.len(), None);
        return_if!(name.first()?.is_ascii_digit(), None);
        s[name.len()..].trim_ascii_start().strip_prefix(b"(")?;
        std::str::from_utf8(name).ok()
    })
}

#[test]
fn extracted_ptx_preserves_latin1_line_info() {
    let dir = temp().unwrap();
    let input = b".file 1 \"/tmp/caf\xe9.cu\"\n.visible .entry k() {}\n";
    fs::write(dir.join("kernel.ptx"), input).unwrap();
    let mut files = sources(&dir);
    fs::remove_dir_all(dir).unwrap();
    let body = files.remove("kernel.ptx").unwrap();
    assert_eq!(body, input);
    assert_eq!(entries(&body).collect::<Vec<_>>(), ["k"]);
    let (out, ()) = transform(body, |s| Some((trampoline(&s), ()))).unwrap();
    assert!(out.ends_with(input));
}

pub(crate) fn trampoline(body: &str) -> String {
    let header = include_str!("../trampoline_ptx.h");
    let (_, body_start) = header.split_once("R\"(").unwrap();
    let (code, _) = body_start.rsplit_once(")\";").unwrap();
    let mut out = String::with_capacity(code.len() + body.len());
    let mut seen = [false; 4];
    for line in code.lines().chain(body.lines()) {
        if let Some(i) = [".version", ".target", ".address_size", "//"]
            .iter()
            .position(|p| line.starts_with(p))
        {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[test]
fn merges_headers_without_losing_entry_points() {
    let merged = trampoline(
        ".version 7.1\n.target sm_75\n.address_size 64\n.visible .entry _a$1 () {}\n.entry\nb() {}",
    );
    for directive in [".version ", ".target ", ".address_size "] {
        assert_eq!(
            merged.lines().filter(|l| l.starts_with(directive)).count(),
            1
        );
    }
    assert_eq!(
        entries(merged.as_bytes()).collect::<Vec<_>>(),
        ["_a$1", "b"]
    );
}
