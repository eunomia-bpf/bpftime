#![forbid(unsafe_code)]
//! Adapt PTX before computing its cache key. Preserve target modifiers and
//! leave the version alone on architectures that need no upgrade.
//! Direct in-process PTX transformation and cubin compilation: zero serialized
//! requests, zero C++ trampoline, and zero plugin `.so` loading.
use crate::ffi;
use bpftime_runtime::{return_if, some_or_return};
use std::collections::{BTreeMap, HashSet};
use std::ffi::{CString, OsStr};
use std::os::unix::{ffi::OsStrExt, fs::DirBuilderExt};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::{env, fs};

pub(crate) type Sources = BTreeMap<String, Vec<u8>>;
// Registered probe metadata tying an eBPF program to its target kernels and pass ID.
pub(crate) struct Probe {
    pub program: CString,
    pub kernels: Vec<String>,
    pub words: Vec<u64>,
    pub pass: usize,
}
// Deterministic attach-id ordering ensures repeatable pass application across runs.
pub(crate) type Probes = BTreeMap<i32, Probe>;
static LATE_PTX: Mutex<(Option<PathBuf>, bool)> = Mutex::new((None, false));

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
    let end = suffix.iter().take_while(|d| d.is_ascii_digit()).count();
    let ver: Option<&[u8]> = match bpftime_runtime::maps::decimal(&suffix[..end]).unwrap_or(0) {
        120.. => Some(b"8.7"),
        103.. => Some(b"8.8"),
        100.. => Some(b"8.5"),
        _ => None,
    };
    if let Some(val) = ver {
        replace(&mut ptx, b".version", val);
    }
    replace(&mut ptx, b".target", sm);
    ptx
}

pub fn set_late_ptx(dir: Option<&[u8]>, disable_cuobjdump: bool) {
    let dir = dir
        .filter(|val| !val.is_empty())
        .map(|val| PathBuf::from(OsStr::from_bytes(val)));
    if let Ok(mut guard) = LATE_PTX.lock() {
        *guard = (dir, disable_cuobjdump);
    }
}

pub(crate) fn arch() -> String {
    static DETECTED: OnceLock<String> = OnceLock::new();
    setting("BPFTIME_SM_ARCH")
        .or_else(|| DETECTED.get().cloned())
        .or_else(|| {
            let sm = crate::device::compute_capability().filter(|&n| n != 0)?;
            Some(DETECTED.get_or_init(|| format!("sm_{sm}")).clone())
        })
        .unwrap_or_else(|| "sm_61".into())
}

pub(crate) fn setting(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.is_empty())
}

fn dir_entries(dir: &Path) -> impl Iterator<Item = fs::DirEntry> {
    fs::read_dir(dir).into_iter().flatten().flatten()
}

pub fn cuobjdump() -> PathBuf {
    let over = setting("BPFTIME_CUOBJDUMP");
    if let Some(bin) = over.filter(|path| !path.contains('/') || Path::new(path).exists()) {
        return bin.into();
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

fn debug() -> bool {
    bpftime_runtime::log_level(false) <= 1
}

// Create a private temporary directory with random suffix for cuobjdump extraction.
fn temp_dir() -> Option<PathBuf> {
    let mut salt = [0u8; 8];
    bpftime_attach_common::linux::getrandom(&mut salt);
    let id = u64::from_ne_bytes(salt);
    let dir = PathBuf::from(format!("/tmp/bpftime-fatbin-work.{id:016x}"));
    fs::DirBuilder::new().mode(0o700).create(&dir).ok()?;
    Some(dir)
}

pub(crate) fn extract(bytes: &[u8]) -> Sources {
    let (in_proc_dir, in_proc_disable) =
        LATE_PTX.lock().map(|g| g.clone()).unwrap_or((None, false));
    let dir = in_proc_dir.or_else(|| setting("BPFTIME_CUDA_LATE_PTX_DIR").map(PathBuf::from));
    if let Some(path) = dir.as_deref().filter(|p| p.is_dir()) {
        return sources(path);
    }
    let disabled = in_proc_disable
        || setting("BPFTIME_CUDA_DISABLE_CUOBJDUMP").is_some_and(|s| s.starts_with('1'));
    return_if!(bytes.is_empty() || disabled, Sources::new());
    let dir = some_or_return!(temp_dir(), Sources::new());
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
        {
            ffi::log(4, "PTX extraction failed");
            Sources::new()
        }
    };
    if !debug() {
        let _ = fs::remove_dir_all(dir);
    }
    result
}

// Pass input stays as in-memory UTF-8 text. Preserve non-UTF-8 PTX bytes
// through the character mapping, then recover them before compilation.
fn transform<T>(
    source: Vec<u8>,
    patch: impl FnOnce(String) -> Option<(String, T)>,
) -> Option<(Vec<u8>, T)> {
    match String::from_utf8(source) {
        Ok(text) => patch(text).map(|(out, changed)| (out.into_bytes(), changed)),
        Err(err) => {
            let (out, changed) = patch(err.into_bytes().into_iter().map(char::from).collect())?;
            let bytes: Option<Vec<u8>> = out.chars().map(|c| u8::try_from(c).ok()).collect();
            Some((bytes?, changed))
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
        return_if!(
            s.len() == tail.len() || name.first()?.is_ascii_digit(),
            None
        );
        s[name.len()..].trim_ascii_start().strip_prefix(b"(")?;
        std::str::from_utf8(name).ok()
    })
}

fn trampoline(body: &str) -> Option<String> {
    let code = include_str!("../trampoline_ptx.h");
    let code = code.split_once("R\"(")?.1;
    let code = code.rsplit_once(")\";")?.0;
    let (mut out, mut seen) = (String::with_capacity(code.len() + body.len()), [false; 4]);
    for line in code.lines().chain(body.lines()) {
        let dup = [".version", ".target", ".address_size", "//"]
            .iter()
            .position(|p| line.starts_with(p))
            .is_some_and(|i| std::mem::replace(&mut seen[i], true));
        if !dup {
            out.extend([line, "\n"]);
        }
    }
    Some(out)
}

// Map attach type + kernel target onto pass IDs: 0 = entry, 1 = retprobe, 2 = memcapture.
pub(crate) fn select(ty: i32, kernel: &str) -> Option<usize> {
    match (ty, kernel) {
        (8, "__memcapture") => Some(2),
        (8, _) => Some(0),
        (9, _) => Some(1),
        _ => None,
    }
}

// Compile a standalone eBPF program into a runnable `bpf_main` PTX module with trampoline.
pub(crate) fn direct(words: &[u64], sm: &str) -> Option<Vec<u8>> {
    let body = ffi::compile_ptx(words, &CString::new(sm).ok()?, c"bpf_main")?;
    let code = rewrite(trampoline(&body)?.into_bytes(), sm.as_bytes());
    if debug() {
        let _ = fs::write("/tmp/directly-run.ptx", &code);
    }
    Some(code)
}

// Run every registered probe pass over `input` and prepend the trampoline if modified.
pub(crate) fn patch(probes: &Probes, mut input: String) -> Option<(String, HashSet<String>)> {
    let mut changed = HashSet::new();
    for probe in probes.values() {
        for kern in &probe.kernels {
            let Some(res) = ffi::run_pass(probe.pass, &input, kern, &probe.words) else {
                return {
                    ffi::log(4, &format!("PTX pass failed for {kern}"));
                    None
                };
            };
            if let Some(out) = res {
                changed.insert(kern.clone());
                input = out;
            }
        }
    }
    return_if!(changed.is_empty(), None);
    Some((trampoline(&input)?, changed))
}

// Only CPU-side passes and cubin compilation run on worker threads;
// loading modules stays on the caller's thread with its active CUDA context.
pub(crate) fn compile(
    probes: &Probes,
    sources: Sources,
    changed: &mut HashSet<String>,
) -> Option<Vec<Vec<u8>>> {
    let arch = arch();
    let debug_dir = debug().then(temp_dir).flatten();
    let count = sources.len();
    let (jobs, results) = (Mutex::new(sources.into_iter()), Mutex::new(BTreeMap::new()));
    let worker = || {
        while let Some((name, bytes)) = crate::unpoison(jobs.lock()).next() {
            let Some((text, kernels)) = transform(bytes, |src| patch(probes, src)) else {
                continue;
            };
            if let Some(dir) = debug_dir.as_ref() {
                let _ = fs::write(dir.join(format!("patched.{name}")), &text);
            }
            let elf = ffi::compile_cubin(&rewrite(text, arch.as_bytes()), &arch, true);
            crate::unpoison(results.lock()).insert(name, (elf, kernels));
        }
    };
    std::thread::scope(|scope| {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let spawn = |_| {
            std::thread::Builder::new()
                .spawn_scoped(scope, worker)
                .map(|_| ())
        };
        let _ = (1..count.min(cpus).min(65)).try_for_each(spawn);
        worker();
    });
    let vals = crate::unpoison(results.into_inner()).into_values();
    vals.map(|(elf, ks)| {
        changed.extend(ks);
        elf
    })
    .collect()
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

#[test]
fn extracted_ptx_preserves_latin1_line_info() {
    let dir = temp_dir().expect("tmp");
    let input = b".file 1 \"/tmp/caf\xe9.cu\"\n.visible .entry k() {}\n";
    fs::write(dir.join("kernel.ptx"), input).expect("join");
    let mut files = sources(&dir);
    fs::remove_dir_all(dir).expect("rm");
    let body = files.remove("kernel.ptx").expect("rm");
    assert_eq!(body, input);
    assert_eq!(entries(&body).collect::<Vec<_>>(), ["k"]);
    let (out, ()) = transform(body, |s| trampoline(&s).map(|text| (text, ()))).expect("ok");
    assert!(out.ends_with(input));
}

#[test]
fn merges_headers_without_losing_entry_points() {
    let merged = trampoline(
        ".version 7.1\n.target sm_75\n.address_size 64\n.visible .entry _a$1 () {}\n.entry\nb() {}",
    )
    .expect("trampoline");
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
