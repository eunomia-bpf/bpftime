//! Adapt PTX before computing its cache key. Preserve target modifiers and
//! leave the version alone on architectures that need no upgrade.
use std::ffi::{c_char, CStr};
use std::ptr;

fn replace(ptx: &mut Vec<u8>, directive: &[u8], value: &[u8]) {
    let Some(pos) = ptx.windows(directive.len()).position(|w| w == directive) else {
        return;
    };
    let mut start = pos + directive.len();
    while matches!(ptx.get(start), Some(b' ' | b'\t')) {
        start += 1;
    }
    let end = ptx[start..]
        .iter()
        .position(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b','))
        .map_or(ptx.len(), |n| start + n);
    if start != end {
        ptx.splice(start..end, value.iter().copied());
    }
}
pub fn rewrite(mut ptx: Vec<u8>, sm: &[u8]) -> Vec<u8> {
    if sm.is_empty() {
        return ptx;
    }
    let arch = sm
        .strip_prefix(b"sm_")
        .unwrap_or_default()
        .iter()
        .copied()
        .take_while(u8::is_ascii_digit)
        .fold(0u32, |n, d| {
            n.saturating_mul(10).saturating_add((d - b'0') as u32)
        });
    let version = match arch {
        120.. => Some(b"8.7"),
        103.. => Some(b"8.8"),
        100.. => Some(b"8.5"),
        _ => None,
    };
    if let Some(v) = version {
        replace(&mut ptx, b".version", v)
    }
    replace(&mut ptx, b".target", sm);
    ptx
}
extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuCtxGetDevice(dev: *mut i32) -> i32;
    fn cuDeviceGet(dev: *mut i32, index: i32) -> i32;
    fn cuDeviceGetAttribute(out: *mut i32, attr: i32, dev: i32) -> i32;
    fn cuModuleLoadDataEx(
        module: *mut usize,
        image: *const u8,
        count: u32,
        opts: *const i32,
        vals: *mut usize,
    ) -> i32;
    pub fn cuModuleUnload(module: usize) -> i32;
    pub fn cuModuleGetGlobal_v2(
        ptr: *mut u64,
        len: *mut usize,
        module: usize,
        name: *const c_char,
    ) -> i32;
    fn cuMemcpyHtoD_v2(dst: u64, src: *const u8, n: usize) -> i32;
}
unsafe fn compute_capability() -> i32 {
    const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    const COMPUTE_CAPABILITY_MINOR: i32 = 76;
    let (mut dev, mut major, mut minor) = (0, 0, 0);
    if cuCtxGetDevice(&mut dev) != 0 && (cuInit(0) != 0 || cuDeviceGet(&mut dev, 0) != 0)
        || cuDeviceGetAttribute(&mut major, COMPUTE_CAPABILITY_MAJOR, dev) != 0
        || cuDeviceGetAttribute(&mut minor, COMPUTE_CAPABILITY_MINOR, dev) != 0
    {
        return 0;
    }
    10 * major + minor
}

unsafe fn copy_global(module: usize, name: &CStr, data: *const u8, len: usize) -> bool {
    let (mut ptr, mut bytes) = (0, 0);
    !data.is_null()
        && cuModuleGetGlobal_v2(&mut ptr, &mut bytes, module, name.as_ptr()) == 0
        && bytes <= len
        && cuMemcpyHtoD_v2(ptr, data, bytes) == 0
}
pub unsafe fn load_module(elf: *const u8, shared: usize, maps: *const u8, len: usize) -> *mut () {
    let mut module = 0;
    if cuModuleLoadDataEx(&mut module, elf, 0, ptr::null(), ptr::null_mut()) != 0 {
        return ptr::null_mut();
    }
    if shared != 0
        && !(copy_global(
            module,
            c"constData",
            (&raw const shared).cast(),
            size_of::<usize>(),
        ) && copy_global(module, c"map_info", maps, len))
    {
        cuModuleUnload(module);
        return ptr::null_mut();
    }
    module as *mut ()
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

use std::{
    collections::BTreeMap,
    env, fs,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};
pub type Sources = BTreeMap<String, Vec<u8>>;
pub fn arch() -> String {
    if let Some(sm) = setting("BPFTIME_SM_ARCH") {
        return sm;
    }
    let sm = unsafe { compute_capability() };
    if sm == 0 {
        return "sm_61".into();
    }
    let sm = format!("sm_{sm}");
    env::set_var("BPFTIME_SM_ARCH", &sm);
    sm
}
pub fn setting(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.is_empty())
}

fn extractor() -> PathBuf {
    if let Some(path) = setting("BPFTIME_CUOBJDUMP") {
        if !path.contains('/') || Path::new(&path).exists() {
            return path.into();
        }
    }
    let roots = [
        "BPFTIME_CUDA_ROOT",
        "CUDA_HOME",
        "CUDA_PATH",
        "LLVMBPF_CUDA_PATH",
        "CUDAToolkit_ROOT",
    ]
    .into_iter()
    .filter_map(setting)
    .map(PathBuf::from);
    let local = fs::read_dir("/usr/local")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|d| d.file_name() == "cuda" || d.file_name().as_bytes().starts_with(b"cuda-"))
        .map(|d| d.path());
    roots
        .chain(local)
        .map(|p| p.join("bin/cuobjdump"))
        .find(|p| p.is_file())
        .unwrap_or_else(|| "cuobjdump".into())
}
fn sources(dir: &Path) -> Sources {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|file| {
            let name = file.file_name().into_string().ok()?;
            if !name.ends_with(".ptx") || !file.path().is_file() {
                return None;
            }
            Some((name, fs::read(file.path()).ok()?))
        })
        .collect()
}
extern "C" {
    fn mkdtemp(template: *mut u8) -> *mut u8;
    fn bpftime_log_level(console: bool) -> i32;
}
pub fn debug() -> bool {
    unsafe { bpftime_log_level(false) <= 1 }
}
pub fn temp() -> Option<PathBuf> {
    let mut template = *b"/tmp/bpftime-fatbin-work.XXXXXX\0";
    if unsafe { mkdtemp(template.as_mut_ptr()) }.is_null() {
        return None;
    }
    Some(Path::new(std::ffi::OsStr::from_bytes(&template[..template.len() - 1])).into())
}
pub fn extract(bytes: &[u8]) -> Sources {
    if let Some(dir) = setting("BPFTIME_CUDA_LATE_PTX_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
    {
        return sources(&dir);
    }
    if bytes.is_empty()
        || setting("BPFTIME_CUDA_DISABLE_CUOBJDUMP").is_some_and(|s| s.starts_with('1'))
    {
        return Sources::new();
    }
    let Some(dir) = temp() else {
        return Sources::new();
    };
    let ok = fs::write(dir.join("temp.fatbin"), bytes).is_ok()
        && std::process::Command::new(extractor())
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

// The pass protocol uses JSON strings. For non-UTF-8 PTX, map each byte to
// the same code point while in JSON, then recover the bytes before compilation.
pub fn transform<T>(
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

pub fn entries(ptx: &[u8]) -> impl Iterator<Item = &str> {
    let directive = b".entry";
    ptx.windows(directive.len())
        .enumerate()
        .filter_map(move |(i, word)| {
            if word != directive {
                return None;
            }
            let tail = &ptx[i + directive.len()..];
            let s = tail.trim_ascii_start();
            let name = s
                .split(|c| !c.is_ascii_alphanumeric() && !b"_.$".contains(c))
                .next()?;
            if s.len() == tail.len()
                || name.first()?.is_ascii_digit()
                || !s[name.len()..].trim_ascii_start().starts_with(b"(")
            {
                return None;
            }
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
pub fn trampoline(body: &str) -> String {
    let header = include_str!("../trampoline_ptx.h");
    let code = header
        .split_once("R\"(")
        .unwrap()
        .1
        .rsplit_once(")\";")
        .unwrap()
        .0;
    let prefixes = [".version", ".target", ".address_size", "//"];
    let mut seen = [false; 4];
    let mut out = String::with_capacity(code.len() + body.len());
    for line in code.lines().chain(body.lines()) {
        if let Some(i) = prefixes.iter().position(|p| line.starts_with(p)) {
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
