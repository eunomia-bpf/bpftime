// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Binary `bpftime cuda-patch` worker and PTX/cubin pipeline.
//!
//! The agent sends a compact request frame; PTX extraction, LLVM passes,
//! and nvPTXCompiler compilation stay in this host-std CLI process.
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void, CString, OsStr};
use std::fs;
use std::io::{Read, Write};
use std::mem::DropGuard;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::io::FromRawFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

const MODE_FATBIN: u8 = 0;
const MODE_PTX: u8 = 1;
const MODE_DIR: u8 = 2;
const MODE_FATBIN_DYNAMIC: u8 = 3;

type Sources = BTreeMap<Vec<u8>, Vec<u8>>;
type EmitFn = unsafe extern "C" fn(Option<NonNull<c_void>>, NonNull<u8>, usize);

#[derive(Debug)]
struct Probe {
    program: Vec<u8>,
    kernels: Vec<u8>,
    attach_type: i32,
    words: Vec<u64>,
}

impl Probe {
    fn kernels(&self) -> impl Iterator<Item = &[u8]> {
        self.kernels
            .split(|byte| *byte == b',')
            .filter(|name| !name.is_empty())
    }
}

struct PatchOutput {
    bytes: Vec<u8>,
    changed: BTreeSet<Vec<u8>>,
    entries: BTreeSet<Vec<u8>>,
}

pub(crate) fn find(ptx: &[u8], directive: &[u8]) -> Option<usize> {
    ptx.windows(directive.len())
        .position(|window| window == directive)
}

fn replace(ptx: &[u8], directive: &[u8], value: &[u8]) -> Option<Vec<u8>> {
    let pos = find(ptx, directive)?.checked_add(directive.len())?;
    let tail = ptx.get(pos..)?;
    let first = tail.iter().position(|byte| !matches!(byte, b' ' | b'\t'))?;
    let start = pos.checked_add(first)?;
    let len = tail
        .get(first..)?
        .iter()
        .take_while(|byte| !b" \t\n\r,".contains(byte))
        .count();
    if len == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(ptx.len() - len + value.len());
    out.extend_from_slice(ptx.get(..start)?);
    out.extend_from_slice(value);
    out.extend_from_slice(ptx.get(start.checked_add(len)?..)?);
    Some(out)
}

pub(crate) fn rewrite(mut ptx: Vec<u8>, sm: &[u8]) -> Vec<u8> {
    if sm.is_empty() {
        return ptx;
    }
    let suffix = sm.strip_prefix(b"sm_").unwrap_or_default();
    let end = suffix
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    let version: Option<&[u8]> =
        match bpftime_runtime::maps::decimal(suffix.get(..end).unwrap_or_default()).unwrap_or(0) {
            120.. => Some(b"8.7"),
            103.. => Some(b"8.8"),
            100.. => Some(b"8.5"),
            _ => None,
        };
    if let Some(next) = version.and_then(|value| replace(&ptx, b".version", value)) {
        ptx = next;
    }
    if let Some(next) = replace(&ptx, b".target", sm) {
        ptx = next;
    }
    ptx
}

fn debug() -> bool {
    bpftime_runtime::log_level(false) <= 1
}

fn temp_dir(prefix: &str) -> Option<PathBuf> {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "bpftime-{prefix}.{}.{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&path)
        .ok()
        .map(|()| path)
}

fn read_ptx_dir(dir: &Path) -> Result<Sources, String> {
    let mut sources = Sources::new();
    for entry in fs::read_dir(dir).map_err(|err| format!("read {dir:?}: {err}"))? {
        let entry = entry.map_err(|err| err.to_string())?;
        let (path, name) = (entry.path(), entry.file_name());
        if name.as_bytes().ends_with(b".ptx") && path.is_file() {
            let data = fs::read(&path).map_err(|err| format!("read {path:?}: {err}"))?;
            sources.insert(name.as_bytes().to_vec(), data);
        }
    }
    Ok(sources)
}

pub fn cuobjdump_path() -> PathBuf {
    if let Some(bin) = std::env::var_os("BPFTIME_CUOBJDUMP") {
        let path = PathBuf::from(&bin);
        if !bin.as_bytes().contains(&b'/') || path.is_file() {
            return path;
        }
    }
    let env_keys = [
        "BPFTIME_CUDA_ROOT",
        "CUDA_HOME",
        "CUDA_PATH",
        "LLVMBPF_CUDA_PATH",
        "CUDAToolkit_ROOT",
    ];
    if let Some(path) = env_keys
        .into_iter()
        .filter_map(std::env::var_os)
        .map(|root| Path::new(&root).join("bin/cuobjdump"))
        .find(|path| path.is_file())
    {
        return path;
    }
    if let Ok(entries) = fs::read_dir("/usr/local") {
        if let Some(path) = entries.flatten().find_map(|entry| {
            let name = entry.file_name();
            let raw = name.as_bytes();
            let path = entry.path().join("bin/cuobjdump");
            ((raw == b"cuda" || raw.starts_with(b"cuda-")) && path.is_file()).then_some(path)
        }) {
            return path;
        }
    }
    PathBuf::from("cuobjdump")
}

fn extract_fatbin(bytes: &[u8]) -> Sources {
    let disabled = std::env::var_os("BPFTIME_CUDA_DISABLE_CUOBJDUMP")
        .is_some_and(|value| value.as_bytes().starts_with(b"1"));
    if bytes.is_empty() || disabled {
        return Sources::new();
    }
    let Some(dir) = temp_dir("cuda-patch") else {
        return Sources::new();
    };
    let ok = fs::write(dir.join("temp.fatbin"), bytes).is_ok()
        && Command::new(cuobjdump_path())
            .current_dir(&dir)
            .args(["--extract-ptx", "all", "temp.fatbin"])
            .env_remove("LD_PRELOAD")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
    let sources = if ok {
        read_ptx_dir(&dir).unwrap_or_default()
    } else {
        eprintln!("cuda-patch: PTX extraction failed");
        Sources::new()
    };
    if !debug() {
        let _ = fs::remove_dir_all(&dir);
    }
    sources
}

pub(crate) fn entries(ptx: &[u8]) -> impl Iterator<Item = &[u8]> {
    let invalid = |byte: &u8| !byte.is_ascii_alphanumeric() && !b"_.$".contains(byte);
    ptx.windows(6).enumerate().filter_map(move |(index, word)| {
        if word != b".entry" {
            return None;
        }
        let tail = ptx.get(index + 6..)?;
        let rest = tail.trim_ascii_start();
        let name = rest.split(invalid).next()?;
        let valid = rest.len() != tail.len()
            && !name.first()?.is_ascii_digit()
            && rest.get(name.len()..)?.trim_ascii_start().first() == Some(&b'(');
        valid.then_some(name)
    })
}

fn byte_lines(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    bytes
        .strip_suffix(b"\n")
        .unwrap_or(bytes)
        .split(|byte| *byte == b'\n')
        .map(|line| line.strip_suffix(b"\r").unwrap_or(line))
}

fn trampoline(body: &[u8]) -> Option<Vec<u8>> {
    let raw = include_bytes!("../../../attach/nv_attach_impl/trampoline_ptx.h");
    let tail = raw.get(find(raw, b"R\"(")?.checked_add(3)?..)?;
    let code = tail.get(..tail.windows(3).rposition(|window| window == b")\";")?)?;
    let mut out = Vec::with_capacity(code.len().checked_add(body.len())?);
    let mut seen = [false; 4];
    let directives: [&[u8]; 4] = [b".version", b".target", b".address_size", b"//"];
    for line in byte_lines(code).chain(byte_lines(body)) {
        let dup = directives
            .iter()
            .position(|prefix| line.starts_with(prefix))
            .and_then(|index| seen.get_mut(index))
            .is_some_and(|slot| core::mem::replace(slot, true));
        if !dup {
            out.extend_from_slice(line);
            out.push(b'\n');
        }
    }
    Some(out)
}

fn latin1_to_utf8(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    let mut encoded = [0u8; 2];
    for &byte in bytes {
        out.extend_from_slice(char::from(byte).encode_utf8(&mut encoded).as_bytes());
    }
    out
}

fn utf8_to_latin1(bytes: &[u8]) -> Option<Vec<u8>> {
    std::str::from_utf8(bytes)
        .ok()?
        .chars()
        .map(|ch| u8::try_from(u32::from(ch)).ok())
        .collect()
}

unsafe extern "C" {
    fn ptx_compile(
        words: *const u64,
        len: usize,
        sm: *const c_char,
        name: *const c_char,
        out: Option<NonNull<c_void>>,
        write: EmitFn,
    ) -> bool;
    fn ptx_pass(
        id: usize,
        ptx: *const u8,
        ptx_len: usize,
        target: *const u8,
        target_len: usize,
        words: *const u64,
        words_len: usize,
        out: Option<NonNull<c_void>>,
        write: EmitFn,
    ) -> i32;
    fn nvPTXCompilerCreate(handle: *mut usize, len: usize, ptx: *const u8) -> i32;
    fn nvPTXCompilerDestroy(handle: *mut usize) -> i32;
    fn nvPTXCompilerCompile(handle: usize, count: i32, args: *const *const c_char) -> i32;
    fn nvPTXCompilerGetErrorLogSize(handle: usize, size: *mut usize) -> i32;
    fn nvPTXCompilerGetErrorLog(handle: usize, out: *mut u8) -> i32;
    fn nvPTXCompilerGetCompiledProgramSize(handle: usize, size: *mut usize) -> i32;
    fn nvPTXCompilerGetCompiledProgram(handle: usize, out: *mut u8) -> i32;
    fn setlocale(category: i32, locale: *const c_char) -> *mut c_char;
    fn dup2(oldfd: i32, newfd: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

unsafe extern "C" fn receive(out: Option<NonNull<c_void>>, data: NonNull<u8>, len: usize) {
    if let Some(out) = out {
        unsafe {
            out.cast::<Vec<u8>>()
                .as_mut()
                .extend_from_slice(std::slice::from_raw_parts(data.as_ptr(), len));
        }
    }
}

fn compile_cubin(source: &[u8], sm: &str, optimize: bool) -> Result<Vec<u8>, String> {
    static LOCALE_INIT: AtomicUsize = AtomicUsize::new(0);
    if LOCALE_INIT.swap(1, Ordering::Relaxed) == 0 {
        unsafe {
            let _ = setlocale(6, c"".as_ptr());
        }
    }
    let arch = CString::new(format!("--gpu-name={sm}")).map_err(|err| err.to_string())?;
    let args = [arch.as_ptr(), c"--verbose".as_ptr(), c"-O3".as_ptr()];
    let mut raw_handle = 0usize;
    let created = unsafe { nvPTXCompilerCreate(&mut raw_handle, source.len(), source.as_ptr()) };
    if created != 0 {
        return Err(format!("nvPTXCompilerCreate failed: {created}"));
    }
    let compiler = DropGuard::new(raw_handle, |mut handle| unsafe {
        let _ = nvPTXCompilerDestroy(&mut handle);
    });
    let status = unsafe { nvPTXCompilerCompile(*compiler, 2 + i32::from(optimize), args.as_ptr()) };
    if status != 0 {
        let mut log_size = 0usize;
        if unsafe { nvPTXCompilerGetErrorLogSize(*compiler, &mut log_size) } == 0 && log_size > 0 {
            let mut log_buf = vec![0u8; log_size];
            if unsafe { nvPTXCompilerGetErrorLog(*compiler, log_buf.as_mut_ptr()) } == 0 {
                let end = log_buf
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(log_size);
                eprintln!("cuda-patch: {}", String::from_utf8_lossy(&log_buf[..end]));
            }
        }
        return Err(format!("nvPTXCompilerCompile failed: {status}"));
    }
    let mut size = 0usize;
    if unsafe { nvPTXCompilerGetCompiledProgramSize(*compiler, &mut size) } != 0 || size == 0 {
        return Err("empty cubin".into());
    }
    let mut cubin = vec![0u8; size];
    let read = unsafe { nvPTXCompilerGetCompiledProgram(*compiler, cubin.as_mut_ptr()) };
    if read != 0 {
        return Err(format!("nvPTXCompilerGetCompiledProgram failed: {read}"));
    }
    Ok(cubin)
}

pub(crate) fn compile_direct(words: &[u64], sm: u32) -> Result<Vec<u8>, String> {
    let sm_text = format!("sm_{sm}");
    let arch = CString::new(sm_text.as_bytes()).map_err(|err| err.to_string())?;
    let mut body = Vec::new();
    let ok = unsafe {
        ptx_compile(
            words.as_ptr(),
            words.len(),
            arch.as_ptr(),
            c"bpf_main".as_ptr(),
            Some(NonNull::from(&mut body).cast()),
            receive,
        )
    };
    if !ok || body.is_empty() {
        return Err("ptx_compile failed".into());
    }
    let code = trampoline(&body).ok_or("trampoline merge failed")?;
    compile_cubin(&rewrite(code, sm_text.as_bytes()), &sm_text, false)
}

fn patch(probes: &[Probe], input: Vec<u8>) -> Option<PatchOutput> {
    let latin1 = std::str::from_utf8(&input).is_err();
    let mut text = if latin1 {
        latin1_to_utf8(&input)
    } else {
        input
    };
    let mut changed = BTreeSet::new();
    for probe in probes {
        let pass = match (probe.attach_type, probe.kernels().next().unwrap_or(b"")) {
            (8, b"__memcapture") => 2,
            (8, _) => 0,
            (9, _) => 1,
            _ => return None,
        };
        for kernel in probe.kernels() {
            let mut out = Vec::new();
            let status = unsafe {
                ptx_pass(
                    pass,
                    text.as_ptr(),
                    text.len(),
                    kernel.as_ptr(),
                    kernel.len(),
                    probe.words.as_ptr(),
                    probe.words.len(),
                    Some(NonNull::from(&mut out).cast()),
                    receive,
                )
            };
            if status < 0 {
                eprintln!(
                    "cuda-patch: PTX pass failed for program {}",
                    String::from_utf8_lossy(&probe.program)
                );
                return None;
            }
            if status == 1 {
                changed.insert(kernel.to_vec());
                text = out;
            }
        }
    }
    if changed.is_empty() {
        return None;
    }
    let output = if latin1 { utf8_to_latin1(&text)? } else { text };
    let bytes = trampoline(&output)?;
    let entries = entries(&bytes).map(Vec::from).collect();
    Some(PatchOutput {
        bytes,
        changed,
        entries,
    })
}

fn compile_sources(
    sm: u32,
    probes: &[Probe],
    sources: Sources,
) -> Result<Vec<PatchOutput>, String> {
    let sm_text = format!("sm_{sm}");
    let items: Vec<(Vec<u8>, Vec<u8>)> = sources.into_iter().collect();
    let debug_dir = debug().then(|| temp_dir("cuda-patch-debug")).flatten();
    let next = AtomicUsize::new(0);
    let cpus = thread::available_parallelism().map_or(1, usize::from);
    let workers = items.len().min(cpus).clamp(1, 32);
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<(usize, PatchOutput)>, String> {
                    let mut results = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some((name, bytes)) = items.get(index) else {
                            break;
                        };
                        let Some(mut patched) = patch(probes, bytes.clone()) else {
                            continue;
                        };
                        if let Some(dir) = &debug_dir {
                            let _ = fs::write(dir.join(OsStr::from_bytes(name)), &patched.bytes);
                        }
                        let ptx = rewrite(patched.bytes, sm_text.as_bytes());
                        patched.bytes = compile_cubin(&ptx, &sm_text, true)?;
                        results.push((index, patched));
                    }
                    Ok(results)
                })
            })
            .collect();
        let mut compiled = Vec::new();
        for handle in handles {
            let batch = handle
                .join()
                .map_err(|_| "cuda-patch worker panicked".to_string())??;
            compiled.extend(batch);
        }
        compiled.sort_by_key(|(index, _)| *index);
        Ok(compiled.into_iter().map(|(_, source)| source).collect())
    })
}

struct FrameReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> FrameReader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(len).ok_or("frame overflow")?;
        let slice = self.data.get(self.pos..end).ok_or("truncated frame")?;
        self.pos = end;
        Ok(slice)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().map_err(|_| "u32")?,
        ))
    }
    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let len = self.u32()? as usize;
        self.take(len)
    }
}

fn push_section<'a>(out: &mut Vec<u8>, items: impl ExactSizeIterator<Item = &'a [u8]>) {
    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for item in items {
        out.extend_from_slice(&(item.len() as u32).to_le_bytes());
        out.extend_from_slice(item);
    }
}

pub(crate) fn run(request: &[u8]) -> Result<Vec<u8>, String> {
    let mut reader = FrameReader {
        data: request,
        pos: 0,
    };
    let (sm, mode) = (reader.u32()?, reader.take(1)?[0]);
    let payload = reader.bytes()?;
    let probe_count = reader.u32()? as usize;
    let mut probes = Vec::with_capacity(probe_count);
    for _ in 0..probe_count {
        let (program, kernels) = (reader.bytes()?.to_vec(), reader.bytes()?.to_vec());
        let attach_type = reader.u32()? as i32;
        let word_count = reader.u32()? as usize;
        let raw_words = reader.take(word_count.checked_mul(8).ok_or("word overflow")?)?;
        let words = raw_words
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_le_bytes(*word))
            .collect();
        probes.push(Probe {
            program,
            kernels,
            attach_type,
            words,
        });
    }
    if reader.pos != reader.data.len() {
        return Err("trailing frame bytes".into());
    }
    let sources = match mode {
        MODE_FATBIN | MODE_FATBIN_DYNAMIC => extract_fatbin(payload),
        MODE_PTX => Sources::from([(b"module.ptx".to_vec(), payload.to_vec())]),
        MODE_DIR => {
            let path = PathBuf::from(std::str::from_utf8(payload).map_err(|_| "invalid dir")?);
            read_ptx_dir(&path)?
        }
        _ => return Err(format!("unknown mode {mode}")),
    };
    let mut entries: BTreeSet<Vec<u8>> = sources
        .values()
        .flat_map(|source| entries(source).map(Vec::from))
        .collect();
    let compiled = compile_sources(sm, &probes, sources)?;
    let (mut cubins, mut changed) = (Vec::with_capacity(compiled.len()), BTreeSet::new());
    for source in compiled {
        cubins.push(source.bytes);
        changed.extend(source.changed);
        entries.extend(source.entries);
    }
    let mut response = Vec::new();
    push_section(&mut response, cubins.iter().map(Vec::as_slice));
    push_section(&mut response, changed.iter().map(Vec::as_slice));
    push_section(&mut response, entries.iter().map(Vec::as_slice));
    Ok(response)
}

// Move the binary response stream off fd 1 and redirect stdout to stderr so no
// child tool (cuobjdump) or native library (LLVM/nvPTXCompiler) can corrupt it.
fn isolate_response_channel() -> Result<fs::File, String> {
    const F_DUPFD_CLOEXEC: i32 = 1030;
    let out_fd = unsafe { fcntl(1, F_DUPFD_CLOEXEC, 3) };
    if out_fd < 0 {
        return Err("failed to duplicate response fd".into());
    }
    let response = unsafe { fs::File::from_raw_fd(out_fd) };
    if unsafe { dup2(2, 1) } < 0 {
        return Err("failed to redirect stdout to stderr".into());
    }
    Ok(response)
}

pub fn main() -> i32 {
    let run_worker = || -> Result<(), String> {
        let mut output = isolate_response_channel()?;
        let mut request = Vec::new();
        std::io::stdin()
            .read_to_end(&mut request)
            .map_err(|_| "failed to read request".to_string())?;
        let response = run(&request)?;
        output
            .write_all(&response)
            .map_err(|_| "failed to write response".to_string())
    };
    match run_worker() {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("cuda-patch: {error}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_modifiers_and_upgrades_version() {
        let input = b".version 8.1\n.target\tsm_61, texmode_independent\n";
        for (arch, version) in [
            ("sm_86", "8.1"),
            ("sm_100a", "8.5"),
            ("sm_103", "8.8"),
            ("sm_120", "8.7"),
        ] {
            assert_eq!(
                rewrite(input.to_vec(), arch.as_bytes()),
                format!(".version {version}\n.target\t{arch}, texmode_independent\n").as_bytes()
            );
        }
    }

    #[test]
    fn rewrites_ptx_with_non_utf8_line_info() {
        let input = b".version 8.1\n.target sm_61\n.file 1 \"/tmp/caf\xe9.cu\"\n";
        assert_eq!(
            rewrite(input.to_vec(), b"sm_120"),
            b".version 8.7\n.target sm_120\n.file 1 \"/tmp/caf\xe9.cu\"\n"
        );
    }

    #[test]
    fn extracted_ptx_preserves_latin1_line_info() {
        let dir = temp_dir("test").expect("tmp");
        let input = b".file 1 \"/tmp/caf\xe9.cu\"\n.visible .entry k() {}\n";
        fs::write(dir.join("kernel.ptx"), input).expect("write ptx");
        let files = read_ptx_dir(&dir).expect("sources");
        let _ = fs::remove_dir_all(&dir);
        let body = files.get(b"kernel.ptx".as_slice()).expect("kernel.ptx");
        assert_eq!(entries(body).collect::<Vec<_>>(), [b"k".as_slice()]);
        assert!(trampoline(body).expect("trampoline").ends_with(input));
    }

    #[test]
    fn latin1_path_round_trips_through_pass_encoding() {
        let input = b".file 1 \"/tmp/caf\xe9.cu\"\n";
        let utf8 = latin1_to_utf8(input);
        assert_eq!(utf8, b".file 1 \"/tmp/caf\xc3\xa9.cu\"\n");
        assert_eq!(utf8_to_latin1(&utf8).expect("latin1 decode"), input);
    }

    #[test]
    fn merges_headers_without_losing_entry_points() {
        let merged = trampoline(
            b".version 7.1\n.target sm_75\n.address_size 64\n.visible .entry _a$1 () {}\n.entry\nb() {}",
        )
        .expect("trampoline");
        for directive in [".version ", ".target ", ".address_size "] {
            assert_eq!(
                merged
                    .split(|byte| *byte == b'\n')
                    .filter(|line| line.starts_with(directive.as_bytes()))
                    .count(),
                1
            );
        }
        assert_eq!(
            entries(&merged).collect::<Vec<_>>(),
            [b"_a$1".as_slice(), b"b".as_slice()]
        );
    }

    #[test]
    fn compiler_recovers_from_invalid_input() {
        let valid =
            b".version 7.0\n.target sm_75\n.address_size 64\n.visible .entry probe() { ret; }\n";
        for source in [valid.as_slice(), b"invalid".as_slice(), valid.as_slice()] {
            let result = compile_cubin(source, "sm_75", false);
            if source == valid {
                assert!(result.expect("compile valid PTX").starts_with(b"\x7fELF"));
            } else {
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn compile_map_lookup_program() {
        let words = [
            0x16bf,
            0x6f000001b7,
            0xfff01a63,
            0x1b7,
            0xfffc1a63,
            0xfff81a63,
            0xfff41a63,
            0xa2bf,
            0xfffffff000000207,
            0x1000001b7,
            0x100000085,
            0x161,
            0x1663,
            0xb7,
            0x95,
        ];
        assert!(compile_direct(&words, 75)
            .expect("generate and compile BPF PTX")
            .starts_with(b"\x7fELF"));
    }

    #[test]
    fn bundled_passes_select_and_patch_only_matching_kernels() {
        let ptx = ".version 7.0\n.target sm_60\n.address_size 64\n.visible .entry k(.param .u64 k_param_0)\n{\n    .reg .b32 %r<2>;\n    .reg .b64 %rd<2>;\n    ld.param.u64 %rd1, [k_param_0];\n    ld.global.u32 %r1, [%rd1];\n    ret;\n}\n";
        let make_probe = |attach_type: i32, kernel: &str, words: &[u64]| Probe {
            program: b"probe".to_vec(),
            kernels: kernel.as_bytes().to_vec(),
            attach_type,
            words: words.to_vec(),
        };
        for (attach_type, function) in [(8, "__probe_func__k"), (9, "__retprobe_func__k")] {
            assert!(patch(
                &[make_probe(attach_type, "missing", &[u64::MAX])],
                ptx.into()
            )
            .is_none());
            let patched = patch(&[make_probe(attach_type, "k", &[0xb7, 0x95])], ptx.into())
                .expect("patch probe PTX");
            assert!(patched.changed.contains(b"k".as_slice()));
            assert!(std::str::from_utf8(&patched.bytes)
                .expect("utf8 PTX")
                .contains(&format!("call {function}")));
        }
        for (words, reads) in [
            (vec![0xb7, 0x95], false),
            (vec![0x1071, 0x95], true),
            (vec![0x7000001b7, 0x10bf, 0x95], false),
            (vec![0x10215, 0x7000001b7, 0x10bf, 0x95], true),
        ] {
            let patched = patch(&[make_probe(8, "__memcapture", &words)], ptx.into())
                .expect("patch capture PTX");
            let text = std::str::from_utf8(&patched.bytes).expect("utf8 PTX");
            let body = text.split_once("__memcapture__1").expect("find capture").1;
            assert!(body.contains("call __memcapture__1;"));
            assert_eq!(
                body.lines().any(|line| {
                    let trimmed = line.trim_start();
                    trimmed.starts_with("st.u64") || trimmed.starts_with("st.local.u64")
                }),
                reads
            );
        }
    }

    #[test]
    fn fatbin_worker_isolates_stdout_from_cuobjdump() {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::io::AsRawFd;
        use std::os::unix::process::CommandExt;

        if std::env::args_os().next().as_deref() == Some(OsStr::new("cuda-patch-child")) {
            let file = fs::File::create(std::env::var_os("BPFTIME_TEST_OUT").expect("out path"))
                .expect("create response file");
            assert!(unsafe { dup2(file.as_raw_fd(), 1) } >= 0);
            drop(file);
            std::process::exit(main());
        }
        let dir = temp_dir("cuda-patch-stdout").expect("temp dir");
        let (tool, out_path) = (dir.join("fake-cuobjdump"), dir.join("response.bin"));
        let script = concat!(
            "#!/bin/sh\n",
            "printf 'Extracting PTX file and ptxas options 1: fake.1.sm_75.ptx\\n'\n",
            "cat > fake.1.sm_75.ptx << 'EOF'\n",
            ".version 7.0\n.target sm_75\n.address_size 64\n",
            ".visible .entry k() { ret; }\nEOF\n",
        );
        fs::write(&tool, script).expect("write fake cuobjdump");
        fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).expect("chmod");
        let mut request = Vec::new();
        request.extend_from_slice(&75u32.to_le_bytes());
        request.push(MODE_FATBIN);
        for chunk in [b"FBN!".as_slice(), b"p", b"k"] {
            request.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
            request.extend_from_slice(chunk);
            if chunk == b"FBN!" {
                request.extend_from_slice(&1u32.to_le_bytes());
            }
        }
        request.extend_from_slice(&8u32.to_le_bytes());
        request.extend_from_slice(&1u32.to_le_bytes());
        request.extend_from_slice(&0x95u64.to_le_bytes());

        let mut child = Command::new(std::env::current_exe().expect("test exe"))
            .arg0("cuda-patch-child")
            .args([
                "--exact",
                "cuda_patch::tests::fatbin_worker_isolates_stdout_from_cuobjdump",
            ])
            .env("BPFTIME_CUOBJDUMP", &tool)
            .env("BPFTIME_TEST_OUT", &out_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn child");
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(&request)
            .expect("write request");
        let output = child.wait_with_output().expect("wait child");
        let response = fs::read(&out_path).unwrap_or_default();
        let _ = fs::remove_dir_all(&dir);
        assert!(
            output.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut reader = FrameReader {
            data: &response,
            pos: 0,
        };
        assert_eq!(reader.u32().expect("cubin count"), 1);
        assert!(reader.bytes().expect("cubin").starts_with(b"\x7fELF"));
        assert_eq!(reader.u32().expect("changed count"), 1);
        assert_eq!(reader.bytes().expect("changed"), b"k");
        assert_eq!(reader.u32().expect("entries count"), 1);
        assert_eq!(reader.bytes().expect("entry"), b"k");
        assert_eq!(reader.pos, reader.data.len());
    }
}
