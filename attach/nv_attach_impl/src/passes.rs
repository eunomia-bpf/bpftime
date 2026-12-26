#![allow(unsafe_code)]
//! Direct in-process PTX transformation and cubin compilation.
//! Zero serialized requests, zero C++ trampoline, and zero plugin `.so` loading.
use crate::{device::output, ffi::*, log, module::handle, ptx, OnDrop};
use bpftime_runtime::return_if;
use std::collections::{BTreeMap, HashSet};
use std::ffi::{c_void, CString};
use std::sync::{Mutex, Once};

// Copy emitted UTF-8 PTX bytes synchronously into the caller-owned `String`.
unsafe extern "C" fn receive_string(out: *mut c_void, data: *const u8, len: usize) {
    if let Ok(text) = std::str::from_utf8(unsafe { std::slice::from_raw_parts(data, len) }) {
        unsafe { *out.cast::<String>() = text.to_owned() };
    }
}

// Query a size-prefixed output buffer (compiled cubin or diagnostic log) from `nvPTXCompiler`.
fn read_buf(
    c: usize,
    size_fn: unsafe extern "C" fn(usize, &mut usize) -> i32,
    read_fn: unsafe extern "C" fn(usize, *mut u8) -> i32,
) -> Option<Vec<u8>> {
    let len = output(|out| unsafe { size_fn(c, out) }).filter(|&n| n != 0)?;
    let mut buf = vec![0; len];
    (unsafe { read_fn(c, buf.as_mut_ptr()) } == 0).then_some(buf)
}

// Compile PTX directly via `libnvptxcompiler_static` (no separate compiler `.so`).
pub(crate) fn compile_cubin(source: &[u8], sm: &str, optimize: bool) -> Option<Vec<u8>> {
    static INIT_LOCALE: Once = Once::new();
    // Early character classification in nvPTXCompiler can fault before locale initialization.
    INIT_LOCALE.call_once(|| {
        unsafe { setlocale(6, c"".as_ptr()) };
    });
    let arch = CString::new(format!("--gpu-name={sm}")).ok()?;
    let args = [arch.as_ptr(), c"--verbose".as_ptr(), c"-O3".as_ptr()];
    let c = handle(|o| unsafe { nvPTXCompilerCreate(o, source.len(), source.as_ptr().cast()) })?;
    let _drop = OnDrop(|| {
        let mut h = c;
        unsafe { nvPTXCompilerDestroy(&mut h) };
    });
    if unsafe { nvPTXCompilerCompile(c, 2 + i32::from(optimize), args.as_ptr()) } == 0 {
        if let Some(bin) = read_buf(
            c,
            nvPTXCompilerGetCompiledProgramSize,
            nvPTXCompilerGetCompiledProgram,
        ) {
            return Some(bin);
        }
    }
    if let Some(mut msg) = read_buf(c, nvPTXCompilerGetErrorLogSize, nvPTXCompilerGetErrorLog) {
        msg.truncate(msg.iter().position(|&b| b == 0).unwrap_or(msg.len()));
        log(4, &String::from_utf8_lossy(&msg));
    }
    None
}

// Registered probe metadata tying an eBPF program to its target kernels and pass ID.
pub(crate) struct Probe {
    pub program: CString,
    pub kernels: Vec<String>,
    pub words: Vec<u64>,
    pub pass: usize,
}
// Deterministic attach-id ordering ensures repeatable pass application across runs.
pub(crate) type Probes = BTreeMap<i32, Probe>;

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
    let arch = CString::new(sm).ok()?;
    let mut body = String::new();
    let (ptr, len, dst) = (words.as_ptr(), words.len(), (&raw mut body).cast());
    let (ap, np) = (arch.as_ptr(), c"bpf_main".as_ptr());
    let ok = unsafe { ptx_compile(ptr, len, ap, np, dst, receive_string) };
    return_if!(!ok || body.is_empty(), None);
    let code = ptx::rewrite(ptx::trampoline(&body).into_bytes(), sm.as_bytes());
    if ptx::debug() {
        let _ = std::fs::write("/tmp/directly-run.ptx", &code);
    }
    Some(code)
}

#[derive(Default)]
pub(crate) struct Pipeline {
    pub probes: Probes,
}
impl Pipeline {
    // Run every registered probe pass over `input` and prepend the trampoline if modified.
    pub(crate) fn patch(&self, mut input: String) -> Option<(String, HashSet<String>)> {
        let mut changed = HashSet::new();
        for p in self.probes.values() {
            for k in &p.kernels {
                let mut out = String::new();
                let (ip, il, kp, kl) = (input.as_ptr(), input.len(), k.as_ptr(), k.len());
                let (wp, wl, dst) = (p.words.as_ptr(), p.words.len(), (&raw mut out).cast());
                let rc = unsafe { ptx_pass(p.pass, ip, il, kp, kl, wp, wl, dst, receive_string) };
                if rc < 0 {
                    log(4, &format!("PTX pass failed for {k}"));
                    return None;
                }
                if rc == 1 {
                    changed.insert(k.clone());
                    input = out;
                }
            }
        }
        (!changed.is_empty()).then(|| (ptx::trampoline(&input), changed))
    }

    // Only CPU-side passes and cubin compilation run on worker threads;
    // loading modules stays on the caller's thread with its active CUDA context.
    pub fn compile(
        &self,
        sources: ptx::Sources,
        changed: &mut HashSet<String>,
    ) -> Option<Vec<Vec<u8>>> {
        let arch = ptx::arch();
        let debug_dir = ptx::debug().then(crate::temp).flatten();
        let count = sources.len();
        let (jobs, results) = (Mutex::new(sources.into_iter()), Mutex::new(BTreeMap::new()));
        let worker = || {
            while let Some((name, bytes)) = jobs.lock().unwrap().next() {
                let Some((text, kernels)) = ptx::transform(bytes, |src| self.patch(src)) else {
                    continue;
                };
                if let Some(dir) = &debug_dir {
                    let _ = std::fs::write(dir.join(format!("patched.{name}")), &text);
                }
                let elf = compile_cubin(&ptx::rewrite(text, arch.as_bytes()), &arch, true);
                results.lock().unwrap().insert(name, (elf, kernels));
            }
        };
        std::thread::scope(|scope| {
            let cpus = std::thread::available_parallelism().map_or(1, usize::from);
            for _ in 1..count.min(cpus).min(65) {
                if std::thread::Builder::new()
                    .spawn_scoped(scope, worker)
                    .is_err()
                {
                    break;
                }
            }
            worker();
        });
        results
            .into_inner()
            .unwrap()
            .into_values()
            .map(|(elf, ks)| {
                changed.extend(ks);
                elf
            })
            .collect()
    }
}
