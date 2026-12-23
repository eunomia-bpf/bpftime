#![allow(unsafe_code)]
//! Pass discovery, transformation and compilation. Each pass lives in its
//! own link namespace. Keep the library alive as long as any entry uses it.
use crate::{log, protocol, ptx, Addr, OnDrop, Str};
use bpftime_runtime::return_if;
use protocol::Config;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::{c_char, CStr, CString},
    ptr,
    sync::{Arc, Mutex},
};
extern "C" {
    fn dlmopen(namespace: isize, path: Str, flags: i32) -> usize;
    fn dlopen(path: Str, flags: i32) -> usize;
    fn dlsym(handle: usize, name: Str) -> usize;
    fn dlclose(handle: usize) -> i32;
    pub fn free(p: Addr);
    fn ptx_regex(pattern: Str, point: Str) -> bool;
    fn ptx_free(s: *mut c_char);
    fn ptx_compile(words: *const u64, n: usize, sm: Str, name: Str, guard: bool) -> *mut c_char;
}
pub struct Library(pub(super) usize);
impl Library {
    pub fn open(path: &CStr, flags: i32) -> Option<Self> {
        let h = unsafe { dlopen(path.as_ptr(), flags) };
        (h != 0).then(|| Self(h))
    }
}
release_handle!(Library, dlclose);
// The symbol table and its owner are created together. Missing required
// exports close the library before returning from the loader.
macro_rules! load_library {
    ($path:expr, $flags:expr, $api:ident { $($field:ident: $name:literal $($required:ident)?),+ $(,)? }) => {{
        let library = $crate::passes::Library::open($path, $flags)?;
        let h = library.0;
        unsafe {
            Some($api {
                $($field: load_library!(@resolve h, $name $($required)?),)+
                _lib: library,
            })
        }
    }};
    (@resolve $h:ident, $name:literal optional) => { $crate::passes::symbol($h, $name) };
    (@resolve $h:ident, $name:literal) => { $crate::passes::symbol($h, $name)? };
}
pub(crate) use load_library;
// The named export must have the destination ABI. The caller owns the
// library and keeps it loaded for the lifetime of the returned function.
pub unsafe fn symbol<T: Copy>(lib: usize, name: &CStr) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<usize>()) }
    unsafe {
        let p = dlsym(lib, name.as_ptr());
        (p != 0).then(|| std::mem::transmute_copy(&p))
    }
}

type Print = unsafe extern "C" fn(i32, *mut u8);
type Process = unsafe extern "C" fn(Str, i32, *mut u8) -> i32;
type ProcessV2 = unsafe extern "C" fn(Str, usize, Str, usize, *mut u8, usize, *mut usize) -> i32;
pub struct Pass {
    _lib: Library,
    config: Config,
    process: Process,
    process_v2: Option<ProcessV2>,
}
impl Pass {
    fn load(path: &str) -> Option<Self> {
        let path = CString::new(path).ok()?;
        // The pass ABI writes at most the supplied capacity. Resolve the
        // entry points while the library owns this isolated namespace.
        let (lib, process, process_v2, buf) = unsafe {
            let h = dlmopen(-1, path.as_ptr(), 2);
            let lib = (h != 0).then(|| Library(h))?;
            let print: Print = symbol(h, c"print_config")?;
            let process = symbol(h, c"process_input")?;
            let process_v2 = symbol(h, c"process_input_v2");
            let mut buf = vec![0; 10 << 20];
            print(buf.len() as i32, buf.as_mut_ptr());
            (lib, process, process_v2, buf)
        };
        let raw = CStr::from_bytes_until_nul(&buf).ok()?;
        let config = Config::parse(raw.to_str().ok()?)?;
        Some(Self {
            _lib: lib,
            config,
            process,
            process_v2,
        })
    }
    fn discover() -> Vec<Self> {
        ptx::setting("BPFTIME_PTXPASS_LIBRARIES")
            .as_deref()
            .unwrap_or(option_env!("NV_PASSES").unwrap_or(""))
            .split(':')
            .filter(|s| !s.is_empty())
            .filter_map(|s| {
                let pass = Self::load(s);
                if pass.is_none() {
                    log(4, &format!("Cannot load PTX pass {s}"));
                }
                pass
            })
            .collect()
    }
    fn matches(&self, ty: i32, kernel: &str) -> bool {
        let prefix = match ty {
            8 => "kprobe/",
            9 => "kretprobe/",
            _ => "",
        };
        CString::new(format!("{prefix}{kernel}")).is_ok_and(|s| {
            self.config.matches(ty, |pattern| unsafe {
                ptx_regex(pattern.as_ptr(), s.as_ptr())
            })
        })
    }
    fn apply(&self, input: &CStr) -> Option<(String, bool)> {
        for shift in 20..=26 {
            let mut buf = vec![0; 1 << shift];
            if unsafe { (self.process)(input.as_ptr(), buf.len() as i32, buf.as_mut_ptr()) } != 0 {
                return None;
            }
            let text = CStr::from_bytes_until_nul(&buf)
                .ok()
                .and_then(|s| s.to_str().ok());
            if let Some(response) = text.and_then(protocol::parse_response) {
                return Some(response);
            }
        }
        None
    }
    fn apply_v2(&self, meta: &str, ptx: &str) -> Option<Option<String>> {
        let process = self.process_v2?;
        let mut cap = ptx.len().saturating_add(64 << 10).max(4096);
        for attempt in 0..2 {
            let mut buf = Vec::<u8>::with_capacity(cap);
            let mut out_len = 0usize;
            // SAFETY: process writes at most buf.capacity() bytes and reports the
            // required length on truncation without touching the buffer.
            let status = unsafe {
                process(
                    meta.as_ptr().cast(),
                    meta.len(),
                    ptx.as_ptr().cast(),
                    ptx.len(),
                    buf.as_mut_ptr(),
                    buf.capacity(),
                    &mut out_len,
                )
            };
            match status {
                0 => return Some(None),
                1 if out_len < buf.capacity() => {
                    // SAFETY: process initialized out_len bytes on success.
                    unsafe { buf.set_len(out_len) };
                    return String::from_utf8(buf).ok().map(Some);
                }
                2 if attempt == 0 => cap = out_len.checked_add(1)?,
                _ => return None,
            }
        }
        None
    }
}

pub struct Compiler {
    _lib: Library,
    pub create: extern "C" fn() -> usize,
    pub destroy: unsafe extern "C" fn(usize),
    pub compile: unsafe extern "C" fn(usize, Str, *const Str, i32) -> i32,
    pub error: unsafe extern "C" fn(usize) -> Str,
    pub program: unsafe extern "C" fn(usize, &mut *const u8, &mut usize) -> i32,
}
impl Compiler {
    pub fn load() -> Option<Self> {
        let path = ptx::setting("BPFTIME_PTX_COMPILER_LIB");
        let path = CString::new(path.as_deref().or(option_env!("NV_COMPILER"))?).ok()?;
        load_library!(
            &path,
            2,
            Self {
                create: c"nv_attach_impl_create_compiler",
                destroy: c"nv_attach_impl_destroy_compiler",
                compile: c"nv_attach_impl_compile",
                error: c"nv_attach_impl_get_error_log",
                program: c"nv_attach_impl_get_compiled_program",
            }
        )
    }
    pub fn build(&self, source: &[u8], sm: &str, opt: bool) -> Option<Vec<u8>> {
        let ptx = CString::new(source).ok()?;
        let arch = CString::new(format!("--gpu-name={sm}")).ok()?;
        let args = [arch.as_ptr(), c"--verbose".as_ptr(), c"-O3".as_ptr()];
        let count = if opt { 3 } else { 2 };
        // The loaded compiler owns both outputs. Copy or log the selected
        // one before releasing the handle, including on compilation failure.
        unsafe {
            let h = (self.create)();
            return_if!(h == 0, None);
            let _compiler = OnDrop(|| (self.destroy)(h));
            let (mut p, mut n) = (ptr::null(), 0);
            if (self.compile)(h, ptx.as_ptr(), args.as_ptr(), count) == 0
                && (self.program)(h, &mut p, &mut n) == 0
                && n != 0
                && !p.is_null()
            {
                Some(std::slice::from_raw_parts(p, n).to_vec())
            } else {
                let error = (self.error)(h);
                if !error.is_null() {
                    log(4, &CStr::from_ptr(error).to_string_lossy());
                }
                None
            }
        }
    }
}
pub struct Probe {
    pub program: CString,
    pub kernels: Vec<String>,
    pub words: Vec<u64>,
    pub pass: usize,
}
impl Probe {
    fn request(&self, input: String, kernel: &str) -> Option<CString> {
        return_if!(input.contains('\0') || kernel.contains('\0'), None);
        CString::new(protocol::request(input, kernel.into(), &self.words)).ok()
    }
    fn request_meta(&self, kernel: &str) -> Option<String> {
        return_if!(kernel.contains('\0'), None);
        Some(protocol::request_meta(kernel, &self.words))
    }
}
pub type Probes = BTreeMap<i32, Probe>;

pub fn direct(words: &[u64], sm: &str) -> Option<Vec<u8>> {
    let name = CString::new(sm).ok()?;
    let entry = c"bpf_main".as_ptr();
    // Only the LLVM compiler returns owned text across this boundary.
    // Release it with the matching allocator even on invalid UTF-8.
    let body = unsafe {
        let raw = ptx_compile(words.as_ptr(), words.len(), name.as_ptr(), entry, false);
        return_if!(raw.is_null(), None);
        let _text = OnDrop(|| ptx_free(raw));
        let text = CStr::from_ptr(raw).to_str().ok()?;
        return_if!(text.is_empty(), None);
        format!(".visible .entry bpf_main {text}")
    };
    let text = ptx::trampoline(&body);
    let code = ptx::rewrite(text.into_bytes(), sm.as_bytes());
    if ptx::debug() {
        let _ = std::fs::write("/tmp/directly-run.ptx", &code);
    }
    Some(code)
}
type Response = (String, bool);
type Binary = Arc<[u8]>;
type PatchV2Key = (usize, String, Arc<String>);
#[derive(Default)]
pub struct Cache {
    patches: Mutex<HashMap<(usize, CString), Response>>,
    patches_v2: Mutex<HashMap<PatchV2Key, Arc<String>>>,
    compiled: Mutex<HashMap<Vec<u8>, Binary>>,
}
pub struct Pipeline {
    passes: Vec<Pass>,
    pub compiler: Compiler,
    pub probes: Probes,
    pub cache: Cache,
}
impl Pipeline {
    pub fn new(compiler: Compiler) -> Self {
        Self {
            passes: Pass::discover(),
            compiler,
            probes: Probes::new(),
            cache: Cache::default(),
        }
    }
    pub fn select(&self, ty: i32, kernel: &str) -> Option<usize> {
        self.passes.iter().position(|p| p.matches(ty, kernel))
    }
    pub fn patch(&self, input: String) -> Option<(String, HashSet<String>)> {
        let mut input = Arc::new(input);
        let mut changed = HashSet::new();
        for probe in self.probes.values() {
            for kernel in &probe.kernels {
                if self.passes[probe.pass].process_v2.is_some() {
                    let meta = probe.request_meta(kernel)?;
                    let hit = {
                        let map = self.cache.patches_v2.lock().unwrap();
                        if map.is_empty() {
                            None
                        } else {
                            map.get(&(probe.pass, meta.clone(), Arc::clone(&input)))
                                .cloned()
                        }
                    };
                    if let Some(hit) = hit {
                        changed.insert(kernel.clone());
                        input = hit;
                        continue;
                    }
                    match self.passes[probe.pass].apply_v2(&meta, &input) {
                        None => {
                            log(4, &format!("PTX pass failed for {kernel}"));
                            return None;
                        }
                        Some(None) => {}
                        Some(Some(out)) => {
                            let out = Arc::new(out);
                            self.cache
                                .patches_v2
                                .lock()
                                .unwrap()
                                .insert((probe.pass, meta, Arc::clone(&input)), Arc::clone(&out));
                            changed.insert(kernel.clone());
                            input = out;
                        }
                    }
                    continue;
                }
                let key = (probe.pass, probe.request((*input).clone(), kernel)?);
                let patches = &self.cache.patches;
                let cached = patches.lock().unwrap().get(&key).cloned();
                let response = cached.or_else(|| {
                    let response = self.passes[probe.pass].apply(&key.1)?;
                    patches.lock().unwrap().insert(key, response.clone());
                    Some(response)
                });
                let Some((output, modified)) = response else {
                    log(4, &format!("PTX pass failed for {kernel}"));
                    return None;
                };
                if modified {
                    changed.insert(kernel.clone());
                    input = Arc::new(output);
                }
            }
        }
        (!changed.is_empty()).then(|| (ptx::trampoline(&input), changed))
    }
    // Only CPU-side passes and compilation run on workers. Loading the
    // resulting images must stay on the calling thread's current context.
    pub fn compile(
        &self,
        sources: ptx::Sources,
        changed: &mut HashSet<String>,
    ) -> Option<Vec<Binary>> {
        let sm = ptx::arch();
        let dir = ptx::debug().then(crate::temp).flatten();
        let count = sources.len();
        let jobs = Mutex::new(sources.into_iter());
        let results = Mutex::new(BTreeMap::new());
        let worker = || loop {
            let Some((name, source)) = jobs.lock().unwrap().next() else {
                break;
            };
            let Some((text, kernels)) = ptx::transform(source, |s| self.patch(s)) else {
                continue;
            };
            if let Some(dir) = &dir {
                let _ = std::fs::write(dir.join(format!("patched.{name}")), &text);
            }
            let input = ptx::rewrite(text, sm.as_bytes());
            let cache = &self.cache.compiled;
            let hit = cache.lock().unwrap().get(&input).cloned();
            let elf = hit.or_else(|| {
                let bytes = self.compiler.build(&input, &sm, true)?;
                let mut cache = cache.lock().unwrap();
                Some(cache.entry(input).or_insert_with(|| bytes.into()).clone())
            });
            results.lock().unwrap().insert(name, (elf, kernels));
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
            .map(|(elf, kernels)| {
                changed.extend(kernels);
                elf
            })
            .collect()
    }
}
