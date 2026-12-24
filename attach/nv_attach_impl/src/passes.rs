#![allow(unsafe_code)]
//! Pass discovery, transformation and compilation. Each pass lives in its
//! own link namespace. Keep the library alive as long as any entry uses it.
use crate::{log, protocol, ptx, Addr, OnDrop, Str};
use bpftime_attach_common::linux::DlHandle;
use bpftime_runtime::return_if;
use protocol::Config;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::{c_char, CStr, CString},
    sync::{Arc, Mutex},
};
extern "C" {
    fn dlmopen(namespace: isize, path: Str, flags: i32) -> Addr;
    fn dlsym(handle: Addr, name: Str) -> Addr;
    pub fn free(p: Addr);
    fn ptx_regex(pattern: Str, point: Str) -> bool;
    fn ptx_free(s: *mut c_char);
    fn ptx_compile(words: *const u64, n: usize, sm: Str, name: Str, guard: bool) -> *mut c_char;
}

// The symbol table and its owner are created together. Missing required
// exports close the library before returning from the loader.
macro_rules! load_library {
    ($vis:vis $api:ident { $($field:ident: $ty:ty => $symbol:literal $($optional:ident)?),+ $(,)? }) => {
        $vis struct $api {
            _lib: bpftime_attach_common::linux::DlHandle,
            $($vis $field: $ty,)+
        }

        impl $api {
            fn open(path: &std::ffi::CStr, flags: i32) -> Option<Self> {
                let lib = unsafe { bpftime_attach_common::linux::DlHandle::open(path, flags) }?;
                Some(Self {
                    $($field: load_library!(@resolve lib, $symbol $($optional)?),)+
                    _lib: lib,
                })
            }
        }
    };
    (@resolve $lib:ident, $name:literal optional) => { unsafe { $crate::passes::symbol($lib.as_raw(), $name) } };
    (@resolve $lib:ident, $name:literal) => { unsafe { $crate::passes::symbol($lib.as_raw(), $name) }? };
}
pub(crate) use load_library;
// The named export must have the destination ABI. The caller owns the
// library and keeps it loaded for the lifetime of the returned function.
pub(crate) unsafe fn symbol<T: Copy>(lib: Addr, name: &CStr) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<Addr>()) }
    unsafe {
        let p = dlsym(lib, name.as_ptr());
        (!p.is_null()).then(|| std::mem::transmute_copy(&p))
    }
}

fn text(buf: &[u8]) -> Option<&str> {
    CStr::from_bytes_until_nul(buf).ok()?.to_str().ok()
}

type Print = unsafe extern "C" fn(i32, *mut u8);
type Process = unsafe extern "C" fn(Str, i32, *mut u8) -> i32;
pub(crate) struct Pass {
    _lib: DlHandle,
    config: Config,
    process: Process,
}

impl Pass {
    fn load(path: &str) -> Option<Self> {
        let path = CString::new(path).ok()?;
        // The pass ABI writes at most the supplied capacity. Resolve both
        // entry points while the library owns this isolated namespace.
        let library = unsafe { DlHandle::from_raw(dlmopen(-1, path.as_ptr(), 2)) }?;
        let print: Print = unsafe { symbol(library.as_raw(), c"print_config") }?;
        let process = unsafe { symbol(library.as_raw(), c"process_input") }?;
        let mut buf = vec![0; 10 << 20];
        unsafe { print(buf.len() as i32, buf.as_mut_ptr()) };
        let config = Config::parse(text(&buf)?)?;
        Some(Self {
            _lib: library,
            config,
            process,
        })
    }

    fn discover() -> Vec<Self> {
        let env = ptx::setting("BPFTIME_PTXPASS_LIBRARIES");
        let paths = env.as_deref().or(option_env!("NV_PASSES")).unwrap_or("");
        let libraries = paths.split(':').filter(|path| !path.is_empty());
        libraries
            .filter_map(|path| {
                Self::load(path).or_else(|| {
                    log(4, &format!("Cannot load PTX pass {path}"));
                    None
                })
            })
            .collect()
    }

    fn apply(&self, input: &CStr) -> Option<(String, bool)> {
        for shift in 20..=26 {
            let mut buf = vec![0; 1 << shift];
            let rc = unsafe { (self.process)(input.as_ptr(), buf.len() as i32, buf.as_mut_ptr()) };
            return_if!(rc != 0, None);
            if let Some(response) = text(&buf).and_then(protocol::parse_response) {
                return Some(response);
            }
        }
        None
    }
}

load_library!(pub(crate) Compiler {
    create: extern "C" fn() -> usize => c"nv_attach_impl_create_compiler",
    destroy: unsafe extern "C" fn(usize) -> () => c"nv_attach_impl_destroy_compiler",
    compile: unsafe extern "C" fn(usize, Str, *const Str, i32) -> i32 => c"nv_attach_impl_compile",
    error: unsafe extern "C" fn(usize) -> Str => c"nv_attach_impl_get_error_log",
    program: unsafe extern "C" fn(usize, &mut *const u8, &mut usize) -> i32
        => c"nv_attach_impl_get_compiled_program",
});

impl Compiler {
    pub(crate) fn load() -> Option<Self> {
        let path = ptx::setting("BPFTIME_PTX_COMPILER_LIB");
        let path = CString::new(path.as_deref().or(option_env!("NV_COMPILER"))?).ok()?;
        Self::open(&path, 2)
    }

    pub(crate) fn build(&self, source: &[u8], sm: &str, opt: bool) -> Option<Vec<u8>> {
        let ptx = CString::new(source).ok()?;
        let arch = CString::new(format!("--gpu-name={sm}")).ok()?;
        let args = [arch.as_ptr(), c"--verbose".as_ptr(), c"-O3".as_ptr()];
        let count = if opt { 3 } else { 2 };
        // The loaded compiler owns both outputs. Copy or log the selected
        // one before releasing the handle, including on compilation failure.
        let handle = (self.create)();
        return_if!(handle == 0, None);
        let _compiler = OnDrop(|| unsafe { (self.destroy)(handle) });
        let rc = unsafe { (self.compile)(handle, ptx.as_ptr(), args.as_ptr(), count) };
        if rc == 0 {
            let program = crate::device::output(|(p, n)| unsafe { (self.program)(handle, p, n) });
            if let Some((data, len)) = program.filter(|(p, n)| !p.is_null() && *n != 0) {
                return Some(unsafe { std::slice::from_raw_parts(data, len) }.to_vec());
            }
        }
        let error = unsafe { (self.error)(handle) };
        return_if!(error.is_null(), None);
        log(4, &unsafe { CStr::from_ptr(error) }.to_string_lossy());
        None
    }
}

pub(crate) struct Probe {
    pub program: CString,
    pub kernels: Vec<String>,
    pub words: Vec<u64>,
    pub pass: usize,
}
pub(crate) type Probes = BTreeMap<i32, Probe>;

pub(crate) fn direct(words: &[u64], sm: &str) -> Option<Vec<u8>> {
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
// Never hold either cache lock across a plugin call. Concurrent misses
// share the first published result.
fn cached<K: Eq + std::hash::Hash, V: Clone>(
    cache: &Mutex<HashMap<K, V>>,
    key: K,
    build: impl FnOnce(&K) -> Option<V>,
) -> Option<V> {
    if let Some(hit) = cache.lock().unwrap().get(&key) {
        return Some(hit.clone());
    }
    let value = build(&key)?;
    Some(cache.lock().unwrap().entry(key).or_insert(value).clone())
}

type Response = (String, bool);
type Binary = Arc<[u8]>;
#[derive(Default)]
pub(crate) struct Cache {
    patches: Mutex<HashMap<(usize, CString), Response>>,
    compiled: Mutex<HashMap<Vec<u8>, Binary>>,
}

pub(crate) struct Pipeline {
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

    pub(crate) fn select(&self, ty: i32, kernel: &str) -> Option<usize> {
        let prefix = match ty {
            8 => "kprobe/",
            9 => "kretprobe/",
            _ => "",
        };
        let point = CString::new(format!("{prefix}{kernel}")).ok()?;
        let hit = |p: &CStr| unsafe { ptx_regex(p.as_ptr(), point.as_ptr()) };
        self.passes.iter().position(|p| p.config.matches(ty, hit))
    }

    pub(crate) fn patch(&self, mut input: String) -> Option<(String, HashSet<String>)> {
        let mut changed = HashSet::new();
        for probe in self.probes.values() {
            for kernel in &probe.kernels {
                return_if!(input.contains('\0') || kernel.contains('\0'), None);
                let req = protocol::request(input, kernel.clone(), &probe.words);
                let key = (probe.pass, CString::new(req).ok()?);
                let response = cached(&self.cache.patches, key, |(pass, req)| {
                    self.passes[*pass].apply(req)
                });
                let Some((output, modified)) = response else {
                    log(4, &format!("PTX pass failed for {kernel}"));
                    return None;
                };
                if modified {
                    changed.insert(kernel.clone());
                }
                input = output;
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
        let next = || jobs.lock().unwrap().next();
        let worker = || {
            for (name, source) in std::iter::from_fn(next) {
                let Some((text, kernels)) = ptx::transform(source, |s| self.patch(s)) else {
                    continue;
                };
                if let Some(dir) = &dir {
                    let _ = std::fs::write(dir.join(format!("patched.{name}")), &text);
                }
                let input = ptx::rewrite(text, sm.as_bytes());
                let elf = cached(&self.cache.compiled, input, |ptx| {
                    self.compiler.build(ptx, &sm, true).map(Into::into)
                });
                results.lock().unwrap().insert(name, (elf, kernels));
            }
        };
        std::thread::scope(|scope| {
            let cpus = std::thread::available_parallelism().map_or(1, usize::from);
            for _ in 1..count.min(cpus).min(65) {
                let builder = std::thread::Builder::new();
                if builder.spawn_scoped(scope, worker).is_err() {
                    break;
                }
            }
            worker();
        });
        let results = results.into_inner().unwrap();
        results
            .into_values()
            .map(|(elf, kernels)| {
                changed.extend(kernels);
                elf
            })
            .collect()
    }
}
