//! Pass discovery, transformation and compilation. Each pass lives in its
//! own link namespace. Keep the library alive as long as any entry uses it.
use crate::{
    log,
    protocol::{self, Config},
    ptx, Str,
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::{c_char, c_void, CStr, CString},
    ptr::{self, NonNull},
    sync::{Arc, Mutex},
};
extern "C" {
    fn dlmopen(namespace: isize, path: Str, flags: i32) -> usize;
    pub fn dlopen(path: Str, flags: i32) -> usize;
    fn dlsym(handle: usize, name: Str) -> usize;
    fn dlclose(handle: usize) -> i32;
    pub fn free(p: *mut c_void);
    fn ptx_regex(pattern: Str, point: Str) -> bool;
    fn ptx_free(s: *mut c_char);
    fn ptx_compile(words: *const u64, n: usize, sm: Str, name: Str, guard: bool) -> *mut c_char;
}
pub struct Library(pub(super) usize);
release_handle!(Library, dlclose);
// The symbol table and its owner are created together. Missing required
// exports close the library before returning from the loader.
macro_rules! load_library {
    ($path:expr, $flags:expr, $api:ident { $($field:ident: $name:literal $($required:ident)?),+ $(,)? }) => {{
        let path: &std::ffi::CStr = $path;
        unsafe {
            let h = $crate::passes::dlopen(path.as_ptr(), $flags);
            let library = (h != 0).then(|| $crate::passes::Library(h))?;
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
    let p = dlsym(lib, name.as_ptr());
    (p != 0).then(|| std::mem::transmute_copy(&p))
}

type Print = unsafe extern "C" fn(i32, *mut u8);
type Process = unsafe extern "C" fn(Str, i32, *mut u8) -> i32;
pub struct Pass {
    _lib: Library,
    config: Config,
    process: Process,
}
impl Pass {
    fn load(path: &str) -> Option<Self> {
        let path = CString::new(path).ok()?;
        // The pass ABI writes at most the supplied capacity. Resolve both
        // entry points while the library owns this isolated namespace.
        let (lib, process, buf) = unsafe {
            let handle = dlmopen(-1, path.as_ptr(), 2);
            let lib = (handle != 0).then(|| Library(handle))?;
            let print: Print = symbol(handle, c"print_config")?;
            let process = symbol(handle, c"process_input")?;
            let mut buf = vec![0; 10 << 20];
            print(buf.len() as i32, buf.as_mut_ptr());
            (lib, process, buf)
        };
        let raw = CStr::from_bytes_until_nul(&buf).ok()?;
        let config = Config::parse(raw.to_str().ok()?)?;
        Some(Self {
            _lib: lib,
            config,
            process,
        })
    }
    #[forbid(unsafe_code)]
    pub fn discover() -> Vec<Self> {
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
    pub fn matches(&self, ty: i32, kernel: &str) -> bool {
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
            if h == 0 {
                return None;
            }
            let (mut p, mut n) = (ptr::null(), 0);
            let result = if (self.compile)(h, ptx.as_ptr(), args.as_ptr(), count) == 0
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
            };
            (self.destroy)(h);
            result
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
    #[forbid(unsafe_code)]
    fn request(&self, input: String, kernel: &str) -> Option<CString> {
        if input.contains('\0') || kernel.contains('\0') {
            return None;
        }
        CString::new(protocol::request(input, kernel.into(), &self.words)).ok()
    }
}
pub type Probes = BTreeMap<i32, Probe>;

pub fn direct(words: &[u64], sm: &str) -> Option<Vec<u8>> {
    let name = CString::new(sm).ok()?;
    let entry = c"bpf_main".as_ptr();
    // Only the LLVM compiler returns owned text across this boundary.
    // Release it with the matching allocator even on invalid UTF-8.
    let body = unsafe {
        let p = NonNull::new(ptx_compile(
            words.as_ptr(),
            words.len(),
            name.as_ptr(),
            entry,
            false,
        ))?;
        let text = CStr::from_ptr(p.as_ptr())
            .to_str()
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| format!(".visible .entry bpf_main {s}"));
        ptx_free(p.as_ptr());
        text?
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
#[derive(Default)]
pub struct Cache {
    patches: Mutex<HashMap<(usize, CString), Response>>,
    compiled: Mutex<HashMap<Vec<u8>, Binary>>,
}
pub struct Pipeline {
    pub passes: Vec<Pass>,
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
    #[forbid(unsafe_code)]
    pub fn patch(&self, mut input: String) -> Option<(String, HashSet<String>)> {
        let mut changed = HashSet::new();
        for probe in self.probes.values() {
            for kernel in &probe.kernels {
                let key = (probe.pass, probe.request(input, kernel)?);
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
                }
                input = output;
            }
        }
        (!changed.is_empty()).then(|| (ptx::trampoline(&input), changed))
    }
    // Only CPU-side passes and compilation run on workers. Loading the
    // resulting images must stay on the calling thread's current context.
    #[forbid(unsafe_code)]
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
