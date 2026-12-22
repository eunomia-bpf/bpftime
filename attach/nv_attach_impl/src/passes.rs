//! Pass discovery, transformation and compilation. Each pass lives in its
//! own link namespace. Keep the library alive as long as any entry uses it.
use crate::{log, ptx, Str};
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
    fn ptx_parse(config: Str) -> *mut c_void;
    fn ptx_matches(config: *const c_void, ty: i32, point: Str) -> bool;
    fn ptx_drop(config: *mut c_void);
    fn ptx_free(s: *mut c_char);
    fn ptx_request(ptx: Str, kernel: Str, words: *const u64, n: usize) -> *mut c_char;
    fn ptx_response(text: Str, modified: *mut bool) -> *mut c_char;
    fn ptx_compile(
        words: *const u64,
        n: usize,
        sm: Str,
        name: Str,
        guard: bool,
        args: bool,
    ) -> *mut c_char;
}
unsafe fn take(p: *mut c_char) -> Option<String> {
    let p = NonNull::new(p)?.as_ptr();
    let s = CStr::from_ptr(p).to_str().ok().map(str::to_owned);
    ptx_free(p);
    s
}
pub struct Library(usize);
impl Library {
    pub fn handle(&self) -> usize {
        self.0
    }
    pub fn open(path: &CStr, flags: i32) -> Option<Self> {
        let h = unsafe { dlopen(path.as_ptr(), flags) };
        (h != 0).then(|| Self(h))
    }
}
// T must match the named function's ABI. Keep the library loaded for all calls.
pub unsafe fn symbol<T: Copy>(lib: usize, name: &CStr) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<usize>()) }
    let p = dlsym(lib, name.as_ptr());
    (p != 0).then(|| std::mem::transmute_copy(&p))
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { dlclose(self.0) };
    }
}

type Print = unsafe extern "C" fn(i32, *mut u8);
type Process = unsafe extern "C" fn(Str, i32, *mut u8) -> i32;
struct Config(NonNull<c_void>);
// SAFETY: ptx_parse owns the patterns and ptx_matches only borrows them
// immutably. The last owner releases the configuration via ptx_drop.
unsafe impl Send for Config {}
unsafe impl Sync for Config {}
impl Drop for Config {
    fn drop(&mut self) {
        unsafe { ptx_drop(self.0.as_ptr()) }
    }
}

pub struct Pass {
    _lib: Library,
    config: Config,
    process: Process,
}
impl Pass {
    fn load(path: &str) -> Option<Self> {
        let path = CString::new(path).ok()?;
        let handle = unsafe { dlmopen(-1, path.as_ptr(), 2) };
        let lib = (handle != 0).then(|| Library(handle))?;
        let print: Print = unsafe { symbol(handle, c"print_config")? };
        let process = unsafe { symbol(handle, c"process_input")? };
        let mut buf = vec![0; 10 << 20];
        unsafe { print(buf.len() as i32, buf.as_mut_ptr()) };
        let raw = CStr::from_bytes_until_nul(&buf).ok()?;
        let config = Config(NonNull::new(unsafe { ptx_parse(raw.as_ptr()) })?);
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
                Self::load(s).or_else(|| {
                    log(4, &format!("Cannot load PTX pass {s}"));
                    None
                })
            })
            .collect()
    }
    pub fn matches(&self, ty: i32, kernel: &str) -> bool {
        let prefix = match ty {
            8 => "kprobe/",
            9 => "kretprobe/",
            _ => "",
        };
        CString::new(format!("{prefix}{kernel}"))
            .is_ok_and(|s| unsafe { ptx_matches(self.config.0.as_ptr(), ty, s.as_ptr()) })
    }
    fn apply(&self, input: &CStr) -> Option<(String, bool)> {
        for shift in 20..=26 {
            let mut buf = vec![0; 1 << shift];
            if unsafe { (self.process)(input.as_ptr(), buf.len() as i32, buf.as_mut_ptr()) } != 0 {
                return None;
            }
            let mut modified = false;
            if let Ok(s) = CStr::from_bytes_until_nul(&buf) {
                if let Some(result) = unsafe { take(ptx_response(s.as_ptr(), &mut modified)) } {
                    return Some((result, modified));
                }
            }
        }
        None
    }
}

pub struct Compiler {
    _lib: Library,
    pub create: unsafe extern "C" fn() -> usize,
    pub destroy: unsafe extern "C" fn(usize),
    pub compile: unsafe extern "C" fn(usize, Str, *const Str, i32) -> i32,
    pub error: unsafe extern "C" fn(usize) -> Str,
    pub program: unsafe extern "C" fn(usize, *mut *const u8, *mut usize) -> i32,
}
impl Compiler {
    pub fn load() -> Option<Self> {
        let path = ptx::setting("BPFTIME_PTX_COMPILER_LIB");
        let path = CString::new(path.as_deref().or(option_env!("NV_COMPILER"))?).ok()?;
        let lib = Library::open(&path, 2)?;
        unsafe {
            symbol::<usize>(lib.0, c"nv_attach_impl_get_info_log")?;
            Some(Self {
                create: symbol(lib.0, c"nv_attach_impl_create_compiler")?,
                destroy: symbol(lib.0, c"nv_attach_impl_destroy_compiler")?,
                compile: symbol(lib.0, c"nv_attach_impl_compile")?,
                error: symbol(lib.0, c"nv_attach_impl_get_error_log")?,
                program: symbol(lib.0, c"nv_attach_impl_get_compiled_program")?,
                _lib: lib,
            })
        }
    }
    pub fn build(&self, source: &[u8], sm: &str, opt: bool) -> Option<Vec<u8>> {
        let ptx = CString::new(source).ok()?;
        let arch = CString::new(format!("--gpu-name={sm}")).ok()?;
        let args = [arch.as_ptr(), c"--verbose".as_ptr(), c"-O3".as_ptr()];
        let h = unsafe { (self.create)() };
        if h == 0 {
            return None;
        }
        let (mut p, mut n) = (ptr::null(), 0);
        let count = if opt { 3 } else { 2 };
        let ok = unsafe {
            (self.compile)(h, ptx.as_ptr(), args.as_ptr(), count) == 0
                && (self.program)(h, &mut p, &mut n) == 0
        };
        let result = if ok && n != 0 && !p.is_null() {
            Some(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
        } else {
            let error = unsafe { (self.error)(h) };
            if !error.is_null() {
                log(4, &unsafe { CStr::from_ptr(error) }.to_string_lossy());
            }
            None
        };
        unsafe { (self.destroy)(h) };
        result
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
        let text = CString::new(input).ok()?;
        let name = CString::new(kernel).ok()?;
        let (p, k) = (text.as_ptr(), name.as_ptr());
        let words = &self.words;
        let request = unsafe { take(ptx_request(p, k, words.as_ptr(), words.len())) }?;
        CString::new(request).ok()
    }
}
pub type Probes = BTreeMap<i32, Probe>;

pub fn direct(words: &[u64], sm: &str) -> Option<Vec<u8>> {
    let name = CString::new(sm).ok()?;
    let entry = c"bpf_main".as_ptr();
    let (ptr, n) = (words.as_ptr(), words.len());
    let body = unsafe { take(ptx_compile(ptr, n, name.as_ptr(), entry, false, false)) }?;
    if body.is_empty() {
        return None;
    }
    let text = ptx::trampoline(&format!(".visible .entry bpf_main {body}"));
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
