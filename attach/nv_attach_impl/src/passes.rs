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
    pub fn dlsym(handle: usize, name: Str) -> usize;
    fn dlclose(handle: usize) -> i32;
    pub fn free(p: *mut std::ffi::c_void);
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
    if p.is_null() {
        return None;
    }
    let s = CStr::from_ptr(p).to_str().ok().map(str::to_owned);
    ptx_free(p);
    s
}
struct Library(usize);
impl Library {
    unsafe fn open(path: &str, isolated: bool) -> Option<Self> {
        let path = CString::new(path).ok()?;
        let h = if isolated {
            dlmopen(-1, path.as_ptr(), 2)
        } else {
            dlopen(path.as_ptr(), 2)
        };
        (h != 0).then(|| Self(h))
    }
    unsafe fn symbol(&self, name: &CStr) -> Option<usize> {
        let sym = dlsym(self.0, name.as_ptr());
        (sym != 0).then_some(sym)
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.0);
        }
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
    unsafe fn load(path: &str) -> Option<Self> {
        let lib = Library::open(path, true)?;
        let print = std::mem::transmute::<usize, Print>(lib.symbol(c"print_config")?);
        let process = std::mem::transmute::<usize, Process>(lib.symbol(c"process_input")?);
        let mut buf = vec![0; 10 << 20];
        print(buf.len() as i32, buf.as_mut_ptr());
        let raw = CStr::from_bytes_until_nul(&buf).ok()?;
        let config = Config(NonNull::new(ptx_parse(raw.as_ptr()))?);
        Some(Self {
            _lib: lib,
            config,
            process,
        })
    }
    pub unsafe fn discover() -> Vec<Self> {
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
    unsafe fn apply(&self, input: &CStr) -> Option<(String, bool)> {
        for shift in 20..=26 {
            let mut buf = vec![0; 1 << shift];
            if (self.process)(input.as_ptr(), buf.len() as i32, buf.as_mut_ptr()) != 0 {
                return None;
            }
            let mut modified = false;
            if let Ok(s) = CStr::from_bytes_until_nul(&buf) {
                if let Some(result) = take(ptx_response(s.as_ptr(), &mut modified)) {
                    return Some((result, modified));
                }
            }
        }
        None
    }
}

type Create = unsafe extern "C" fn() -> usize;
type Destroy = unsafe extern "C" fn(usize);
type Compile = unsafe extern "C" fn(usize, Str, *const Str, i32) -> i32;
type ErrorLog = unsafe extern "C" fn(usize) -> Str;
type Program = unsafe extern "C" fn(usize, *mut *const u8, *mut usize) -> i32;
pub struct Compiler {
    _lib: Library,
    pub create: Create,
    pub destroy: Destroy,
    pub compile: Compile,
    pub error: ErrorLog,
    pub program: Program,
}
impl Compiler {
    pub unsafe fn load() -> Option<Self> {
        let path = ptx::setting("BPFTIME_PTX_COMPILER_LIB");
        let lib = Library::open(path.as_deref().or(option_env!("NV_COMPILER"))?, false)?;
        macro_rules! api {
            ($ty:ty,$name:literal) => {
                std::mem::transmute::<usize, $ty>(lib.symbol($name)?)
            };
        }
        lib.symbol(c"nv_attach_impl_get_info_log")?;
        Some(Self {
            create: api!(Create, c"nv_attach_impl_create_compiler"),
            destroy: api!(Destroy, c"nv_attach_impl_destroy_compiler"),
            compile: api!(Compile, c"nv_attach_impl_compile"),
            error: api!(ErrorLog, c"nv_attach_impl_get_error_log"),
            program: api!(Program, c"nv_attach_impl_get_compiled_program"),
            _lib: lib,
        })
    }
    pub unsafe fn build(&self, source: &[u8], sm: &str, opt: bool) -> Option<Vec<u8>> {
        let ptx = CString::new(source).ok()?;
        let arch = CString::new(format!("--gpu-name={sm}")).ok()?;
        let args = [arch.as_ptr(), c"--verbose".as_ptr(), c"-O3".as_ptr()];
        let h = (self.create)();
        if h == 0 {
            return None;
        }
        let (mut p, mut n) = (ptr::null(), 0);
        let result = if (self.compile)(h, ptx.as_ptr(), args.as_ptr(), if opt { 3 } else { 2 }) == 0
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
pub struct Probe {
    pub program: CString,
    pub kernels: Vec<String>,
    pub words: Vec<u64>,
    pub pass: usize,
}
pub type Probes = BTreeMap<i32, Probe>;

pub unsafe fn direct(words: &[u64], sm: &str) -> Option<Vec<u8>> {
    let name = CString::new(sm).ok()?;
    let body = take(ptx_compile(
        words.as_ptr(),
        words.len(),
        name.as_ptr(),
        c"bpf_main".as_ptr(),
        false,
        false,
    ))?;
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
    pub unsafe fn patch(&self, mut input: String) -> Option<(String, HashSet<String>)> {
        let mut changed = HashSet::new();
        for probe in self.probes.values() {
            for kernel in &probe.kernels {
                let name = CString::new(kernel.as_bytes()).ok()?;
                let text = CString::new(input).ok()?;
                let request = ptx_request(
                    text.as_ptr(),
                    name.as_ptr(),
                    probe.words.as_ptr(),
                    probe.words.len(),
                );
                let key = (probe.pass, CString::new(take(request)?).ok()?);
                let cached = self.cache.patches.lock().unwrap().get(&key).cloned();
                let (output, modified) = if let Some(hit) = cached {
                    hit
                } else {
                    let Some(response) = self.passes[probe.pass].apply(&key.1) else {
                        log(4, &format!("PTX pass failed for {kernel}"));
                        return None;
                    };
                    self.cache
                        .patches
                        .lock()
                        .unwrap()
                        .insert(key, response.clone());
                    response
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
        let dir = ptx::debug().then(ptx::temp).flatten();
        let count = sources.len();
        let jobs = Mutex::new(sources.into_iter());
        let results = Mutex::new(BTreeMap::new());
        let worker = || unsafe {
            loop {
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
                let hit = self.cache.compiled.lock().unwrap().get(&input).cloned();
                let elf = hit.or_else(|| {
                    let bytes = self.compiler.build(&input, &sm, true)?;
                    Some(
                        self.cache
                            .compiled
                            .lock()
                            .unwrap()
                            .entry(input)
                            .or_insert_with(|| bytes.into())
                            .clone(),
                    )
                });
                results.lock().unwrap().insert(name, (elf, kernels));
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..count
                .min(std::thread::available_parallelism().map_or(1, usize::from))
                .min(65)
            {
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
