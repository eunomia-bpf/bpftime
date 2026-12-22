//! Runtime backend registration and session-owned CUDA resources.
use crate::{
    device::{self, output},
    elf::Images,
    hooks::Hooks,
    log,
    mailbox::Context,
    maps::{self, Info},
    passes::{self, Compiler, Pass, Pipeline, Probes},
    ptx::{self, Sources},
    Addr, Str,
};
use bpftime_runtime::{
    bpftime_attach_ctx_create, bpftime_attach_ctx_init_from_handlers, bpftime_ctx_destroy, Ops, Run,
};
use std::{
    collections::{HashMap, HashSet},
    ffi::{CStr, CString},
    mem::size_of_val,
    ptr::{null, null_mut},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, RwLock, Weak,
    },
    time::{Duration, Instant},
};
extern "C" fn release(_: Addr) {}

extern "C" {
    fn cuModuleLoadDataEx(
        module: *mut usize,
        image: *const u8,
        count: u32,
        opts: *const i32,
        vals: *mut usize,
    ) -> i32;
    #[cfg(any(not(test), native))]
    fn cuModuleUnload(module: usize) -> i32;
    fn cuModuleGetGlobal_v2(ptr: *mut u64, len: *mut usize, module: usize, name: Str) -> i32;
    fn cuModuleGetFunction(out: *mut usize, module: usize, name: Str) -> i32;
    fn cuCtxSynchronize() -> i32;
    fn cuEventCreate(event: *mut usize, flags: u32) -> i32;
    fn cuEventRecord(event: usize, stream: usize) -> i32;
    fn cuEventQuery(event: usize) -> i32;
    #[cfg(any(not(test), native))]
    fn cuEventDestroy_v2(event: usize) -> i32;
    pub fn cuLaunchKernel(
        f: usize,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: usize,
        args: usize,
        extra: usize,
    ) -> i32;
    fn __cxa_demangle(
        name: Str,
        buffer: Addr,
        len: *mut usize,
        status: *mut i32,
    ) -> *mut std::ffi::c_char;
}
struct Module(usize);
#[cfg(any(not(test), native))]
impl Drop for Module {
    fn drop(&mut self) {
        unsafe { cuModuleUnload(self.0) };
    }
}
impl Module {
    // Only compiler-produced cubins reach this loader. The driver copies
    // both globals synchronously while the slices are still borrowed.
    fn load(image: &[u8], mailbox: usize, maps: &[Info]) -> Option<Self> {
        if image.is_empty() {
            return None;
        }
        let data = image.as_ptr();
        let handle = output(|p| unsafe { cuModuleLoadDataEx(p, data, 0, null(), null_mut()) })?;
        (handle != 0).then_some(())?;
        let module = Self(handle);
        if mailbox != 0 {
            let copy = |name: &CStr, src, len| {
                let (ptr, bytes) = module.global(name)?;
                (bytes <= len && unsafe { device::cuMemcpyHtoD_v2(ptr, src, bytes) } == 0)
                    .then_some(())
            };
            let data = mailbox.to_ne_bytes();
            copy(c"constData", data.as_ptr(), data.len())?;
            copy(c"map_info", maps.as_ptr().cast(), size_of_val(maps))?;
        }
        Some(module)
    }
    fn function(&self, name: &CStr) -> Option<usize> {
        output(|p| unsafe { cuModuleGetFunction(p, self.0, name.as_ptr()) }).filter(|&f| f != 0)
    }
    fn global(&self, name: &CStr) -> Option<(u64, usize)> {
        let (mut base, mut len) = (0, 0);
        (unsafe { cuModuleGetGlobal_v2(&mut base, &mut len, self.0, name.as_ptr()) } == 0)
            .then_some((base, len))
    }
}
struct Event(usize);
#[cfg(any(not(test), native))]
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cuEventDestroy_v2(self.0) };
    }
}
#[derive(Default)]
struct Session {
    modules: Vec<Module>,
    pool: HashMap<Arc<[u8]>, usize>,
    functions: HashMap<Vec<u8>, usize>,
    registered: HashMap<usize, usize>,
    globals: HashMap<usize, (u64, usize)>,
    pending: HashMap<usize, Sources>,
    registrations: HashMap<usize, Vec<usize>>,
    changed: HashSet<String>,
    events: Mutex<HashMap<usize, Event>>,
    driver_modules: HashMap<usize, Vec<Module>>,
    driver_functions: HashMap<usize, (usize, Option<usize>)>,
    images: Images,
    loaded: bool,
}
impl Session {
    fn add_probe(&mut self, probes: &mut Probes, id: i32, probe: passes::Probe) {
        if self.loaded {
            // Bootstrap rebuilds static images only. Dynamic handles belong to
            // their original driver load until unload or the last detach.
            *self = Self {
                driver_modules: std::mem::take(&mut self.driver_modules),
                driver_functions: std::mem::take(&mut self.driver_functions),
                ..Self::default()
            };
        }
        probes.insert(id, probe);
    }
}
pub struct Runtime {
    hooks: Hooks,
    pipeline: Pipeline,
    next_id: i32,
    mailbox: usize,
    maps: Vec<Info>,
    session: Session,
}

// A callback upgrades the weak reference before borrowing any session data.
// Reentrant callbacks during module loading must pass through to the driver.
#[macro_use]
#[path = "../../common/tls.rs"]
mod tls;
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    "nv_entered: .zero 1",
    ".popsection"
);
struct Guard(*mut u8);
impl Guard {
    fn enter() -> Option<Self> {
        unsafe {
            let slot = tls!("nv_entered", u8);
            (slot.replace(1) == 0).then(|| Self(slot))
        }
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { self.0.write(0) }
    }
}
type Backend = RwLock<Option<Runtime>>;
static ACTIVE: Mutex<Weak<Backend>> = Mutex::new(Weak::new());
static HAS_PROBES: AtomicBool = AtomicBool::new(false);

fn active() -> Option<(Guard, Arc<Backend>)> {
    if !HAS_PROBES.load(Ordering::Acquire) {
        return None;
    }
    let guard = Guard::enter()?;
    let owner = ACTIVE.lock().ok()?.upgrade()?;
    Some((guard, owner))
}
pub fn read<T>(f: impl FnOnce(&Runtime) -> Option<T>) -> Option<T> {
    // Zero skips the loader lookup for callbacks without a host symbol.
    read_symbol(0, |r, _| f(r))
}
pub fn read_symbol<T>(
    addr: usize,
    f: impl FnOnce(&Runtime, Option<&CStr>) -> Option<T>,
) -> Option<T> {
    let (_guard, owner) = active()?;
    // Constructors can enter registration with the loader lock already held.
    let symbol = Images::dynamic_symbol(addr);
    let runtime = owner.read().ok()?;
    let r = runtime.as_ref().filter(|r| !r.pipeline.probes.is_empty())?;
    f(r, symbol.as_deref())
}
pub fn write(f: impl FnOnce(&mut Runtime)) {
    let Some((_guard, owner)) = active() else {
        return;
    };
    let mut runtime = owner.write().unwrap();
    if let Some(r) = runtime.as_mut().filter(|r| !r.pipeline.probes.is_empty()) {
        f(r)
    }
}

enum Origin {
    Existing,
    Fatbin(usize),
    Driver(usize),
}
#[forbid(unsafe_code)]
fn missing<'a>(
    probes: &'a Probes,
    changed: &'a HashSet<String>,
) -> impl Iterator<Item = (&'a CStr, &'a str)> {
    probes.values().flat_map(|probe| {
        probe
            .kernels
            .iter()
            .filter(|k| !changed.contains(*k))
            .map(|k| (probe.program.as_c_str(), k.as_str()))
    })
}
impl Runtime {
    pub unsafe fn record(&self, stream: usize) {
        let Some(event) = output(|p| unsafe { cuEventCreate(p, 2) }).filter(|&e| e != 0) else {
            return;
        };
        let event = Event(event);
        if unsafe { cuEventRecord(event.0, stream) } == 0 {
            self.session.events.lock().unwrap().insert(stream, event);
        }
    }
    fn drain(&mut self) {
        let events = self.session.events.get_mut().unwrap();
        if !events.is_empty() {
            device::ensure_context();
            let start = Instant::now();
            loop {
                events.retain(|_, e| unsafe { cuEventQuery(e.0) == 600 });
                if events.is_empty() {
                    break;
                }
                if start.elapsed() >= Duration::from_secs(2) {
                    log(3, "Timed out waiting for CUDA launches");
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        self.pipeline.cache = Default::default();
    }
    fn clear(&mut self) {
        self.drain();
        self.session = Session::default();
    }
    #[forbid(unsafe_code)]
    fn ingest(&mut self, sources: Sources, origin: Origin) -> Option<()> {
        if sources.is_empty() {
            return Some(());
        }
        let names = sources.values().flat_map(|s| ptx::entries(s));
        let mut kernels: HashSet<_> = names.map(str::to_owned).collect();
        let probes = &self.pipeline.probes;
        if kernels.is_empty() {
            kernels.extend(probes.values().flat_map(|p| p.kernels.iter().cloned()))
        }
        let s = &mut self.session;
        let images = self.pipeline.compile(sources, &mut s.changed)?;
        // Driver handles own their patched copies, including module globals.
        // Never reuse a module across independent dynamic loads.
        let load = |image: &Arc<[u8]>| Module::load(image, self.mailbox, &self.maps);
        if let Origin::Driver(handle) = origin {
            let modules = images.iter().map(load).collect::<Option<_>>()?;
            s.driver_modules.insert(handle, modules);
            return Some(());
        }
        let mut ids = Vec::new();
        for image in images {
            if let Some(&id) = s.pool.get(&image) {
                ids.push(id);
                continue;
            }
            let module = load(&image).or_else(|| {
                log(4, "Cannot load patched CUDA module");
                None
            })?;
            let id = s.modules.len();
            s.modules.push(module);
            s.pool.insert(image, id);
            ids.push(id);
        }
        for &id in &ids {
            s.functions.extend(kernels.iter().filter_map(|kernel| {
                let name = CString::new(kernel.as_str()).ok()?;
                let f = s.modules[id].function(&name)?;
                Some((name.into_bytes(), f))
            }));
        }
        if let Origin::Fatbin(handle) = origin {
            s.registrations.insert(handle, ids);
        }
        Some(())
    }
    #[forbid(unsafe_code)]
    fn bootstrap(&mut self, mut images: Images) {
        if self.session.loaded {
            return;
        }
        device::ensure_context();
        let mut loaded = true;
        let mut ingested = false;
        for bytes in images.bins.drain(..) {
            let sources = ptx::extract(&bytes);
            if !sources.is_empty() {
                loaded &= self.ingest(sources, Origin::Existing).is_some();
                ingested = true;
            }
        }
        self.session.images = images;
        if !ingested {
            let sources = ptx::extract(&[]);
            ingested = !sources.is_empty();
            loaded &= self.ingest(sources, Origin::Existing).is_some();
        }
        self.session.loaded = loaded;
        if ingested {
            for (program, kernel) in missing(&self.pipeline.probes, &self.session.changed) {
                log(3,&format!("No PTX pass instrumented kernel {kernel} (program {}) in loaded CUDA modules",program.to_string_lossy()));
            }
        }
    }
    pub fn begin_registration(&mut self, handle: usize, sources: Sources) {
        self.session.pending.insert(handle, sources);
    }
    pub fn end_registration(&mut self, handle: usize) {
        self.session.pending.remove(&handle);
        self.session.registrations.remove(&handle);
    }
    pub fn register(&mut self, handle: usize, addr: usize, name: &CStr, variable: bool) {
        if let Some(sources) = self.session.pending.remove(&handle) {
            let _ = self.ingest(sources, Origin::Fatbin(handle));
        }
        let s = &mut self.session;
        let Some(ids) = s.registrations.get(&handle) else {
            return;
        };
        let mut modules = ids.iter().map(|&id| &s.modules[id]);
        if variable {
            if let Some(info) = modules.find_map(|m| m.global(name)) {
                s.globals.insert(addr, info);
            }
        } else if let Some(f) = modules.find_map(|m| m.function(name)) {
            s.functions.insert(name.to_bytes().to_vec(), f);
            s.registered.insert(addr, f);
        }
    }
    #[forbid(unsafe_code)]
    pub fn host(&self, addr: usize, symbol: Option<&CStr>) -> Option<usize> {
        let s = &self.session;
        s.registered.get(&addr).copied().or_else(|| {
            s.loaded.then_some(())?;
            let name = s.images.resolve(addr, symbol)?;
            s.functions.get(name.as_ref()).copied()
        })
    }
    pub fn driver_load(&mut self, handle: usize, sources: Sources) {
        self.driver_unload(handle);
        self.session.driver_modules.insert(handle, vec![]);
        let _ = self.ingest(sources, Origin::Driver(handle));
    }
    pub fn driver_unload(&mut self, module: usize) {
        self.session.driver_modules.remove(&module);
        self.session
            .driver_functions
            .retain(|_, (owner, _)| *owner != module);
    }
    pub fn driver_function(&mut self, module: usize, f: usize, name: &CStr) {
        let s = &mut self.session;
        if let Some(modules) = s.driver_modules.get(&module) {
            let target = modules.iter().find_map(|m| m.function(name));
            s.driver_functions.insert(f, (module, target));
        }
    }
    pub unsafe fn driver(&self, func: usize, kern: usize) -> Option<usize> {
        let s = &self.session;
        if let Some((_, target)) = s.driver_functions.get(&func) {
            return *target;
        }
        if !s.loaded {
            return None;
        }
        let (get, arg) = match (func, kern) {
            (0, 0) => return None,
            (0, k) => (self.hooks.kernel_name?, k),
            (f, _) => (self.hooks.function_name?, f),
        };
        let name = output(|p| get(p, arg)).filter(|p| !p.is_null())?;
        s.functions.get(CStr::from_ptr(name).to_bytes()).copied()
    }
    pub fn retry_bootstrap() {
        if read(|r| Some(!r.session.loaded)) == Some(true) {
            let images = Images::scan();
            write(|r| r.bootstrap(images))
        }
    }
    pub fn global(&self, addr: usize, symbol: Option<&CStr>) -> Option<(u64, usize)> {
        let s = &self.session;
        if let Some(pair) = s.globals.get(&addr) {
            return Some(*pair);
        }
        let name = CString::new(s.images.resolve(addr, symbol)?.as_ref()).ok()?;
        let find = |p| s.modules.iter().find_map(|m| m.global(p));
        if let Some(pair) = find(&name) {
            return Some(pair);
        }
        let raw = unsafe { __cxa_demangle(name.as_ptr(), null_mut(), null_mut(), null_mut()) };
        let raw = std::ptr::NonNull::new(raw)?.as_ptr();
        let result = find(unsafe { CStr::from_ptr(raw) });
        unsafe { passes::free(raw.cast()) };
        result
    }
    fn run(&self, name: &CStr, dims: &[i32; 7]) -> Option<()> {
        let mut probes = self.pipeline.probes.values();
        let probe = probes.find(|p| p.program.as_c_str() == name)?;
        if dims[0] < 1 {
            return None;
        }
        let [n, gx, gy, gz, bx, by, bz] = dims.map(|i| i as u32);
        let arch = ptx::arch();
        let code = passes::direct(&probe.words, &arch)?;
        let elf = self.pipeline.compiler.build(&code, &arch, false)?;
        device::ensure_context();
        let m = Module::load(&elf, self.mailbox, &self.maps)?;
        let f = m.function(c"bpf_main")?;
        for _ in 0..n {
            if unsafe {
                cuLaunchKernel(f, gx, gy, gz, bx, by, bz, 0, 0, 0, 0) != 0
                    || cuCtxSynchronize() != 0
            } {
                return None;
            }
        }
        Some(())
    }
}

extern "C" fn unavailable(_: Addr, _: Str, _: *mut Addr) -> i32 {
    -19
}
unsafe extern "C" fn parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    if arg.is_null() || out.is_null() {
        return -22;
    }
    let Ok(input) = CStr::from_ptr(arg).to_str() else {
        return -22;
    };
    let names = input.split(',').filter(|s| !s.is_empty());
    let names: Vec<_> = names.map(str::to_owned).collect();
    *out = Box::into_raw(Box::new(names)).cast();
    0
}
extern "C" fn free_event(event: Addr) {
    if !event.is_null() {
        unsafe { drop(Box::from_raw(event.cast::<Vec<String>>())) }
    }
}
unsafe extern "C" fn detach(obj: Addr, id: i32) -> i32 {
    let Some(_guard) = Guard::enter() else {
        return -16;
    };
    let mut backend = (*obj.cast::<Backend>()).write().unwrap();
    let Some(r) = backend.as_mut() else {
        return -19;
    };
    if r.pipeline.probes.remove(&id).is_none() {
        return -2;
    }
    if r.pipeline.probes.is_empty() {
        publish_probes(obj, false);
        r.clear()
    }
    0
}
unsafe extern "C" fn destroy(obj: Addr) {
    let owner = Arc::from_raw(obj.cast::<Backend>());
    {
        let mut current = ACTIVE.lock().unwrap();
        if current.as_ptr() == obj.cast() {
            HAS_PROBES.store(false, Ordering::Release);
            *current = Weak::new()
        }
    }
    if let Some(r) = owner.write().unwrap().as_mut() {
        r.clear()
    };
}
extern "C" fn arm(_: Addr, _: Run, _: Addr, _: Addr, _: i32) -> i32 {
    -22
}
fn publish_probes(obj: Addr, present: bool) {
    let current = ACTIVE.lock().unwrap();
    if current.as_ptr() == obj.cast() {
        HAS_PROBES.store(present, Ordering::Release);
    }
}
#[no_mangle]
pub extern "C" fn bpftime_gpu_is_nv_backend(obj: Addr) -> bool {
    !obj.is_null() && ACTIVE.lock().unwrap().as_ptr() == obj.cast()
}
/// # Safety
/// Use a live backend, its parsed event, a NUL-terminated program name and
/// writable `out`. `code` must cover `n` eight-byte instructions. Keep the
/// attach state and its mailbox live while the link is active.
#[no_mangle]
pub unsafe extern "C" fn bpftime_gpu_instantiate_link(
    ctx: *const Context,
    event: Addr,
    obj: Addr,
    code: *const u8,
    n: usize,
    program: Str,
    ty: i32,
    out: *mut i32,
) -> i32 {
    if !bpftime_gpu_is_nv_backend(obj)
        || ctx.is_null()
        || code.is_null()
        || program.is_null()
        || out.is_null()
        || n == 0
        || n > isize::MAX as usize / 8
    {
        return -22;
    }
    let Some(kernels) = event.cast::<Vec<String>>().as_ref() else {
        return -22;
    };
    let Some(_guard) = Guard::enter() else {
        return -16;
    };
    let owner = &*obj.cast::<Backend>();
    let backend = owner.read().unwrap();
    let Some(r) = backend.as_ref() else {
        return -19;
    };
    let kernel = kernels.first().map_or("", String::as_str);
    let Some(pass) = r.pipeline.passes.iter().position(|p| p.matches(ty, kernel)) else {
        return -1;
    };
    drop(backend);
    let maps = maps::descriptors();
    let images = Images::scan();
    let mut backend = owner.write().unwrap();
    let Some(r) = backend.as_mut() else {
        return -19;
    };
    let words = (0..n)
        .map(|i| code.cast::<u64>().add(i).read_unaligned())
        .collect();
    let id = r.next_id;
    r.next_id += 1;
    if r.session.loaded {
        r.drain();
    }
    r.session.add_probe(
        &mut r.pipeline.probes,
        id,
        passes::Probe {
            program: CStr::from_ptr(program).to_owned(),
            kernels: kernels.clone(),
            words,
            pass,
        },
    );
    publish_probes(obj, true);
    r.maps = maps;
    r.mailbox = (*ctx).device;
    r.bootstrap(images);
    *out = id;
    0
}

unsafe extern "C" fn factory(ctx: Addr) -> Addr {
    let ready = Compiler::load().and_then(|compiler| {
        Some(Runtime {
            hooks: Hooks::install()?,
            pipeline: Pipeline {
                passes: Pass::discover(),
                compiler,
                probes: Default::default(),
                cache: Default::default(),
            },
            next_id: 1,
            mailbox: 0,
            maps: Vec::new(),
            session: Session::default(),
        })
    });
    let enabled = ready.is_some();
    if !enabled {
        log(4, "CUDA backend unavailable")
    }
    let runtime = Arc::new(RwLock::new(ready));
    let ops = Ops {
        attach: Some(arm),
        detach: Some(detach),
        parse: Some(if enabled { parse } else { unavailable }),
        free: Some(if enabled { free_event } else { release }),
        mapped: None,
        destroy: Some(destroy),
        signal: false,
        helpers: None,
        stack: None,
    };
    let obj = Arc::as_ptr(&runtime).cast_mut().cast();
    if ops.register(ctx, &[8, 9], obj) != 0 {
        return null_mut();
    }
    let mut current = ACTIVE.lock().unwrap();
    HAS_PROBES.store(false, Ordering::Release);
    *current = Arc::downgrade(&runtime);
    Arc::into_raw(runtime).cast_mut().cast()
}
#[no_mangle]
pub static bpftime_cuda_factory: unsafe extern "C" fn(Addr) -> Addr = factory;

/// # Safety
/// Provide a NUL-terminated `name` and an aligned, readable `dims` array
/// of seven `i32` values for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bpftime_cuda_run(name: Str, dims: *const [i32; 7]) -> i32 {
    if name.is_null() || dims.is_null() {
        return 1;
    }
    let ctx = bpftime_attach_ctx_create();
    if ctx.is_null() {
        return 1;
    }
    let obj = factory(ctx);
    let ok = !obj.is_null()
        && bpftime_attach_ctx_init_from_handlers(ctx, null_mut()) == 0
        && read(|r| r.run(CStr::from_ptr(name), &*dims)).is_some();
    bpftime_ctx_destroy(ctx);
    i32::from(!ok)
}

#[cfg(all(test, not(native)))]
#[test]
fn second_probe_preserves_driver_modules_and_functions() {
    let mut session = Session::default();
    let mut probes = Probes::new();
    let probe = |kernel: &str| passes::Probe {
        program: c"probe".to_owned(),
        kernels: vec![kernel.into()],
        words: vec![],
        pass: 0,
    };
    session.add_probe(&mut probes, 1, probe("k"));
    session.loaded = true;
    session.driver_modules.insert(10, vec![Module(11)]);
    session.driver_functions.insert(20, (10, Some(21)));
    session.add_probe(&mut probes, 2, probe("other"));
    assert_eq!(probes.len(), 2);
    assert!(!session.loaded);
    assert_eq!(session.driver_modules[&10][0].0, 11);
    assert_eq!(session.driver_functions[&20], (10, Some(21)));
}

#[test]
fn reports_only_unpatched_probe_kernels() {
    let mut probes = Probes::new();
    probes.insert(
        1,
        passes::Probe {
            program: c"probe".to_owned(),
            kernels: vec!["first".into(), "late".into()],
            words: vec![],
            pass: 0,
        },
    );
    let patched = HashSet::from(["first".into()]);
    assert_eq!(
        missing(&probes, &patched).collect::<Vec<_>>(),
        [(c"probe", "late")]
    );
}

#[cfg(all(test, native))]
#[test]
fn backend_can_register_again_after_teardown() {
    unsafe {
        let _lock = crate::native::SHM.lock().unwrap();
        for _ in 0..2 {
            let ctx = bpftime_attach_ctx_create();
            assert!(!ctx.is_null());
            let obj = factory(ctx);
            assert!(bpftime_gpu_is_nv_backend(obj));
            assert!((*obj.cast::<Backend>()).read().unwrap().is_some());
            bpftime_ctx_destroy(ctx);
            assert!(!bpftime_gpu_is_nv_backend(obj));
        }
    }
}
