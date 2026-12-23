#![allow(unsafe_code)]
//! Runtime backend registration and session-owned CUDA resources.
use crate::{
    device::{self, output},
    elf::Images,
    hooks::Hooks,
    log,
    mailbox::{self, Context},
    maps::{self, Info},
    passes::{self, Compiler, Pipeline, Probes},
    ptx::{self, Sources},
    Addr, Str,
};
use bpftime_runtime::{
    bpftime_attach_ctx_create, bpftime_attach_ctx_init_from_handlers, bpftime_ctx_destroy, Ops, Run,
};
use bpftime_runtime::{return_if, some_or_return};
use std::{
    collections::{HashMap, HashSet},
    ffi::{CStr, CString},
    mem::size_of_val,
    ptr::null_mut,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, RwLock, Weak,
    },
    time::{Duration, Instant},
};

extern "C" {
    fn cuModuleLoadData(module: &mut usize, image: *const u8) -> i32;
    #[cfg(any(not(test), native))]
    fn cuModuleUnload(module: usize) -> i32;
    fn cuModuleGetGlobal_v2(ptr: &mut u64, len: &mut usize, module: usize, name: Str) -> i32;
    fn cuModuleGetFunction(out: &mut usize, module: usize, name: Str) -> i32;
    fn cuCtxSynchronize() -> i32;
    fn cuEventCreate(event: &mut usize, flags: u32) -> i32;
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
struct Event(usize);
// CPU tests use synthetic handles and do not link the driver.
#[cfg(any(not(test), native))]
release_handle!(Module, cuModuleUnload);
#[cfg(any(not(test), native))]
release_handle!(Event, cuEventDestroy_v2);
impl Module {
    // Only compiler-produced cubins reach this loader. The driver copies
    // both globals synchronously while the slices are still borrowed.
    fn load(image: &[u8], mailbox: usize, maps: &[Info]) -> Option<Self> {
        return_if!(image.is_empty(), None);
        // Copy only the extent exported by the loaded module.
        unsafe {
            let handle = output(|p| cuModuleLoadData(p, image.as_ptr())).filter(|&h| h != 0)?;
            let module = Self(handle);
            if mailbox != 0 {
                let copy = |name: &CStr, src, len| {
                    let (ptr, bytes) = module.global(name)?;
                    (bytes <= len && device::cuMemcpyHtoD_v2(ptr, src, bytes) == 0).then_some(())
                };
                let data = mailbox.to_ne_bytes();
                copy(c"constData", data.as_ptr(), data.len())?;
                copy(c"map_info", maps.as_ptr().cast(), size_of_val(maps))?;
            }
            Some(module)
        }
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
use bpftime_attach_common::tls;
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    "nv_entered: .zero 1",
    ".popsection"
);
struct Guard(&'static std::cell::Cell<u8>);
impl Guard {
    fn enter() -> Option<Self> {
        unsafe {
            // This thread's static TLS byte is shared only through Cell.
            let slot = &*tls!("nv_entered", std::cell::Cell<u8>);
            (slot.replace(1) == 0).then(|| Self(slot))
        }
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        self.0.set(0)
    }
}
type Backend = RwLock<Option<Runtime>>;
static ACTIVE: Mutex<Weak<Backend>> = Mutex::new(Weak::new());
static HAS_PROBES: AtomicBool = AtomicBool::new(false);

fn active() -> Option<(Guard, Arc<Backend>)> {
    return_if!(!HAS_PROBES.load(Ordering::Acquire), None);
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
    pub unsafe fn launched(&self, stream: usize, rc: i32) -> i32 {
        if rc == 0 {
            if let Some(event) = output(|p| unsafe { cuEventCreate(p, 2) })
                .filter(|&e| e != 0)
                .map(Event)
            {
                if (unsafe { cuEventRecord(event.0, stream) }) == 0 {
                    self.session.events.lock().unwrap().insert(stream, event);
                }
            }
        }
        rc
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
    fn ingest(&mut self, sources: Sources, origin: Origin) -> Option<()> {
        return_if!(sources.is_empty(), Some(()));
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
        let mut ids = Vec::with_capacity(images.len());
        for image in images {
            if let Some(&id) = s.pool.get(&image) {
                ids.push(id);
                continue;
            }
            let Some(module) = load(&image) else {
                log(4, "Cannot load patched CUDA module");
                return None;
            };
            ids.push(s.modules.len());
            s.pool.insert(image, s.modules.len());
            s.modules.push(module);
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
    fn bootstrap(&mut self, mut images: Images) {
        return_if!(self.session.loaded);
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
                log(
                    3,
                    &format!(
                        "No PTX pass instrumented kernel {kernel} (program {}) in loaded CUDA modules",
                        program.to_string_lossy()
                    ),
                );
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
        return_if!(!s.loaded, None);
        let (get, arg) = match (func, kern) {
            (0, 0) => return None,
            (0, k) => (self.hooks.kernel_name?, k),
            (f, _) => (self.hooks.function_name?, f),
        };
        let name = output(|p| unsafe { get(p, arg) }).filter(|p| !p.is_null())?;
        s.functions
            .get(unsafe { CStr::from_ptr(name) }.to_bytes())
            .copied()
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
        // __cxa_demangle returns a malloc-owned string.
        find(&name).or_else(|| unsafe {
            let raw = __cxa_demangle(name.as_ptr(), null_mut(), null_mut(), null_mut());
            let raw = std::ptr::NonNull::new(raw)?;
            let result = find(CStr::from_ptr(raw.as_ptr()));
            passes::free(raw.as_ptr().cast());
            result
        })
    }
}

extern "C" fn unavailable(_: Addr, _: Str, _: *mut Addr) -> i32 {
    -19
}
unsafe extern "C" fn parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    return_if!(arg.is_null() || out.is_null(), -22);
    let Ok(input) = unsafe { CStr::from_ptr(arg) }.to_str() else {
        return -22;
    };
    let names: Vec<_> = input
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    // Ops transfers one pointer-sized owner to the event's free callback.
    unsafe { *out = Box::into_raw(Box::new(names)).cast() };
    0
}
unsafe extern "C" fn free_event(event: Addr) {
    if !event.is_null() {
        drop(unsafe { Box::from_raw(event.cast::<Vec<String>>()) });
    }
}
unsafe extern "C" fn detach(obj: Addr, id: i32) -> i32 {
    let _guard = some_or_return!(Guard::enter(), -16);
    let mut backend = unsafe { (*obj.cast::<Backend>()).write() }.unwrap();
    let r = some_or_return!(backend.as_mut(), -19);
    return_if!(r.pipeline.probes.remove(&id).is_none(), -2);
    if r.pipeline.probes.is_empty() {
        publish_probes(obj, false);
        r.clear()
    }
    0
}
unsafe extern "C" fn destroy(obj: Addr) {
    let owner = unsafe { Arc::from_raw(obj.cast::<Backend>()) };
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
pub fn owns(obj: Addr) -> bool {
    !obj.is_null() && ACTIVE.lock().unwrap().as_ptr() == obj.cast()
}
// The runtime owns this state through detach and releases it on context reset.
pub unsafe fn attach(
    state: &std::cell::Cell<Addr>,
    event: Addr,
    obj: Addr,
    p: &bpftime_runtime::ProgState,
    ty: i32,
) -> i32 {
    if state.get().is_null() {
        let ctx = some_or_return!(unsafe { mailbox::create() }, -12);
        state.set(Box::into_raw(ctx).cast());
    }
    let ctx = unsafe { &*state.get().cast::<Context>() };
    let (code, n, program) = (p.data, p.count, p.name);
    if !owns(obj) || code.is_null() || program.is_null() || n == 0 || n > isize::MAX as usize / 8 {
        return -22;
    }
    let kernels = some_or_return!(unsafe { event.cast::<Vec<String>>().as_ref() }, -22);
    let _guard = some_or_return!(Guard::enter(), -16);
    let owner = unsafe { &*obj.cast::<Backend>() };
    let backend = owner.read().unwrap();
    let r = some_or_return!(backend.as_ref(), -19);
    let kernel = kernels.first().map_or("", String::as_str);
    let pass = some_or_return!(
        r.pipeline.passes.iter().position(|p| p.matches(ty, kernel)),
        -1
    );
    drop(backend);
    let maps = unsafe { maps::descriptors() };
    let images = Images::scan();
    let mut backend = owner.write().unwrap();
    let r = some_or_return!(backend.as_mut(), -19);
    let words = unsafe { std::slice::from_raw_parts(code.cast::<[u8; 8]>(), n) }
        .iter()
        .copied()
        .map(u64::from_ne_bytes)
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
            program: unsafe { CStr::from_ptr(program) }.to_owned(),
            kernels: kernels.clone(),
            words,
            pass,
        },
    );
    publish_probes(obj, true);
    r.maps = maps;
    r.mailbox = ctx.device;
    r.bootstrap(images);
    id
}

/// # Safety
/// Pass a live attach context that owns the registered backend until teardown.
pub unsafe fn bpftime_cuda_factory(ctx: Addr) -> Addr {
    if !crate::register() {
        return null_mut();
    }
    let ready = Compiler::load().and_then(|compiler| {
        Some(Runtime {
            hooks: Hooks::install()?,
            pipeline: Pipeline::new(compiler),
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
        free: Some(free_event),
        mapped: None,
        destroy: Some(destroy),
        signal: false,
        helpers: None,
        stack: None,
    };
    let obj = Arc::as_ptr(&runtime).cast_mut().cast();
    return_if!(
        unsafe { ops.register(ctx, crate::HOOKS.types, obj) } != 0,
        null_mut()
    );
    let mut current = ACTIVE.lock().unwrap();
    HAS_PROBES.store(false, Ordering::Release);
    *current = Arc::downgrade(&runtime);
    Arc::into_raw(runtime).cast_mut().cast()
}

struct AttachContext(Addr);
release_handle!(AttachContext, bpftime_ctx_destroy);
impl AttachContext {
    fn new() -> Option<Self> {
        let ctx = bpftime_attach_ctx_create();
        (!ctx.is_null()).then(|| Self(ctx))
    }
}
/// # Safety
/// Provide a NUL-terminated `name` and an aligned, readable `dims` array
/// of seven `i32` values for the duration of the call.
pub unsafe fn bpftime_cuda_run(name: Str, dims: &[i32; 7]) -> i32 {
    return_if!(name.is_null(), 1);
    let ctx = some_or_return!(AttachContext::new(), 1);
    if unsafe { bpftime_cuda_factory(ctx.0) }.is_null()
        || (unsafe { bpftime_attach_ctx_init_from_handlers(ctx.0, null_mut()) }) != 0
    {
        return 1;
    }
    let name = unsafe { CStr::from_ptr(name) };
    let ran = read(|r| {
        let probe = r
            .pipeline
            .probes
            .values()
            .find(|p| p.program.as_c_str() == name)?;
        (dims[0] > 0).then_some(())?;
        let [n, gx, gy, gz, bx, by, bz] = dims.map(|i| i as u32);
        let arch = ptx::arch();
        let code = passes::direct(&probe.words, &arch)?;
        let elf = r.pipeline.compiler.build(&code, &arch, false)?;
        device::ensure_context();
        let m = Module::load(&elf, r.mailbox, &r.maps)?;
        let f = m.function(c"bpf_main")?;
        (0..n)
            .all(|_| {
                (unsafe { cuLaunchKernel(f, gx, gy, gz, bx, by, bz, 0, 0, 0, 0) }) == 0
                    && (unsafe { cuCtxSynchronize() }) == 0
            })
            .then_some(())
    });
    i32::from(ran.is_none())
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
        static OTHER: crate::DeviceHooks = crate::DeviceHooks { ..crate::HOOKS };
        assert!(crate::register());
        assert!(!bpftime_runtime::install_device_hooks(&OTHER));
        for _ in 0..2 {
            let ctx = AttachContext::new().unwrap();
            let obj = bpftime_cuda_factory(ctx.0);
            assert!(owns(obj));
            assert!((*obj.cast::<Backend>()).read().unwrap().is_some());
            drop(ctx);
            assert!(!owns(obj));
        }
    }
}
