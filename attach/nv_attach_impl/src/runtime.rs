#![allow(unsafe_code)]
//! Runtime backend registration and session-owned CUDA resources.
use crate::device::{self, output};
use crate::elf::Images;
use crate::ffi::*;
use crate::hooks::Hooks;
use crate::mailbox::{self, Context};
use crate::maps::{self, Info};
use crate::module::{handle, Module};
use crate::passes::{self, Pipeline, Probes};
use crate::ptx::{self, Sources};
use crate::{log, Addr, OnDrop, Str};
use bpftime_attach_common::tls;
use bpftime_runtime::*;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

// CPU tests use synthetic handles and do not link the driver.
release_handle!(#[cfg(any(not(test), native))] Event: usize, cuEventDestroy_v2);
#[derive(Default)]
pub(crate) struct Session {
    modules: Vec<Module>,
    functions: HashMap<Vec<u8>, usize>,
    registered: HashMap<usize, usize>,
    globals: HashMap<usize, (u64, usize)>,
    registrations: HashMap<usize, (Option<Sources>, Vec<usize>)>,
    changed: HashSet<String>,
    events: Mutex<HashMap<usize, Event>>,
    driver_modules: HashMap<usize, Vec<Module>>,
    driver_functions: HashMap<usize, (usize, Option<usize>)>,
    images: Images,
    pub(crate) loaded: bool,
}

impl Session {
    fn add_probe(&mut self, probes: &mut Probes, id: i32, probe: passes::Probe) {
        if self.loaded {
            // Bootstrap rebuilds static images only. Dynamic handles belong to
            // their original driver load until unload or the last detach.
            let driver_modules = std::mem::take(&mut self.driver_modules);
            let driver_functions = std::mem::take(&mut self.driver_functions);
            *self = Self {
                driver_modules,
                driver_functions,
                ..Self::default()
            };
        }
        probes.insert(id, probe);
    }
}

pub(crate) struct Runtime {
    hooks: Hooks,
    pub(crate) pipeline: Pipeline,
    next_id: i32,
    pub(crate) mailbox: usize,
    pub(crate) maps: Vec<Info>,
    pub(crate) session: Session,
}

// A callback upgrades the weak reference before borrowing any session data.
// Reentrant callbacks during module loading must pass through to the driver.
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    "nv_entered: .zero 1",
    ".popsection"
);
fn enter() -> Option<impl Drop> {
    // This thread's static TLS byte is shared only through Cell.
    let slot = unsafe { &*tls!("nv_entered", Cell<u8>) };
    (slot.replace(1) == 0).then(|| OnDrop(move || slot.set(0)))
}
type Backend = RwLock<Option<Runtime>>;
static ACTIVE: Mutex<Weak<Backend>> = Mutex::new(Weak::new());
static HAS_PROBES: AtomicBool = AtomicBool::new(false);

fn active() -> Option<(impl Drop, Arc<Backend>)> {
    return_if!(!HAS_PROBES.load(Ordering::Acquire), None);
    Some((enter()?, ACTIVE.lock().ok()?.upgrade()?))
}

pub fn read_symbol<T>(
    addr: usize,
    f: impl FnOnce(&Runtime, Option<&CStr>) -> Option<T>,
) -> Option<T> {
    let (_g, owner) = active()?;
    // Constructors can enter registration with the loader lock already held.
    let sym = Images::dynamic_symbol(addr);
    let rt = owner.read().ok()?;
    let r = rt.as_ref().filter(|r| !r.pipeline.probes.is_empty())?;
    f(r, sym.as_deref())
}

pub fn write(f: impl FnOnce(&mut Runtime)) {
    let (_g, owner) = some_or_return!(active());
    let mut rt = owner.write().unwrap();
    let r = some_or_return!(rt.as_mut().filter(|r| !r.pipeline.probes.is_empty()));
    f(r);
}

fn missing<'a>(
    probes: &'a Probes,
    changed: &'a HashSet<String>,
) -> impl Iterator<Item = (&'a CStr, &'a str)> {
    probes.values().flat_map(|p| {
        p.kernels
            .iter()
            .filter(|k| !changed.contains(*k))
            .map(|k| (p.program.as_c_str(), k.as_str()))
    })
}

impl Runtime {
    pub(crate) fn launched(&self, stream: usize, rc: i32) -> i32 {
        return_if!(rc != 0, rc);
        let raw = some_or_return!(handle(|p| cuEventCreate(p, 2)), rc);
        let event = Event { raw };
        return_if!(unsafe { cuEventRecord(raw, stream) } != 0, rc);
        self.session.events.lock().unwrap().insert(stream, event);
        rc
    }

    fn drain(&mut self) {
        let events = self.session.events.get_mut().unwrap();
        return_if!(events.is_empty());
        device::ensure_context();
        let start = Instant::now();
        while {
            events.retain(|_, e| unsafe { cuEventQuery(e.raw) == 600 });
            !events.is_empty()
        } {
            if start.elapsed() >= Duration::from_secs(2) {
                return log(3, "Timed out waiting for CUDA launches");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn clear(&mut self) {
        self.drain();
        self.session = Session::default();
    }

    fn load_modules(&mut self, sources: Sources) -> Option<Vec<Module>> {
        let cubins = self.pipeline.compile(sources, &mut self.session.changed)?;
        cubins
            .into_iter()
            .map(|b| Module::load(&b, self.mailbox, &self.maps))
            .collect()
    }

    fn ingest(&mut self, sources: Sources) -> Option<Vec<usize>> {
        return_if!(sources.is_empty(), Some(Vec::new()));
        let pks = self
            .pipeline
            .probes
            .values()
            .flat_map(|p| p.kernels.iter().map(String::as_str));
        let ks = sources.values().flat_map(|s| ptx::entries(s)).chain(pks);
        let kernels: HashSet<_> = ks.filter_map(|k| CString::new(k).ok()).collect();
        let mods = self.load_modules(sources)?;
        let s = &mut self.session;
        let range = s.modules.len()..s.modules.len() + mods.len();
        for m in &mods {
            let found = kernels
                .iter()
                .filter_map(|n| Some((n.to_bytes().to_vec(), m.function(n)?)));
            s.functions.extend(found);
        }
        s.modules.extend(mods);
        Some(range.collect())
    }

    // Bootstrap rebuilds static images only; dynamic handles keep their load lifetime.
    pub(crate) fn bootstrap(&mut self, mut images: Images) {
        return_if!(self.session.loaded);
        device::ensure_context();
        // An empty input still checks the configured PTX directory.
        let mut avail = images
            .bins
            .drain(..)
            .map(|b| ptx::extract(&b))
            .filter(|s| !s.is_empty());
        let first = avail.next().unwrap_or_else(|| ptx::extract(&[]));
        let ingested = !first.is_empty();
        // Visit every image even after a failed load.
        self.session.loaded = std::iter::once(first)
            .chain(avail)
            .fold(true, |ok, b| ok & self.ingest(b).is_some());
        self.session.images = images;
        return_if!(!ingested);
        for (prog, kern) in missing(&self.pipeline.probes, &self.session.changed) {
            let name = prog.to_string_lossy();
            log(3, &format!("No PTX pass instrumented kernel {kern} (program {name}) in loaded CUDA modules"));
        }
    }

    // Stash extracted PTX until the first registered symbol materializes the module.
    pub fn begin_registration(&mut self, handle: usize, sources: Sources) {
        self.session.registrations.entry(handle).or_default().0 = Some(sources);
    }
    pub fn end_registration(&mut self, handle: usize) {
        self.session.registrations.remove(&handle);
    }

    pub fn register(&mut self, handle: usize, addr: usize, name: &CStr, variable: bool) {
        // First symbol materializes the pending fatbin until __cudaRegisterFatBinaryEnd.
        let pending = self
            .session
            .registrations
            .get_mut(&handle)
            .and_then(|e| e.0.take());
        if let Some(src) = pending {
            let ids = self.ingest(src).unwrap_or_default();
            self.session
                .registrations
                .entry(handle)
                .and_modify(|e| e.1 = ids);
        }
        let s = &mut self.session;
        let (_, ids) = some_or_return!(s.registrations.get(&handle));
        let mut mods = ids.iter().map(|&id| &s.modules[id]);
        if variable {
            if let Some(info) = mods.find_map(|m| m.global(name)) {
                s.globals.insert(addr, info);
            }
        } else if let Some(f) = mods.find_map(|m| m.function(name)) {
            s.functions.insert(name.to_bytes().to_vec(), f);
            s.registered.insert(addr, f);
        }
    }

    pub(crate) fn host(&self, addr: usize, symbol: Option<&CStr>) -> Option<usize> {
        let s = &self.session;
        s.registered.get(&addr).copied().or_else(|| {
            let name = s.loaded.then(|| s.images.resolve(addr, symbol)).flatten()?;
            s.functions.get(name.as_ref()).copied()
        })
    }

    // Driver handles own their patched copies, including module globals.
    // Never reuse a module across independent dynamic loads.
    // Keep an empty entry even on failure to suppress static fallback.
    pub(crate) fn driver_load(&mut self, handle: usize, sources: Sources) {
        self.driver_unload(handle);
        let mods = self.load_modules(sources).unwrap_or_default();
        self.session.driver_modules.insert(handle, mods);
    }
    pub(crate) fn driver_unload(&mut self, module: usize) {
        self.session.driver_modules.remove(&module);
        self.session
            .driver_functions
            .retain(|_, (owner, _)| *owner != module);
    }
    pub(crate) fn driver_function(&mut self, module: usize, f: usize, name: &CStr) {
        if let Some(mods) = self.session.driver_modules.get(&module) {
            let target = mods.iter().find_map(|m| m.function(name));
            self.session.driver_functions.insert(f, (module, target));
        }
    }

    pub(crate) fn driver(&self, func: usize, kern: usize) -> Option<usize> {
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
        // CUDA lends the queried name for the lifetime of the function.
        let name = output(|p| unsafe { get(p, arg) }).filter(|p| !p.is_null())?;
        s.functions
            .get(unsafe { CStr::from_ptr(name) }.to_bytes())
            .copied()
    }

    pub(crate) fn global(&self, addr: usize, symbol: Option<&CStr>) -> Option<(u64, usize)> {
        let s = &self.session;
        s.globals.get(&addr).copied().or_else(|| {
            let name = CString::new(s.images.resolve(addr, symbol)?.as_ref()).ok()?;
            let find = |p| s.modules.iter().find_map(|m| m.global(p));
            // __cxa_demangle returns a malloc-owned string.
            find(&name).or_else(|| {
                let p = name.as_ptr();
                let raw = unsafe { __cxa_demangle(p, null_mut(), null_mut(), null_mut()) };
                return_if!(raw.is_null(), None);
                let _name = OnDrop(|| unsafe { free(raw.cast()) });
                find(unsafe { CStr::from_ptr(raw) })
            })
        })
    }
}

extern "C" fn unavailable(_: Addr, _: Str, _: *mut Addr) -> i32 {
    -19
}
extern "C" fn arm(_: Addr, _: Run, _: Addr, _: Addr, _: i32) -> i32 {
    -22
}

extern "C" fn parse(_: Addr, arg: Str, out: *mut Addr) -> i32 {
    return_if!(arg.is_null() || out.is_null(), -22);
    let input = some_or_return!(unsafe { CStr::from_ptr(arg) }.to_str().ok(), -22);
    let names: Vec<_> = input
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    // Ops transfers one pointer-sized owner to the event's free callback.
    unsafe { *out = Box::into_raw(Box::new(names)).cast() };
    0
}

extern "C" fn free_event(event: Addr) {
    if !event.is_null() {
        unsafe { drop(Box::from_raw(event.cast::<Vec<String>>())) };
    }
}

extern "C" fn detach(obj: Addr, id: i32) -> i32 {
    let _guard = some_or_return!(enter(), -16);
    let mut backend = unsafe { &*obj.cast::<Backend>() }.write().unwrap();
    let r = some_or_return!(backend.as_mut(), -19);
    return_if!(r.pipeline.probes.remove(&id).is_none(), -2);
    if r.pipeline.probes.is_empty() {
        publish_probes(obj, false, false);
        r.clear();
    }
    0
}

extern "C" fn destroy(obj: Addr) {
    let owner = unsafe { Arc::from_raw(obj.cast::<Backend>()) };
    publish_probes(obj, false, true);
    some_or_return!(owner.write().unwrap().as_mut()).clear();
}

fn publish_probes(obj: Addr, present: bool, clear: bool) {
    let mut cur = ACTIVE.lock().unwrap();
    if cur.as_ptr() == obj.cast() {
        HAS_PROBES.store(present, Ordering::Release);
        if clear {
            *cur = Weak::new();
        }
    }
}

pub(crate) fn owns(obj: Addr) -> bool {
    !obj.is_null() && ACTIVE.lock().unwrap().as_ptr() == obj.cast()
}

// The runtime owns this state through detach and releases it on context reset.
pub(crate) fn attach(state: &Cell<Addr>, event: Addr, obj: Addr, p: &ProgState, ty: i32) -> i32 {
    if state.get().is_null() {
        let ctx = some_or_return!(mailbox::create(), -12);
        state.set(Box::into_raw(ctx).cast());
    }
    return_if!(!owns(obj) || p.data.is_null() || p.name.is_null(), -22);
    return_if!(p.count == 0 || p.count > isize::MAX as usize / 8, -22);
    let _guard = some_or_return!(enter(), -16);
    // The live program supplies possibly unaligned instructions and a C name.
    let code = unsafe { std::slice::from_raw_parts(p.data.cast::<[u8; 8]>(), p.count) };
    let ctx = unsafe { &*state.get().cast::<Context>() };
    let owner = unsafe { &*obj.cast::<Backend>() };
    let kernels = some_or_return!(unsafe { event.cast::<Vec<String>>().as_ref() }, -22);
    let program = unsafe { CStr::from_ptr(p.name) }.to_owned();
    let (maps, images) = (maps::descriptors(), Images::scan());
    let mut backend = owner.write().unwrap();
    let r = some_or_return!(backend.as_mut(), -19);
    let pass = some_or_return!(
        passes::select(ty, kernels.first().map_or("", String::as_str)),
        -1
    );
    let words = code.iter().copied().map(u64::from_ne_bytes).collect();
    let id = r.next_id;
    r.next_id += 1;
    if r.session.loaded {
        r.drain();
    }
    r.session.add_probe(
        &mut r.pipeline.probes,
        id,
        passes::Probe {
            program,
            kernels: kernels.clone(),
            words,
            pass,
        },
    );
    publish_probes(obj, true, false);
    (r.maps, r.mailbox) = (maps, ctx.device);
    r.bootstrap(images);
    id
}

pub(crate) fn factory(ctx: Addr) -> Addr {
    return_if!(!crate::register(), null_mut());
    let ready = Hooks::install().map(|hooks| Runtime {
        hooks,
        pipeline: Pipeline::default(),
        next_id: 1,
        mailbox: 0,
        maps: vec![],
        session: Session::default(),
    });
    let parse_fn = if ready.is_some() {
        parse
    } else {
        log(4, "CUDA backend unavailable");
        unavailable
    };
    let rt = Arc::new(RwLock::new(ready));
    let ops = Ops {
        attach: Some(arm),
        detach: Some(detach),
        parse: Some(parse_fn),
        free: Some(free_event),
        destroy: Some(destroy),
        ..Ops::default()
    };
    let obj = Arc::as_ptr(&rt).cast_mut().cast();
    return_if!(
        unsafe { ops.register(ctx, crate::HOOKS.types, obj) } != 0,
        null_mut()
    );
    HAS_PROBES.store(false, Ordering::Release);
    *ACTIVE.lock().unwrap() = Arc::downgrade(&rt);
    Arc::into_raw(rt).cast_mut().cast()
}

#[cfg(test)]
#[path = "tests/runtime.rs"]
mod tests;
