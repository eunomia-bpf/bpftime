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
use crate::{log, Addr, OnDrop};
use bpftime_attach_common::tls;
use bpftime_runtime::*;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

// CPU tests use synthetic handles and do not link the driver.
release_handle!(#[cfg(any(not(test), native))] Event: usize, cuEventDestroy_v2);
#[derive(Default)]
pub(crate) struct Session {
    modules: Vec<Module>,
    functions: HashMap<Vec<u8>, usize>,
    registered: HashMap<usize, usize>,
    globals: HashMap<usize, (u64, usize)>,
    pub(crate) registrations: HashMap<usize, (Option<Sources>, Vec<usize>)>,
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
    mailbox_ctx: Option<Box<Context>>,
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
static ACTIVE: Mutex<Option<Arc<Backend>>> = Mutex::new(None);
static HAS_PROBES: AtomicBool = AtomicBool::new(false);

fn active() -> Option<(impl Drop, Arc<Backend>)> {
    return_if!(!HAS_PROBES.load(Ordering::Acquire), None);
    Some((enter()?, ACTIVE.lock().ok()?.clone()?))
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
    p: &'a Probes,
    changed: &'a HashSet<String>,
) -> impl Iterator<Item = (&'a CStr, &'a str)> {
    p.values().flat_map(move |p| {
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
        self.pipeline
            .compile(sources, &mut self.session.changed)?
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

struct CudaAttach;
static BACKEND: CudaAttach = CudaAttach;

impl Attach for CudaAttach {
    fn flags(&self) -> u8 {
        ATTACH_DEVICE
    }
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        let owner = ACTIVE.lock().unwrap().clone().ok_or(-19)?;
        return_if!(owner.read().unwrap().is_none(), Err(-19));
        let names: Vec<_> = arg
            .to_str()
            .map_err(|_| -22)?
            .split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        Ok(Box::into_raw(Box::new(names)) as usize)
    }
    fn free_event(&self, event: usize) {
        if event != 0 {
            unsafe { drop(Box::from_raw(event as *mut Vec<String>)) };
        }
    }
    fn attach_device(
        &self,
        _: &mut AttachGuard,
        event: usize,
        name: &CStr,
        code: &[[u8; 8]],
        ty: i32,
    ) -> Result<i32, i32> {
        let owner = ACTIVE.lock().unwrap().clone().ok_or(-22)?;
        return_if!(code.is_empty(), Err(-22));
        let _guard = enter().ok_or(-16)?;
        let kernels = unsafe { (event as *const Vec<String>).as_ref() }.ok_or(-22)?;
        let (maps, images) = (maps::descriptors(), Images::scan());
        let mut backend = owner.write().unwrap();
        let r = backend.as_mut().ok_or(-19)?;
        if r.mailbox_ctx.is_none() {
            let ctx = mailbox::create().ok_or(-12)?;
            (r.mailbox, r.mailbox_ctx) = (ctx.device, Some(ctx));
        }
        let pass = passes::select(ty, kernels.first().map_or("", String::as_str)).ok_or(-1)?;
        let id = r.next_id;
        r.next_id += 1;
        if r.session.loaded {
            r.drain();
        }
        let probe = passes::Probe {
            program: name.to_owned(),
            kernels: kernels.clone(),
            words: code.iter().copied().map(u64::from_ne_bytes).collect(),
            pass,
        };
        r.session.add_probe(&mut r.pipeline.probes, id, probe);
        HAS_PROBES.store(true, Ordering::Release);
        r.maps = maps;
        r.bootstrap(images);
        Ok(id)
    }
    fn detach(&self, _: &mut AttachGuard, id: i32) -> i32 {
        let _guard = some_or_return!(enter(), -16);
        let owner = some_or_return!(ACTIVE.lock().unwrap().clone(), -19);
        let mut backend = owner.write().unwrap();
        let r = some_or_return!(backend.as_mut(), -19);
        return_if!(r.pipeline.probes.remove(&id).is_none(), -2);
        if r.pipeline.probes.is_empty() {
            HAS_PROBES.store(false, Ordering::Release);
            r.clear();
        }
        0
    }
    fn destroy(&self, _: &mut AttachGuard, close: bool) {
        let mut guard = ACTIVE.lock().unwrap();
        let owner = if close {
            HAS_PROBES.store(false, Ordering::Release);
            guard.take()
        } else {
            guard.clone()
        };
        drop(guard);
        if let Some(owner) = owner {
            if let Some(r) = owner.write().unwrap().as_mut() {
                if close {
                    r.clear();
                }
                (r.mailbox_ctx, r.mailbox) = (None, 0);
            }
        }
    }
}

pub fn factory(ctx: Addr) -> i32 {
    return_if!(!crate::register(), -22);
    let ready = Hooks::install().map(|hooks| Runtime {
        hooks,
        pipeline: Pipeline::default(),
        next_id: 1,
        mailbox_ctx: None,
        mailbox: 0,
        maps: vec![],
        session: Session::default(),
    });
    if ready.is_none() {
        log(4, "CUDA backend unavailable");
    }
    let prev = ACTIVE.lock().unwrap().replace(Arc::new(RwLock::new(ready)));
    let rc = register_attach(ctx, crate::HOOKS.types, &BACKEND);
    if rc < 0 {
        *ACTIVE.lock().unwrap() = prev;
        return rc;
    }
    HAS_PROBES.store(false, Ordering::Release);
    0
}

#[cfg(test)]
#[path = "tests/runtime.rs"]
mod tests;
