//! Runtime backend registration and session-owned CUDA resources.
use crate::ffi::{self, Event, Module};
use crate::{device, elf::Images, hooks::Hooks, mailbox, maps, ptx, Addr};
use bpftime_runtime::*;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(crate) struct Session {
    modules: Vec<Module>,
    pub(crate) functions: HashMap<Vec<u8>, usize>,
    registered: HashMap<usize, usize>,
    globals: HashMap<usize, (u64, usize)>,
    pub(crate) registrations: HashMap<usize, (Option<ptx::Sources>, Vec<usize>)>,
    changed: HashSet<String>,
    pub(crate) events: Mutex<HashMap<usize, Event>>,
    driver_modules: HashMap<usize, Vec<Module>>,
    pub(crate) driver_functions: HashMap<usize, (usize, Option<usize>)>,
    images: Images,
    pub(crate) loaded: bool,
}
impl Session {
    fn add_probe(&mut self, probes: &mut ptx::Probes, id: i32, probe: ptx::Probe) {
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

pub(crate) struct Runtime {
    pub(crate) hooks: Hooks,
    pub(crate) probes: ptx::Probes,
    next_id: i32,
    parsed: HashMap<usize, Vec<String>>,
    pub(crate) mailbox: Option<mailbox::Context>,
    pub(crate) maps: Vec<maps::Info>,
    pub(crate) session: Session,
}

// A callback upgrades the weak reference before borrowing any session data.
type Backend = RwLock<Option<Runtime>>;
static ACTIVE: Mutex<Option<Arc<Backend>>> = Mutex::new(None);
static HAS_PROBES: AtomicBool = AtomicBool::new(false);

fn active() -> Option<(impl Drop, Arc<Backend>)> {
    return_if!(!HAS_PROBES.load(Ordering::Acquire), None);
    Some((ffi::enter()?, ACTIVE.lock().ok()?.clone()?))
}
fn with_rt<T>(f: impl FnOnce(&mut Runtime) -> Result<T, i32>) -> Result<T, i32> {
    let owner = ACTIVE.lock().unwrap().clone().ok_or(-19)?;
    let mut g = owner.write().unwrap();
    f(g.as_mut().ok_or(-19)?)
}
pub fn read_symbol<T>(
    addr: usize,
    f: impl FnOnce(&Runtime, Option<&CStr>) -> Option<T>,
) -> Option<T> {
    let (_g, owner) = active()?;
    // Constructors can enter registration with the loader lock already held.
    let sym = ffi::dynamic_symbol(addr);
    let rt = owner.read().ok()?;
    f(
        rt.as_ref().filter(|r| !r.probes.is_empty())?,
        sym.as_deref(),
    )
}
pub fn write(f: impl FnOnce(&mut Runtime)) {
    let (_g, owner) = some_or_return!(active());
    let mut rt = owner.write().unwrap();
    let r = some_or_return!(rt.as_mut().filter(|r| !r.probes.is_empty()));
    f(r);
}
fn missing<'a>(
    probes: &'a ptx::Probes,
    changed: &'a HashSet<String>,
) -> impl Iterator<Item = (&'a CStr, &'a str)> {
    probes.values().flat_map(move |probe| {
        let prog = probe.program.as_c_str();
        probe
            .kernels
            .iter()
            .filter(|kern| !changed.contains(*kern))
            .map(move |kern| (prog, kern.as_str()))
    })
}

impl Runtime {
    fn drain(&mut self) {
        let events = self.session.events.get_mut().unwrap();
        return_if!(events.is_empty());
        device::ensure_context();
        let start = Instant::now();
        while {
            events.retain(|_, e| e.pending());
            !events.is_empty()
        } {
            if start.elapsed() >= Duration::from_secs(2) {
                return ffi::log(3, "Timed out waiting for CUDA launches");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn clear(&mut self) {
        self.drain();
        self.session = Session::default();
    }
    fn load_modules(&mut self, sources: ptx::Sources) -> Option<Vec<Module>> {
        let mb = self.mailbox.as_ref().map_or(0, |ctx| ctx.device);
        let compiled = ptx::compile(&self.probes, sources, &mut self.session.changed)?;
        compiled
            .iter()
            .map(|bin| Module::load(bin, mb, &self.maps))
            .collect()
    }
    fn ingest(&mut self, sources: ptx::Sources) -> Option<Vec<usize>> {
        return_if!(sources.is_empty(), Some(Vec::new()));
        let probe_kernels = self.probes.values().flat_map(|probe| &probe.kernels);
        let kernels: HashSet<_> = sources
            .values()
            .flat_map(|src| ptx::entries(src))
            .chain(probe_kernels.map(String::as_str))
            .filter_map(|name| CString::new(name).ok())
            .collect();
        let mods = self.load_modules(sources)?;
        let sess = &mut self.session;
        let range = sess.modules.len()..sess.modules.len() + mods.len();
        sess.functions.extend(mods.iter().flat_map(|module| {
            kernels
                .iter()
                .filter_map(|name| Some((name.to_bytes().to_vec(), module.function(name)?)))
        }));
        sess.modules.extend(mods);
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
            .map(|bin| ptx::extract(&bin))
            .filter(|src| !src.is_empty());
        let first = avail.next().unwrap_or_else(|| ptx::extract(&[]));
        let ingested = !first.is_empty();
        // Visit every image even after a failed load.
        let all = std::iter::once(first).chain(avail);
        self.session.loaded = all.fold(true, |ok, bin| ok & self.ingest(bin).is_some());
        self.session.images = images;
        return_if!(!ingested);
        for (prog, kern) in missing(&self.probes, &self.session.changed) {
            let name = prog.to_string_lossy();
            let msg = format!(
                "No PTX pass instrumented kernel {kern} (program {name}) in loaded CUDA modules"
            );
            ffi::log(3, &msg);
        }
    }
    pub fn register(&mut self, handle: usize, addr: usize, name: &CStr, variable: bool) {
        // First symbol materializes the pending fatbin until __cudaRegisterFatBinaryEnd.
        if let Some(src) = self
            .session
            .registrations
            .get_mut(&handle)
            .and_then(|e| e.0.take())
        {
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
            s.globals
                .extend(mods.find_map(|m| m.global(name)).map(|i| (addr, i)));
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
    pub(crate) fn driver_load(&mut self, handle: usize, sources: ptx::Sources) {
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
    pub(crate) fn global(&self, addr: usize, symbol: Option<&CStr>) -> Option<(u64, usize)> {
        let s = &self.session;
        s.globals.get(&addr).copied().or_else(|| {
            let name = CString::new(s.images.resolve(addr, symbol)?.as_ref()).ok()?;
            let find = |p: &CStr| s.modules.iter().find_map(|m| m.global(p));
            find(&name).or_else(|| find(&ffi::demangle(&name)?))
        })
    }
}

struct CudaAttach;

impl Attach for CudaAttach {
    fn flags(&self) -> u8 {
        ATTACH_DEVICE
    }
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        let raw = arg.to_str().map_err(|_| -22)?;
        let names = raw
            .split(',')
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect();
        with_rt(|rt| {
            let id = rt.next_id as usize;
            rt.next_id += 1;
            rt.parsed.insert(id, names);
            Ok(id)
        })
    }
    fn free_event(&self, event: usize) {
        let _ = with_rt(|r| Ok(r.parsed.remove(&event)));
    }
    fn attach_device(
        &self,
        _: &mut AttachGuard,
        event: usize,
        name: &CStr,
        code: &[[u8; 8]],
        ty: i32,
    ) -> Result<i32, i32> {
        return_if!(code.is_empty() || event == 0, Err(-22));
        let _guard = ffi::enter().ok_or(-16)?;
        let (maps, images) = (maps::descriptors(), Images::scan());
        with_rt(|r| {
            let kernels = r.parsed.get(&event).cloned().ok_or(-22)?;
            if r.mailbox.is_none() {
                r.mailbox = Some(mailbox::create().ok_or(-12)?);
            }
            let pass = ptx::select(ty, kernels.first().map_or("", String::as_str)).ok_or(-1)?;
            let id = r.next_id;
            r.next_id += 1;
            if r.session.loaded {
                r.drain();
            }
            let probe = ptx::Probe {
                program: name.to_owned(),
                kernels,
                words: code.iter().copied().map(u64::from_ne_bytes).collect(),
                pass,
            };
            r.session.add_probe(&mut r.probes, id, probe);
            HAS_PROBES.store(true, Ordering::Release);
            r.maps = maps;
            r.bootstrap(images);
            Ok(id)
        })
    }
    fn detach(&self, _: &mut AttachGuard, id: i32) -> i32 {
        let _guard = some_or_return!(ffi::enter(), -16);
        with_rt(|r| {
            return_if!(r.probes.remove(&id).is_none(), Err(-2));
            if r.probes.is_empty() {
                HAS_PROBES.store(false, Ordering::Release);
                r.clear();
            }
            Ok(0)
        })
        .unwrap_or_else(|e| e)
    }
    fn destroy(&self, _: &mut AttachGuard, close: bool) {
        let mut active = ACTIVE.lock().unwrap();
        let owner = if close {
            HAS_PROBES.store(false, Ordering::Release);
            active.take()
        } else {
            active.clone()
        };
        drop(active);
        if let Some(rt) = some_or_return!(owner).write().unwrap().as_mut() {
            if close {
                rt.clear();
            }
            rt.mailbox = None;
        }
    }
    fn notify(&self, args: Option<&[u8]>, _start: bool) {
        let (mut late_dir, mut disable_cuobjdump) = (None, false);
        for token in some_or_return!(args).split(|byte| matches!(byte, b';' | b' ' | b'\t')) {
            if let Some(val) = token.strip_prefix(b"cuda_late_ptx_dir=") {
                late_dir = Some(val);
            } else if let Some(val) = token.strip_prefix(b"cuda_disable_cuobjdump=") {
                disable_cuobjdump = val.starts_with(b"1");
            }
        }
        if late_dir.is_some() || disable_cuobjdump {
            ptx::set_late_ptx(late_dir, disable_cuobjdump);
        }
    }
}

pub fn factory(ctx: Addr) -> i32 {
    return_if!(!crate::register(), -22);
    let ready = Hooks::install().map(|hooks| Runtime {
        hooks,
        probes: ptx::Probes::new(),
        next_id: 1,
        parsed: HashMap::new(),
        mailbox: None,
        maps: vec![],
        session: Session::default(),
    });
    if ready.is_none() {
        ffi::log(4, "CUDA backend unavailable");
    }
    let prev = ACTIVE.lock().unwrap().replace(Arc::new(RwLock::new(ready)));
    let rc = register_attach(ctx, ffi::HOOKS.types, &CudaAttach);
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
