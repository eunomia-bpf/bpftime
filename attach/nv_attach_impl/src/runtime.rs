#![forbid(unsafe_code)]
//! Runtime backend registration and session-owned CUDA resources.
use crate::ffi::{self, Buf, Bytes, CStrBuf, Event, Module, PatchProbe, Table};
use crate::{device, elf::Images, hooks::Hooks, mailbox, maps, Addr};
use bpftime_runtime::*;
use core::ffi::CStr;
use core::mem::DropGuard;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct Probe {
    pub(crate) program: CStrBuf,
    kernels: Bytes,
    pub(crate) words: Buf<u64>,
    attach_type: i32,
}

impl Probe {
    pub(crate) fn kernels(&self) -> impl Iterator<Item = &[u8]> {
        self.kernels
            .split(|byte| *byte == b',')
            .filter(|name| !name.is_empty())
    }
}

pub(crate) type Probes = Table<i32, Probe>;

#[derive(Default)]
pub(crate) struct Session {
    modules: Buf<Module>,
    pub(crate) functions: Table<Bytes, usize>,
    registered: Table<usize, usize>,
    globals: Table<usize, (u64, usize)>,
    pub(crate) registrations: Table<usize, (Option<Bytes>, Range<usize>)>,
    changed: Table<Bytes, ()>,
    pub(crate) events: BoundedLock<Table<usize, Event>>,
    pub(crate) driver_modules: Table<usize, Buf<Module>>,
    pub(crate) driver_functions: Table<usize, (usize, Option<usize>)>,
    images: Images,
    pub(crate) loaded: bool,
}
impl Session {
    fn add_probe(&mut self, probes: &mut Probes, id: i32, probe: Probe) -> Result<(), i32> {
        if self.loaded {
            // Bootstrap rebuilds static images only. Dynamic handles belong to
            // their original driver load until unload or the last detach.
            let previous = core::mem::take(self);
            self.driver_modules = previous.driver_modules;
            self.driver_functions = previous.driver_functions;
        }
        probes.insert(id, probe).ok_or(-12)?;
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Runtime {
    pub(crate) _hooks: Hooks,
    pub(crate) probes: Probes,
    next_id: i32,
    parsed: Table<usize, Bytes>,
    pub(crate) mailbox: Option<mailbox::Context>,
    pub(crate) maps: Buf<maps::Info>,
    pub(crate) session: Session,
}

// Reentrant callbacks during module loading must pass through to the driver.
fn enter() -> Option<impl Drop> {
    ffi::tls_enter().then(|| DropGuard::new((), |_| ffi::tls_clear()))
}

static ACTIVE: BoundedLock<Option<Runtime>> = BoundedLock::new(None);
static HAS_PROBES: AtomicBool = AtomicBool::new(false);

fn with_rt<T>(run: impl FnOnce(&mut Runtime) -> Result<T, i32>) -> Result<T, i32> {
    ACTIVE
        .try_lock(|slot| run(slot.as_mut().ok_or(-19)?))
        .ok_or(-16)?
}
pub fn read_symbol<T>(
    addr: usize,
    run: impl FnOnce(&Runtime, Option<&CStr>) -> Option<T>,
) -> Option<T> {
    return_if!(!HAS_PROBES.load(Ordering::Acquire), None);
    let _guard = enter()?;
    // Constructors can enter registration with the loader lock already held.
    let symbol =
        ffi::with_dynamic_symbol(addr, |sym| CStrBuf::from_bytes(sym.to_bytes())).flatten();
    ACTIVE.try_read(|slot| {
        let active = slot.as_ref().filter(|item| !item.probes.is_empty())?;
        run(active, symbol.as_deref())
    })?
}
pub fn write(run: impl FnOnce(&mut Runtime)) {
    return_if!(!HAS_PROBES.load(Ordering::Acquire));
    let _guard = some_or_return!(enter());
    let _ = ACTIVE.try_lock(|slot| {
        if let Some(rt) = slot.as_mut().filter(|item| !item.probes.is_empty()) {
            run(rt);
        }
    });
}

fn missing<'a>(
    probes: &'a Probes,
    changed: &'a Table<Bytes, ()>,
) -> impl Iterator<Item = (&'a CStr, &'a [u8])> {
    probes.values().flat_map(|probe| {
        probe
            .kernels()
            .filter(|kernel| changed.get(*kernel).is_none())
            .map(move |kernel| (&*probe.program, kernel))
    })
}

impl Runtime {
    fn drain(&mut self) {
        let events = self.session.events.get_mut();
        return_if!(events.is_empty());
        device::ensure_context();
        let start = clock(1);
        loop {
            events.retain(|_, event| event.pending());
            return_if!(events.is_empty());
            if clock(1).saturating_sub(start) >= 2_000_000_000 {
                ffi::log(3, b"Timed out waiting for CUDA launches");
                return;
            }
            ffi::sleep_ms(5);
        }
    }
    fn clear(&mut self) {
        self.drain();
        self.session = Session::default();
    }
}
pub(crate) const MODE_FATBIN: u8 = 0;
pub(crate) const MODE_PTX: u8 = 1;
pub(crate) const MODE_DIR: u8 = 2;
pub(crate) const MODE_FATBIN_DYNAMIC: u8 = 3;

pub(crate) fn sm_arch() -> u32 {
    bpftime_runtime::env(c"BPFTIME_SM_ARCH", |value| {
        let digits = value?.strip_prefix(b"sm_").unwrap_or(value?);
        let end = digits
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        let sm = bpftime_runtime::maps::decimal(digits.get(..end)?)?;
        u32::try_from(sm).ok().filter(|&val| val > 0)
    })
    .or_else(|| {
        device::compute_capability()
            .filter(|&val| val > 0)
            .map(|val| val as u32)
    })
    .unwrap_or(61)
}

impl Runtime {
    fn patch_and_load(
        &mut self,
        mode: u8,
        payload: &[u8],
    ) -> Option<(Buf<Module>, Buf<Bytes>, bool)> {
        let mut probe_requests = Buf::with_capacity(self.probes.len())?;
        for probe in self.probes.values() {
            probe_requests.push(PatchProbe {
                program: probe.program.to_bytes(),
                kernels: &probe.kernels,
                attach_type: probe.attach_type,
                words: &probe.words,
            })?;
        }
        let response = ffi::run_cuda_patch(sm_arch(), mode, payload, &probe_requests)?;
        for name in response.changed.iter() {
            self.session.changed.insert(name.try_clone()?, ())?;
        }
        let mailbox = self.mailbox.as_ref().map_or(0, |context| context.device);
        let mut modules = Buf::with_capacity(response.cubins.len())?;
        for cubin in response.cubins.iter() {
            modules.push(Module::load(cubin, mailbox, &self.maps)?)?;
        }
        let found = !response.entries.is_empty();
        Some((modules, response.entries, found))
    }

    pub(crate) fn load_modules(&mut self, mode: u8, payload: &[u8]) -> Option<Buf<Module>> {
        self.patch_and_load(mode, payload)
            .map(|(modules, _, _)| modules)
    }

    fn ingest(&mut self, mode: u8, payload: &[u8]) -> Option<(Range<usize>, bool)> {
        let (mut modules, entries, found) = self.patch_and_load(mode, payload)?;
        let session = &mut self.session;
        let start = session.modules.len();
        let end = start.checked_add(modules.len())?;
        let probe_kernels = self.probes.values().flat_map(Probe::kernels);
        let names = entries
            .iter()
            .map(core::ops::Deref::deref)
            .chain(probe_kernels);
        for name in names {
            let Some(c_name) = CStrBuf::from_bytes(name) else {
                continue;
            };
            for module in modules.iter() {
                if let Some(function) = module.function(&c_name) {
                    session
                        .functions
                        .insert(Bytes::from_slice(name)?, function)?;
                }
            }
        }
        session.modules.append(&mut modules)?;
        Some((start..end, found))
    }

    // Bootstrap rebuilds static images only; dynamic handles keep their load lifetime.
    pub(crate) fn bootstrap(&mut self, mut images: Images) {
        return_if!(self.session.loaded);
        device::ensure_context();
        let (exe_bins, lib_bins) = (
            core::mem::take(&mut images.exe_bins),
            core::mem::take(&mut images.lib_bins),
        );
        let (mut loaded, mut ingested, mut pre_complete) = (true, false, false);
        if let Some(dir) = ffi::late_ptx_dir() {
            match self.ingest(MODE_DIR, &dir) {
                Some((_, found)) => (pre_complete, ingested) = (found, ingested | found),
                None => loaded = false,
            }
        }
        // Pre-extraction covers only the main executable; shared libraries still
        // have their own .nv_fatbin images and must be scanned independently.
        let exe = if pre_complete { Buf::new() } else { exe_bins };
        let mode = if pre_complete {
            MODE_FATBIN_DYNAMIC
        } else {
            MODE_FATBIN
        };
        for bin in exe.iter().chain(lib_bins.iter()) {
            if pre_complete && ffi::cuobjdump_disabled() {
                continue;
            }
            match self.ingest(mode, bin) {
                Some((_, found)) => ingested |= found,
                None => loaded = false,
            }
        }
        (self.session.loaded, self.session.images) = (loaded, images);
        return_if!(!ingested);
        for (program, kernel) in missing(&self.probes, &self.session.changed) {
            if let Some(msg) = Bytes::concat(&[
                b"No PTX pass instrumented kernel ",
                kernel,
                b" (program ",
                program.to_bytes(),
                b") in loaded CUDA modules",
            ]) {
                ffi::log(3, &msg);
            }
        }
    }
    pub fn register(&mut self, handle: usize, addr: usize, name: &CStr, variable: bool) {
        // First symbol materializes the pending fatbin until __cudaRegisterFatBinaryEnd.
        let slot = self.session.registrations.get_mut(&handle);
        if let Some(source) = slot.and_then(|entry| entry.0.take()) {
            let ids = self
                .ingest(MODE_FATBIN, &source)
                .map(|(ids, _)| ids)
                .unwrap_or(0..0);
            if let Some(entry) = self.session.registrations.get_mut(&handle) {
                entry.1 = ids;
            }
        }
        let sess = &mut self.session;
        let ids = some_or_return!(sess.registrations.get(&handle)).1.clone();
        let Some(mods) = sess.modules.get(ids) else {
            return;
        };
        if variable {
            if let Some(info) = mods.iter().find_map(|item| item.global(name)) {
                let _ = sess.globals.insert(addr, info);
            }
        } else if let Some(function) = mods.iter().find_map(|item| item.function(name)) {
            if let Some(key) = Bytes::from_slice(name.to_bytes()) {
                let _ = sess.functions.insert(key, function);
            }
            let _ = sess.registered.insert(addr, function);
        }
    }
    pub(crate) fn host(&self, addr: usize, symbol: Option<&CStr>) -> Option<usize> {
        let session = &self.session;
        session.registered.get(&addr).copied().or_else(|| {
            let name = session
                .loaded
                .then(|| session.images.resolve(addr, symbol))
                .flatten()?;
            session.functions.get(&*name).copied()
        })
    }
    pub(crate) fn driver_unload(&mut self, module: usize) {
        let _ = self.session.driver_modules.remove(&module);
        self.session
            .driver_functions
            .retain(|_, (owner, _)| *owner != module);
    }
    pub(crate) fn global(&self, addr: usize, symbol: Option<&CStr>) -> Option<(u64, usize)> {
        let session = &self.session;
        session.globals.get(&addr).copied().or_else(|| {
            let name = session.images.resolve(addr, symbol)?;
            let c_name = CStrBuf::from_bytes(&name)?;
            let find = |candidate: &CStr| {
                session
                    .modules
                    .iter()
                    .find_map(|module| module.global(candidate))
            };
            find(&c_name).or_else(|| ffi::demangle(&c_name).and_then(|demangled| find(&demangled)))
        })
    }
}

struct CudaAttach;

impl Attach for CudaAttach {
    fn flags(&self) -> u8 {
        ATTACH_DEVICE
    }
    fn parse(&self, arg: &CStr) -> Result<usize, i32> {
        let raw = Bytes::from_slice(arg.to_bytes()).ok_or(-12)?;
        with_rt(|rt| {
            let id = rt.next_id as usize;
            rt.next_id += 1;
            rt.parsed.insert(id, raw).ok_or(-12)?;
            Ok(id)
        })
    }
    fn free_event(&self, event: usize) {
        let _ = with_rt(|rt| Ok(rt.parsed.remove(&event)));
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
        let _guard = enter().ok_or(-16)?;
        let maps = maps::descriptors().ok_or(-12)?;
        let images = Images::scan();
        with_rt(|rt| {
            let raw = rt.parsed.get(&event).ok_or(-22)?;
            if rt.mailbox.is_none() {
                rt.mailbox = Some(mailbox::create().ok_or(-12)?);
            }
            if !matches!(ty, 8 | 9) {
                return Err(-1);
            }
            let kernels = raw.try_clone().ok_or(-12)?;
            let id = rt.next_id;
            rt.next_id += 1;
            if rt.session.loaded {
                rt.drain();
            }
            let mut words = Buf::with_capacity(code.len()).ok_or(-12)?;
            for word in code {
                words.push(u64::from_ne_bytes(*word)).ok_or(-12)?;
            }
            let probe = Probe {
                program: CStrBuf::from_bytes(name.to_bytes()).ok_or(-12)?,
                kernels,
                words,
                attach_type: ty,
            };
            rt.session.add_probe(&mut rt.probes, id, probe)?;
            HAS_PROBES.store(true, Ordering::Release);
            rt.maps = maps;
            rt.bootstrap(images);
            Ok(id)
        })
    }
    fn detach(&self, _: &mut AttachGuard, id: i32) -> i32 {
        let _guard = some_or_return!(enter(), -16);
        with_rt(|rt| {
            return_if!(rt.probes.remove(&id).is_none(), Err(-2));
            if rt.probes.is_empty() {
                HAS_PROBES.store(false, Ordering::Release);
                rt.clear();
            }
            Ok(0)
        })
        .unwrap_or_else(|error| error)
    }
    fn destroy(&self, _: &mut AttachGuard, close: bool) {
        if close {
            HAS_PROBES.store(false, Ordering::Release);
        }
        let old = ACTIVE.try_lock(|slot| {
            if let Some(rt) = slot.as_mut() {
                if close {
                    rt.clear();
                }
                rt.mailbox = None;
            }
            close.then(|| slot.take()).flatten()
        });
        drop(old);
    }
    fn notify(&self, args: Option<&[u8]>, _start: bool) {
        let (mut late_dir, mut disable) = (None, false);
        for token in some_or_return!(args).split(|byte| matches!(byte, b';' | b' ' | b'\t')) {
            late_dir = token.strip_prefix(b"cuda_late_ptx_dir=").or(late_dir);
            if let Some(value) = token.strip_prefix(b"cuda_disable_cuobjdump=") {
                disable = value.starts_with(b"1");
            }
        }
        if late_dir.is_some() || disable {
            ffi::set_late_ptx(late_dir, disable);
        }
    }
}

pub fn factory(ctx: Addr) -> i32 {
    return_if!(!crate::register(), -22);
    let ready = Hooks::install().map(|_hooks| Runtime {
        _hooks,
        next_id: 1,
        ..Runtime::default()
    });
    if ready.is_none() {
        ffi::log(4, b"CUDA backend unavailable");
    }
    let previous = some_or_return!(ACTIVE.try_lock(|slot| core::mem::replace(slot, ready)), -16);
    let rc = register_attach(ctx, &[8, 9], &CudaAttach);
    if rc < 0 {
        drop(ACTIVE.try_lock(|slot| core::mem::replace(slot, previous)));
        return rc;
    }
    drop(previous);
    HAS_PROBES.store(false, Ordering::Release);
    0
}

#[cfg(test)]
#[path = "tests/runtime.rs"]
mod tests;
