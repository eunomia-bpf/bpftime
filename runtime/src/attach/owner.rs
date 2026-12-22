// SPDX-License-Identifier: MIT
//! Backend objects and private data remain live through the last detach.
use super::*;
use core::cell::Cell;
use core::fmt::Write;
use core::ptr::NonNull;
use core::sync::atomic::AtomicUsize;
use core::sync::atomic::Ordering::{Relaxed, SeqCst};
use sys::{EBUSY, ENOMEM, ENOTSUP};
storage::weak_gpu! {
    bpftime_gpu_is_nv_backend(Ptr) -> bool = false;
    bpftime_gpu_create_attach_state() -> Ptr = null_mut();
    bpftime_gpu_start_watcher(Ptr) -> () = ();
    bpftime_gpu_stop_watcher(Ptr) -> () = ();
    bpftime_gpu_destroy_attach_state(Ptr) -> () = ();
    bpftime_gpu_instantiate_link(Ptr, Ptr, Ptr, *const u8, usize, Name, i32, *mut i32) -> i32 = -ENOTSUP as i32;
}
#[path = "ops.rs"]
mod ops;
pub use ops::{Ops, Register, Run};
struct Backend {
    ops: Ops,
    object: Ptr,
}
struct Context {
    registry: AttachRegistry,
    backends: [Backend; 64],
    len: usize,
    busy: ExecutionCount,
    readers: ExecutionCount,
    epoch: Cell<u64>,
    gpu: Cell<Ptr>,
    slots: AtomicPtr<u8>,
    slot_len: AtomicUsize,
}
// Only the busy writer touches the cells. Readers see just published.
// The mapping starts zeroed, including the Empty discriminant.
struct Slot<'a> {
    published: AtomicPtr<ProgState>,
    ticket: Cell<u64>,
    owner: Cell<Owner<'a>>,
}
#[repr(u8)]
#[derive(Clone, Copy)]
enum Owner<'a> {
    Empty(i32) = 0,
    Program(Program),
    Event(&'a Backend, Ptr),
    Link(NonNull<Link<'a>>, i32),
}
struct Link<'a> {
    bindings: [(i32, u64); 3],
    program: Program,
    backend: &'a Backend,
    cookie: Option<u64>,
    ctx: &'a Context,
    active: ExecutionCount,
}
#[forbid(unsafe_code)]
fn valid(bindings: &[(i32, u64); 3]) -> bool {
    bindings.iter().all(|&(fd, ticket)| ticket == fd_ticket(fd))
}
#[repr(C)]
struct SignalHooks {
    ip: unsafe extern "C" fn(*mut bool) -> u64,
    set: unsafe extern "C" fn(u64, u64) -> u64,
}
// Only copy values out of the current thread's callback record.
fn callbacks<T>(read: impl FnOnce(&sys::task::Callbacks) -> T) -> T {
    unsafe { read(&*sys::task::bpftime_callback_state()) }
}
#[forbid(unsafe_code)]
pub(crate) fn callback_active() -> bool {
    callbacks(|c| c.depth != 0)
}
#[cfg(target_os = "linux")]
pub(super) fn event_generation(config: &mut u32) -> u64 {
    let c = unsafe { &*bpftime_config() };
    let bytes = c.probe_read_window_bytes.min(512);
    *config = (bytes + 1) | (c.probe_read_lookbehind_bytes.min(bytes) << 13);
    callbacks(|c| c.generation)
}
pub(super) unsafe extern "C" fn override_value(ctx: u64, v: u64) -> u64 {
    let (signal, set, data) = callbacks(|c| (c.signal, c.override_cb.set, c.override_cb.data));
    if !signal.is_null() {
        let hooks = ATTACH.load(Acquire).cast::<SignalHooks>();
        return hooks.as_ref().map_or(-EINVAL as u64, |h| (h.set)(ctx, v));
    }
    some_or_return!(set, -EINVAL as u64)(data, ctx, v);
    0
}
fn link<T>(read: impl FnOnce(&Link) -> T) -> Option<T> {
    // run pins the link for the TLS entry's lifetime. Never return a borrowed link.
    unsafe { current_link().cast::<Link>().as_ref() }.map(read)
}
pub(crate) fn callback(want_ip: bool) -> Option<u64> {
    let (signal, depth, ip) = callbacks(|c| (c.signal, c.signal_depth != 0 && c.depth != 0, c.ip));
    if let Some(s) = unsafe { sample() }.filter(|_| signal.is_null() && !depth) {
        return_if!(want_ip, Some(s.func_ip));
        return s.has_cookie.then_some(s.attach_cookie);
    }
    return_if!(!want_ip, link(|l| l.cookie)?);
    return_if!(signal.is_null(), Some(ip as u64));
    // The installed table remains live for this callback only.
    let hooks = ATTACH.load(Acquire).cast::<SignalHooks>();
    unsafe { Some((hooks.as_ref()?.ip)(&mut true)) }
}
// Local objects are mapped at setup. They must never alias shared payloads.
pub(super) fn local<T>(n: usize) -> *mut T {
    extern "C" {
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    let linux = cfg!(target_os = "linux");
    let flags = if linux { 0x22 } else { 0x1002 };
    let p = unsafe { mmap(null_mut(), n, 3, flags, -1, 0) };
    return_if!(p as isize == -1, null_mut());
    p.cast()
}
// Count only the handoff from GLOBAL to Context.readers. Close admission
// for the final reader check and unpublish, never across backend callbacks.
static ADMISSION: AtomicU32 = AtomicU32::new(0);
const CLOSED: u32 = 1 << 31;
static GLOBAL: AtomicPtr<Context> = AtomicPtr::new(null_mut());
// A link pins the context, but a reader lease also pins the slot mapping.
fn current<T>(
    frame: &mut Option<LeaseFrame>,
    use_ctx: impl FnOnce(Option<&Context>) -> T,
) -> (T, Option<Execution<'_>>) {
    let active = link(|l| core::ptr::from_ref(l.ctx));
    let ptr = active.or_else(|| {
        (ADMISSION.fetch_add(1, Acquire) & CLOSED == 0).then(|| GLOBAL.load(Acquire).cast_const())
    });
    // Admission or the active callback protects this handoff.
    let c = ptr.and_then(|p| unsafe { p.as_ref() });
    let lease = c.map(|c| Execution::enter(&c.readers, frame));
    if active.is_none() {
        ADMISSION.fetch_sub(1, Release);
    }
    (use_ctx(c), lease)
}
#[forbid(unsafe_code)]
fn backend(c: Option<&Context>, ty: i32) -> Option<&Backend> {
    let c = c?;
    c.backends.get(c.registry.lookup(ty) as usize)
}
pub(super) fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let stack = |b: &Backend| b.ops.stack.map(|walk| (walk, b.object));
    current(&mut None, |ctx| {
        let active = link(|l| stack(l.backend)).flatten();
        let provider = active.or_else(|| backend(ctx, 6).and_then(stack));
        let (walk, object) = some_or_return!(provider, -ENOTSUP as i32);
        let n = unsafe { walk(object, out.as_mut_ptr(), out.len()) };
        return_if!(n > out.len() as i32, -EFAULT as i32);
        n
    })
    .0
}
#[no_mangle]
pub extern "C" fn bpftime_attach_ctx_create() -> Ptr {
    let c = local::<Context>(size_of::<Context>());
    return_if!(c.is_null(), null_mut());
    GLOBAL.store(c, Release);
    c.cast()
}
export!(unsafe fn bpftime_attach_ctx_register_ops(ctx: Ptr, types: *const i32, n: usize, ops: Ptr, obj: Ptr) -> i32 => {
    let ops = some_or_return!(ops.cast::<Ops>().as_ref(), INVALID);
    return_if!(ops.signal, -ENOTSUP as i32);
    return_if!(types.is_null() || n == 0, INVALID);
    return_if!(n > 64, -ENOMEM as i32);
    ops.register(ctx, core::slice::from_raw_parts(types, n), obj)
});
impl Ops {
    /// # Safety
    /// The context must be exclusive. Keep the object and callbacks valid through detach.
    pub unsafe fn register(&self, ctx: Ptr, types: &[i32], obj: Ptr) -> i32 {
        let c = some_or_return!(ctx.cast::<Context>().as_mut(), INVALID);
        c.register(*self, types, obj)
    }
}
#[forbid(unsafe_code)]
impl Context {
    fn backends(&self) -> impl Iterator<Item = &Backend> {
        self.backends.iter().take(self.len)
    }
    fn prepare(&self, fd: i32, desc: &(u64, Handler), late: bool) -> Result<Owner<'_>, i32> {
        let (ticket, h) = desc;
        let s = self.slots().get(fd as usize).ok_or(MISSING)?;
        let (old, owner) = (s.ticket.get(), s.owner.get());
        return_if!(old != 0 && old != *ticket, Err(MISSING));
        s.ticket.set(*ticket);
        return_if!(!matches!(owner, Owner::Empty(_)), Ok(owner));
        let result = match h.kind {
            3 => load(Some(self), fd, desc).map(Owner::Program),
            4 if h.ty != 1 => backend(Some(self), h.ty)
                .ok_or(MISSING)
                .and_then(|b| b.parse(h, late)),
            2 => self.attach(fd, *ticket, h, late),
            _ => Ok(Owner::Empty(0)),
        };
        s.owner.set(result.unwrap_or_else(Owner::Empty));
        if let Ok(Owner::Program(p)) = result {
            s.published.store(p, Release);
        }
        result
    }
    fn attach(&self, fd: i32, ticket: u64, h: &Handler, late: bool) -> Result<Owner<'_>, i32> {
        let (prog, event) = (handler(h.ty, 3)?, handler(h.id, 4)?);
        self.prepare(h.ty, &prog, late)?;
        let Owner::Event(backend, data) = self.prepare(h.id, &event, late)? else {
            return Err(MISSING);
        };
        let program = self.program(h.ty);
        return_if!(program.is_null(), Err(MISSING));
        Link {
            bindings: [(fd, ticket), (h.ty, prog.0), (h.id, event.0)],
            ctx: self,
            program,
            backend,
            cookie: h.has_cookie.then_some(h.value),
            active: ExecutionCount::default(),
        }
        .attach(data, event.1.ty)
    }
    fn register(&mut self, ops: Ops, types: &[i32], obj: Ptr) -> i32 {
        let first = some_or_return!(types.first(), INVALID);
        return_if!(ops.attach.is_none() || ops.detach.is_none(), INVALID);
        return_if!(ops.parse.is_none() || ops.free.is_none(), INVALID);
        let duplicate = !obj.is_null() && self.backends().any(|b| b.object == obj);
        return_if!(duplicate, -sys::EEXIST as i32);
        let Some(b) = self.backends.get_mut(self.len) else {
            return_if!(self.registry.lookup(*first) >= 0, -sys::EEXIST as i32);
            return -ENOMEM as i32;
        };
        *b = Backend { ops, object: obj };
        let rc = self.registry.publish(types, self.len as u32);
        return_if!(rc != 0, rc);
        self.len += 1;
        0
    }
}
pub unsafe fn bpftime_backend(ctx: Ptr, ty: i32) -> Ptr {
    backend(ctx.cast::<Context>().as_ref(), ty).map_or(null_mut(), |b| b.object)
}
pub unsafe fn bpftime_program(ctx: Ptr, fd: i32) -> Program {
    let c = some_or_return!(ctx.cast::<Context>().as_ref(), null_mut());
    let mut frame = None;
    let _lease = Execution::enter(&c.readers, &mut frame);
    c.program(fd)
}
impl Context {
    fn shutdown(&self, close: bool) {
        // Detach drains patched kernels before releasing their mailbox.
        unsafe {
            if close {
                let destroy = |b: &Backend| b.ops.destroy.map_or((), |f| f(b.object));
                self.backends().for_each(destroy);
            }
            let gpu = self.gpu.get();
            return_if!(gpu.is_null());
            bpftime_gpu_stop_watcher(gpu);
            bpftime_gpu_destroy_attach_state(gpu);
            self.gpu.set(null_mut());
        }
    }
    fn grow(&self, n: usize) -> Result<(), i32> {
        let len = self.slot_len.load(Acquire);
        return_if!(n <= len, Ok(()));
        // Withdraw only the length. A reader pinned before this SC store
        // keeps the mapping busy. Later readers see zero or the new length.
        self.slot_len.store(0, SeqCst);
        let busy = len != 0 && self.readers.busy();
        let bytes = n * size_of::<Slot>();
        let p = if busy { null_mut() } else { local::<u8>(bytes) };
        if p.is_null() {
            self.slot_len.store(len, Release);
            return_if!(busy, Err(-EBUSY as i32));
            return Err(-ENOMEM as i32);
        }
        if len != 0 {
            let old = self.slots.load(Acquire);
            let used = len * size_of::<Slot>();
            unsafe {
                copy_nonoverlapping(old, p, used);
                sys::shm::munmap(old, used);
            }
        }
        self.slots.store(p, Release);
        self.slot_len.store(n, Release);
        Ok(())
    }
    fn slots(&self) -> &[Slot<'_>] {
        let len = self.slot_len.load(SeqCst);
        return_if!(len == 0, &[]);
        let ptr = self.slots.load(Acquire);
        // The writer or a reader lease keeps this mapping live.
        unsafe { core::slice::from_raw_parts(ptr.cast(), len) }
    }
    fn program(&self, fd: i32) -> Program {
        let slot = some_or_return!(self.slots().get(fd as usize), null_mut());
        let p = slot.published.load(SeqCst);
        let prog = some_or_return!(unsafe { p.as_ref() }, null_mut());
        return_if!(prog.ticket != fd_ticket(fd), null_mut());
        p
    }
}

// The high half identifies the process generation. A child can invalidate
// every inherited count without walking slots another thread was replacing.
static FORK_GENERATION: AtomicU32 = AtomicU32::new(0);
#[derive(Default)]
struct ExecutionCount(AtomicU64);
#[forbid(unsafe_code)]
impl ExecutionCount {
    fn pin(&self) {
        return_if!(self.acquire(false));
        self.0.fetch_add(1, SeqCst);
    }
    fn acquire(&self, exclusive: bool) -> bool {
        let generation = u64::from(FORK_GENERATION.load(Relaxed));
        let old = self.0.load(Relaxed);
        let inherited = old >> 32 != generation;
        return_if!(!inherited && (!exclusive || old as u32 != 0), false);
        let first = (generation << 32) | 1;
        self.0.compare_exchange(old, first, SeqCst, Relaxed).is_ok()
    }
    fn busy(&self) -> bool {
        let word = self.0.load(SeqCst);
        word as u32 != 0 && (word >> 32) as u32 == FORK_GENERATION.load(Relaxed)
    }
}
pub(crate) struct LeaseFrame {
    count: *const ExecutionCount,
    prev: *mut LeaseFrame,
}
pub(crate) struct Execution<'a>(&'a LeaseFrame, &'a AtomicU64);
fn leases() -> &'static AtomicPtr<LeaseFrame> {
    // The lease stack lives in static TLS and is accessed only by this thread.
    unsafe { &(*sys::helpers::local()).leases }
}
#[forbid(unsafe_code)]
impl<'a> Execution<'a> {
    fn enter(count: &'a ExecutionCount, slot: &'a mut Option<LeaseFrame>) -> Self {
        count.pin();
        Self::push(count, slot)
    }
    fn push(count: &'a ExecutionCount, slot: &'a mut Option<LeaseFrame>) -> Self {
        let head = leases();
        let prev = head.load(Acquire);
        let frame = slot.insert(LeaseFrame { count, prev });
        head.store(frame, Release);
        Self(frame, &count.0)
    }
}
#[forbid(unsafe_code)]
impl Drop for Execution<'_> {
    fn drop(&mut self) {
        leases().store(self.0.prev, Release);
        self.1.fetch_sub(1, AcqRel);
    }
}
pub(super) unsafe fn after_fork() {
    // Drop the inherited mapping without touching parent backends or PID.
    #[cfg(target_os = "linux")]
    if bpftime_mode() == 1 && !GLOBAL.load(Acquire).is_null() {
        bind_log_ring(null_mut());
        session::INITIALIZED.store(false, Release);
        segment::close_session();
    }
    ADMISSION.store(0, Relaxed);
    FORK_GENERATION.fetch_add(1, Relaxed);
    // Re-pin each surviving frame, including nested leases on the same count.
    let mut p = leases().load(Acquire);
    while let Some(frame) = p.as_ref() {
        (*frame.count).pin();
        p = frame.prev;
    }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_exec_sample(ctx: Ptr, fd: i32, ticket: u64, data: Ptr, n: usize) {
    let Some(c) = ctx.cast::<Context>().as_ref() else {
        return;
    };
    for retry in [false, true] {
        if retry {
            bpftime_ctx_run(ctx, 2, -1);
        }
        let mut frame = None;
        let _lease = Execution::enter(&c.readers, &mut frame);
        if let Some(p) = c.program(fd).as_ref() {
            return_if!(ticket != 0 && p.ticket != ticket);
            bpftime_rs_exec(p, data, n, &mut 0, false, null_mut());
            return;
        }
    }
}
#[forbid(unsafe_code)]
pub(crate) fn attached_program(
    fd: i32,
    frame: &mut Option<LeaseFrame>,
) -> (*const ProgState, Option<Execution<'_>>) {
    current(frame, |c| c.map_or(core::ptr::null(), |c| c.program(fd)))
}
pub(crate) unsafe fn destroy_program(owner: *const u8) {
    let p = owner.cast_mut().cast::<ProgState>();
    bpftime_rs_prog_unload(p, true);
    sys::shm::munmap(p.cast(), size_of::<ProgState>() + 40 + (*p).count * 8);
}
unsafe extern "C" fn register(p: Ptr, id: u32, name: Name, f: Ptr) -> i32 {
    return_if!(name.is_null() || f.is_null(), INVALID);
    bpftime_rs_register(p.cast(), id, name, f)
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_load_program(p: Program) -> i32 {
    (*p).ticket = fd_ticket((*p).fd);
    let cfg = &*bpftime_config();
    for (id, on) in [
        (1, cfg.enable_kernel_helper_group),
        (2, cfg.enable_shm_maps_helper_group),
        (3, cfg.enable_ufunc_helper_group),
    ] {
        if on {
            register_group(p, id);
        }
    }
    #[cfg(feature = "llvm-aot")]
    if cfg.jit_enabled && !(*p).cuda && !(*p).rocm {
        if let Some(h) = get((*p).fd, 3).filter(|h| h.value != 0 || h.aot_len != 0) {
            let (bytes, len) = object(h).unwrap_or((null_mut(), 0));
            return bpftime_rs_prog_aot(p, bytes, len);
        }
    }
    let vm = cfg.vm_name.as_ptr();
    bpftime_rs_load(p, false, if cfg.jit_enabled { vm } else { null_mut() })
}
// Snapshot the handler before callbacks can release or reuse its descriptor.
fn handler(fd: i32, kind: i32) -> Result<(u64, Handler), i32> {
    let ticket = fd_ticket(fd);
    let h = *unsafe { get(fd, kind) }.ok_or(MISSING)?;
    return_if!(!matches!(h.kind, 2..=4), Err(MISSING));
    return_if!(ticket == 0 || ticket != fd_ticket(fd), Err(MISSING));
    Ok((ticket, h))
}
fn load(c: Option<&Context>, fd: i32, (ticket, h): &(u64, Handler)) -> Result<Program, i32> {
    let data = h.data();
    return_if!(h.aux == 0 || h.len / 8 != h.aux, Err(INVALID));
    return_if!(data.is_null(), Err(INVALID));
    unsafe { load_code(c, fd, Some(*ticket), h.name.as_ptr(), 40, data, h.aux) }
}

// The iterator validates its private bytes before publishing the descriptor.
// Compile that same copy, without borrowing the shared handler during a sweep.
#[cfg(target_os = "linux")]
pub unsafe fn iter_prepare(fd: i32, name: &CStr, code: &[u8]) -> Result<Program, i32> {
    return_if!(
        code.is_empty() || !code.len().is_multiple_of(8),
        Err(INVALID)
    );
    load_code(
        None,
        fd,
        None,
        name.as_ptr(),
        name.to_bytes().len().min(39),
        code.as_ptr(),
        code.len() / 8,
    )
}
unsafe fn load_code(
    c: Option<&Context>,
    fd: i32,
    ticket: Option<u64>,
    name: Name,
    name_len: usize,
    data: *const u8,
    count: usize,
) -> Result<Program, i32> {
    let bytes = instruction_bytes(data, count)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or(INVALID)?;
    let p = local::<ProgState>(size_of::<ProgState>() + 40 + bytes);
    return_if!(p.is_null(), Err(-ENOMEM as i32));
    // Set the private VM's GPU capability before it checks the cuda__ prefix.
    unsafe {
        let prog = &mut *p;
        let label = p.add(1).cast::<c_char>();
        copy_nonoverlapping(name, label, name_len);
        prog.name = label;
        prog.owner = p.cast();
        prog.count = count;
        prog.data = label.add(40).cast();
        copy_nonoverlapping(data, prog.data, bytes);
        prog.cuda = backend(c, 8).is_some_and(|b| bpftime_gpu_is_nv_backend(b.object));
        bpftime_rs_prog_init(p, (*bpftime_config()).vm_name.as_ptr());
        (*p).fd = fd;
    }
    // Helpers borrow the unpublished VM synchronously.
    unsafe {
        let error = c.into_iter().flat_map(Context::backends).find_map(|b| {
            let rc = b.ops.helpers?(b.object, register, p.cast());
            (rc < 0).then_some(rc)
        });
        let rc = error.unwrap_or_else(|| bpftime_load_program(p));
        return_if!(
            rc >= 0 && ticket.is_none_or(|t| t != 0 && t == fd_ticket(fd)),
            Ok(p)
        );
        destroy_program(p.cast());
        Err(if rc < 0 { rc } else { MISSING })
    }
}
#[forbid(unsafe_code)]
pub(crate) fn create_program(fd: i32) -> Program {
    let h = some_or_return!(handler(fd, 3).ok(), null_mut());
    current(&mut None, |c| load(c, fd, &h).unwrap_or(null_mut())).0
}
unsafe extern "C" fn run(data: Ptr, mem: Ptr, n: usize, out: *mut u64) -> i32 {
    let l = &*data.cast::<Link>();
    let t = platform::tls();
    let mut frame = None;
    let _lease = Execution::enter(&l.active, &mut frame);
    return_if!(!valid(&l.bindings), MISSING);
    let prev = t.entry.replace((mem as u64, n, data));
    let rc = bpftime_rs_exec(l.program, mem, n, out, l.backend.ops.signal, data);
    t.entry.set(prev);
    rc
}
fn arm_cuda(c: &Context, b: &Backend, event: Ptr, p: &ProgState, ty: i32) -> i32 {
    let mut id = -1;
    let rc = unsafe {
        if c.gpu.get().is_null() {
            let state = bpftime_gpu_create_attach_state();
            return_if!(state.is_null(), -ENOMEM as i32);
            c.gpu.set(state);
            bpftime_gpu_start_watcher(state);
        }
        let gpu = c.gpu.get();
        bpftime_gpu_instantiate_link(gpu, event, b.object, p.data, p.count, p.name, ty, &mut id)
    };
    return_if!(rc < 0, rc);
    id
}

struct Message<'a>(core::slice::IterMut<'a, u8>);
#[forbid(unsafe_code)]
impl Message<'_> {
    fn append(&mut self, bytes: &[u8]) -> core::fmt::Result {
        for &b in bytes {
            *self.0.next().ok_or(core::fmt::Error)? = b;
        }
        Ok(())
    }
}
#[forbid(unsafe_code)]
impl Write for Message<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.append(s.as_bytes())
    }
}
impl Backend {
    fn parse(&self, h: &Handler, late: bool) -> Result<Owner<'_>, i32> {
        let (obj, mut arg) = (self.object, h.label());
        let mut buf = [0u8; 2070];
        if !h.custom && !matches!(h.ty, 8 | 9) {
            let mut text = Message(buf.iter_mut());
            if h.ty != 2 {
                // The handler owns the label, including spilled names.
                let bytes = unsafe {
                    let mapped = self.ops.mapped;
                    return_if!(late && mapped.is_some_and(|f| !f(obj, arg)), Err(MISSING));
                    name_bytes(arg)
                };
                return_if!(bytes.len() >= 2048, Err(MISSING));
                text.append(bytes).map_err(|_| MISSING)?;
                text.write_char(':').map_err(|_| MISSING)?;
            }
            write!(text, "{}", h.value).map_err(|_| MISSING)?;
            arg = buf.as_ptr().cast()
        }
        let mut data = null_mut();
        let rc = unsafe { self.ops.parse.ok_or(MISSING)?(obj, arg, &mut data) };
        return_if!(rc < 0, Err(rc));
        Ok(Owner::Event(self, data))
    }
}
impl<'a> Link<'a> {
    fn attach(self, event: Ptr, ty: i32) -> Result<Owner<'a>, i32> {
        let (b, p, c) = (self.backend, self.program, self.ctx);
        // Finish signal compilation before handing the link to the backend.
        let cuda = unsafe {
            let cuda = matches!(ty, 8 | 9) && bpftime_gpu_is_nv_backend(b.object);
            return_if!(cuda != (*p).cuda, Err(INVALID));
            if b.ops.signal {
                let rc = bpftime_rs_load(p, true, null_mut());
                return_if!(rc < 0, Err(rc));
            }
            cuda
        };
        let attach = b.ops.attach.ok_or(MISSING)?;
        let ptr = NonNull::new(local::<Link>(size_of::<Link>())).ok_or(-ENOMEM as i32)?;
        // Failed attach retains no callback. Success transfers ownership to the slot.
        unsafe {
            ptr.write(self);
            let id = if cuda {
                arm_cuda(c, b, event, &*p, ty)
            } else {
                attach(b.object, run, ptr.as_ptr().cast(), event, ty)
            };
            if id < 0 {
                sys::shm::munmap(ptr.as_ptr().cast(), size_of::<Link>());
                return Err(id);
            }
            Ok(Owner::Link(ptr, id))
        }
    }
}
impl Slot<'_> {
    #[forbid(unsafe_code)]
    fn unpublish(&self) -> bool {
        return_if!(!matches!(self.owner.get(), Owner::Program(_)), false);
        self.published.store(null_mut(), SeqCst);
        self.ticket.set(0);
        true
    }
    fn detach(&self, action: i32, retiring: bool) -> i32 {
        let Owner::Link(ptr, id) = self.owner.get() else {
            return if action == 3 { MISSING } else { 0 };
        };
        // Only a successful detach or final backend destruction drains the link.
        let rc = unsafe {
            let l = ptr.as_ref();
            let remove = action != 0 || !valid(&l.bindings);
            return_if!((remove || retiring) && l.active.busy(), -EBUSY as i32);
            return_if!(!remove, 0);
            some_or_return!(l.backend.ops.detach, INVALID)(l.backend.object, id)
        };
        if rc >= 0 {
            self.clear();
        }
        return_if!(action == 6, 0);
        rc
    }
    fn clear(&self) {
        self.ticket.set(0);
        // Detach or backend destruction has quiesced links. Programs
        // are unpublished and all readers have drained before reclamation.
        unsafe {
            match self.owner.replace(Owner::Empty(0)) {
                Owner::Link(ptr, _) => {
                    while ptr.as_ref().active.busy() {
                        core::hint::spin_loop()
                    }
                    sys::shm::munmap(ptr.as_ptr().cast(), size_of::<Link>());
                }
                Owner::Event(b, data) => b.ops.free.map_or((), |free| free(data)),
                Owner::Program(p) => destroy_program(p.cast()),
                Owner::Empty(_) => {}
            }
        }
    }
}
#[forbid(unsafe_code)]
fn quiescent(c: &Context, close: bool) -> bool {
    return_if!(!close, !c.readers.busy());
    let gate = ADMISSION.compare_exchange(0, CLOSED, Acquire, Relaxed);
    return_if!(gate.is_err(), false);
    let idle = !c.readers.busy();
    if idle {
        let ptr = core::ptr::from_ref(c).cast_mut();
        let _ = GLOBAL.compare_exchange(ptr, null_mut(), AcqRel, Acquire);
    }
    // A rejected reader may still be subtracting its count.
    ADMISSION.fetch_and(!CLOSED, Release);
    idle
}
#[forbid(unsafe_code)]
fn reset(c: &Context, action: i32) -> i32 {
    let (refresh, close) = (action == 0, action == 6);
    let slots = c.slots();
    let (mut retiring, mut changed) = (false, false);
    if refresh {
        for (i, s) in slots.iter().enumerate() {
            let t = s.ticket.get();
            if t == 0 || t != fd_ticket(i as i32) {
                changed |= t != 0 || !matches!(s.owner.get(), Owner::Empty(_));
                s.ticket.set(0);
                retiring |= s.unpublish();
            }
        }
        return_if!(!changed, 0);
    }
    for s in slots {
        let rc = s.detach(action, retiring);
        return_if!(rc < 0, rc);
    }
    return_if!(action == 4, 0);
    // A reader pins before withdrawal or sees the empty publication.
    if refresh {
        return_if!(retiring && c.readers.busy(), -EBUSY as i32);
    } else {
        for slot in slots {
            slot.unpublish();
        }
        return_if!(!quiescent(c, close), -EBUSY as i32);
        c.shutdown(close);
    }
    let retired = slots.iter().filter(|s| !refresh || s.ticket.get() == 0);
    retired.for_each(Slot::clear);
    0
}
#[forbid(unsafe_code)]
fn pass(c: &Context, action: i32, fd: i32) -> i32 {
    if action == 3 {
        let s = some_or_return!(c.slots().get(fd as usize), MISSING);
        return_if!(s.ticket.get() != fd_ticket(fd), MISSING);
        return s.detach(action, false);
    }
    return_if!(action >= 4, reset(c, action));
    let late = action == 1;
    let kind = match action {
        0 => 0,
        1 => 2,
        _ => 3,
    };
    let (n, epoch) = segment::with_mapped((0, 0), |_, h| (h.count, h.epoch.load(Acquire)));
    return_if!(n == 0, MISSING);
    let changed = epoch != c.epoch.get();
    return_if!(late && changed, 0);
    let rc = reset(c, if changed { 5 } else { 0 });
    return_if!(rc < 0, rc);
    c.epoch.set(epoch);
    status!(c.grow(n));
    let apply = || {
        return_if!(late && read_agent_epoch() != Some(epoch), 0);
        for fd in live_fds() {
            let _ = handler(fd, kind).and_then(|desc| c.prepare(fd, &desc, late));
        }
        0
    };
    return_if!(late, with_shm_lock(apply).max(0));
    apply();
    return_if!(kind != 0, 0);
    let slots = c.slots().iter().take(n);
    let errors = slots.enumerate().filter_map(|(i, s)| match s.owner.get() {
        Owner::Empty(rc) if rc < 0 => Some((i, rc)),
        _ => None,
    });
    let failures = errors.clone().count() as i32;
    return_if!(failures == 0, 0);
    let mut bytes = [0u8; logger::MAX];
    let mut text = Message(bytes.iter_mut());
    let prefix = "handler(s) could not be instantiated: ";
    let _ = write!(text, "bpftime: {failures} {prefix}");
    let _ = errors.enumerate().try_for_each(|(index, (i, rc))| {
        let sep = if index == 0 { "" } else { ", " };
        write!(text, "{sep}{i} ({rc})")
    });
    let n = logger::MAX - text.0.len();
    emit(bytes.get(..n).unwrap_or_default());
    failures
}
fn emit(msg: &[u8]) {
    unsafe { log_emit(3, msg) }
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_ctx_run(ctx: Ptr, action: i32, fd: i32) -> i32 {
    let c = some_or_return!(ctx.cast::<Context>().as_ref(), INVALID);
    let busy = if action == 1 { 0 } else { -EBUSY as i32 };
    return_if!(!c.busy.acquire(true), busy);
    let mut frame = None;
    let _guard = Execution::push(&c.busy, &mut frame);
    pass(c, action, fd)
}
unsafe fn close(ctx: Ptr) -> i32 {
    let c = some_or_return!(ctx.cast::<Context>().as_ref(), 0);
    let rc = bpftime_ctx_run(ctx, 6, -1);
    return_if!(rc < 0, rc);
    let len = c.slot_len.load(Acquire);
    if len != 0 {
        sys::shm::munmap(c.slots.load(Acquire), len * size_of::<Slot>());
    }
    sys::shm::munmap(ctx.cast(), size_of::<Context>());
    0
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_attach_ctx_init_from_handlers(ctx: Ptr, failed: *mut i32) -> i32 {
    let r = bpftime_ctx_run(ctx, 0, -1);
    write_out(failed, r.max(0));
    r.min(0)
}
export!(unsafe fn bpftime_attach_ctx_attach_uninstantiated(ctx: Ptr) -> i32 => bpftime_ctx_run(ctx, 1, -1));
export!(unsafe fn bpftime_attach_ctx_detach_all(ctx: Ptr) -> i32 => bpftime_ctx_run(ctx, 4, -1));
export!(unsafe fn bpftime_attach_ctx_destroy_all(ctx: Ptr) -> i32 => bpftime_ctx_run(ctx, 5, -1));
export!(unsafe fn bpftime_attach_ctx_destroy(ctx: Ptr) -> i32 => {
    return_if!(ctx.is_null(), 0);
    let rc = bpftime_attach_ctx_destroy_all(ctx);
    return_if!(rc < 0, rc);
    close(ctx)
});
export!(unsafe fn bpftime_ctx_destroy(ctx: Ptr) => { close(ctx); });

#[test]
fn uprobe_parser_receives_module_and_offset() {
    unsafe extern "C" fn parse(_: Ptr, arg: Name, _: *mut Ptr) -> i32 {
        return_if!(name_bytes(arg) != b"/proc/self/exe:123", INVALID);
        0
    }
    // Empty ops and an inline handler with no spilled name.
    let (mut backend, mut h): (Backend, Handler) = unsafe { core::mem::zeroed() };
    backend.ops.parse = Some(parse);
    h.ty = 6;
    h.spill = -1;
    h.value = 123;
    for (dst, &b) in h.name.iter_mut().zip(b"/proc/self/exe") {
        *dst = b as c_char;
    }
    assert!(backend.parse(&h, false).is_ok());
}

#[cfg(test)]
#[path = "../tests/helpers/mod.rs"]
mod tests;
