// SPDX-License-Identifier: MIT
//! Backend objects and private data remain live through the last detach.
use super::*;
use core::cell::{Cell, UnsafeCell};
use core::fmt::Write;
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
    slots: AtomicPtr<Slot>,
    slot_len: AtomicUsize,
}
struct Slot {
    published: AtomicPtr<ProgState>,
    // Only the busy writer accesses owner. Callbacks read published independently.
    owner: UnsafeCell<Owner>,
}
#[derive(Default)]
struct Owner {
    ticket: u64,
    program: Program,
    event: Ptr,
    backend: *const Backend,
    link: *mut Link,
    id: i32,
    error: i32,
}
struct Link {
    bindings: [(i32, u64); 3],
    program: Program,
    backend: *const Backend,
    cookie: Option<u64>,
    ctx: *const Context,
    active: ExecutionCount,
}
impl Link {
    fn valid(&self) -> bool {
        self.bindings
            .iter()
            .all(|&(fd, ticket)| ticket == fd_ticket(fd))
    }
}
#[repr(C)]
struct SignalHooks {
    ip: unsafe extern "C" fn(*mut bool) -> u64,
    set: unsafe extern "C" fn(u64, u64) -> u64,
}
fn signal_hooks() -> Option<&'static SignalHooks> {
    // The installed hook table is immutable for the duration of callbacks.
    unsafe { ATTACH.load(Acquire).cast::<SignalHooks>().as_ref() }
}
pub(crate) fn callback_active() -> bool {
    unsafe { (*sys::task::bpftime_callback_state()).depth != 0 }
}
#[cfg(target_os = "linux")]
pub(super) fn event_generation(config: &mut u32) -> u64 {
    let c = unsafe { &*bpftime_config() };
    let bytes = c.probe_read_window_bytes.min(512);
    *config = (bytes + 1) | (c.probe_read_lookbehind_bytes.min(bytes) << 13);
    unsafe { (*sys::task::bpftime_callback_state()).generation }
}
pub(super) unsafe extern "C" fn override_value(ctx: u64, v: u64) -> u64 {
    let c = &*sys::task::bpftime_callback_state();
    if !c.signal.is_null() {
        return signal_hooks().map_or(-EINVAL as u64, |h| (h.set)(ctx, v));
    }
    let set = some_or_return!(c.override_cb.set, -EINVAL as u64);
    set(c.override_cb.data, ctx, v);
    0
}
fn link<T>(read: impl FnOnce(&Link) -> T) -> Option<T> {
    // run pins the link for the TLS entry's lifetime. Never return a borrowed link.
    unsafe { current_link().cast::<Link>().as_ref() }.map(read)
}
fn replay() -> Option<(u64, Option<u64>)> {
    let s = unsafe { sample()? };
    let c = unsafe { &*sys::task::bpftime_callback_state() };
    let replay = c.signal.is_null() && (c.signal_depth == 0 || c.depth == 0);
    replay.then(|| (s.func_ip, s.has_cookie.then_some(s.attach_cookie)))
}
#[forbid(unsafe_code)]
fn cookie() -> Option<u64> {
    replay().map_or_else(|| link(|l| l.cookie)?, |(_, cookie)| cookie)
}
pub(crate) fn callback(ip: bool) -> u64 {
    return_if!(!ip, cookie().unwrap_or(0));
    if let Some((ip, _)) = replay() {
        return ip;
    }
    let c = unsafe { &*sys::task::bpftime_callback_state() };
    return_if!(c.signal.is_null(), c.ip as u64);
    signal_hooks().map_or(0, |h| unsafe { (h.ip)(&mut true) })
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_get_current_thread_cookie(out: *mut u64) -> i32 {
    let v = some_or_return!(cookie(), 0);
    write_out(out, v);
    1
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
    if let Some(ctx) = link(|l| l.ctx) {
        let c = unsafe { ctx.as_ref() };
        let lease = c.map(|c| Execution::enter(&c.readers, frame));
        return (use_ctx(c), lease);
    }
    let open = ADMISSION.fetch_add(1, Acquire) & CLOSED == 0;
    let c = open
        .then(|| GLOBAL.load(Acquire))
        .and_then(|p| unsafe { p.as_ref() });
    let lease = c.map(|c| Execution::enter(&c.readers, frame));
    ADMISSION.fetch_sub(1, Release);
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
        let active = link(|l| unsafe { l.backend.as_ref() }.and_then(stack)).flatten();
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
    if !c.is_null() {
        GLOBAL.store(c, Release)
    }
    c.cast()
}
export!(unsafe fn bpftime_attach_ctx_register_ops(ctx: Ptr, types: *const i32, n: usize, ops: Ptr, obj: Ptr) -> i32 => {
    let o = some_or_return!(ops.cast::<Ops>().as_ref(), INVALID);
    return_if!(o.signal, -ENOTSUP as i32);
    bpftime_register_backend(ctx, types, n, ops, obj)
});
export!(unsafe fn bpftime_register_backend(ctx: Ptr, types: *const i32, n: usize, ops: Ptr, obj: Ptr) -> i32 => {
    let ops = some_or_return!(ops.cast::<Ops>().as_ref(), INVALID);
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
    fn slot(&self, fd: i32) -> Option<&Slot> {
        self.slots().get(fd as usize)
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
        if rc == 0 {
            self.len += 1
        }
        rc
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
    fn slots(&self) -> &[Slot] {
        let len = self.slot_len.load(Acquire);
        return_if!(len == 0, &[]);
        let ptr = self.slots.load(Acquire);
        return_if!(ptr.is_null(), &[]);
        // The writer or a reader lease keeps this mapping live.
        unsafe { core::slice::from_raw_parts(ptr, len) }
    }
    fn program(&self, fd: i32) -> Program {
        let slot = some_or_return!(self.slot(fd), null_mut());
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
        if !self.acquire(false) {
            self.0.fetch_add(1, SeqCst);
        }
    }
    fn acquire(&self, exclusive: bool) -> bool {
        let generation = u64::from(FORK_GENERATION.load(Relaxed));
        let old = self.0.load(Relaxed);
        // Only the first entrant in a child replaces the inherited word.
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
pub(crate) struct Execution<'a>(&'a LeaseFrame);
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
        Self(frame)
    }
}
impl Drop for Execution<'_> {
    fn drop(&mut self) {
        leases().store(self.0.prev, Release);
        // Execution borrows both the frame and its counter until this pop.
        unsafe { &*self.0.count }.0.fetch_sub(1, AcqRel);
    }
}
pub(super) unsafe fn after_fork() {
    // A fork child cannot use the inherited preload context. Drop only its
    // mapping, without running backend teardown or touching the parent's PID.
    #[cfg(target_os = "linux")]
    if bpftime_mode() == 1 && !GLOBAL.load(Acquire).is_null() {
        bind_log_ring(null_mut());
        session::INITIALIZED.store(false, Release);
        segment::close_session();
    }
    ADMISSION.store(0, Relaxed);
    FORK_GENERATION.fetch_add(1, Relaxed);
    // Only the caller's stack survives. Each guard keeps its frame borrowed
    // until it pops, including nested entries for the same counter.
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
        let p = c.program(fd);
        if !p.is_null() {
            if ticket == 0 || (*p).ticket == ticket {
                bpftime_rs_exec(p, data, n, &mut 0, false, null_mut());
            }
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
fn load(c: Option<&Context>, fd: i32) -> Result<Program, i32> {
    let (ticket, h) = unsafe { (fd_ticket(fd), get(fd, 3).ok_or(MISSING)?) };
    let data = h.data();
    return_if!(h.aux == 0 || h.len / 8 != h.aux, Err(INVALID));
    return_if!(data.is_null(), Err(INVALID));
    unsafe { load_code(c, fd, Some(ticket), h.name.as_ptr(), 40, data, h.aux) }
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
    // Private mapping holds ProgState, the fixed label and the validated bytecode.
    unsafe {
        let label = p.add(1).cast::<c_char>();
        copy_nonoverlapping(name, label, name_len);
        (*p).name = label;
        (*p).owner = p.cast();
        (*p).count = count;
        (*p).data = label.add(40).cast();
        copy_nonoverlapping(data, (*p).data, bytes);
        // Set the local capability before prog_init checks the cuda__ prefix.
        let vm = (*bpftime_config()).vm_name.as_ptr();
        (*p).cuda = backend(c, 8).is_some_and(|b| bpftime_gpu_is_nv_backend(b.object));
        bpftime_rs_prog_init(p, vm);
        (*p).fd = fd;
    }
    let mut backends = c.into_iter().flat_map(Context::backends);
    let error = backends.find_map(|b| {
        let rc = unsafe { b.ops.helpers?(b.object, register, p.cast()) };
        (rc < 0).then_some(rc)
    });
    let rc = error.unwrap_or_else(|| unsafe { bpftime_load_program(p) });
    if rc >= 0 && ticket.is_none_or(|t| t != 0 && t == fd_ticket(fd)) {
        return Ok(p);
    }
    unsafe { destroy_program(p.cast()) };
    Err(if rc < 0 { rc } else { MISSING })
}
pub(crate) fn create_program(fd: i32) -> Program {
    current(&mut None, |c| load(c, fd)).0.unwrap_or(null_mut())
}
unsafe extern "C" fn run(data: Ptr, mem: Ptr, n: usize, out: *mut u64) -> i32 {
    let l = &*data.cast::<Link>();
    let t = platform::tls();
    let mut frame = None;
    let _lease = Execution::enter(&l.active, &mut frame);
    return_if!(!l.valid(), MISSING);
    let prev = t.entry.replace((mem as u64, n, data));
    let rc = bpftime_rs_exec(l.program, mem, n, out, (*l.backend).ops.signal, data);
    t.entry.set(prev);
    rc
}
fn arm_cuda(c: &Context, b: &Backend, event: Ptr, p: &ProgState, ty: i32) -> i32 {
    if c.gpu.get().is_null() {
        let state = unsafe { bpftime_gpu_create_attach_state() };
        return_if!(state.is_null(), -ENOMEM as i32);
        c.gpu.set(state);
        unsafe { bpftime_gpu_start_watcher(state) };
    }
    let mut id = -1;
    let gpu = c.gpu.get();
    let rc = unsafe {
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
fn instantiate(c: &Context, fd: i32, late: bool) -> Result<(), i32> {
    let (ticket, h) = unsafe { (fd_ticket(fd), get(fd, 0).ok_or(MISSING)?) };
    let slot = c.slot(fd).ok_or(MISSING)?;
    return_if!(!matches!(h.kind, 2..=4), Ok(()));
    // The writer owns this slot. End the borrow before visiting dependencies.
    let s = unsafe { &mut *slot.owner.get() };
    let old = s.ticket;
    return_if!(ticket == 0 || old != 0 && old != ticket, Err(MISSING));
    s.ticket = ticket;
    match h.kind {
        3 if s.program.is_null() => {
            let program = load(Some(c), fd)?;
            unsafe { (*slot.owner.get()).program = program };
            slot.published.store(program, Release);
        }
        4 if s.backend.is_null() && h.ty != 1 => {
            let b = backend(Some(c), h.ty).ok_or(MISSING)?;
            let mut arg = h.label();
            let mut buf = [0u8; 2070];
            if !h.custom && !matches!(h.ty, 8 | 9) {
                let mut text = Message(buf.iter_mut());
                if h.ty != 2 {
                    if late && b.ops.mapped.is_some_and(|f| unsafe { !f(b.object, arg) }) {
                        return Err(MISSING);
                    }
                    let bytes = unsafe { name_bytes(arg) };
                    return_if!(bytes.len() >= 2048, Err(MISSING));
                    text.append(bytes).map_err(|_| MISSING)?;
                    text.write_char(':').map_err(|_| MISSING)?;
                }
                write!(text, "{}", h.value).map_err(|_| MISSING)?;
                arg = buf.as_ptr().cast()
            }
            let rc = unsafe { b.ops.parse.ok_or(MISSING)?(b.object, arg, &mut s.event) };
            return_if!(rc < 0, Err(rc));
            s.backend = b;
        }
        2 if s.link.is_null() => {
            unsafe { get(h.ty, 3) }.ok_or(MISSING)?;
            let e = unsafe { get(h.id, 4) }.ok_or(MISSING)?;
            instantiate(c, h.ty, late)?;
            instantiate(c, h.id, late)?;
            let p = c.program(h.ty);
            let prog = unsafe { p.as_ref() }.ok_or(MISSING)?;
            let (is_cuda, program_ticket) = (prog.cuda, prog.ticket);
            let event = unsafe { &*c.slot(h.id).ok_or(MISSING)?.owner.get() };
            let b = unsafe { event.backend.as_ref() }.ok_or(MISSING)?;
            let cuda = matches!(e.ty, 8 | 9) && unsafe { bpftime_gpu_is_nv_backend(b.object) };
            return_if!(cuda != is_cuda, Err(INVALID));
            if b.ops.signal {
                let rc = unsafe { bpftime_rs_load(p, true, null_mut()) };
                return_if!(rc < 0, Err(rc));
            }
            let l = local::<Link>(size_of::<Link>());
            return_if!(l.is_null(), Err(-ENOMEM as i32));
            let link = Link {
                bindings: [(fd, ticket), (h.ty, program_ticket), (h.id, event.ticket)],
                ctx: c,
                program: p,
                backend: b,
                cookie: h.has_cookie.then_some(h.value),
                active: ExecutionCount::default(),
            };
            unsafe { l.write(link) };
            let rc = if cuda {
                arm_cuda(c, b, event.event, unsafe { &*p }, e.ty)
            } else {
                unsafe { b.ops.attach.ok_or(MISSING)?(b.object, run, l.cast(), event.event, e.ty) }
            };
            if rc < 0 {
                unsafe { sys::shm::munmap(l.cast(), size_of::<Link>()) };
                return Err(rc);
            }
            let s = unsafe { &mut *slot.owner.get() };
            s.link = l;
            s.id = rc;
        }
        _ => {}
    }
    Ok(())
}
impl Owner {
    #[forbid(unsafe_code)]
    fn empty(&self) -> bool {
        self.program.is_null() && self.backend.is_null() && self.link.is_null()
    }
    #[forbid(unsafe_code)]
    fn unpublish(&self, published: &AtomicPtr<ProgState>) -> bool {
        return_if!(self.program.is_null(), false);
        published.store(null_mut(), SeqCst);
        true
    }
    fn detach(&mut self) -> i32 {
        let l = some_or_return!(unsafe { self.link.as_ref() }, MISSING);
        return_if!(l.active.busy(), -EBUSY as i32);
        let b = unsafe { &*l.backend };
        let detach = some_or_return!(b.ops.detach, INVALID);
        let rc = unsafe { detach(b.object, self.id) };
        if rc >= 0 {
            unsafe { sys::shm::munmap(self.link.cast(), size_of::<Link>()) };
            self.link = null_mut()
        }
        rc
    }
    fn clear(&mut self) {
        if let Some(l) = unsafe { self.link.as_ref() } {
            while l.active.busy() {
                core::hint::spin_loop()
            }
            unsafe { sys::shm::munmap(self.link.cast(), size_of::<Link>()) };
        }
        if let Some(f) = unsafe { self.backend.as_ref() }.and_then(|b| b.ops.free) {
            unsafe { f(self.event) }
        }
        if !self.program.is_null() {
            unsafe { destroy_program(self.program.cast()) }
        }
        *self = Owner::default()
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
fn reset(c: &Context, action: i32) -> i32 {
    let close = action == 6;
    let refresh = action < 4;
    let slots = c.slots();
    // A refresh retires only stale owners, before detaching dependent links.
    let mut retiring = false;
    if refresh {
        let mut changed = false;
        for (i, slot) in slots.iter().enumerate() {
            let s = unsafe { &mut *slot.owner.get() };
            if s.ticket != 0 && s.ticket == fd_ticket(i as i32) {
                continue;
            }
            changed |= s.ticket != 0 || !s.empty();
            s.ticket = 0;
            retiring |= s.unpublish(&slot.published);
        }
        return_if!(!changed, 0);
    }
    // Unpublish before scanning readers. Either the reader pins the old
    // mapping first, or its subsequent lookup sees the empty slot.
    for slot in slots {
        let s = unsafe { &mut *slot.owner.get() };
        let Some(link) = (unsafe { s.link.as_ref() }) else {
            continue;
        };
        return_if!((retiring || close) && link.active.busy(), -EBUSY as i32);
        if !refresh || !link.valid() {
            let rc = s.detach();
            return_if!(rc < 0 && !close, rc);
        }
    }
    return_if!(action == 4, 0);
    if !refresh {
        for slot in slots {
            let s = unsafe { &mut *slot.owner.get() };
            if s.unpublish(&slot.published) {
                s.ticket = 0;
            }
        }
    }
    let drain = retiring || !refresh;
    return_if!(drain && !quiescent(c, close), -EBUSY as i32);
    if close {
        for b in c.backends() {
            if let Some(f) = b.ops.destroy {
                unsafe { f(b.object) }
            }
        }
    }
    // Detach drains patched kernels before releasing their mailbox.
    if !refresh && !c.gpu.get().is_null() {
        unsafe {
            bpftime_gpu_stop_watcher(c.gpu.get());
            bpftime_gpu_destroy_attach_state(c.gpu.get());
        }
        c.gpu.set(null_mut());
    }
    for slot in slots {
        let s = unsafe { &mut *slot.owner.get() };
        if !refresh || s.ticket == 0 {
            s.clear()
        }
    }
    0
}
fn refresh(c: &Context, kind: i32) -> i32 {
    let n = unsafe { segment::table() }.len();
    return_if!(n == 0, MISSING);
    let epoch = unsafe { bpftime_epoch(false) };
    let late = kind == 2;
    let changed = epoch != c.epoch.get();
    return_if!(late && changed, 0);
    let rc = reset(c, if changed { 5 } else { 0 });
    return_if!(rc < 0, rc);
    c.epoch.set(epoch);
    let old_len = c.slot_len.load(Acquire);
    if n > old_len {
        let p = local::<Slot>(n * size_of::<Slot>());
        return_if!(p.is_null(), -ENOMEM as i32);
        if old_len != 0 {
            c.slot_len.store(0, Release);
            let old = c.slots.swap(null_mut(), AcqRel);
            // Claim an idle count so later reader pins acquire the withdrawal.
            // A callback may itself hold a lease, so never wait for it here.
            if !c.readers.acquire(true) {
                c.slots.store(old, Release);
                c.slot_len.store(old_len, Release);
                unsafe { sys::shm::munmap(p.cast(), n * size_of::<Slot>()) };
                return -EBUSY as i32;
            }
            let mut frame = None;
            let _guard = Execution::push(&c.readers, &mut frame);
            unsafe {
                copy_nonoverlapping(old, p, old_len);
                sys::shm::munmap(old.cast(), old_len * size_of::<Slot>());
            }
        }
        c.slots.store(p, Release);
        c.slot_len.store(n, Release);
    }
    let apply = || {
        return_if!(late && unsafe { bpftime_epoch(false) } != epoch, 0);
        for fd in live_fds().filter(|&fd| unsafe { get(fd, kind) }.is_some()) {
            let error = instantiate(c, fd, late).err().unwrap_or(0);
            if let Some(slot) = c.slot(fd) {
                unsafe { (*slot.owner.get()).error = error };
            }
        }
        0
    };
    return_if!(late, with_shm_lock(apply).max(0));
    apply();
    return_if!(kind != 0, 0);
    let owners = c.slots().iter().take(n).map(|s| unsafe { &*s.owner.get() });
    let failures = owners.clone().filter(|s| s.error < 0 && s.empty()).count() as i32;
    if failures > 0 {
        let mut bytes = [0u8; logger::MAX];
        let n = report(owners, failures, &mut bytes);
        unsafe { log_emit(3, bytes.get(..n).unwrap_or_default()) }
    }
    failures
}
#[forbid(unsafe_code)]
fn report<'a>(owners: impl Iterator<Item = &'a Owner>, failures: i32, bytes: &mut [u8]) -> usize {
    let capacity = bytes.len();
    let mut text = Message(bytes.iter_mut());
    let _ = write!(
        text,
        "bpftime: {failures} handler(s) could not be instantiated: "
    );
    let mut sep = "";
    for (i, s) in owners.enumerate().filter(|(_, s)| s.error < 0) {
        if write!(text, "{sep}{i} ({})", s.error).is_err() {
            break;
        }
        sep = ", ";
    }
    capacity - text.0.len()
}
fn detach(c: &Context, fd: i32) -> i32 {
    let slot = some_or_return!(c.slot(fd), MISSING);
    let owner = unsafe { &mut *slot.owner.get() };
    return_if!(owner.ticket != fd_ticket(fd), MISSING);
    owner.detach()
}
#[forbid(unsafe_code)]
fn pass(c: &Context, action: i32, fd: i32) -> i32 {
    match action {
        0 => refresh(c, 0),
        1 => refresh(c, 2),
        3 => detach(c, fd),
        4.. => reset(c, action),
        _ => refresh(c, 3),
    }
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
#[no_mangle]
pub unsafe extern "C" fn bpftime_attach_ctx_init_from_handlers(ctx: Ptr, failed: *mut i32) -> i32 {
    let r = bpftime_ctx_run(ctx, 0, -1);
    write_out(failed, r.max(0));
    r.min(0)
}
export!(unsafe fn bpftime_attach_ctx_attach_uninstantiated(ctx: Ptr) -> i32 => bpftime_ctx_run(ctx, 1, -1));
export!(unsafe fn bpftime_attach_ctx_detach_all(ctx: Ptr) -> i32 => bpftime_ctx_run(ctx, 4, -1));
export!(unsafe fn bpftime_attach_ctx_destroy_all(ctx: Ptr) -> i32 => bpftime_ctx_run(ctx, 5, -1));
export!(unsafe fn bpftime_ctx_destroy(ctx: Ptr) => { destroy(ctx, false); });
export!(unsafe fn bpftime_attach_ctx_destroy(ctx: Ptr) -> i32 => destroy(ctx, true));
unsafe fn destroy(ctx: Ptr, destroy_all: bool) -> i32 {
    return_if!(ctx.is_null(), 0);
    let first = if destroy_all { 5 } else { 6 };
    for action in first..=6 {
        let rc = bpftime_ctx_run(ctx, action, -1);
        return_if!(rc < 0, rc);
    }
    let c = ctx.cast::<Context>();
    let ptr = (*c).slots.swap(null_mut(), AcqRel);
    let len = (*c).slot_len.swap(0, AcqRel);
    if !ptr.is_null() && len != 0 {
        sys::shm::munmap(ptr.cast(), len * size_of::<Slot>());
    }
    sys::shm::munmap(ctx.cast(), size_of::<Context>());
    0
}

#[cfg(test)]
#[path = "../tests/helpers/mod.rs"]
mod tests;
