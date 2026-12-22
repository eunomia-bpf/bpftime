// SPDX-License-Identifier: MIT
//! Backend objects and private data remain live through the last detach.
use super::AttachRegistry;
use crate::*;
use core::fmt::Write;
use core::sync::atomic::Ordering::SeqCst;
use sys::{EBUSY, ENOENT, ENOMEM, ENOTSUP};
storage::weak_gpu! {
    bpftime_gpu_is_nv_backend(Ptr) -> bool = false;
    bpftime_gpu_create_attach_state() -> Ptr = null_mut();
    bpftime_gpu_start_watcher(Ptr) -> () = ();
    bpftime_gpu_stop_watcher(Ptr) -> () = ();
    bpftime_gpu_destroy_attach_state(Ptr) -> () = ();
    bpftime_gpu_instantiate_link(Ptr, Ptr, Ptr, *const u8, usize, Name, i32, *mut i32) -> i32 = -ENOTSUP as i32;
}
pub type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
pub type Register = unsafe extern "C" fn(Ptr, u32, Name, Ptr) -> i32;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ops {
    pub attach: Option<unsafe extern "C" fn(Ptr, Run, Ptr, Ptr, i32) -> i32>,
    pub detach: Option<unsafe extern "C" fn(Ptr, i32) -> i32>,
    pub parse: Option<unsafe extern "C" fn(Ptr, Name, *mut Ptr) -> i32>,
    pub free: Option<unsafe extern "C" fn(Ptr)>,
    pub mapped: Option<unsafe extern "C" fn(Ptr, Name) -> bool>,
    pub destroy: Option<unsafe extern "C" fn(Ptr)>,
    pub signal: bool,
    pub helpers: Option<unsafe extern "C" fn(Ptr, Register, Ptr) -> i32>,
    pub stack: Option<unsafe extern "C" fn(Ptr, *mut u64, usize) -> i32>,
}
struct Backend {
    ops: Ops,
    object: Ptr,
}
struct Context {
    registry: AttachRegistry,
    backends: [Backend; 64],
    len: usize,
    busy: AtomicBool,
    readers: ExecutionCount,
    epoch: u64,
    gpu: Ptr,
    slots: *mut Slot,
    n: usize,
}
impl Context {
    fn backends(&self) -> impl Iterator<Item = &Backend> {
        self.backends.iter().take(self.len)
    }
}
struct Slot {
    published: AtomicPtr<ProgState>,
    owner: Owner,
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
impl Owner {
    fn empty(&self) -> bool {
        self.program.is_null() && self.backend.is_null() && self.link.is_null()
    }
}
struct Link {
    bindings: [(i32, u64); 3],
    program: Program,
    backend: *const Backend,
    cookie: Option<u64>,
    ctx: *mut Context,
    active: ExecutionCount,
}
impl Link {
    unsafe fn valid(&self) -> bool {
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
static ATTACH: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
#[export_name = "bpftime_set_hooks"]
pub extern "C" fn bpftime_set_hooks(kind: i32, hooks: Ptr) {
    if kind == 3 {
        ATTACH.store(hooks, Release)
    }
}

unsafe fn signal_hooks() -> Option<&'static SignalHooks> {
    ATTACH.load(Acquire).cast::<SignalHooks>().as_ref()
}
unsafe fn callbacks() -> &'static sys::task::Callbacks {
    &*sys::task::bpftime_callback_state()
}
pub(crate) unsafe fn callback_active() -> bool {
    callbacks().depth != 0
}
#[cfg(target_os = "linux")]
pub(crate) unsafe fn event_generation(config: &mut u32) -> u64 {
    let c = &*shm::config();
    let bytes = c.probe_read_window_bytes.min(512);
    *config = (bytes + 1) | (c.probe_read_lookbehind_bytes.min(bytes) << 13);
    callbacks().generation
}
pub(crate) unsafe extern "C" fn override_value(ctx: u64, v: u64) -> u64 {
    let c = callbacks();
    return_if!(
        !c.signal.is_null(),
        signal_hooks().map_or(-EINVAL as u64, |h| (h.set)(ctx, v))
    );
    let set = some_or_return!(c.override_cb.set, -EINVAL as u64);
    set(c.override_cb.data, ctx, v);
    0
}
unsafe fn link() -> Option<&'static Link> {
    current_link().cast::<Link>().as_ref()
}
unsafe fn replay() -> Option<&'static PerfSample> {
    let c = callbacks();
    sample().filter(|_| c.signal.is_null() && (c.signal_depth == 0 || c.depth == 0))
}
pub(crate) unsafe fn cookie() -> Option<u64> {
    replay().map_or_else(
        || link().and_then(|l| l.cookie),
        |s| s.has_cookie.then_some(s.attach_cookie),
    )
}
pub(crate) unsafe fn callback(ip: bool) -> u64 {
    return_if!(!ip, cookie().unwrap_or(0));
    if let Some(s) = replay() {
        s.func_ip
    } else if !callbacks().signal.is_null() {
        signal_hooks().map_or(0, |h| (h.ip)(&mut true))
    } else {
        callbacks().ip as u64
    }
}
#[cfg_attr(native_tests, export_name = "bpftime_get_current_thread_cookie")]
pub unsafe extern "C" fn get_current_thread_cookie(out: *mut u64) -> i32 {
    let v = some_or_return!(cookie(), 0);
    write_out(out, v);
    1
}
// Local objects are mapped at setup. They must never alias shared payloads.
unsafe fn local<T>(n: usize) -> *mut T {
    extern "C" {
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    let flags = if cfg!(target_os = "linux") {
        0x22
    } else {
        0x1002
    };
    let p = mmap(null_mut(), n, 3, flags, -1, 0);
    return_if!(p as isize == -1, null_mut());
    p.cast()
}
unsafe fn unmap<T>(p: *mut T, n: usize) {
    if !p.is_null() {
        sys::shm::munmap(p.cast(), n);
    }
}
static GLOBAL: AtomicPtr<Context> = AtomicPtr::new(null_mut());
unsafe fn current() -> *mut Context {
    link().map_or_else(|| GLOBAL.load(Acquire), |l| l.ctx)
}
fn backend(c: Option<&Context>, ty: i32) -> Option<&Backend> {
    let c = c?;
    c.backends.get(c.registry.lookup(ty) as usize)
}
pub(crate) unsafe fn walk_stack(out: &mut [u64; 127]) -> i32 {
    let stack = |b: &Backend| b.ops.stack.map(|walk| (walk, b.object));
    let provider = link()
        .and_then(|l| l.backend.as_ref())
        .and_then(stack)
        .or_else(|| backend(current().as_ref(), 6).and_then(stack));
    let (walk, object) = some_or_return!(provider, -ENOTSUP as i32);
    let n = walk(object, out.as_mut_ptr(), out.len());
    return_if!(n > out.len() as i32, -EFAULT as i32);
    n
}
#[export_name = "bpftime_attach_ctx_create"]
pub unsafe extern "C" fn create() -> Ptr {
    let c = local::<Context>(size_of::<Context>());
    if !c.is_null() {
        GLOBAL.store(c, Release)
    }
    c.cast()
}
#[no_mangle]
pub unsafe extern "C" fn bpftime_attach_ctx_register_ops(
    ctx: Ptr,
    types: *const i32,
    n: usize,
    ops: Ptr,
    obj: Ptr,
) -> i32 {
    let o = some_or_return!(ops.cast::<Ops>().as_ref(), -EINVAL as i32);
    return_if!(o.signal, -ENOTSUP as i32);
    attach::register_backend(ctx, types, n, ops, obj)
}
#[export_name = "bpftime_register_backend"]
pub unsafe extern "C" fn register_backend(
    ctx: Ptr,
    types: *const i32,
    n: usize,
    ops: Ptr,
    obj: Ptr,
) -> i32 {
    let ops = some_or_return!(ops.cast::<Ops>().as_ref(), -EINVAL as i32);
    return_if!(types.is_null() || n == 0, -EINVAL as i32);
    return_if!(n > 64, -ENOMEM as i32);
    ops.register(ctx, core::slice::from_raw_parts(types, n), obj)
}
impl Ops {
    /// # Safety
    /// The context must be exclusive. Keep the object and callbacks valid through detach.
    pub unsafe fn register(&self, ctx: Ptr, types: &[i32], obj: Ptr) -> i32 {
        let c = some_or_return!(ctx.cast::<Context>().as_mut(), -EINVAL as i32);
        let first = some_or_return!(types.first(), -EINVAL as i32);
        let complete = self.attach.is_some()
            && self.detach.is_some()
            && self.parse.is_some()
            && self.free.is_some();
        return_if!(!complete, -EINVAL as i32);
        return_if!(
            !obj.is_null() && c.backends().any(|b| b.object == obj),
            -sys::EEXIST as i32
        );
        let b = some_or_return!(
            c.backends.get_mut(c.len),
            if c.registry.lookup(*first) >= 0 {
                -sys::EEXIST as i32
            } else {
                -ENOMEM as i32
            }
        );
        *b = Backend {
            ops: *self,
            object: obj,
        };
        let rc = c.registry.publish(types, c.len as u32);
        if rc == 0 {
            c.len += 1
        }
        rc
    }
}
pub unsafe fn backend_object(ctx: Ptr, ty: i32) -> Ptr {
    backend(ctx.cast::<Context>().as_ref(), ty).map_or(null_mut(), |b| b.object)
}
pub unsafe fn program_ptr(ctx: Ptr, fd: i32) -> Program {
    let c = ctx.cast::<Context>();
    return_if!(c.is_null() || fd as usize >= (*c).n, null_mut());
    let p = (*(*c).slots.add(fd as usize)).published.load(SeqCst);
    return_if!(p.is_null() || (*p).ticket != fd_ticket(fd), null_mut());
    p
}

// The high half identifies the process generation. A child can invalidate
// every inherited count without walking slots another thread was replacing.
static FORK_GENERATION: AtomicU32 = AtomicU32::new(0);
#[derive(Default)]
struct ExecutionCount {
    word: AtomicU64,
}
impl ExecutionCount {
    fn pin(&self) {
        let generation = u64::from(FORK_GENERATION.load(Ordering::Relaxed));
        let old = self.word.load(Ordering::Relaxed);
        // Only the first entrant in a child replaces the inherited word.
        if old >> 32 != generation
            && self
                .word
                .compare_exchange(old, (generation << 32) | 1, SeqCst, Ordering::Relaxed)
                .is_ok()
        {
            return;
        }
        self.word.fetch_add(1, SeqCst);
    }
    fn busy(&self) -> bool {
        let word = self.word.load(SeqCst);
        word as u32 != 0 && (word >> 32) as u32 == FORK_GENERATION.load(Ordering::Relaxed)
    }
}
pub(crate) struct LeaseFrame {
    count: &'static ExecutionCount,
    prev: *mut LeaseFrame,
}
pub(crate) struct Execution<'a>(&'a LeaseFrame);
impl Execution<'_> {
    unsafe fn enter<'a>(
        count: &'static ExecutionCount,
        slot: &'a mut Option<LeaseFrame>,
    ) -> Execution<'a> {
        let head = &(*sys::helpers::local()).leases;
        count.pin();
        let frame = slot.insert(LeaseFrame {
            count,
            prev: head.load(Acquire),
        });
        head.store(frame, Release);
        Execution(frame)
    }
}
impl Drop for Execution<'_> {
    fn drop(&mut self) {
        unsafe { (*sys::helpers::local()).leases.store(self.0.prev, Release) };
        self.0.count.word.fetch_sub(1, AcqRel);
    }
}
pub(crate) unsafe fn after_fork() {
    FORK_GENERATION.fetch_add(1, Ordering::Relaxed);
    // Only the caller's stack survives. Each guard keeps its frame borrowed
    // until it pops, including nested entries for the same counter.
    let mut p = (*sys::helpers::local()).leases.load(Acquire);
    while let Some(frame) = p.as_ref() {
        frame.count.pin();
        p = frame.prev;
    }
}
#[cfg_attr(native_tests, export_name = "bpftime_exec_sample")]
pub unsafe extern "C" fn exec_sample(ctx: Ptr, fd: i32, ticket: u64, data: Ptr, n: usize) {
    return_if!(ctx.is_null());
    for retry in [false, true] {
        if retry {
            attach::run(ctx, 2, -1);
        }
        let mut frame = None;
        let _lease = Execution::enter(&(*ctx.cast::<Context>()).readers, &mut frame);
        let p = attach::program_ptr(ctx, fd);
        if !p.is_null() {
            if ticket == 0 || (*p).ticket == ticket {
                prog::exec(p, data, n, &mut 0, false, null_mut());
            }
            return;
        }
    }
}
// An active link already pins its whole tail chain. Other callers
// must enter before looking up a program, including on a cache miss.
pub(crate) unsafe fn attached_program(
    fd: i32,
    frame: &mut Option<LeaseFrame>,
) -> (*const ProgState, Option<Execution<'_>>) {
    let (c, lease) = if let Some(l) = link() {
        (l.ctx, None)
    } else {
        let c = GLOBAL.load(Acquire);
        return_if!(c.is_null(), (null_mut(), None));
        (c, Some(Execution::enter(&(*c).readers, frame)))
    };
    (attach::program_ptr(c.cast(), fd), lease)
}
pub(crate) unsafe fn destroy_program(owner: *const u8) {
    let p = owner.cast_mut().cast::<ProgState>();
    prog::unload(p, true);
    unmap(p, size_of::<ProgState>() + 40 + (*p).count * 8)
}
unsafe extern "C" fn register(p: Ptr, id: u32, name: Name, f: Ptr) -> i32 {
    return_if!(name.is_null() || f.is_null(), -EINVAL as i32);
    prog::register_helper(p.cast(), id, name, f)
}
#[cfg_attr(native_tests, export_name = "bpftime_load_program")]
pub unsafe extern "C" fn load_program(p: Program) -> i32 {
    (*p).ticket = fd_ticket((*p).fd);
    let cfg = &*shm::config();
    for (id, on) in [
        (1, cfg.enable_kernel_helper_group),
        (2, cfg.enable_shm_maps_helper_group),
        (3, cfg.enable_ufunc_helper_group),
    ] {
        if on {
            register_group(p, id);
        }
    }
    #[cfg(aot)]
    if cfg.jit_enabled && !(*p).cuda && !(*p).rocm {
        if let Some(h) = get((*p).fd, 3).filter(|h| h.value != 0 || h.aot_len != 0) {
            let (bytes, len) = handler::object(h).unwrap_or((null_mut(), 0));
            return prog::load_aot(p, bytes, len);
        }
    }
    let vm = cfg.vm_name.as_ptr();
    prog::load(p, false, if cfg.jit_enabled { vm } else { null_mut() })
}
unsafe fn load(c: *mut Context, fd: i32) -> Result<Program, i32> {
    let ticket = fd_ticket(fd);
    let h = get(fd, 3).ok_or(-ENOENT as i32)?;
    let data = h.data();
    return_if!(
        h.aux == 0 || h.len / 8 != h.aux || data.is_null(),
        Err(-EINVAL as i32)
    );
    let p = local::<ProgState>(size_of::<ProgState>() + 40 + h.len);
    return_if!(p.is_null(), Err(-ENOMEM as i32));
    let label = p.add(1).cast::<c_char>();
    copy_nonoverlapping(h.name.as_ptr(), label, 40);
    (*p).name = label;
    (*p).owner = p.cast();
    (*p).count = h.aux;
    (*p).data = label.add(40).cast();
    copy_nonoverlapping(data, (*p).data, h.len);
    // The shared handler carries the program name, not the process-local
    // backend. Set the capability before prog_init checks the cuda__ prefix.
    let vm = (*shm::config()).vm_name.as_ptr();
    (*p).cuda = backend(c.as_ref(), 8).is_some_and(|b| bpftime_gpu_is_nv_backend(b.object));
    prog::init(p, vm);
    (*p).fd = fd;
    let register_backend = |b: &Backend| b.ops.helpers.map(|f| f(b.object, register, p.cast()));
    let rc = c
        .as_ref()
        .into_iter()
        .flat_map(Context::backends)
        .filter_map(register_backend)
        .find(|&rc| rc < 0)
        .unwrap_or_else(|| attach::load_program(p));
    if rc >= 0 && ticket != 0 && ticket == fd_ticket(fd) {
        return Ok(p);
    }
    destroy_program(p.cast());
    Err(if rc < 0 { rc } else { -ENOENT as i32 })
}
pub(crate) unsafe fn materialize(fd: i32) -> Program {
    load(current(), fd).unwrap_or(null_mut())
}
unsafe extern "C" fn run_callback(data: Ptr, mem: Ptr, n: usize, out: *mut u64) -> i32 {
    let l = &*data.cast::<Link>();
    let t = platform::tls();
    let mut frame = None;
    let _lease = Execution::enter(&l.active, &mut frame);
    return_if!(!l.valid(), -ENOENT as i32);
    let prev = t.entry.replace((mem as u64, n, data));
    let rc = prog::exec(l.program, mem, n, out, (*l.backend).ops.signal, data);
    t.entry.set(prev);
    rc
}
unsafe fn arm_cuda(c: *mut Context, b: &Backend, event: Ptr, p: &ProgState, ty: i32) -> i32 {
    if (*c).gpu.is_null() {
        let state = bpftime_gpu_create_attach_state();
        return_if!(state.is_null(), -ENOMEM as i32);
        (*c).gpu = state;
        bpftime_gpu_start_watcher(state);
    }
    let mut id = -1;
    let gpu = (*c).gpu;
    let rc =
        bpftime_gpu_instantiate_link(gpu, event, b.object, p.data, p.count, p.name, ty, &mut id);
    return_if!(rc < 0, rc);
    id
}

struct Message<'a>(core::slice::IterMut<'a, u8>);
impl Message<'_> {
    fn append(&mut self, bytes: &[u8]) -> core::fmt::Result {
        for &b in bytes {
            *self.0.next().ok_or(core::fmt::Error)? = b;
        }
        Ok(())
    }
}
impl Write for Message<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.append(s.as_bytes())
    }
}
unsafe fn instantiate(c: *mut Context, fd: i32, late: bool) -> Result<(), i32> {
    let err = -ENOENT as i32;
    let ticket = fd_ticket(fd);
    let h = get(fd, 0).ok_or(err)?;
    return_if!(fd as usize >= (*c).n, Err(err));
    return_if!(!matches!(h.kind, 2..=4), Ok(()));
    let slot = (*c).slots.add(fd as usize);
    let s = &raw mut (*slot).owner;
    return_if!(
        ticket == 0 || (*s).ticket != 0 && (*s).ticket != ticket,
        Err(err)
    );
    (*s).ticket = ticket;
    match h.kind {
        3 if (*s).program.is_null() => {
            (*s).program = load(c, fd)?;
            (*slot).published.store((*s).program, Release);
        }
        4 if (*s).backend.is_null() && h.ty != 1 => {
            let b = backend(c.as_ref(), h.ty).ok_or(err)?;
            let mut arg = h.label();
            let mut buf = [0u8; 2070];
            if !h.custom && !matches!(h.ty, 8 | 9) {
                let mut text = Message(buf.iter_mut());
                if h.ty != 2 {
                    return_if!(
                        late && b.ops.mapped.is_some_and(|f| !f(b.object, arg)),
                        Err(err)
                    );
                    let bytes = name_bytes(arg);
                    return_if!(bytes.len() >= 2048, Err(err));
                    text.append(bytes).map_err(|_| err)?;
                    text.write_char(':').map_err(|_| err)?;
                }
                write!(text, "{}", h.value).map_err(|_| err)?;
                arg = buf.as_ptr().cast()
            }
            let rc = b.ops.parse.ok_or(err)?(b.object, arg, &raw mut (*s).event);
            return_if!(rc < 0, Err(rc));
            (*s).backend = b;
        }
        2 if (*s).link.is_null() => {
            get(h.ty, 3).ok_or(err)?;
            let e = get(h.id, 4).ok_or(err)?;
            instantiate(c, h.ty, late)?;
            instantiate(c, h.id, late)?;
            let p = attach::program_ptr(c.cast(), h.ty);
            return_if!(p.is_null(), Err(err));
            let event = &(*(*c).slots.add(h.id as usize)).owner;
            let b = event.backend.as_ref().ok_or(err)?;
            let cuda = matches!(e.ty, 8 | 9) && bpftime_gpu_is_nv_backend(b.object);
            return_if!(cuda != (*p).cuda, Err(-EINVAL as i32));
            if b.ops.signal {
                let rc = prog::load(p, true, null_mut());
                return_if!(rc < 0, Err(rc));
            }
            let l = local::<Link>(size_of::<Link>());
            return_if!(l.is_null(), Err(-ENOMEM as i32));
            l.write(Link {
                bindings: [(fd, ticket), (h.ty, (*p).ticket), (h.id, event.ticket)],
                ctx: c,
                program: p,
                backend: b,
                cookie: h.has_cookie.then_some(h.value),
                active: ExecutionCount::default(),
            });
            let rc = if cuda {
                arm_cuda(c, b, event.event, &*p, e.ty)
            } else {
                b.ops.attach.ok_or(err)?(b.object, run_callback, l.cast(), event.event, e.ty)
            };
            if rc < 0 {
                unmap(l, size_of::<Link>());
                return Err(rc);
            }
            (*s).link = l;
            (*s).id = rc;
        }
        _ => {}
    }
    Ok(())
}
unsafe fn detach(s: &mut Owner) -> i32 {
    let l = some_or_return!(s.link.as_ref(), -ENOENT as i32);
    return_if!(l.active.busy(), -EBUSY as i32);
    let b = &*l.backend;
    let rc = b.ops.detach.map_or(-EINVAL as i32, |f| f(b.object, s.id));
    if rc >= 0 {
        unmap(s.link, size_of::<Link>());
        s.link = null_mut()
    }
    rc
}
unsafe fn reset(c: *mut Context, action: i32) -> i32 {
    let close = action == 6;
    let refresh = action < 4;
    // Mark stale owners before detaching links that borrow their programs or events.
    let mut retiring = false;
    if refresh {
        let mut changed = false;
        for i in 0..(*c).n {
            let slot = (*c).slots.add(i);
            let s = &mut (*slot).owner;
            if s.ticket != 0 && s.ticket == fd_ticket(i as i32) {
                continue;
            }
            changed |= s.ticket != 0 || !s.empty();
            s.ticket = 0;
            if !s.program.is_null() {
                (*slot).published.store(null_mut(), SeqCst);
                retiring = true;
            }
        }
        return_if!(!changed, 0);
    }
    // Unpublish before scanning readers. Either the reader pins the old
    // mapping first, or its subsequent lookup sees the empty slot.
    for i in 0..(*c).n {
        let s = &mut (*(*c).slots.add(i)).owner;
        let Some(link) = s.link.as_ref() else {
            continue;
        };
        return_if!((retiring || close) && link.active.busy(), -EBUSY as i32);
        if !refresh || !link.valid() {
            let rc = detach(s);
            return_if!(rc < 0 && !close, rc);
        }
    }
    return_if!(action == 4, 0);
    if !refresh {
        for i in 0..(*c).n {
            let slot = (*c).slots.add(i);
            if !(*slot).owner.program.is_null() {
                (*slot).owner.ticket = 0;
                (*slot).published.store(null_mut(), SeqCst);
            }
        }
    }
    return_if!((retiring || !refresh) && (*c).readers.busy(), -EBUSY as i32);
    if close {
        for b in (*c).backends() {
            if let Some(f) = b.ops.destroy {
                f(b.object)
            }
        }
    }
    // Detach drains patched kernels before releasing their mailbox.
    if !refresh && !(*c).gpu.is_null() {
        bpftime_gpu_stop_watcher((*c).gpu);
        bpftime_gpu_destroy_attach_state((*c).gpu);
        (*c).gpu = null_mut();
    }
    for i in 0..(*c).n {
        let s = &mut (*(*c).slots.add(i)).owner;
        if refresh && s.ticket != 0 {
            continue;
        }
        if let Some(l) = s.link.as_ref() {
            while l.active.busy() {
                core::hint::spin_loop()
            }
            unmap(s.link, size_of::<Link>())
        }
        if let Some(f) = s.backend.as_ref().and_then(|b| b.ops.free) {
            f(s.event)
        }
        if !s.program.is_null() {
            destroy_program(s.program.cast())
        }
        *s = Owner::default()
    }
    0
}
unsafe fn pass(c: *mut Context, action: i32, fd: i32) -> i32 {
    if action == 3 {
        return_if!(fd as usize >= (*c).n, -ENOENT as i32);
        let owner = &mut (*(*c).slots.add(fd as usize)).owner;
        return_if!(owner.ticket != fd_ticket(fd), -ENOENT as i32);
        return detach(owner);
    }
    return_if!(action >= 4, reset(c, action));
    let n = segment::table().len();
    return_if!(n == 0, -ENOENT as i32);
    let epoch = shm::epoch(false);
    return_if!(action == 1 && epoch != (*c).epoch, 0);
    let rc = reset(c, if epoch == (*c).epoch { action } else { 5 });
    return_if!(rc < 0, rc);
    (*c).epoch = epoch;
    if n > (*c).n {
        let p = local::<Slot>(n * size_of::<Slot>());
        return_if!(p.is_null(), -ENOMEM as i32);
        if (*c).n != 0 {
            copy_nonoverlapping((*c).slots, p, (*c).n);
            unmap((*c).slots, (*c).n * size_of::<Slot>())
        }
        (*c).slots = p;
        (*c).n = n
    }
    let late = action == 1;
    let lock = late.then(|| shm::lifecycle_lock(name_bytes(shm_name()), true));
    return_if!(lock.is_some_and(|fd| fd < 0), 0);
    if !late || shm::epoch(false) == epoch {
        let kind = match action {
            0 => 0,
            1 => 2,
            _ => 3,
        };
        for i in live_fds() {
            if get(i, kind).is_some() {
                (*(*c).slots.add(i as usize)).owner.error =
                    instantiate(c, i, late).err().unwrap_or(0);
            }
        }
    }
    if let Some(fd) = lock {
        shm::lifecycle_unlock(fd);
    }
    return_if!(action != 0, 0);
    let slots = core::slice::from_raw_parts((*c).slots, n);
    let failures = slots
        .iter()
        .filter(|s| s.owner.error < 0 && s.owner.empty())
        .count() as i32;
    if failures > 0 {
        let mut bytes = [0u8; logger::MAX];
        let mut text = Message(bytes.iter_mut());
        let _ = write!(
            text,
            "bpftime: {failures} handler(s) could not be instantiated: "
        );
        let mut sep = "";
        for (s, slot) in slots.iter().enumerate() {
            let err = slot.owner.error;
            if err < 0 {
                if write!(text, "{sep}{s} ({err})").is_err() {
                    break;
                }
                sep = ", ";
            }
        }
        let n = logger::MAX - text.0.len();
        log_emit(3, bytes.get(..n).unwrap_or_default());
    }
    failures
}
#[export_name = "bpftime_ctx_run"]
pub unsafe extern "C" fn run(ctx: Ptr, action: i32, fd: i32) -> i32 {
    let c = ctx.cast::<Context>();
    return_if!(c.is_null(), -EINVAL as i32);
    return_if!(
        (*c).busy.swap(true, AcqRel),
        if action == 1 { 0 } else { -EBUSY as i32 }
    );
    let rc = pass(c, action, fd);
    (*c).busy.store(false, Release);
    rc
}
#[export_name = "bpftime_attach_ctx_init_from_handlers"]
pub unsafe extern "C" fn init_from_handlers(ctx: Ptr, failed: *mut i32) -> i32 {
    let r = attach::run(ctx, 0, -1);
    write_out(failed, r.max(0));
    r.min(0)
}
#[export_name = "bpftime_ctx_destroy"]
pub unsafe extern "C" fn destroy(ctx: Ptr) {
    let c = ctx.cast::<Context>();
    return_if!(c.is_null());
    return_if!(attach::run(ctx, 6, -1) < 0);
    let _ = GLOBAL.compare_exchange(c, null_mut(), AcqRel, Acquire);
    unmap((*c).slots, (*c).n * size_of::<Slot>());
    unmap(c, size_of::<Context>())
}
#[cfg(native_tests)]
#[cfg_attr(native_tests, export_name = "bpftime_attach_ctx_destroy")]
pub unsafe extern "C" fn try_destroy(ctx: Ptr) -> i32 {
    return_if!(ctx.is_null(), 0);
    let rc = run(ctx, 5, -1);
    if rc == 0 {
        attach::destroy(ctx)
    }
    rc
}

#[cfg(test)]
#[path = "../../test/helpers/mod.rs"]
mod tests;
