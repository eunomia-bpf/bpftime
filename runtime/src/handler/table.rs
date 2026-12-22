// SPDX-License-Identifier: MIT
use super::*;
use handler_manager as hm;
use segment::{base, header, slot, table};
use sys::{EBUSY, ENOENT, ENOMEM, ENOSPC};
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MapAttr {
    pub ty: i32,
    pub key_size: u32,
    pub value_size: u32,
    pub max_ents: u32,
    pub flags: u64,
    pub ifindex: u32,
    pub btf_vmlinux_value_type_id: u32,
    pub btf_id: u32,
    pub btf_key_type_id: u32,
    pub btf_value_type_id: u32,
    pub map_extra: u64,
    pub kernel_bpf_map_id: u32,
    pub gpu_thread_count: u64,
}
record!(
    Handler {
        kind: i32,
        ty: i32,
        id: i32,
        owner: i32,
        value: u64,
        aux: usize,
        offset: usize,
        len: usize,
        spill: i32,
        enabled: bool,
        custom: bool,
        has_cookie: bool,
        name: [c_char; 72],
        aot_len: u64,
        attr: MapAttr,
    },
    Clone,
    Copy
);
impl Handler {
    pub fn data(&self) -> *mut u8 {
        let p = base().wrapping_add(self.offset);
        return_if!(
            self.offset == 0 || !segment::bounds(p as u64, self.len as u64),
            null_mut()
        );
        p
    }
    pub unsafe fn label(&self) -> Name {
        header()
            .and_then(|h| h.names.get(self.spill as usize))
            .map_or(self.name.as_ptr(), |n| n.name.get().cast())
    }
}
static mut RESERVE: Option<Reserve> = None;
static mut RELEASE: Option<ReleaseFd> = None;
static mut EPOLL: Option<extern "C" fn(i32) -> i32> = None;
pub unsafe fn fd_hooks(
    reserve: Option<Reserve>,
    release: Option<ReleaseFd>,
    epoll: Option<extern "C" fn(i32) -> i32>,
) {
    RESERVE = reserve;
    RELEASE = release;
    EPOLL = epoll
}
// Reload the table after callbacks that can release descriptors.
pub fn live_fds() -> impl Iterator<Item = i32> {
    let mut start = 0;
    core::iter::from_fn(move || {
        let fd = unsafe { hm::next_live(table(), start) };
        return_if!(fd < 0, None);
        start = fd as usize + 1;
        Some(fd)
    })
}
pub(crate) unsafe fn fd_ticket(fd: i32) -> u64 {
    hm::live(table(), fd)
}
pub unsafe fn get(fd: i32, kind: i32) -> Option<&'static Handler> {
    return_if!(fd_ticket(fd) == 0, None);
    slot(fd).as_ref().filter(|h| kind == 0 || h.kind == kind)
}
pub fn contains(fd: i32, kind: i32) -> bool {
    unsafe { get(fd, kind).is_some() }
}
pub unsafe fn enabled_event(fd: i32) -> Option<&'static Handler> {
    get(fd, 4).filter(|h| AtomicBool::from_ptr((&raw const h.enabled).cast_mut()).load(Acquire))
}
#[cfg(native_tests)]
#[cfg_attr(native_tests, export_name = "bpftime_handler")]
pub extern "C" fn bpftime_handler(fd: i32, kind: i32) -> *const Handler {
    unsafe { get(fd, kind).map_or(core::ptr::null(), core::ptr::from_ref) }
}
#[cfg_attr(native_tests, export_name = "bpftime_handler_name")]
pub unsafe extern "C" fn name(fd: i32) -> Name {
    get(fd, 0).map_or(null_mut(), |h| h.label())
}
pub unsafe fn epoll_hook(f: Option<extern "C" fn(i32) -> i32>) {
    EPOLL = f
}
pub unsafe fn reserve_fd() -> i32 {
    hm::allocate(
        table(),
        RESERVE,
        |fd| handler::release_fd(fd),
        |fd| EPOLL.is_some_and(|f| f(fd) != 0),
    )
}
pub unsafe fn release_fd(fd: i32) {
    if let Some(f) = RELEASE {
        f(fd)
    }
}
pub(crate) unsafe fn spill(name: Name, idx: i32) -> i32 {
    let h = some_or_return!(header(), -ENOENT as i32);
    if name.is_null() {
        if let Some(s) = h.names.get(idx as usize) {
            s.state.store(0, Release)
        }
        return 0;
    }
    let bytes = name_bytes(name);
    return_if!(bytes.len() >= 2048, -sys::ENAMETOOLONG);
    for (i, n) in h.names.iter().enumerate() {
        if n.state.compare_exchange(0, 1, AcqRel, Acquire).is_ok() {
            copy_nonoverlapping(name, n.name.get().cast(), bytes.len() + 1);
            n.state.store(2, Release);
            return i as i32;
        }
    }
    -ENOSPC as i32
}
pub fn object(h: &Handler) -> Option<(*mut u8, usize)> {
    let (off, n) = (h.value as usize, h.aot_len as usize);
    let p = base().wrapping_add(off);
    (off != 0 && n != 0 && segment::bounds(p as u64, n as u64)).then_some((p, n))
}
unsafe fn store_object(h: &mut Handler, src: *const u8, len: usize) -> Option<*mut u8> {
    let p = segment::allocate(len, 8)?;
    copy_nonoverlapping(src, p, len);
    h.value = p as u64 - base() as u64;
    h.aot_len = len as u64;
    Some(p)
}
pub unsafe fn unpublish(fd: i32) {
    if hm::claim_live(table(), fd) {
        clear(fd, false);
        hm::clear(table(), fd)
    }
}
unsafe fn dispose(h: &Handler) {
    match h.kind {
        1 => storage::drop_map(h),
        3 => {
            segment::deallocate(h.data());
            if let Some((p, _)) = object(h) {
                segment::deallocate(p)
            }
        }
        4 => {
            if h.ty == 1 && !h.custom {
                drop_perf(h)
            }
            spill(null_mut(), h.spill);
        }
        _ => {}
    }
}
pub(crate) unsafe fn clear(fd: i32, cascade: bool) {
    let h = &*slot(fd);
    dispose(h);
    return_if!(!cascade);
    if h.kind == 2 && get(h.id, 4).is_some() {
        handler::close(h.id)
    }
    return_if!(!matches!(h.kind, 3 | 4));
    for i in live_fds() {
        let Some(link) = get(i, 2) else { continue };
        let target = if h.kind == 3 { link.ty } else { link.id };
        if target != fd || !hm::claim_live(table(), i) {
            continue;
        }
        let own = link.owner != 0 && link.owner == local_pid();
        if h.kind == 3 {
            clear(i, true)
        }
        hm::clear(table(), i);
        if own {
            handler::release_fd(i)
        }
    }
}
#[export_name = "bpftime_close"]
pub unsafe extern "C" fn close(fd: i32) {
    if hm::claim_live(table(), fd) {
        clear(fd, true);
        hm::clear(table(), fd);
        handler::release_fd(fd)
    }
}
unsafe fn prepare(fd: i32, a: &HandlerInit) -> Result<Handler, i32> {
    let mut h: Handler = core::mem::zeroed();
    h.kind = a.kind.min(4);
    h.ty = a.ty;
    h.id = a.id;
    h.aux = a.aux;
    h.value = a.value;
    h.spill = -1;
    if a.kind >= 4 {
        h.spill = a.slot;
        h.custom = a.kind == 5;
        h.enabled = !h.custom && h.ty >= 1008;
    }
    if h.spill < 0 {
        let n = name_bytes(a.name);
        return_if!(n.len() >= h.name.len(), Err(-sys::ENAMETOOLONG));
        copy_nonoverlapping(n.as_ptr(), h.name.as_mut_ptr().cast(), n.len())
    }
    match h.kind {
        1 => storage::create_slab(&mut h, fd, a)?,
        2 => {
            h.owner = a.slot;
            h.has_cookie = a.has_cookie;
        }
        3 => {
            h.len = a.aux.checked_mul(8).ok_or(-ENOMEM as i32)?;
            let p = segment::allocate(h.len, 8).ok_or(-ENOMEM as i32)?;
            copy_nonoverlapping(a.payload, p, h.len);
            h.offset = p as usize - base() as usize;
            if a.object_len != 0 && store_object(&mut h, a.object, a.object_len).is_none() {
                segment::deallocate(p);
                return Err(-ENOMEM as i32);
            }
        }
        4 if h.ty == 1 && !h.custom => init_perf(&mut h)?,
        _ => {}
    }
    Ok(h)
}
// Private to the preload boundary. Prepare the alias while the previous
// handler still owns its resources. Nothing after a successful dup3 can fail.
pub unsafe fn map_dup3(fd: i32, to: i32, flags: i32, dup: fn(i32, i32, i32, Ptr) -> i32) -> i32 {
    let ring = if map::kind(to) == 27 {
        map::storage_ptr(to)
    } else {
        null_mut()
    };
    hm::replace(table(), to, |live| {
        let alias = match prepare(to, &HandlerInit::alias(fd, to)) {
            Ok(h) => h,
            Err(e) => return e,
        };
        let rc = dup(fd, to, flags, ring.cast());
        if rc < 0 {
            dispose(&alias);
            return rc;
        }
        if live {
            clear(to, true);
        }
        slot(to).write(alias);
        rc
    })
}
pub(crate) unsafe fn install(fd: i32, a: &HandlerInit) -> i32 {
    let t = table();
    return_if!(fd as usize >= t.len(), -ENOSPC as i32);
    let program = match (a.kind == 3).then(|| prepare(fd, a)).transpose() {
        Ok(h) => h,
        Err(e) => return e,
    };
    let replace = a.kind == 1 && a.slot >= 0 && hm::claim_live(t, fd);
    if replace {
        clear(fd, true)
    }
    let ticket = hm::prepare(t, fd, replace);
    if ticket == 0 {
        if let Some(h) = program {
            dispose(&h)
        }
        return -sys::EEXIST as i32;
    }
    let h = match program.map_or_else(|| prepare(fd, a), Ok) {
        Ok(h) => h,
        Err(e) => {
            hm::finish(t, fd, ticket, false);
            return e;
        }
    };
    if !hm::finish(t, fd, ticket, true) {
        if h.kind != 4 || h.spill < 0 {
            dispose(&h)
        }
        return -EBUSY as i32;
    }
    slot(fd).write(h);
    return_if!(
        !hm::installed(t, fd) || !hm::publish(t, fd, ticket),
        if a.kind >= 4 {
            -sys::ECANCELED
        } else {
            -EBUSY as i32
        }
    );
    fd
}
record!(PerfData {
    cpu: i32,
    config: i64,
    sample_type: i32,
    sample_period_or_freq: u64,
    is_freq: bool,
    target_pid: i32,
    pagesize: usize,
    mapping: PerfMapping,
    ready: bool,
    lost_records: u64,
    write_lock: ShmLock,
});
pub(crate) unsafe fn perf_ready(p: *mut PerfData) -> bool {
    AtomicBool::from_ptr(&raw mut (*p).ready).load(Acquire)
}
unsafe fn init_perf(h: &mut Handler) -> Result<(), i32> {
    h.len = size_of::<PerfData>();
    let p = segment::allocate(h.len, 8)
        .ok_or(-ENOMEM as i32)?
        .cast::<PerfData>();
    h.offset = p as usize - base() as usize;
    (*p).cpu = h.id;
    (*p).config = h.value as i64;
    (*p).sample_type = h.aux as i32;
    (*p).target_pid = -1;
    (*p).pagesize = header().map_or(0, |h| h.page);
    (*p).mapping.offset = 1;
    if !(*p).write_lock.init() {
        segment::deallocate(p.cast());
        return Err(-ENOMEM as i32);
    }
    Ok(())
}
unsafe fn drop_perf(h: &Handler) {
    let p = h.data().cast::<PerfData>();
    return_if!(p.is_null());
    if (*p).mapping.offset != 1 {
        segment::deallocate(base().wrapping_add((*p).mapping.offset))
    }
    (*p).write_lock.destroy();
    segment::deallocate(p.cast())
}
pub fn perf_data(fd: i32) -> *mut PerfData {
    unsafe {
        get(fd, 4)
            .filter(|h| h.ty == 1 && !h.custom)
            .map_or(null_mut(), |h| h.data().cast())
    }
}
pub unsafe fn configure_perf(fd: i32, period: u64, freq: bool, pid: i32, on: bool) -> i32 {
    let p = handler::perf_data(fd);
    return_if!(p.is_null(), -EINVAL as i32);
    (*p).sample_period_or_freq = period;
    (*p).is_freq = freq;
    (*p).target_pid = pid;
    set_event_enabled(fd, on)
}
pub unsafe fn perf_buffer(fd: i32, bytes: usize) -> Result<*mut u8, i64> {
    let p = perf_data(fd);
    return_if!(p.is_null(), Err(-EINVAL));
    segment::perf_mapping(p, bytes)
}
pub unsafe fn perf_event_output(fd: i32, buf: *const u8, n: usize) -> i32 {
    let p = handler::perf_data(fd);
    return_if!(
        p.is_null(),
        if get(fd, 4).is_some() {
            -sys::ENOTSUP as i32
        } else {
            -EINVAL as i32
        }
    );
    let page = (*p).pagesize;
    let cap = if perf_ready(p) {
        (*p).mapping.len.saturating_sub(page)
    } else {
        0
    };
    let rc = shm::perf::admit(n, cap);
    return_if!(rc <= 0, rc);
    let b = base().wrapping_add((*p).mapping.offset);
    let g = (*p).write_lock.try_lock_bounded(128);
    perf_ring_output(
        (b.add(1024), b.add(1032)),
        b.add(page),
        cap,
        &raw mut (*p).lost_records,
        g.is_some(),
        buf,
        n,
    )
}
pub unsafe fn segment_lock() -> *const ShmLock {
    header().map_or(core::ptr::null(), |h| &h.lock)
}
pub(crate) unsafe fn perf_set_enabled(enabled: *mut bool, value: bool) -> i32 {
    let flag = some_or_return!(enabled.cast::<AtomicBool>().as_ref(), -EINVAL as i32);
    shm::perf::set_enabled(flag, value);
    0
}

// The caller owns the producer lock and provides disjoint storage for
// the payload and ring. Ring::new checks all three ring pointers.
#[inline(always)]
pub(crate) unsafe fn perf_append<T>(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    capacity: usize,
    make_header: impl FnOnce(u16) -> T,
    buf: *const u8,
    size: usize,
) -> i32 {
    use core::{mem::size_of, ptr};
    let ring = some_or_return!(Ring::new(base, tail, head, capacity), -sys::EINVAL as i32);
    return_if!(size > 0 && buf.is_null(), -sys::EINVAL as i32);
    let len = some_or_return!(shm::perf::record_size::<T>(size), -sys::E2BIG as i32);
    let pos = sys::load64(head);
    let slot = match ring.reserve(pos, sys::load64(tail), len.into(), Wrap::Split) {
        Ok(slot) => slot,
        Err(e) => return e as i32,
    };
    let header = make_header(len);
    ring.write(base, pos, ptr::from_ref(&header).cast(), size_of::<T>());
    if size > 0 {
        ring.write(base, pos + size_of::<T>() as u64, buf, size);
    }
    sys::store64(head, slot.end);
    0
}
record!(PerfMapping {
    offset: usize,
    len: usize
});

pub(crate) unsafe fn perf_ring_output(
    (head, tail): (*mut u8, *const u8),
    base: *mut u8,
    capacity: usize,
    lost: *mut u64,
    locked: bool,
    buf: *const u8,
    size: usize,
) -> i32 {
    return_if!(lost.is_null(), -sys::EINVAL as i32);
    let (head, tail) = (head.cast(), tail.cast());
    shm::perf::output(
        sys::atom64(lost),
        locked,
        |n| {
            let header = |len| perf::lost(len, n);
            perf_append(head, tail, base, capacity, header, core::ptr::null(), 0)
        },
        || perf_append(head, tail, base, capacity, perf::sample, buf, size),
    )
}
