// SPDX-License-Identifier: MIT
//! Linux bpf_attr variants. Short inputs have zero tails. Only output
//! fields are copied back, and unknown commands retain their original size.
use super::*;
use core::mem::size_of_val;
// Linux bpf_cmd values, kept in UAPI order.
macro_rules! commands {
    ($($name:ident = $nr:literal),*) => { $(const $name: i32 = $nr;)* };
}
commands! {
    CREATE = 0, LOOKUP = 1, UPDATE = 2, DELETE = 3, NEXT_KEY = 4, LOAD = 5,
    ATTACH = 8, TEST_RUN = 10, INFO = 15, RAW_TRACE = 17, BTF_LOAD = 18,
    POP = 21, FREEZE = 22, LOOKUP_BATCH = 24, POP_BATCH = 25, UPDATE_BATCH = 26,
    DELETE_BATCH = 27, LINK = 28, TOKEN = 36
}
syscall_attrs! {
    Map {
        ty: i32, key: u32, value: u32, max: u32, flags: u32, inner: i32, node: u32,
        name: [u8; 16], ifindex: u32, btf: u32, key_type: u32, value_type: u32,
        vmlinux: u32, extra: u64,
    }
    MapInfo {
        ty: i32, id: i32, key: u32, value: u32, max: u32, flags: u32,
        name: [u8; 16], ifindex: u32, vmlinux: u32, netns: [u64; 2],
        btf: u32, key_type: u32, value_type: u32, btf_vmlinux_id: u32, extra: u64,
    }
    RawTrace { name: Name, prog: i32 }
    Query { fd: i32, size: u32, data: *mut u8 }
    Element { fd: i32, key: *mut u8, value: *mut u8, flags: u64 }
    Batch {
        input: *mut u8, output: *mut u8, keys: *mut u8, values: *mut u8,
        count: u32, fd: i32, elem_flags: u64, flags: u64,
    }
    Link {
        prog: i32, target: i32, kind: i32, flags: u32,
        cookie: u64, // iter_info for BPF_TRACE_ITER
        iter_info_len: u32,
    }
}

mod program;

/// # Safety
/// `p` must satisfy the Linux `bpf(cmd, p, n)` syscall ABI for `n` bytes.
unsafe fn forward(cmd: i32, p: Ptr, n: usize) -> i32 {
    (unsafe { original(BPF, [cmd.into(), p as i64, n as i64, 0, 0, 0]) }) as i32
}
fn query(fd: i32) -> Result<MapInfo, i32> {
    let mut info = MapInfo::default();
    let (size, data) = (size_of::<MapInfo>() as u32, (&raw mut info).cast());
    let mut q = Query { fd, size, data };
    let rc = unsafe { forward(INFO, (&raw mut q).cast(), size_of::<Query>()) };
    (rc >= 0).then_some(info).ok_or(rc)
}
// Pair the two UAPI layouts with the same runtime fields in both directions.
macro_rules! map_fields {
    ($m:ident, $a:ident, $dir:ident) => {
        map_fields!{@$dir $m, $a; ty:ty, key:key_size, value:value_size, max:max_ents,
            ifindex:ifindex, btf:btf_id, key_type:btf_key_type_id,
            value_type:btf_value_type_id, vmlinux:btf_vmlinux_value_type_id}
    };
    (@to_info $q:ident, $a:ident; $($u:ident:$r:ident),*) => {
        MapInfo { id: $q.fd, flags: $a.flags as u32, extra: $a.map_extra,
                  $($u: $a.$r,)* ..MapInfo::default() }
    };
    (@from $m:ident, $a:ident; $($u:ident:$r:ident),*) => {
        let mut $a = MapAttr { flags: $m.flags.into(), $($r: $m.$u,)* ..MapAttr::default() };
    };
}
fn create(map: &mut Map, n: usize) -> i32 {
    let ty = map.ty;
    let mut label = [0u8; 17];
    if kernel() {
        (map.ty == GPU_KERNEL_SHARED_ARRAY_MAP).then(|| map.ty = ARRAY_MAP);
        let len = n.min(size_of::<Map>());
        let fd = unsafe { forward(CREATE, core::ptr::from_mut(map).cast(), len) };
        return fd::create(fd, |fd| {
            let info = or_return!(query(fd));
            return_if!(is_map(info.id), fd);
            map_fields!(info, a, from);
            a.ty = ty.wrapping_add(if ty == map.ty { 1000 } else { 0 });
            a.kernel_bpf_map_id = info.id as u32;
            label[..16].copy_from_slice(&info.name);
            let rc = unsafe { bpftime_maps_create(info.id, label.as_ptr().cast(), a) };
            return_if!(rc < 0, rc);
            fd
        });
    }
    return_if!(map.ty == 0, -EINVAL);
    map_fields!(map, a, from);
    a.map_extra = map.extra;
    label[..16].copy_from_slice(&map.name);
    // Automatic reservations skip occupied slots through the server's fd hook.
    unsafe { bpftime_maps_create(-1, label.as_ptr().cast(), a) }
}
/// # Safety
/// `q.data` must be writable for `q.size` bytes when non-null.
unsafe fn info(q: &Query) -> i32 {
    if let Some((a, name)) = handler_fields(q.fd, 1, |h| (h.attr, h.name)) {
        return_if!(q.data.is_null(), -EFAULT);
        let mut out = map_fields!(q, a, to_info);
        out.name = core::array::from_fn(|i| if i < 15 { name[i] as u8 } else { 0 });
        let len = size_of::<MapInfo>().min(q.size as usize);
        unsafe { copy_nonoverlapping((&raw const out).cast(), q.data, len) };
    } else if is_program(q.fd) && q.size >= 8 {
        return_if!(q.data.is_null(), -EFAULT);
        unsafe { q.data.cast::<i32>().add(1).write_unaligned(q.fd) }
    }
    0
}
/// # Safety
/// `a.key` and `a.value` must satisfy the buffer requirements of `cmd` for map `a.fd`.
unsafe fn single(cmd: i32, a: &Element) -> i32 {
    let fd = a.fd;
    // The selected command determines which buffers are readable or writable.
    match cmd {
        UPDATE => return unsafe { fd::change(fd, a.key, Some(a.value), a.flags) },
        DELETE => return unsafe { fd::change(fd, a.key, None, 0) },
        _ => perf::poll(true),
    }
    if cmd == LOOKUP {
        let len = or_return!(map_value_size(fd)) as usize;
        return unsafe { map_lookup_copy(fd, a.key, a.value, len) };
    }
    let op = if cmd == NEXT_KEY { 4 } else { 3 };
    unsafe { bpftime_map_apply(fd, op, a.key, a.value, 0, true) as i32 }
}

/// # Safety
/// Batch buffer pointers in `b` must be valid for `b.count` entries of map `b.fd`.
unsafe fn batch(cmd: i32, b: &mut Batch) -> i32 {
    let fd = b.fd;
    let ks = some_or_return!(handler_fields(fd, 1, |h| h.attr.key_size), -ENOENT) as usize;
    let vs = or_return!(map_value_size(fd)) as usize;
    let missing = b.keys.is_null() || (cmd != DELETE_BATCH && b.values.is_null());
    return_if!(b.count > 0 && missing, -EFAULT);
    let plain = matches!(cmd, LOOKUP_BATCH | DELETE_BATCH);
    return_if!(plain && b.elem_flags != 0, -EINVAL);
    return_if!(cmd == POP_BATCH && b.flags != 0, -EINVAL);
    let key = |i: u32| b.keys.wrapping_add(i as usize * ks);
    let value = |i: u32| b.values.wrapping_add(i as usize * vs);
    let want = core::mem::take(&mut b.count);
    if matches!(cmd, UPDATE_BATCH | DELETE_BATCH) {
        for i in 0..want {
            let v = (cmd == UPDATE_BATCH).then(|| value(i));
            let rc = unsafe { fd::change(fd, key(i), v, b.elem_flags) };
            return_if!(rc != 0, rc);
            b.count += 1;
        }
        return 0;
    }

    // Snapshot keys before POP. Deletion invalidates the iteration cursor.
    let pop = cmd == POP_BATCH;
    let mut prev = if pop { null_mut() } else { b.input };
    let (mut walked, mut end) = (0, 0);
    for i in 0..want {
        for _ in 0..4 {
            end = unsafe { bpftime_map_apply(fd, 4, prev, key(i), 0, true) } as i32;
            if end != 0 || pop {
                break;
            }
            end = unsafe { map_lookup_copy(fd, key(i), value(i), vs) };
            if end != -ENOENT {
                return_if!(end != 0, end);
                break;
            }
            end = -4; // Retry a disappearing key, then report EINTR.
        }
        if end != 0 {
            break;
        }
        prev = key(i);
        walked += 1;
    }
    if pop {
        let mut copied = 0;
        for i in 0..walked {
            match unsafe { bpftime_map_apply(fd, 3, key(i), value(copied), 0, true) } as i32 {
                0 if i != copied => unsafe { copy_nonoverlapping(key(i), key(copied), ks) },
                0 => (),
                rc if rc == -ENOENT => continue,
                error => return error,
            }
            copied += 1;
        }
        b.count = copied;
        return if walked < want { -ENOENT } else { 0 };
    }
    b.count = walked;
    return_if!(walked == 0, end);
    return_if!(b.output.is_null(), -EFAULT);
    unsafe { core::ptr::copy(prev, b.output, ks) };
    end
}
// A raw tracepoint has no perf event fd. Keep the attachment in the
// ordinary link table so close and program teardown both detach it.
const SYS_ENTER: i32 = -1;
const TRACEPOINT_PROG: i32 = 5;
const RAW_TRACEPOINT_PROG: i32 = 17;

// Bound the search by attachments made here, not the shared table capacity.
// Always resolve the live link again, including after fd reuse.
static LAST_ENTRY: AtomicI32 = AtomicI32::new(0);
pub(super) fn entry(fd: i32) -> Option<(i32, i32)> {
    let (prog, target) = handler_fields(fd, 2, |h| (h.ty, h.id))?;
    let matched = match handler_fields(prog, 3, |h| h.ty)? {
        RAW_TRACEPOINT_PROG => target == SYS_ENTER,
        TRACEPOINT_PROG => handler_fields(target, 4, |h| {
            h.ty == 2 && h.value == u64::from(utils::BPF_ENTRY)
        })?,
        _ => false,
    };
    matched.then_some((prog, target))
}
pub(super) fn entries() -> impl Iterator<Item = (i32, i32)> {
    (3..=LAST_ENTRY.load(Acquire)).filter_map(entry)
}
pub(super) fn attach(fd: i32) -> i32 {
    return_if!(fd < 0 || entry(fd).is_none(), fd);
    LAST_ENTRY.fetch_max(fd, Release);
    fd
}

fn enter(cmd: i32, p: Ptr, n: usize, tid: u32) {
    let tls = helper_tls();
    // An active execution already has a tail-call cache on this thread.
    return_if!(tls.is_null() || !unsafe { (*tls).cache }.is_null());
    let enabled = |id| id <= 0 || id == tid as i32 || (tid == 0 && id == identity() as i32);
    for (prog, target) in entries() {
        let raw = target == SYS_ENTER;
        if !raw && !enabled_event_target(target).is_some_and(enabled) {
            continue;
        }
        // A notification worker runs on behalf of the blocked syscall thread.
        let stack = ZERO_STACK.as_ptr() as u64 + 4096;
        let stack = if raw { stack } else { 0 };
        let mut ctx = [stack, BPF as u64, cmd as u64, p as u64, n as u64, 0, 0, 0];
        let len = if raw { 16 } else { size_of_val(&ctx) };
        let saved = unsafe { core::ptr::replace(&raw mut (*tls).caller, tid) };
        let bytes = unsafe { core::slice::from_raw_parts_mut(ctx.as_mut_ptr().cast(), len) };
        let _ = program::execute(prog, Some(bytes), 1);
        unsafe { (*tls).caller = saved };
    }
}
fn link_attach(cmd: i32, l: &mut Link, mirror: bool, host: impl FnOnce() -> i32) -> i32 {
    // BPF_PROG_ATTACH reverses the first two fields of BPF_LINK_CREATE.
    let target = if cmd == ATTACH { l.prog } else { l.target };
    return_if!(mirror && !is_perf_event(target), host());
    if cmd == ATTACH {
        return attach(attach_link(-1, target, l.target, None, 0));
    }
    #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
    if !mirror && l.kind == 28 {
        return_if!(l.flags != 0 || l.target != 0, -EINVAL);
        let rc =
            fd::with_iter_fd(|fd| bpftime_bpf_iter::link(fd, l.prog, l.cookie, l.iter_info_len));
        return_if!(rc != -ENOSYS, rc);
    }
    // The runtime validates both fds and reads the perf cookie.
    attach(unsafe { bpftime_link_create(-1, core::ptr::from_mut(l).cast()) })
}
/// # Safety
/// `p` must satisfy the Linux `bpf(cmd, p, n)` syscall ABI for `n` bytes.
pub(crate) unsafe fn handle(cmd: i32, p: Ptr, n: usize, tid: u32) -> i32 {
    let host = || unsafe { forward(cmd, p, n) };
    return_if!(cmd == TOKEN && tid != 0, -EINVAL);
    return_if!(!active(), host());
    return_if!(cmd == LINK && tid == 0 && fd::pass_through(), host());
    let mirror = kernel();
    (!mirror).then(|| enter(cmd, p, n, tid));
    // A failed feature probe must not leave its errno on the next BPF request.
    bpftime_runtime::sys::raw::errno_slot().set(0);
    return_if!(p.is_null() && n != 0, -EFAULT);
    // Reject or forward without inspecting the caller's memory.
    return_if!(cmd == TOKEN, -EINVAL);
    return_if!(cmd == BTF_LOAD, fd::reserve(3));
    let mirrored = matches!(cmd, CREATE | LOAD | ATTACH | TEST_RUN | LINK);
    return_if!(mirror && !mirrored, host());
    return_if!(cmd == FREEZE, 0);
    let mut storage = [0u64; 32];
    let size = n.min(size_of_val(&storage));

    let out = |offset: usize, v: u32| {
        return_if!(size < offset + 4);
        unsafe { p.add(offset).cast::<u32>().write_unaligned(v) }
    };
    // A short selector must not silently become an unrestricted sweep.
    match cmd {
        #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
        LOAD | LINK | 33 => {
            let dst = storage.as_mut_ptr().cast();
            let bytes = unsafe { core::slice::from_raw_parts_mut(dst, size) };
            let copy = bpftime_perf_event::os::copy;
            return_if!(size != 0 && !copy(getpid(), p as u64, bytes), -EFAULT);
            if cmd == 33 {
                // BPF_ITER_CREATE
                let word = storage[0];
                let rc = bpftime_bpf_iter::create(word as i32, (word >> 32) as u32);
                return if rc == -ENOSYS { host() } else { rc };
            }
        }
        CREATE..=LOAD | ATTACH | TEST_RUN | INFO | RAW_TRACE | POP | LOOKUP_BATCH..=LINK => {
            unsafe { copy_attr(p, size, &mut storage) };
        }
        _ => return host(),
    }
    let arg = storage.as_mut_ptr().cast::<c_void>();
    // The selected layout fits the aligned, zero-filled storage.
    match cmd {
        CREATE => create(unsafe { &mut *arg.cast() }, size),
        LOOKUP..=NEXT_KEY | POP => unsafe { single(cmd, &*arg.cast()) },
        LOOKUP_BATCH..=DELETE_BATCH => {
            let b = unsafe { &mut *arg.cast::<Batch>() };
            let rc = unsafe { batch(cmd, b) };
            out(32, b.count);
            rc
        }
        LOAD => {
            let fd = unsafe { program::load(arg.cast(), p, n, size) };
            // Loading the compiler can change errno on a successful request.
            (fd >= 0).then(|| bpftime_runtime::sys::raw::errno_slot().set(0));
            fd
        }
        INFO => unsafe { info(&*arg.cast()) },
        TEST_RUN => unsafe { program::test(&*arg.cast(), out) }.unwrap_or_else(host),
        RAW_TRACE => {
            let raw = unsafe { &*arg.cast::<RawTrace>() };
            let name = unsafe { optional_cstr(raw.name) };
            return_if!(name != Some(c"sys_enter"), host());
            return_if!(
                handler_fields(raw.prog, 3, |h| h.ty) != Some(RAW_TRACEPOINT_PROG),
                -EINVAL
            );
            let mut link = [raw.prog, SYS_ENTER, 0];
            attach(unsafe { bpftime_link_create(-1, link.as_mut_ptr().cast()) })
        }
        ATTACH | LINK => link_attach(cmd, unsafe { &mut *arg.cast() }, mirror, host),
        _ => host(),
    }
}
