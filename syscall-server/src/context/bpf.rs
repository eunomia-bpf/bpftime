// SPDX-License-Identifier: MIT
//! Linux bpf_attr variants. Short inputs have zero tails. Only output
//! fields are copied back, and unknown commands retain their original size.
use super::*;
use core::{ffi::c_char, mem::size_of_val};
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
        name: [c_char; 16], ifindex: u32, btf: u32, key_type: u32, value_type: u32,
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

unsafe fn forward(cmd: i32, p: Ptr, n: usize) -> i32 {
    (unsafe { original(BPF, [cmd.into(), p as i64, n as i64, 0, 0, 0]) }) as i32
}
fn query(fd: i32) -> Result<MapInfo, i32> {
    let mut info = MapInfo::default();
    let size = size_of::<MapInfo>() as u32;
    let data = (&raw mut info).cast();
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
unsafe fn create(map: &mut Map, n: usize) -> i32 {
    let ty = map.ty;
    if kernel() {
        if map.ty == GPU_KERNEL_SHARED_ARRAY_MAP {
            map.ty = ARRAY_MAP;
        }
        let fd = unsafe { forward(CREATE, core::ptr::from_mut(map).cast(), n) };
        return fd::create(fd, |fd| {
            let info = or_return!(query(fd));
            return_if!(is_map(info.id), fd);
            map_fields!(info, a, from);
            a.ty = ty.wrapping_add(if ty == map.ty { 1000 } else { 0 });
            a.kernel_bpf_map_id = info.id as u32;
            let rc = unsafe { bpftime_maps_create(info.id, info.name.as_ptr().cast(), a) };
            return_if!(rc < 0, rc);
            fd
        });
    }
    return_if!(map.ty == 0, -EINVAL);
    map_fields!(map, a, from);
    a.map_extra = map.extra;
    let make = |fd| unsafe { bpftime_maps_create(fd, map.name.as_ptr(), a) };
    fd::create_available(3, |min| fd::reserve(min as i32), make)
}
unsafe fn info(q: &Query) -> i32 {
    if is_map(q.fd) {
        let (a, name) = or_return!(map_info(q.fd));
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
unsafe fn single(cmd: i32, a: &Element) -> i32 {
    let (fd, key, value) = (a.fd, a.key, a.value);
    // The selected command determines which buffers are readable or writable.
    unsafe {
        match cmd {
            UPDATE => return fd::change(fd, key, Some(value), a.flags),
            DELETE => return fd::change(fd, key, None, 0),
            _ => perf::poll(true),
        }
        if cmd == LOOKUP {
            return map_lookup_copy(fd, key, value, or_return!(map_value_size(fd)) as usize);
        }
        let op = if cmd == NEXT_KEY { 4 } else { 3 };
        bpftime_map_apply(fd, op, key, value, 0, true) as i32
    }
}
unsafe fn batch(cmd: i32, b: &mut Batch) -> i32 {
    let fd = b.fd;
    let ks = or_return!(map_info(fd)).0.key_size as usize;
    let vs = or_return!(map_value_size(fd)) as usize;
    let want = b.count;
    let missing = b.keys.is_null() || (cmd != DELETE_BATCH && b.values.is_null());
    return_if!(want > 0 && missing, -EFAULT);
    let plain = matches!(cmd, LOOKUP_BATCH | DELETE_BATCH);
    return_if!(plain && b.elem_flags != 0, -EINVAL);
    return_if!(cmd == POP_BATCH && b.flags != 0, -EINVAL);
    let key = |i: u32| b.keys.wrapping_add(i as usize * ks);
    let value = |i: u32| b.values.wrapping_add(i as usize * vs);
    let next = |prev, i| unsafe { bpftime_map_apply(fd, 4, prev, key(i), 0, true) } as i32;
    b.count = 0;
    if matches!(cmd, UPDATE_BATCH | DELETE_BATCH) {
        for i in 0..want {
            let v = (cmd == UPDATE_BATCH).then(|| value(i));
            let rc = unsafe { fd::change(fd, key(i), v, b.elem_flags) };
            return_if!(rc != 0, rc);
            b.count += 1;
        }
        return 0;
    }
    if cmd == POP_BATCH {
        // Snapshot keys first. Deletion invalidates the iteration cursor.
        let (mut prev, mut walked) = (null_mut(), 0);
        while walked < want && next(prev, walked) == 0 {
            prev = key(walked);
            walked += 1;
        }
        for i in 0..walked {
            let rc = unsafe { bpftime_map_apply(fd, 3, key(i), value(b.count), 0, true) } as i32;
            match rc {
                0 if i != b.count => unsafe { copy_nonoverlapping(key(i), key(b.count), ks) },
                0 => (),
                rc if rc == -ENOENT => continue,
                _ => {
                    b.count = 0;
                    return rc;
                }
            }
            b.count += 1;
        }
        return if walked < want { -ENOENT } else { 0 };
    }
    let mut prev = b.input;
    let mut end = 0;
    'page: for i in 0..want {
        for attempt in 0..4 {
            end = next(prev, i);
            if end != 0 {
                break 'page;
            }
            end = unsafe { map_lookup_copy(fd, key(i), value(i), vs) };
            match end {
                0 => break,
                rc if rc == -ENOENT && attempt < 3 => continue,
                rc if rc == -ENOENT => end = -4,
                rc if rc < 0 => b.count = 0,
                _ => {}
            }
            break 'page;
        }
        prev = key(i);
        b.count += 1;
    }
    if b.count != 0 {
        return_if!(b.output.is_null(), -EFAULT);
        unsafe { core::ptr::copy(prev, b.output, ks) };
    }
    end
}
// A raw tracepoint has no perf event fd. Keep the attachment in the
// ordinary link table so close and program teardown both detach it.
const SYS_ENTER: i32 = -1;
const TRACEPOINT_PROG: i32 = 5;
const RAW_TRACEPOINT_PROG: i32 = 17;

// Bound the search by attachments made here, not the shared table capacity.
// Always resolve the live link again, including after fd reuse.
static LAST_ENTRY: AtomicI32 = AtomicI32::new(-1);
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
pub(super) fn attach(make: impl FnOnce(i32) -> i32) -> i32 {
    let fd = fd::with_fd(make);
    if fd >= 0 && entry(fd).is_some() {
        LAST_ENTRY.fetch_max(fd, Release);
    }
    fd
}

fn enter(cmd: i32, p: Ptr, n: usize, tid: u32) {
    let tls = helper_tls();
    // An active execution already has a tail-call cache on this thread.
    return_if!(tls.is_null() || !unsafe { (*tls).cache }.is_null());
    for (prog, target) in entries() {
        let raw = target == SYS_ENTER;
        let enabled = |id| {
            let caller = match tid {
                0 => unsafe { identity() as i32 },
                _ => tid as i32,
            };
            id <= 0 || id == caller
        };
        if !raw && !enabled_event_target(target).is_some_and(enabled) {
            continue;
        }
        // A notification worker runs on behalf of the blocked syscall thread.
        let stack = ZERO_STACK.as_ptr() as u64 + 4096;
        let stack = if raw { stack } else { 0 };
        let mut ctx = [stack, BPF as u64, cmd as u64, p as u64, n as u64, 0, 0, 0];
        let len = if raw { 16 } else { size_of_val(&ctx) };
        unsafe {
            let saved = core::ptr::replace(&raw mut (*tls).caller, tid);
            let _ = program::execute(prog, ctx.as_mut_ptr().cast(), len, 1);
            (*tls).caller = saved;
        }
    }
}
pub(crate) unsafe fn handle(cmd: i32, p: Ptr, n: usize, tid: u32) -> i32 {
    let host = || unsafe { forward(cmd, p, n) };
    return_if!(!active(), host());
    return_if!(cmd == LINK && tid == 0 && fd::pass_through(), host());
    let mirror = kernel();
    if !mirror {
        enter(cmd, p, n, tid)
    }
    // A failed feature probe must not leave its errno on the next BPF request.
    unsafe { *__errno_location() = 0 };
    return_if!(p.is_null() && n != 0, -EFAULT);
    // Reject or forward without inspecting the caller's memory.
    return_if!(cmd == TOKEN, -EINVAL);
    return_if!(cmd == BTF_LOAD, fd::reserve(3));
    let local_only = !matches!(cmd, CREATE | LOAD | ATTACH | TEST_RUN | LINK);
    return_if!(mirror && local_only, host());
    return_if!(cmd == FREEZE, 0);
    let mut storage = [0u64; 32];
    let size = n.min(size_of_val(&storage));

    let out = |offset: usize, v: u32| {
        if size >= offset + 4 {
            unsafe { p.add(offset).cast::<u32>().write_unaligned(v) }
        }
    };
    // A short selector must not silently become an unrestricted sweep.
    match cmd {
        #[cfg(all(
            feature = "bpftime_kernel_user_map",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        LOAD | LINK | 33 => {
            let dst = storage.as_mut_ptr().cast();
            let bytes = unsafe { core::slice::from_raw_parts_mut(dst, size) };
            let copy = bpftime_perf_event::os::copy;
            return_if!(size != 0 && !copy(getpid(), p as u64, bytes), -EFAULT);
            if cmd == 33 {
                // BPF_ITER_CREATE
                let word = storage[0];
                let rc = unsafe { bpftime_bpf_iter::create(word as i32, (word >> 32) as u32) };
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
    unsafe {
        match cmd {
            CREATE => create(&mut *arg.cast(), size),
            LOOKUP..=NEXT_KEY | POP => single(cmd, &*arg.cast()),
            LOOKUP_BATCH..=DELETE_BATCH => {
                let b = &mut *arg.cast::<Batch>();
                let rc = batch(cmd, b);
                out(32, b.count);
                rc
            }
            LOAD => {
                let fd = program::load(&mut *arg.cast(), p, n, size);
                if fd >= 0 {
                    // Loading the compiler can change errno on a successful request.
                    *__errno_location() = 0;
                }
                fd
            }
            INFO => info(&*arg.cast()),
            TEST_RUN => program::test(&*arg.cast(), out).unwrap_or_else(host),
            RAW_TRACE => {
                let raw = &*arg.cast::<RawTrace>();
                return_if!(optional_cstr(raw.name) != Some(c"sys_enter"), host());
                let prog = raw.prog;
                let ty = handler_fields(prog, 3, |h| h.ty);
                return_if!(ty != Some(RAW_TRACEPOINT_PROG), -EINVAL);
                let mut link = [prog, SYS_ENTER, 0];
                attach(|fd| bpftime_link_create(fd, link.as_mut_ptr().cast()))
            }
            ATTACH | LINK => {
                let l = &*arg.cast::<Link>();
                let (prog, target) = match cmd {
                    ATTACH => (l.target, l.prog),
                    _ => (l.prog, l.target),
                };
                return_if!(mirror && !is_perf_event(target), host());
                if cmd == ATTACH {
                    return attach(|fd| attach_link(fd, target, prog, None, 0));
                }
                #[cfg(all(
                    feature = "bpftime_kernel_user_map",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                if !mirror && l.kind == 28 {
                    return_if!(l.flags != 0 || l.target != 0, -EINVAL);
                    let rc = fd::with_fd(|fd| {
                        bpftime_bpf_iter::link(fd, prog, l.cookie, l.iter_info_len)
                    });
                    return_if!(rc != -ENOSYS, rc);
                }
                attach(|fd| {
                    let rc = bpftime_link_create(fd, arg);
                    if rc < 0 && l.kind == 41 && is_program(prog) && is_perf_event(target) {
                        attach_link(fd, target, prog, Some(l.cookie), 0)
                    } else {
                        rc
                    }
                })
            }
            _ => host(),
        }
    }
}
