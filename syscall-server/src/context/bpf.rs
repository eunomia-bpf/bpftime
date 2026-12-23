// SPDX-License-Identifier: MIT
//! Linux bpf_attr variants. Short inputs have zero tails. Only output
//! fields are copied back, and unknown commands retain their original size.
use super::*;
use core::mem::size_of_val;
const CREATE: i32 = 0;
const LOOKUP: i32 = 1;
const UPDATE: i32 = 2;
const DELETE: i32 = 3;
const NEXT_KEY: i32 = 4;
const LOAD: i32 = 5;
const ATTACH: i32 = 8;
const TEST_RUN: i32 = 10;
const INFO: i32 = 15;
const RAW_TRACE: i32 = 17;
const BTF_LOAD: i32 = 18;
const POP: i32 = 21;
const FREEZE: i32 = 22;
const LOOKUP_BATCH: i32 = 24;
const POP_BATCH: i32 = 25;
const UPDATE_BATCH: i32 = 26;
const DELETE_BATCH: i32 = 27;
const LINK: i32 = 28;
#[cfg(all(
    feature = "bpftime_kernel_user_map",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const ITER_CREATE: i32 = 33;
const TOKEN: i32 = 36;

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
    let mut q = Query {
        fd,
        size: size_of::<MapInfo>() as u32,
        data: (&raw mut info).cast(),
    };
    let rc = unsafe { forward(INFO, (&raw mut q).cast(), size_of::<Query>()) };
    (rc >= 0).then_some(info).ok_or(rc)
}
unsafe fn create(map: &mut Map, n: usize) -> i32 {
    // bpf_map_info and the create attribute carry the same fields at
    // different offsets. Keep the runtime conversion in one place.
    macro_rules! attrs {
        ($m:ident) => {
            MapAttr {
                ty: $m.ty,
                key_size: $m.key,
                value_size: $m.value,
                max_ents: $m.max,
                flags: $m.flags.into(),
                ifindex: $m.ifindex,
                btf_id: $m.btf,
                btf_key_type_id: $m.key_type,
                btf_value_type_id: $m.value_type,
                btf_vmlinux_value_type_id: $m.vmlinux,
                ..MapAttr::default()
            }
        };
    }
    let ty = map.ty;
    if kernel() {
        if map.ty == GPU_KERNEL_SHARED_ARRAY_MAP {
            map.ty = ARRAY_MAP;
        }
        let fd = unsafe { forward(CREATE, core::ptr::from_mut(map).cast(), n) };
        return fd::create(fd, |fd| {
            let info = or_return!(query(fd));
            return_if!(is_map(info.id), fd);
            let mut a = attrs!(info);
            a.ty = ty.wrapping_add(if ty == map.ty { 1000 } else { 0 });
            a.kernel_bpf_map_id = info.id as u32;
            let rc = unsafe { bpftime_maps_create(info.id, info.name.as_ptr().cast(), a) };
            return_if!(rc < 0, rc);
            fd
        });
    }
    return_if!(map.ty == 0, -EINVAL);
    let mut a = attrs!(map);
    a.map_extra = map.extra;
    fd::create_available(
        3,
        |min| fd::reserve(min as i32),
        |fd| unsafe { bpftime_maps_create(fd, map.name.as_ptr(), a) },
    )
}
unsafe fn info(q: &Query) -> i32 {
    if is_map(q.fd) {
        let (a, name) = or_return!(map_info(q.fd));
        return_if!(q.data.is_null(), -EFAULT);
        let mut out = MapInfo {
            ty: a.ty,
            id: q.fd,
            key: a.key_size,
            value: a.value_size,
            max: a.max_ents,
            flags: a.flags as u32,
            ifindex: a.ifindex,
            vmlinux: a.btf_vmlinux_value_type_id,
            btf: a.btf_id,
            key_type: a.btf_key_type_id,
            value_type: a.btf_value_type_id,
            extra: a.map_extra,
            ..MapInfo::default()
        };
        for (dst, src) in out.name.iter_mut().take(15).zip(name) {
            *dst = src.to_ne_bytes()[0];
        }
        let len = size_of::<MapInfo>().min(q.size as usize);
        unsafe { copy_nonoverlapping((&raw const out).cast(), q.data, len) };
    } else if is_program(q.fd) && q.size >= 8 {
        return_if!(q.data.is_null(), -EFAULT);
        unsafe { q.data.cast::<i32>().add(1).write_unaligned(q.fd) }
    }
    0
}
unsafe fn single(cmd: i32, a: &Element) -> i32 {
    let fd = a.fd;
    let (key, value) = (a.key, a.value);
    if matches!(cmd, LOOKUP | NEXT_KEY | POP) {
        perf::poll(true)
    }
    match cmd {
        LOOKUP => {
            let len = or_return!(map_value_size(fd)) as usize;
            unsafe { map_lookup_copy(fd, key, value, len) }
        }
        UPDATE => unsafe { fd::change(fd, key, Some(value), a.flags) },
        DELETE => unsafe { fd::change(fd, key, None, 0) },
        _ => {
            let op = if cmd == NEXT_KEY { 4 } else { 3 };
            (unsafe { bpftime_map_apply(fd, op, key, value, 0, true) }) as i32
        }
    }
}
unsafe fn batch(cmd: i32, b: &mut Batch) -> i32 {
    let fd = b.fd;
    let ks = or_return!(map_info(fd)).0.key_size as usize;
    let vs = or_return!(map_value_size(fd)) as usize;
    let want = b.count;
    let missing = b.keys.is_null() || (cmd != DELETE_BATCH && b.values.is_null());
    return_if!(want > 0 && missing, -EFAULT);
    if (matches!(cmd, LOOKUP_BATCH | DELETE_BATCH) && b.elem_flags != 0)
        || (cmd == POP_BATCH && b.flags != 0)
    {
        return -EINVAL;
    }
    let key = |i: u32| b.keys.wrapping_add(i as usize * ks);
    let value = |i: u32| b.values.wrapping_add(i as usize * vs);
    let next = |prev, i| unsafe { bpftime_map_apply(fd, 4, prev, key(i), 0, true) } as i32;
    b.count = 0;
    if cmd == POP_BATCH {
        // Snapshot keys first. Deletion invalidates the iteration cursor.
        let mut prev = null_mut();
        let mut walked = 0;
        while walked < want && next(prev, walked) == 0 {
            prev = key(walked);
            walked += 1;
        }
        for i in 0..walked {
            let rc = unsafe { bpftime_map_apply(fd, 3, key(i), value(b.count), 0, true) } as i32;
            if rc == -ENOENT {
                continue;
            }
            if rc != 0 {
                b.count = 0;
                return rc;
            }
            if i != b.count {
                unsafe { copy_nonoverlapping(key(i), key(b.count), ks) }
            }
            b.count += 1;
        }
        return if walked < want { -ENOENT } else { 0 };
    }
    if cmd != LOOKUP_BATCH {
        for i in 0..want {
            let v = (cmd == UPDATE_BATCH).then(|| value(i));
            let rc = unsafe { fd::change(fd, key(i), v, b.elem_flags) };
            return_if!(rc != 0, rc);
            b.count += 1;
        }
        return 0;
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
    if fd >= 0 {
        if entry(fd).is_some() {
            LAST_ENTRY.fetch_max(fd, Release);
        }
        notify_local_agent();
    }
    fd
}

unsafe fn enter(cmd: i32, p: Ptr, n: usize, tid: u32) {
    let tls = helper_tls();
    // An active execution already has a tail-call cache on this thread.
    return_if!(tls.is_null() || !unsafe { (*tls).cache }.is_null());
    for (prog, target) in entries() {
        let raw = target == SYS_ENTER;
        if !raw {
            let Some(id) = enabled_event_target(target) else {
                continue;
            };
            let caller = if tid == 0 {
                (unsafe { identity() }) as u32
            } else {
                tid
            };
            if id > 0 && id != caller as i32 {
                continue;
            }
        }
        // A notification worker runs on behalf of the blocked syscall thread.
        let saved = unsafe { (*tls).caller };
        unsafe { (*tls).caller = tid };
        let mut ctx = [0, BPF as u64, cmd as u64, p as u64, n as u64, 0, 0, 0];
        let data = if raw {
            ctx[0] = ZERO_STACK.as_ptr() as u64 + 4096;
            &mut ctx[..2]
        } else {
            &mut ctx[..]
        };
        let _ = unsafe { program::execute(prog, data.as_mut_ptr().cast(), size_of_val(data), 1) };
        unsafe { (*tls).caller = saved };
    }
}
pub(crate) unsafe fn handle(cmd: i32, p: Ptr, n: usize, tid: u32) -> i32 {
    let host = || unsafe { forward(cmd, p, n) };
    return_if!(
        !active() || (cmd == LINK && tid == 0 && fd::pass_through()),
        host()
    );
    if !kernel() {
        unsafe { enter(cmd, p, n, tid) };
    }
    // A failed feature probe must not leave its errno on the next BPF request.
    unsafe { *__errno_location() = 0 };
    return_if!(p.is_null() && n != 0, -EFAULT);
    // Forward unknown commands without reading any caller memory.
    match cmd {
        TOKEN => return -EINVAL,
        BTF_LOAD => return fd::reserve(3),
        CREATE | LOAD | ATTACH | TEST_RUN | LINK => {}
        _ if kernel() => return host(),
        FREEZE => return 0,
        #[cfg(all(
            feature = "bpftime_kernel_user_map",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        ITER_CREATE => {}
        LOOKUP..=NEXT_KEY | INFO | RAW_TRACE | POP | LOOKUP_BATCH..=DELETE_BATCH => {}
        _ => return host(),
    }
    let mut storage = [0u64; 32];
    let size = match cmd {
        #[cfg(all(
            feature = "bpftime_kernel_user_map",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        LOAD | LINK | ITER_CREATE if n != 0 => {
            // A short copy must not turn a partial selector into an unrestricted sweep.
            let len = n.min(size_of_val(&storage));
            let bytes =
                unsafe { core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), len) };
            let copied = bpftime_perf_event::os::copy(getpid(), p as u64, bytes);
            return_if!(!copied, -EFAULT);
            len
        }
        _ => unsafe { copy_attr(p, n, &mut storage) },
    };
    let arg = storage.as_mut_ptr().cast::<c_void>();
    let out = |offset: usize, v: u32| {
        if size >= offset + 4 {
            unsafe { p.add(offset).cast::<u32>().write_unaligned(v) }
        }
    };
    match cmd {
        CREATE => unsafe { create(&mut *arg.cast(), size) },
        LOOKUP..=NEXT_KEY | POP => unsafe { single(cmd, &*arg.cast()) },
        LOOKUP_BATCH..=DELETE_BATCH => {
            let b = unsafe { &mut *arg.cast::<Batch>() };
            let rc = unsafe { batch(cmd, b) };
            out(32, b.count);
            rc
        }
        LOAD => {
            let fd = unsafe { program::load(&mut *arg.cast(), p, n, size) };
            if fd >= 0 {
                // Loading the compiler can change errno on a successful request.
                unsafe { *__errno_location() = 0 };
            }
            fd
        }
        INFO => unsafe { info(&*arg.cast()) },
        TEST_RUN => unsafe { program::test(&*arg.cast(), out) }.unwrap_or_else(host),
        RAW_TRACE => {
            let name = unsafe { optional_cstr(storage[0] as Name) };
            return_if!(name != Some(c"sys_enter"), host());
            let [a, b, c, d, ..] = storage[1].to_ne_bytes();
            let prog = i32::from_ne_bytes([a, b, c, d]);
            let ty = handler_fields(prog, 3, |h| h.ty);
            return_if!(ty != Some(RAW_TRACEPOINT_PROG), -EINVAL);
            let mut link = [prog, SYS_ENTER, 0];
            attach(|fd| unsafe { bpftime_link_create(fd, link.as_mut_ptr().cast()) })
        }
        #[cfg(all(
            feature = "bpftime_kernel_user_map",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        ITER_CREATE => {
            let rc =
                unsafe { bpftime_bpf_iter::create(storage[0] as i32, (storage[0] >> 32) as u32) };
            return_if!(rc == -ENOSYS, host());
            rc
        }
        ATTACH | LINK => {
            let l = unsafe { &*arg.cast::<Link>() };
            let (prog, target) = match cmd {
                ATTACH => (l.target, l.prog),
                _ => (l.prog, l.target),
            };
            return_if!(kernel() && !is_perf_event(target), host());
            #[cfg(all(
                feature = "bpftime_kernel_user_map",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if !kernel() && cmd == LINK && l.kind == 28 && bpftime_bpf_iter::is_program(prog) {
                return_if!(l.flags != 0 || l.target != 0, -EINVAL);
                // Each iterator link needs a distinct inode across descriptor copies.
                let name = c"iter/task".as_ptr() as i64;
                let link = unsafe { raw(fd::MEMFD, name, 1, 0, 0, 0, 0) } as i32;
                return fd::create(fd::relocate(link, 3, true), |fd| {
                    return_if!(fd as usize >= bpftime_capacity(), -ENOSPC);
                    bpftime_bpf_iter::link(fd, prog, l.cookie, l.iter_info_len)
                });
            }
            attach(|fd| {
                return_if!(cmd == ATTACH, attach_link(fd, target, prog, None, 0));
                let rc = unsafe { bpftime_link_create(fd, arg) };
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
