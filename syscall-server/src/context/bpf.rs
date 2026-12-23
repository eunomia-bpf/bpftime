// SPDX-License-Identifier: MIT
//! Linux bpf_attr variants. Short inputs have zero tails. Only output
//! fields are copied back, and unknown commands retain their original size.
use super::*;
use core::mem::size_of_val;
mod program;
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
const ITER_CREATE: i32 = 33;
const TOKEN: i32 = 36;

#[repr(C)]
struct Map {
    ty: i32,
    key: u32,
    value: u32,
    max: u32,
    flags: u32,
    inner: i32,
    node: u32,
    name: [c_char; 16],
    ifindex: u32,
    btf: u32,
    key_type: u32,
    value_type: u32,
    vmlinux: u32,
    extra: u64,
}
#[repr(C)]
#[derive(Default)]
struct MapInfo {
    ty: i32,
    id: i32,
    key: u32,
    value: u32,
    max: u32,
    flags: u32,
    name: [u8; 16],
    ifindex: u32,
    vmlinux: u32,
    netns: [u64; 2],
    btf: u32,
    key_type: u32,
    value_type: u32,
    btf_vmlinux_id: u32,
    extra: u64,
}
#[repr(C)]
struct Query {
    fd: i32,
    size: u32,
    data: Ptr,
}
#[repr(C)]
struct Element {
    fd: i32,
    key: Ptr,
    value: Ptr,
    flags: u64,
}
#[repr(C)]
struct Batch {
    input: Ptr,
    output: Ptr,
    keys: Ptr,
    values: Ptr,
    count: u32,
    fd: i32,
    elem_flags: u64,
    flags: u64,
}
#[repr(C)]
struct Link {
    prog: i32,
    target: i32,
    kind: i32,
    flags: u32,
    cookie: u64, // iter_info for BPF_TRACE_ITER
    iter_info_len: u32,
}

unsafe fn forward(cmd: i32, p: Ptr, n: usize) -> i32 {
    original(BPF, [cmd.into(), p as i64, n as i64, 0, 0, 0]) as i32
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
        let fd = forward(CREATE, core::ptr::from_mut(map).cast(), n);
        return fd::create(fd, |fd| {
            let info = or_return!(query(fd));
            if is_map(info.id) {
                return 0;
            }
            let mut a = attrs!(info);
            a.ty = ty.wrapping_add(if ty == map.ty { 1000 } else { 0 });
            a.kernel_bpf_map_id = info.id as u32;
            let rc = bpftime_maps_create(info.id, info.name.as_ptr().cast(), a);
            if rc < 0 {
                return rc;
            }
            fd
        });
    }
    if map.ty == 0 {
        return -EINVAL;
    }
    let mut a = attrs!(map);
    a.map_extra = map.extra;
    // Raise the lower bound on each occupied slot instead of accumulating
    // descriptors in a temporary vector.
    let mut min = 3;
    loop {
        let fd = fd::reserve(min);
        let rc = fd::create(fd, |fd| bpftime_maps_create(fd, map.name.as_ptr(), a));
        if rc != -EEXIST || fd < 0 {
            return rc;
        }
        min = fd + 1;
    }
}
unsafe fn info(q: &Query) -> i32 {
    if is_map(q.fd) {
        let (a, name) = or_return!(fd::info(q.fd));
        if q.data.is_null() {
            return -EFAULT;
        }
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
        if !name.is_null() {
            let name = CStr::from_ptr(name).to_bytes();
            let len = name.len().min(out.name.len() - 1);
            out.name[..len].copy_from_slice(&name[..len]);
        }
        let len = size_of::<MapInfo>().min(q.size as usize);
        copy_nonoverlapping((&raw const out).cast(), q.data, len);
    } else if is_program(q.fd) && q.size >= 8 {
        if q.data.is_null() {
            return -EFAULT;
        }
        q.data.cast::<i32>().add(1).write_unaligned(q.fd)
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
        LOOKUP => map_lookup_copy(
            fd,
            key.cast(),
            value.cast(),
            bpftime_map_value_size_from_syscall(fd) as usize,
        ),
        UPDATE => fd::change(fd, key, Some(value), a.flags),
        DELETE => fd::change(fd, key, None, 0),
        NEXT_KEY => bpftime_map_apply(fd, 4, key.cast(), value.cast(), 0, true) as i32,
        _ => bpftime_map_apply(fd, 3, key.cast(), value.cast(), 0, true) as i32,
    }
}
unsafe fn batch(cmd: i32, b: &mut Batch) -> i32 {
    let fd = b.fd;
    let ks = or_return!(fd::info(fd)).0.key_size as usize;
    let vs = bpftime_map_value_size_from_syscall(fd) as usize;
    let want = b.count;
    if want > 0 && (b.keys.is_null() || (cmd != DELETE_BATCH && b.values.is_null())) {
        return -EFAULT;
    }
    if (matches!(cmd, LOOKUP_BATCH | DELETE_BATCH) && b.elem_flags != 0)
        || (cmd == POP_BATCH && b.flags != 0)
    {
        return -EINVAL;
    }
    let key = |i: u32| b.keys.wrapping_add(i as usize * ks);
    let value = |i: u32| b.values.wrapping_add(i as usize * vs);
    let next = |prev: Ptr, i| bpftime_map_apply(fd, 4, prev.cast(), key(i).cast(), 0, true) as i32;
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
            let rc = bpftime_map_apply(fd, 3, key(i).cast(), value(b.count).cast(), 0, true) as i32;
            if rc == -ENOENT {
                continue;
            }
            if rc != 0 {
                b.count = 0;
                return rc;
            }
            if i != b.count {
                copy_nonoverlapping(key(i), key(b.count), ks)
            }
            b.count += 1;
        }
        return if walked < want { -ENOENT } else { 0 };
    }
    let mut prev = b.input;
    let mut end = 0;
    for i in 0..want {
        let k = key(i);
        let rc = match cmd {
            UPDATE_BATCH => fd::change(fd, k, Some(value(i)), b.elem_flags),
            DELETE_BATCH => fd::change(fd, k, None, 0),
            _ => {
                let mut retries = 3;
                loop {
                    let rc = next(prev, i);
                    if rc != 0 {
                        break rc;
                    }
                    match map_lookup_copy(fd, k.cast(), value(i).cast(), vs) {
                        rc if rc == -ENOENT && retries > 0 => retries -= 1,
                        rc if rc == -ENOENT => break -4,
                        rc if rc < 0 => {
                            b.count = 0;
                            return rc;
                        }
                        rc => break rc,
                    }
                }
            }
        };
        if rc != 0 {
            end = rc;
            break;
        }
        prev = k;
        b.count += 1;
    }
    if cmd == LOOKUP_BATCH && b.count != 0 {
        if b.output.is_null() {
            return -EFAULT;
        }
        core::ptr::copy(prev, b.output, ks);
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
// Copy only the fields needed for dispatch. No handler borrow escapes the lookup.
fn fields<T>(fd: i32, kind: i32, read: impl FnOnce(&Handler) -> T) -> Option<T> {
    unsafe { bpftime_handler(fd, kind).as_ref() }.map(read)
}
#[forbid(unsafe_code)]
pub(super) fn entry(fd: i32) -> Option<(i32, i32)> {
    let (prog, target) = fields(fd, 2, |h| (h.ty, h.id))?;
    let matched = match fields(prog, 3, |h| h.ty)? {
        RAW_TRACEPOINT_PROG => target == SYS_ENTER,
        TRACEPOINT_PROG => fields(target, 4, |h| {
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

fn regs() -> u64 {
    let task = current_task();
    let offset = unsafe { AtomicU64::from_ptr(&raw mut (*bpftime_config()).task_offsets) }
        .load(Acquire) as u16;
    let mut stack = 0u64;
    let dst = &raw mut stack as usize;
    if task == 0 || unsafe { probe(dst, 8, task as usize + offset as usize) } != 0 || stack == 0 {
        return 0;
    }
    stack.wrapping_add(4096)
}
unsafe fn enter(cmd: i32, p: Ptr, n: usize, tid: u32) {
    let tls = helper_tls();
    // An active execution already has a tail-call cache on this thread.
    if !(*tls).cache.is_null() {
        return;
    }
    for (prog, target) in entries() {
        let raw = target == SYS_ENTER;
        if !raw {
            let event = bpftime_handler(target, 4);
            if event.is_null()
                || !AtomicBool::from_ptr((&raw const (*event).enabled).cast_mut()).load(Acquire)
            {
                continue;
            }
            let caller = if tid == 0 { identity() as u32 } else { tid };
            if (*event).id > 0 && (*event).id != caller as i32 {
                continue;
            }
        }
        // A notification worker runs on behalf of the blocked syscall thread.
        let saved = ((*tls).local, (*tls).host);
        if tid != 0 {
            let id = (getpid() as u64) << 32 | tid as u64;
            ((*tls).local, (*tls).host) = (id, id);
        }
        let mut ctx = [0, BPF as u64, cmd as u64, p as u64, n as u64, 0, 0, 0];
        let data = if raw {
            ctx[0] = regs();
            &mut ctx[..2]
        } else {
            &mut ctx[..]
        };
        let _ = program::execute(prog, data.as_mut_ptr().cast(), size_of_val(data), 1);
        ((*tls).local, (*tls).host) = saved;
    }
}
pub(crate) unsafe fn handle(cmd: i32, p: Ptr, n: usize, tid: u32) -> i32 {
    let host = || forward(cmd, p, n);
    if !active() {
        return host();
    }
    if !kernel() {
        enter(cmd, p, n, tid);
    }
    // A failed feature probe must not leave its errno on the next BPF request.
    *__errno_location() = 0;
    if p.is_null() && n != 0 {
        return -EFAULT;
    }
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
            let bytes = core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), len);
            if !bpftime_perf_event::os::copy(getpid(), p as u64, bytes) {
                return -EFAULT;
            }
            len
        }
        _ => copy_attr(p, n, &mut storage),
    };
    let arg = storage.as_mut_ptr().cast::<c_void>();
    let out = |offset: usize, v: u32| {
        if size >= offset + 4 {
            p.add(offset).cast::<u32>().write_unaligned(v)
        }
    };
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
            let fd = program::load(arg, p, n, size);
            if fd >= 0 {
                // Loading the compiler can change errno on a successful request.
                *__errno_location() = 0;
            }
            fd
        }
        INFO => info(&*arg.cast()),
        TEST_RUN => program::test(arg, out).unwrap_or_else(host),
        RAW_TRACE => {
            let name = storage[0] as Name;
            if name.is_null() || CStr::from_ptr(name) != c"sys_enter" {
                return host();
            }
            let [a, b, c, d, ..] = storage[1].to_ne_bytes();
            let prog = i32::from_ne_bytes([a, b, c, d]);
            if fields(prog, 3, |h| h.ty) != Some(RAW_TRACEPOINT_PROG) {
                return -EINVAL;
            }
            let mut link = [prog, SYS_ENTER, 0];
            attach(|fd| bpftime_link_create(fd, link.as_mut_ptr().cast()))
        }
        #[cfg(all(
            feature = "bpftime_kernel_user_map",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        ITER_CREATE => {
            let rc = bpftime_bpf_iter::create(storage[0] as i32, (storage[0] >> 32) as u32);
            if rc == -ENOSYS {
                host()
            } else {
                rc
            }
        }
        ATTACH | LINK => {
            let l = &*arg.cast::<Link>();
            let (prog, target) = match cmd {
                ATTACH => (l.target, l.prog),
                _ => (l.prog, l.target),
            };
            if kernel() && !is_perf_event(target) {
                return host();
            }
            #[cfg(all(
                feature = "bpftime_kernel_user_map",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if !kernel() && cmd == LINK && l.kind == 28 {
                if l.flags != 0 || l.target != 0 {
                    return -EINVAL;
                }
                let rc =
                    fd::with_fd(|fd| bpftime_bpf_iter::link(fd, prog, l.cookie, l.iter_info_len));
                if rc != -ENOSYS {
                    return rc;
                }
            }
            attach(|fd| {
                if cmd == ATTACH {
                    return attach_link(fd, target, prog, None, 0);
                }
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
