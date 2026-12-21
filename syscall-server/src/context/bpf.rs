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
struct MapInfo {
    ty: i32,
    id: i32,
    key: u32,
    value: u32,
    max: u32,
    flags: u32,
    name: [c_char; 16],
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
    cookie: u64,
}

unsafe fn forward(cmd: i32, p: Ptr, n: usize) -> i32 {
    original(BPF, [cmd.into(), p as i64, n as i64, 0, 0, 0]) as i32
}
unsafe fn query(fd: i32) -> Result<MapInfo, i32> {
    let mut info: MapInfo = zeroed();
    let mut q = Query {
        fd,
        size: size_of::<MapInfo>() as u32,
        data: (&raw mut info).cast(),
    };
    let rc = forward(INFO, (&raw mut q).cast(), size_of::<Query>());
    if rc < 0 {
        Err(rc)
    } else {
        Ok(info)
    }
}
unsafe fn create(map: &mut Map, n: usize) -> i32 {
    let mut a: MapAttr = zeroed();
    a.ty = map.ty;
    if kernel() {
        map.ty = bpftime_translate_shared_map_type_to_kernel_map_type(map.ty);
        let fd = forward(CREATE, (map as *mut Map).cast(), n);
        if fd < 0 {
            return fd;
        }
        return fd::create(fd, |fd| {
            let info = match query(fd) {
                Ok(q) => q,
                Err(e) => return e,
            };
            if bpftime_is_map_fd(info.id) != 0 {
                return 0;
            }
            if a.ty == map.ty {
                a.ty = a.ty.wrapping_add(1000)
            }
            a.kernel_bpf_map_id = info.id as u32;
            a.key_size = info.key;
            a.value_size = info.value;
            a.max_ents = info.max;
            a.flags = info.flags.into();
            a.ifindex = info.ifindex;
            a.btf_id = info.btf;
            a.btf_key_type_id = info.key_type;
            a.btf_value_type_id = info.value_type;
            a.btf_vmlinux_value_type_id = info.vmlinux;
            let rc = bpftime_maps_create(info.id, info.name.as_ptr(), a);
            if rc < 0 {
                rc
            } else {
                fd
            }
        });
    }
    if map.ty == 0 {
        return -EINVAL;
    }
    a.key_size = map.key;
    a.value_size = map.value;
    a.max_ents = map.max;
    a.flags = map.flags.into();
    a.ifindex = map.ifindex;
    a.btf_id = map.btf;
    a.btf_key_type_id = map.key_type;
    a.btf_value_type_id = map.value_type;
    a.btf_vmlinux_value_type_id = map.vmlinux;
    a.map_extra = map.extra;
    // Raise the lower bound on each occupied slot instead of accumulating
    // descriptors in a temporary vector.
    let mut min = 3;
    loop {
        let fd = fd::reserve(min);
        if fd < 0 {
            return fd;
        }
        let rc = bpftime_maps_create(fd, map.name.as_ptr(), a);
        if rc >= 0 {
            return rc;
        }
        close::call(fd);
        if rc != -EEXIST {
            return rc;
        }
        min = fd + 1;
    }
}
unsafe fn info(q: &Query) -> i32 {
    if bpftime_is_map_fd(q.fd) != 0 {
        let (a, name) = match fd::info(q.fd) {
            Ok(x) => x,
            Err(e) => return e,
        };
        if q.data.is_null() {
            return -EFAULT;
        }
        let mut out: MapInfo = zeroed();
        out.ty = a.ty;
        out.id = q.fd;
        out.key = a.key_size;
        out.value = a.value_size;
        out.max = a.max_ents;
        out.flags = a.flags as u32;
        out.ifindex = a.ifindex;
        out.vmlinux = a.btf_vmlinux_value_type_id;
        out.btf = a.btf_id;
        out.key_type = a.btf_key_type_id;
        out.value_type = a.btf_value_type_id;
        out.extra = a.map_extra;
        if !name.is_null() {
            let len = CStr::from_ptr(name).to_bytes().len().min(15);
            copy_nonoverlapping(name, out.name.as_mut_ptr(), len);
        }
        copy_nonoverlapping(
            (&raw const out).cast::<u8>(),
            q.data.cast(),
            size_of::<MapInfo>().min(q.size as usize),
        );
    } else if bpftime_is_prog_fd(q.fd) != 0 && q.size >= 8 {
        if q.data.is_null() {
            return -EFAULT;
        }
        q.data.cast::<i32>().add(1).write_unaligned(q.fd)
    }
    0
}
unsafe fn lookup(fd: i32, key: Ptr, out: Ptr, len: usize) -> i32 {
    let mut err = 0;
    let src = bpftime_map_lookup(fd, key, &mut err);
    if src.is_null() {
        return if err < 0 { err } else { -ENOENT };
    }
    if out.is_null() {
        return -EFAULT;
    }
    core::ptr::copy(src, out, len);
    0
}
unsafe fn single(cmd: i32, a: &Element) -> i32 {
    let Element {
        fd,
        key,
        value,
        flags,
    } = *a;
    if matches!(cmd, LOOKUP | NEXT_KEY | POP) {
        perf::poll(true)
    }
    match cmd {
        LOOKUP => lookup(
            fd,
            key,
            value,
            bpftime_map_value_size_from_syscall(fd) as usize,
        ),
        UPDATE => fd::change(fd, key, Some(value), flags),
        DELETE => fd::change(fd, key, None, 0),
        NEXT_KEY => bpftime_map_get_next_key(fd, key, value),
        _ => bpftime_map_lookup_and_delete_elem(fd, key, value) as i32,
    }
}
unsafe fn batch(cmd: i32, b: &mut Batch) -> i32 {
    let fd = b.fd;
    let ks = match fd::info(fd) {
        Ok((a, _)) => a.key_size as usize,
        Err(e) => return e,
    };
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
    b.count = 0;
    if cmd == POP_BATCH {
        // Snapshot keys first. Deletion invalidates the iteration cursor.
        let mut prev = null_mut();
        let mut walked = 0;
        while walked < want && bpftime_map_get_next_key(fd, prev, key(walked)) == 0 {
            prev = key(walked);
            walked += 1;
        }
        for i in 0..walked {
            let rc = bpftime_map_lookup_and_delete_elem(fd, key(i), value(b.count)) as i32;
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
                    let rc = bpftime_map_get_next_key(fd, prev, k);
                    if rc != 0 {
                        break rc;
                    }
                    let rc = lookup(fd, k, value(i), vs);
                    if rc != -ENOENT {
                        if rc < 0 {
                            b.count = 0;
                            return rc;
                        }
                        break rc;
                    }
                    if retries == 0 {
                        break -4;
                    }
                    retries -= 1;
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
pub(super) unsafe fn entry(fd: i32) -> Option<(i32, i32)> {
    let link = bpftime_handler(fd, 2).cast::<Handler>().as_ref()?;
    let (prog, target) = (link.ty, link.id);
    let ty = bpftime_handler(prog, 3).cast::<Handler>().as_ref()?.ty;
    match ty {
        RAW_TRACEPOINT_PROG if target == SYS_ENTER => Some((prog, target)),
        TRACEPOINT_PROG => {
            let event = bpftime_handler(target, 4).cast::<Handler>().as_ref()?;
            (event.ty == 2 && event.value == u64::from(utils::BPF_ENTRY)).then_some((prog, target))
        }
        _ => None,
    }
}
pub(super) unsafe fn entries() -> impl Iterator<Item = (i32, i32)> {
    (3..=LAST_ENTRY.load(Acquire)).filter_map(|fd| entry(fd))
}
pub(super) unsafe fn attach(make: impl FnOnce(i32) -> i32) -> i32 {
    let fd = fd::with_fd(make);
    if fd >= 0 && entry(fd).is_some() {
        LAST_ENTRY.fetch_max(fd, Release);
    }
    fd
}

unsafe fn raw_trace(arg: Ptr) -> Option<i32> {
    let name = arg.cast::<Name>().read();
    if name.is_null() || CStr::from_ptr(name) != c"sys_enter" {
        return None;
    }
    let prog = arg.add(8).cast::<i32>().read();
    if bpftime_handler(prog, 3)
        .cast::<Handler>()
        .as_ref()
        .is_none_or(|p| p.ty != RAW_TRACEPOINT_PROG)
    {
        return Some(-EINVAL);
    }
    let mut link = [prog, SYS_ENTER, 0];
    Some(attach(|fd| {
        bpftime_link_create(fd, link.as_mut_ptr().cast())
    }))
}

unsafe fn regs() -> u64 {
    let task = bpftime_get_current_task(0, 0, 0, 0, 0);
    let offset =
        AtomicU64::from_ptr(&raw mut (*bpftime_config()).task_offsets).load(Acquire) as u16;
    let mut stack = 0u64;
    let dst = &raw mut stack as usize;
    if task == 0
        || bpftime_probe_read(dst, 8, task as usize + offset as usize, 0, 0) != 0
        || stack == 0
    {
        return 0;
    }
    stack.wrapping_add(4096)
}
unsafe fn enter(cmd: i32, p: Ptr, n: usize, tid: u32) {
    let tls = bpftime_tls_state();
    // An active execution already has a tail-call cache on this thread.
    if !(*tls).cache.is_null() {
        return;
    }
    for (prog, target) in entries() {
        let raw = target == SYS_ENTER;
        if !raw {
            let event = bpftime_handler(target, 4).cast::<Handler>();
            if event.is_null()
                || !AtomicBool::from_ptr((&raw const (*event).enabled).cast_mut()).load(Acquire)
            {
                continue;
            }
            let caller = if tid == 0 {
                bpftime_get_current_pid_tgid(0, 0, 0, 0, 0) as i32
            } else {
                tid as i32
            };
            if (*event).id > 0 && (*event).id != caller {
                continue;
            }
        }
        // A notification worker runs on behalf of the blocked syscall thread.
        let saved = ((*tls).local, (*tls).host);
        if tid != 0 {
            let id = (getpid() as u64) << 32 | tid as u64;
            (*tls).local = id;
            (*tls).host = id;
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
    if !matches!(cmd,CREATE..=LOAD|ATTACH|TEST_RUN|INFO|RAW_TRACE|BTF_LOAD|POP|FREEZE|LOOKUP_BATCH..=LINK|TOKEN)
        || (kernel()
            && !matches!(
                cmd,
                CREATE | LOAD | ATTACH | TEST_RUN | LINK | BTF_LOAD | TOKEN
            ))
    {
        return host();
    }
    let mut storage = [0u64; 32];
    let size = n.min(size_of_val(&storage));
    let arg = storage.as_mut_ptr().cast::<c_void>();
    if size != 0 {
        copy_nonoverlapping(p, arg, size)
    }
    let out = |offset: usize, v: u32| {
        if size >= offset + 4 {
            p.add(offset).cast::<u32>().write_unaligned(v)
        }
    };
    match cmd {
        TOKEN => -EINVAL,
        BTF_LOAD => fd::reserve(3),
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
        FREEZE => 0,
        INFO => info(&*arg.cast()),
        TEST_RUN => program::test(arg, out).unwrap_or_else(host),
        RAW_TRACE => raw_trace(arg).unwrap_or_else(host),
        ATTACH | LINK => {
            let l = &*arg.cast::<Link>();
            let (prog, target) = if cmd == ATTACH {
                (l.target, l.prog)
            } else {
                (l.prog, l.target)
            };
            if kernel() && bpftime_is_perf_event_fd(target) == 0 {
                return host();
            }
            attach(|fd| {
                if cmd == ATTACH {
                    return bpftime_rs_attach_link(fd, target, prog, null(), 0);
                }
                let rc = bpftime_link_create(fd, arg);
                if rc < 0
                    && l.kind == 41
                    && bpftime_is_prog_fd(prog) != 0
                    && bpftime_is_perf_event_fd(target) != 0
                {
                    bpftime_rs_attach_link(fd, target, prog, &l.cookie, 0)
                } else {
                    rc
                }
            })
        }
        _ => host(),
    }
}
