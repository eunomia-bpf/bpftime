// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux bpf_attr variants. Short inputs have zero tails. Only output
//! fields are copied back, and unknown commands retain their original size.
use super::*;
use bpftime_attach_common::linux::ENOENT;
use bpftime_runtime::status as or_return;
use bpftime_vm::Insn;
use core::ptr::{copy_nonoverlapping, NonNull};
use core::sync::atomic::AtomicI32;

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
    Load {
        ty: i32, count: u32, code: *const Insn, license: Name,
        level: u32, log_size: u32, log: *mut u8, version: u32, flags: u32,
        name: [u8; 16], ifindex: u32, attach: u32, btf: u32,
        // Function and line info (record sizes, pointers and counts).
        debug_info: [u32; 8], attach_btf_id: u32, attach_btf_obj_fd: u32,
    }
    Run {
        fd: i32, retval: u32, data_len: u32, data_capacity: u32,
        data: *mut u8, data_out: *mut u8, repeat: u32, duration: u32,
        ctx_len: u32, ctx_capacity: u32, ctx: *mut u8, ctx_out: *mut u8, flags: u32,
    }
    RawTrace { name: Name, prog: i32 }
    Query { fd: i32, size: u32, data: *mut u8 }
    Element { fd: i32, key: *mut u8, value: *mut u8, flags: u64 }
    Batch {
        input: *mut u8, output: *mut u8, keys: *mut u8, values: *mut u8,
        count: u32, fd: i32, elem_flags: u64, flags: u64,
    }
    Link {
        prog: i32, target: i32, kind: i32, flags: u32, cookie: u64, iter_info_len: u32,
    }
}

unsafe fn forward(cmd: i32, p: Ptr, n: usize) -> i32 {
    (unsafe { hooks::original(BPF, [cmd.into(), p as i64, n as i64, 0, 0, 0]) }) as i32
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
static INNER_LOCK: AtomicU32 = AtomicU32::new(0);
fn outer(fd: i32) -> Option<MapAttr> {
    handler_fields(fd, 1, |h| h.attr).filter(|a| matches!(a.ty, 12 | 13))
}
pub(super) fn referenced(fd: i32) -> bool {
    let map = unsafe { bpftime_is_map_referenced_by_prog(fd) != 0 };
    map || (is_program(fd) && entries().any(|(prog, _)| prog == fd))
}
pub(super) fn release_inner(fd: i32) {
    let attr = some_or_return!(outer(fd).filter(|_| bpftime_map_refs(fd) == 1));
    let (mut stack, size) = ([0u8; 512], attr.key_size as usize);
    let buf = some_or_return!(buffer(if size > 512 { size } else { 0 }).ok());
    let key = buf
        .as_ref()
        .map_or(stack.as_mut_ptr(), MappedRegion::as_ptr);
    let mut prev = null_mut();
    loop {
        let guard = lock(&INNER_LOCK, 1);
        return_if!(unsafe { bpftime_map_apply(fd, 4, prev, key, 0, false) } != 0);
        let old = unsafe { bpftime_map_lookup_elem_with_origin(fd, key, false) } as i32;
        drop(guard);
        prev = key;
        (old > 0).then(|| fd::dispose(old));
    }
}
unsafe fn map_change(fd: i32, key: *const u8, val: Option<*mut u8>, f: u64) -> i32 {
    let op = if val.is_some() { 1 } else { 2 };
    let apply = |v| unsafe { bpftime_map_apply(fd, op, key, v, f, true) as i32 };
    let attr = some_or_return!(outer(fd), apply(val.unwrap_or_default()));
    let mut new = 0;
    if let Some(v) = val {
        return_if!(attr.flags & 8 != 0, -1);
        return_if!(attr.ty == 12 && f != 0, -EINVAL);
        return_if!(v.is_null(), -EFAULT);
        new = maps_dup(unsafe { v.cast::<i32>().read_unaligned() }, -1);
        return_if!(new < 0, new);
    }
    let rep = val.map_or(null_mut(), |_| (&raw mut new).cast());
    let guard = lock(&INNER_LOCK, 1);
    let old = unsafe { bpftime_map_lookup_elem_with_origin(fd, key, false) } as i32;
    let rc = apply(rep);
    drop(guard);
    let stale = if rc < 0 { new } else { old };
    (stale > 0).then(|| fd::dispose(stale));
    rc
}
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
    let make = |fd, name: &[u8; 16], attr| {
        let mut label = [0u8; 17];
        label[..16].copy_from_slice(name);
        unsafe { bpftime_maps_create(fd, label.as_ptr().cast(), attr) }
    };
    let ty = map.ty;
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
            let rc = make(info.id, &info.name, a);
            return_if!(rc < 0, rc);
            fd
        });
    }
    return_if!(map.ty == 0, -EINVAL);
    map_fields!(map, a, from);
    a.map_extra = map.extra;
    make(-1, &map.name, a)
}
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
unsafe fn single(cmd: i32, a: &Element) -> i32 {
    let (fd, upd) = (a.fd, cmd == UPDATE);
    if upd || cmd == DELETE {
        let f = if upd { a.flags } else { 0 };
        return unsafe { map_change(fd, a.key, upd.then_some(a.value), f) };
    }
    hooks::perf_poll(true);
    if cmd == LOOKUP {
        let len = or_return!(map_value_size(fd)) as usize;
        return unsafe { map_lookup_copy(fd, a.key, a.value, len) };
    }
    let op = if cmd == NEXT_KEY { 4 } else { 3 };
    unsafe { bpftime_map_apply(fd, op, a.key, a.value, 0, true) as i32 }
}
unsafe fn batch(cmd: i32, b: &mut Batch) -> i32 {
    let fd = b.fd;
    let ks = some_or_return!(handler_fields(fd, 1, |h| h.attr.key_size), -ENOENT) as usize;
    let vs = or_return!(map_value_size(fd)) as usize;
    let missing = b.keys.is_null() || (cmd != DELETE_BATCH && b.values.is_null());
    return_if!(b.count > 0 && missing, -EFAULT);
    let bad = (matches!(cmd, LOOKUP_BATCH | DELETE_BATCH) && b.elem_flags != 0)
        || (cmd == POP_BATCH && b.flags != 0);
    return_if!(bad, -EINVAL);
    let key = |i: u32| b.keys.wrapping_add(i as usize * ks);
    let value = |i: u32| b.values.wrapping_add(i as usize * vs);
    let want = core::mem::take(&mut b.count);
    if matches!(cmd, UPDATE_BATCH | DELETE_BATCH) {
        for i in 0..want {
            let v = (cmd == UPDATE_BATCH).then(|| value(i));
            let rc = unsafe { map_change(fd, key(i), v, b.elem_flags) };
            return_if!(rc != 0, rc);
            b.count += 1;
        }
        return 0;
    }
    let pop = cmd == POP_BATCH;
    let (mut prev, mut walked, mut end) = (if pop { null_mut() } else { b.input }, 0, 0);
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
            end = -4;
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
                err => return err,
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
const SRC_SHIFT: u8 = if cfg!(target_endian = "little") { 4 } else { 0 };
unsafe fn prog_load(a: &mut Load, orig: Ptr, n: usize, size: usize) -> i32 {
    return_if!(a.count != 0 && a.code.is_null(), -EFAULT);
    let mut label = [0; 17];
    label[..16].copy_from_slice(&a.name);
    let (name, len) = (cstr(&label).unwrap_or(c""), a.count as usize * 8);
    let p = if len == 0 {
        NonNull::dangling().as_ptr()
    } else {
        a.code.cast()
    };
    let b = unsafe { core::slice::from_raw_parts(p, len) };
    let imm = |w: &[u8; 8]| i32::from_ne_bytes([w[4], w[5], w[6], w[7]]);
    if kernel() {
        let stub = [0xb7u64, 0x95];
        let fd = if matches_not_load(name) {
            (a.code, a.count) = (stub.as_ptr().cast(), 2);
            a.debug_info.fill(0);
            unsafe { forward(LOAD, core::ptr::from_mut(a).cast(), size) }
        } else {
            unsafe { forward(LOAD, orig, n) }
        };
        return fd::create(fd, |fd| {
            let buf = or_return!(buffer(len));
            let p = buf
                .as_ref()
                .map_or(NonNull::dangling().as_ptr(), MappedRegion::as_ptr);
            let dst = unsafe { core::slice::from_raw_parts_mut(p, len) };
            dst.copy_from_slice(b);
            for w in dst.as_chunks_mut::<8>().0 {
                if w[0] == 0x18 && matches!((w[1] >> SRC_SHIFT) & 0xf, 1 | 2) {
                    let id = or_return!(query(imm(w))).id;
                    w[4..8].copy_from_slice(&id.to_ne_bytes());
                }
            }
            publish_prog(fd, dst, name, a.ty)
        });
    }
    #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
    if a.ty == 26 && a.attach == 28 && a.attach_btf_id != 0 && a.attach_btf_obj_fd == 0 {
        let rc = fd::with_iter_fd(|fd| {
            bpftime_bpf_iter::load(fd, a.attach_btf_id, a.code as u64, a.count, name)
        });
        return_if!(rc != -ENOSYS, rc);
    }
    let vma = |w: &[u8; 8]| w[0] == 0x85 && (w[1] >> SRC_SHIFT) & 0xf == 0 && imm(w) == 180;
    if b.as_chunks::<8>().0.iter().any(vma) {
        return_if!(a.log.is_null() || a.log_size == 0, -EINVAL);
        let msg = b"invalid func bpf_find_vma#180\n";
        let k = msg.len().min(a.log_size as usize - 1);
        unsafe {
            copy_nonoverlapping(msg.as_ptr(), a.log, k);
            a.log.add(k).write(0);
        }
        return -EINVAL;
    }
    #[cfg(feature = "verifier")]
    or_return!(verify_program(a.ty, b));
    fd::create(fd::reserve(3), |fd| publish_prog(fd, b, name, a.ty))
}
unsafe fn prog_test(a: &Run, out: impl Fn(usize, u32)) -> Option<i32> {
    return_if!(!is_program(a.fd), None);
    let ctx = a.ctx_len != 0;
    let unused = if ctx { a.data_out } else { a.ctx_out };
    return_if!(a.flags != 0 || !unused.is_null(), Some(-EINVAL));
    let (p, len, dst, cap) = match ctx {
        true => (a.ctx, a.ctx_len, a.ctx_out, a.ctx_capacity),
        false => (a.data, a.data_len, a.data_out, a.data_capacity),
    };
    return_if!(p.is_null() && len != 0, Some(-EFAULT));
    let buf = or_return!(buffer(len as usize).map_err(Some));
    let mem = buf.as_ref().map(|m| unsafe {
        copy_nonoverlapping(p, m.as_ptr(), len as usize);
        core::slice::from_raw_parts_mut(m.as_ptr(), len as usize)
    });
    let (rv, time) = or_return!(execute(a.fd, mem, a.repeat.max(1)).map_err(Some));
    out(4, rv);
    out(36, time);
    return_if!(ctx && dst.is_null(), Some(0));
    let copied = if !ctx && cap == 0 { len } else { len.min(cap) };
    if let Some(m) = buf.as_ref().filter(|_| !dst.is_null() && copied != 0) {
        unsafe { copy_nonoverlapping(m.as_ptr(), dst, copied as usize) };
    }
    out(if ctx { 44 } else { 12 }, len);
    Some(if copied < len { -ENOSPC } else { 0 })
}

const SYS_ENTER: i32 = -1;
const TRACEPOINT_PROG: i32 = 5;
const RAW_TRACEPOINT_PROG: i32 = 17;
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
    return_if!(tls.is_null() || !unsafe { (*tls).cache }.is_null());
    let enabled = |id| id <= 0 || id == tid as i32 || (tid == 0 && id == identity() as i32);
    let saved = unsafe { core::ptr::replace(&raw mut (*tls).caller, tid) };
    for (prog, target) in entries() {
        let raw = target == SYS_ENTER;
        if !raw && !enabled_event_target(target).is_some_and(enabled) {
            continue;
        }
        let sp = if raw {
            ZERO_STACK.as_ptr() as u64 + 4096
        } else {
            0
        };
        let mut ctx =
            [sp, BPF as u64, cmd as u64, p as u64, n as u64, 0, 0, 0].map(u64::to_ne_bytes);
        let len = if raw {
            16
        } else {
            core::mem::size_of_val(&ctx)
        };
        let _ = execute(prog, Some(&mut ctx.as_flattened_mut()[..len]), 1);
    }
    unsafe { (*tls).caller = saved };
}
fn link_attach(cmd: i32, l: &mut Link, mirror: bool, host: impl FnOnce() -> i32) -> i32 {
    let target = if cmd == ATTACH { l.prog } else { l.target };
    return_if!(mirror && !is_perf_event(target), host());
    return_if!(
        cmd == ATTACH,
        attach(attach_link(-1, target, l.target, None, 0))
    );
    #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
    if !mirror && l.kind == 28 {
        return_if!(l.flags != 0 || l.target != 0, -EINVAL);
        let rc =
            fd::with_iter_fd(|fd| bpftime_bpf_iter::link(fd, l.prog, l.cookie, l.iter_info_len));
        return_if!(rc != -ENOSYS, rc);
    }
    attach(unsafe { bpftime_link_create(-1, core::ptr::from_mut(l).cast()) })
}
pub(super) unsafe fn handle(cmd: i32, p: Ptr, n: usize, tid: u32) -> i32 {
    let host = || unsafe { forward(cmd, p, n) };
    return_if!(cmd == TOKEN && tid != 0, -EINVAL);
    return_if!(!active(), host());
    return_if!(cmd == LINK && tid == 0 && fd::pass_through(), host());
    let mirror = kernel();
    (!mirror).then(|| enter(cmd, p, n, tid));
    set_errno(0);
    return_if!(p.is_null() && n != 0, -EFAULT);
    return_if!(cmd == TOKEN, -EINVAL);
    return_if!(cmd == BTF_LOAD, fd::reserve(3));
    let mirrored = matches!(cmd, CREATE | LOAD | ATTACH | TEST_RUN | LINK);
    return_if!(mirror && !mirrored, host());
    return_if!(cmd == FREEZE, 0);
    let (mut storage, size) = ([0u64; 32], n.min(256));
    match cmd {
        #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
        LOAD | LINK | 33 => {
            let b = unsafe { core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), size) };
            let copied = size == 0 || bpftime_perf_event::os::copy(getpid(), p as u64, b);
            return_if!(!copied, -EFAULT);
            if cmd == 33 {
                let rc = bpftime_bpf_iter::create(storage[0] as i32, (storage[0] >> 32) as u32);
                return if rc == -ENOSYS { host() } else { rc };
            }
        }
        CREATE..=LOAD | ATTACH | TEST_RUN | INFO | RAW_TRACE | POP | LOOKUP_BATCH..=LINK => {
            unsafe { hooks::copy_attr(p, size, &mut storage) };
        }
        _ => return host(),
    }
    let out = |off, v: u32| {
        return_if!(size < off + 4);
        unsafe { p.add(off).cast::<u32>().write_unaligned(v) }
    };
    let arg = storage.as_mut_ptr().cast::<c_void>();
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
            let fd = unsafe { prog_load(&mut *arg.cast(), p, n, size) };
            (fd >= 0).then(|| set_errno(0));
            fd
        }
        INFO => unsafe { info(&*arg.cast()) },
        TEST_RUN => unsafe { prog_test(&*arg.cast(), out) }.unwrap_or_else(host),
        RAW_TRACE => {
            let r = unsafe { &*arg.cast::<RawTrace>() };
            let name = unsafe { hooks::optional_cstr(r.name) };
            return_if!(name != Some(c"sys_enter"), host());
            let ok = handler_fields(r.prog, 3, |h| h.ty) == Some(RAW_TRACEPOINT_PROG);
            return_if!(!ok, -EINVAL);
            attach(unsafe { bpftime_link_create(-1, [r.prog, SYS_ENTER, 0].as_mut_ptr().cast()) })
        }
        ATTACH | LINK => link_attach(cmd, unsafe { &mut *arg.cast() }, mirror, host),
        _ => host(),
    }
}
#[cfg(all(test, native_tests))]
use {core::mem::zeroed, hooks::close};
#[cfg(all(test, native_tests))]
#[path = "bpf/program/tests.rs"]
mod program_tests;
