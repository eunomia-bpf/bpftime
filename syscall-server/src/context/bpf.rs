// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux `bpf(2)` attribute decoding and safe map/command dispatch.
//! Short inputs have zero tails; only output fields are copied back, and
//! unknown commands retain their original size.
use super::*;
use bpftime_runtime::status as or_return;
use bpftime_vm::Insn;
use core::ptr::copy_nonoverlapping;

mod program;
pub(super) use program::{attach, entries, entry};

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
        prog: i32, target: i32, kind: i32, flags: u32,
        cookie: u64, // iter_info for BPF_TRACE_ITER
        iter_info_len: u32,
    }
}

/// # Safety
/// `p` must satisfy the Linux `bpf(cmd, p, n)` syscall ABI for `n` bytes.
unsafe fn forward(cmd: i32, p: Ptr, n: usize) -> i32 {
    (unsafe { hooks::original(BPF, [cmd.into(), p as i64, n as i64, 0, 0, 0]) }) as i32
}
fn query(fd: i32) -> Result<MapInfo, i32> {
    let mut info = MapInfo::default();
    let (size, data) = (size_of::<MapInfo>() as u32, (&raw mut info).cast());
    let mut q = Query { fd, size, data };
    let rc = unsafe { forward(INFO, (&raw mut q).cast(), size_of::<Query>()) };
    (rc >= 0).then_some(info).ok_or(rc)
}
// Serialize replacement and retrieval of the previous owned inner fd.
// The guard never spans disposal, which can re-enter descriptor handling.
static INNER_LOCK: AtomicU32 = AtomicU32::new(0);
fn outer(fd: i32) -> Option<MapAttr> {
    handler_fields(fd, 1, |h| h.attr).filter(|a| matches!(a.ty, 12 | 13))
}
pub(super) fn release_inner(fd: i32) {
    let attr = some_or_return!(outer(fd).filter(|_| bpftime_map_refs(fd) == 1));
    let (mut stack, size) = ([0u8; 512], attr.key_size as usize);
    let heap = (size > 512).then(|| MappedRegion::writable(size));
    let buf = some_or_return!(heap.transpose().ok());
    // Both cursors use the key-sized storage above.
    let key = buf.as_ref().map_or(stack.as_mut_ptr(), |m| m.as_ptr());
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
// Apply an update or delete using validated pointers copied from a `Call` frame.
fn change(fd: i32, key: *const u8, value: Option<*mut u8>, f: u64) -> i32 {
    let op = if value.is_some() { 1 } else { 2 };
    let apply = |v| unsafe { bpftime_map_apply(fd, op, key, v, f, true) as i32 };
    let attr = some_or_return!(outer(fd), apply(value.unwrap_or_default()));
    let mut new = 0;
    if let Some(v) = value {
        return_if!(attr.flags & 8 != 0, -1);
        return_if!(attr.ty == 12 && f != 0, -EINVAL);
        return_if!(v.is_null(), -EFAULT);
        // The runtime reserves a free descriptor through our registered hook.
        new = maps_dup(unsafe { v.cast::<i32>().read_unaligned() }, -1);
        return_if!(new < 0, new);
    }
    let rep = value.map_or(null_mut(), |_| (&raw mut new).cast());
    let guard = lock(&INNER_LOCK, 1);
    let old = unsafe { bpftime_map_lookup_elem_with_origin(fd, key, false) } as i32;
    let rc = apply(rep);
    drop(guard);
    let stale = if rc < 0 { new } else { old };
    (stale > 0).then(|| fd::dispose(stale));
    rc
}
// Pair the two UAPI layouts with the same runtime fields in both directions.
macro_rules! map_fields {
    ($m:ident, $a:ident, $dir:ident) => {
        map_fields!{@$dir $m, $a; ty:ty, key:key_size, value:value_size, max:max_ents,
            ifindex:ifindex, btf:btf_id, key_type:btf_key_type_id,
            value_type:btf_value_type_id, vmlinux:btf_vmlinux_value_type_id}
    };
    (@to_info $fd:ident, $a:ident; $($u:ident:$r:ident),*) => {
        MapInfo { id: $fd, flags: $a.flags as u32, extra: $a.map_extra,
                  $($u: $a.$r,)* ..MapInfo::default() }
    };
    (@from $m:ident, $a:ident; $($u:ident:$r:ident),*) => {
        let mut $a = MapAttr { flags: $m.flags.into(), $($r: $m.$u,)* ..MapAttr::default() };
    };
}
fn create(map: &mut Map, n: usize) -> i32 {
    let make = |fd, name: &[u8; 16], attr| {
        let mut label = [0; 17];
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
    // Automatic reservations skip occupied slots through the server's fd hook.
    make(-1, &map.name, a)
}
// Caller-owned, 8-byte aligned bpf_attr storage copied from a validated `Call`.
#[repr(C, align(8))]
struct BpfBuf([u8; 256]);
/// # Safety
/// Implementors must be `#[repr(C)]` plain-data records where all-zero and arbitrary
/// copied kernel ABI bit patterns are valid values.
unsafe trait ZeroAbi {}
unsafe impl ZeroAbi for Map {}
unsafe impl ZeroAbi for Load {}
unsafe impl ZeroAbi for Run {}
unsafe impl ZeroAbi for Batch {}
unsafe impl ZeroAbi for Link {}
unsafe impl ZeroAbi for RawTrace {}
unsafe impl ZeroAbi for Element {}
unsafe impl ZeroAbi for Query {}
impl BpfBuf {
    fn as_mut<T: ZeroAbi>(&mut self) -> &mut T {
        const { assert!(size_of::<T>() <= 256 && align_of::<T>() <= 8) };
        unsafe { &mut *self.0.as_mut_ptr().cast() }
    }
}
/// # Safety
/// `q.data` must be writable for `q.size` bytes when non-null (guaranteed by a validated `Call`).
fn info(q: &Query) -> i32 {
    let fd = q.fd;
    if let Some((a, name)) = handler_fields(fd, 1, |h| (h.attr, h.name)) {
        return_if!(q.data.is_null(), -EFAULT);
        let mut out = map_fields!(fd, a, to_info);
        out.name = core::array::from_fn(|i| if i < 15 { name[i] as u8 } else { 0 });
        let len = size_of::<MapInfo>().min(q.size as usize);
        unsafe { copy_nonoverlapping((&raw const out).cast(), q.data, len) };
    } else if is_program(fd) && q.size >= 8 {
        return_if!(q.data.is_null(), -EFAULT);
        unsafe { q.data.cast::<i32>().add(1).write_unaligned(fd) };
    }
    0
}
/// # Safety
/// `a.key` and `a.value` must satisfy the buffer requirements of `cmd` for map `a.fd`
/// (guaranteed by a validated `Call`).
fn single(cmd: i32, a: &Element) -> i32 {
    let fd = a.fd;
    // The selected command determines which buffers are readable or writable.
    match cmd {
        UPDATE => return change(fd, a.key, Some(a.value), a.flags),
        DELETE => return change(fd, a.key, None, 0),
        _ => perf::perf_poll(true),
    }
    if cmd == LOOKUP {
        let len = or_return!(map_value_size(fd)) as usize;
        return unsafe { map_lookup_copy(fd, a.key, a.value, len) };
    }
    let op = if cmd == NEXT_KEY { 4 } else { 3 };
    unsafe { bpftime_map_apply(fd, op, a.key, a.value, 0, true) as i32 }
}
/// # Safety
/// Batch buffer pointers in `b` must be valid for `b.count` entries of map `b.fd`
/// (guaranteed by a validated `Call`).
fn batch(cmd: i32, b: &mut Batch) -> i32 {
    let fd = b.fd;
    let ks = some_or_return!(handler_fields(fd, 1, |h| h.attr.key_size), -ENOENT) as usize;
    let vs = or_return!(map_value_size(fd)) as usize;
    let missing = b.keys.is_null() || (cmd != DELETE_BATCH && b.values.is_null());
    return_if!(b.count > 0 && missing, -EFAULT);
    let bad = (cmd == POP_BATCH && b.flags != 0)
        || (matches!(cmd, LOOKUP_BATCH | DELETE_BATCH) && b.elem_flags != 0);
    return_if!(bad, -EINVAL);
    let key = |i: u32| b.keys.wrapping_add(i as usize * ks);
    let value = |i: u32| b.values.wrapping_add(i as usize * vs);
    let want = core::mem::take(&mut b.count);
    if matches!(cmd, UPDATE_BATCH | DELETE_BATCH) {
        for i in 0..want {
            let v = (cmd == UPDATE_BATCH).then(|| value(i));
            let rc = change(fd, key(i), v, b.elem_flags);
            return_if!(rc != 0, rc);
            b.count += 1;
        }
        return 0;
    }
    // Snapshot keys before POP. Deletion invalidates the iteration cursor.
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
            end = -4; // Retry a disappearing key, then report EINTR.
        }
        if end != 0 {
            break;
        }
        (prev, walked) = (key(i), walked + 1);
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
pub(super) fn handle_call(call: Call, tid: u32) -> i32 {
    let (nr, [cmd, p_raw, n_raw, ..]) = call.parts();
    return_if!(nr != BPF, -EINVAL);
    let (cmd, p, n) = (cmd as i32, p_raw as Ptr, n_raw as usize);
    let host = || call.forward() as i32;
    return_if!(cmd == TOKEN && tid != 0, -EINVAL);
    return_if!(!active(), host());
    return_if!(cmd == LINK && tid == 0 && fd::pass_through(), host());
    let mirror = kernel();
    (!mirror).then(|| program::enter(cmd, p, n, tid));
    // A failed feature probe must not leave its errno on the next BPF request.
    errno_slot().set(0);
    return_if!(p.is_null() && n != 0, -EFAULT);
    // Reject or forward without inspecting the caller's memory.
    return_if!(cmd == TOKEN, -EINVAL);
    return_if!(cmd == BTF_LOAD, fd::reserve(3));
    let mirrored = matches!(cmd, CREATE | LOAD | ATTACH | TEST_RUN | LINK);
    return_if!(mirror && !mirrored, host());
    return_if!(cmd == FREEZE, 0);
    let (mut buf, size) = (BpfBuf([0; 256]), n.min(256));
    match cmd {
        #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
        LOAD | LINK | 33 => {
            // A short selector must not silently become an unrestricted sweep.
            let b = &mut buf.0[..size];
            let copied = size == 0 || bpftime_perf_event::os::copy(getpid(), p as u64, b);
            return_if!(!copied, -EFAULT);
            if cmd == 33 {
                // BPF_ITER_CREATE
                let u = |s: &[u8]| u32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
                let rc = bpftime_bpf_iter::create(u(&buf.0) as i32, u(&buf.0[4..]));
                return if rc == -ENOSYS { host() } else { rc };
            }
        }
        CREATE..=LOAD | ATTACH | TEST_RUN | INFO | RAW_TRACE | POP | LOOKUP_BATCH..=LINK => {
            unsafe { copy_attr(p, size, &mut buf.0) };
        }
        _ => return host(),
    }
    let out = |off, v: u32| {
        return_if!(size < off + 4);
        unsafe { p.add(off).cast::<u32>().write_unaligned(v) }
    };
    // The selected layout fits the aligned, zero-filled storage.
    match cmd {
        CREATE => create(buf.as_mut(), size),
        LOOKUP..=NEXT_KEY | POP => single(cmd, buf.as_mut()),
        LOOKUP_BATCH..=DELETE_BATCH => {
            let rc = batch(cmd, buf.as_mut());
            out(32, buf.as_mut::<Batch>().count);
            rc
        }
        LOAD => {
            let fd = program::load(buf.as_mut(), size, host);
            // Loading the compiler can change errno on a successful request.
            (fd >= 0).then(|| errno_slot().set(0));
            fd
        }
        INFO => info(buf.as_mut()),
        TEST_RUN => program::test(buf.as_mut(), out).unwrap_or_else(host),
        RAW_TRACE => program::raw_trace(buf.as_mut(), host),
        ATTACH | LINK => program::link_attach(cmd, buf.as_mut(), mirror, host),
        _ => host(),
    }
}
#[cfg(all(test, native_tests))]
pub(super) unsafe fn handle(cmd: i32, p: Ptr, n: usize, tid: u32) -> i32 {
    handle_call(
        unsafe { Call::new(BPF, [cmd.into(), p as i64, n as i64, 0, 0, 0]) },
        tid,
    )
}
