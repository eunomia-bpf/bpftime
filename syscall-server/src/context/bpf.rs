// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux `bpf(2)` attribute decoding and safe map/command dispatch.
//! Short inputs have zero tails; only output fields are copied back, and
//! unknown commands retain their original size.
use super::*;
use bpftime_runtime::status as or_return;
use bpftime_runtime::sys::os::probe_read_into;
use core::ptr::copy_nonoverlapping as copy_raw;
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
// All pointer-sized fields use UAPI `u64` (Linux `__aligned_u64`), avoiding raw pointers.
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
        ty: i32, count: u32, code: u64, license: u64,
        level: u32, log_size: u32, log: u64, version: u32, flags: u32,
        name: [u8; 16], ifindex: u32, attach: u32, btf: u32,
        // Function and line info (record sizes, pointers and counts).
        debug_info: [u32; 8], attach_btf_id: u32, attach_btf_obj_fd: u32,
    }
    Run {
        fd: i32, retval: u32, data_len: u32, data_capacity: u32,
        data: u64, data_out: u64, repeat: u32, duration: u32,
        ctx_len: u32, ctx_capacity: u32, ctx: u64, ctx_out: u64, flags: u32,
    }
    RawTrace { name: u64, prog: i32 }
    Query { fd: i32, size: u32, data: u64 }
    Element { fd: i32, key: u64, value: u64, flags: u64 }
    Batch {
        input: u64, output: u64, keys: u64, values: u64,
        count: u32, fd: i32, elem_flags: u64, flags: u64,
    }
    Link {
        prog: i32, target: i32, kind: i32, flags: u32,
        cookie: u64, // iter_info for BPF_TRACE_ITER
        iter_info_len: u32,
    }
}
// Decode a zero-padded UAPI attribute record from a validated `bpf(2)` stack buffer.
fn from_buf<T: PlainAttr>(buf: &[u8; 256]) -> T {
    const { assert!(size_of::<T>() <= 256) };
    // SAFETY: `PlainAttr` types are `#[repr(C)]` plain-data records fitting within 256 bytes.
    unsafe { buf.as_ptr().cast::<T>().read_unaligned() }
}
fn query(fd: i32) -> Result<MapInfo, i32> {
    let mut info = MapInfo::default();
    let (size, data) = (size_of::<MapInfo>() as u32, from_mut(&mut info) as u64);
    let rc = unsafe { hooks::bpf_attr(INFO, &mut Query { fd, size, data }, size_of::<Query>()) };
    (rc >= 0).then_some(info).ok_or(rc)
}
// Serialize replacement and retrieval of the previous owned inner fd.
// The guard never spans disposal, which can re-enter descriptor handling.
static INNER_LOCK: AtomicU32 = AtomicU32::new(0);
fn outer(fd: i32) -> Option<MapAttr> {
    handler_fields(fd, 1, |ent| ent.attr).filter(|attr| matches!(attr.ty, 12 | 13))
}
pub(super) fn release_inner(fd: i32) {
    let attr = some_or_return!(outer(fd).filter(|_| bpftime_map_refs(fd) == 1));
    let drain = |buf: &mut [u8]| {
        let (prev_buf, next_buf) = buf.split_at_mut(buf.len() / 2);
        let mut has_prev = false;
        loop {
            let guard = lock(&INNER_LOCK, 1);
            let prev = has_prev.then_some(&prev_buf[..]);
            let old = some_or_return!(map_next_val(fd, prev, next_buf, false)) as i32;
            prev_buf.copy_from_slice(next_buf);
            drop(guard);
            has_prev = true;
            if old > 0 {
                fd::dispose(old);
            }
        }
    };
    let size = attr.key_size as usize;
    let _ = bpftime_runtime::sys::os::with_scratch(size * 2, drain);
}
// Apply an update or delete using validated user addresses copied from a `Call` frame.
fn change(fd: i32, key: u64, value: Option<u64>, flags: u64) -> i32 {
    let op = if value.is_some() { 1 } else { 2 };
    let run = |val| unsafe { map_apply(fd, op, key as _, val, flags, true) as i32 };
    let attr = some_or_return!(outer(fd), run(value.unwrap_or(0) as _));
    let mut new_fd = 0;
    if let Some(val_addr) = value {
        return_if!(attr.flags & 8 != 0, -1);
        return_if!(attr.ty == 12 && flags != 0, -EINVAL);
        return_if!(val_addr == 0, -EFAULT);
        let mut raw = [0u8; 4];
        return_if!(probe_read_into(&mut raw, val_addr as usize) != 0, -EFAULT);
        // The runtime reserves a free descriptor through our registered hook.
        new_fd = maps_dup(i32::from_ne_bytes(raw), -1);
        return_if!(new_fd < 0, new_fd);
    }
    let rep = value.map_or(null_mut(), |_| core::ptr::from_mut(&mut new_fd).cast());
    let guard = lock(&INNER_LOCK, 1);
    let old = unsafe { map_lookup(fd, key as _, i32::MIN, &mut 0) } as i32;
    let rc = run(rep);
    drop(guard);
    let stale = if rc < 0 { new_fd } else { old };
    if stale > 0 {
        fd::dispose(stale);
    }
    rc
}
// Pair the two UAPI layouts with the same runtime fields in both directions.
macro_rules! map_fields {
    ($src:ident, $dst:ident, $dir:ident) => {
        map_fields!{@$dir $src, $dst; ty:ty, key:key_size, value:value_size, max:max_ents,
            ifindex:ifindex, btf:btf_id, key_type:btf_key_type_id,
            value_type:btf_value_type_id, vmlinux:btf_vmlinux_value_type_id}
    };
    (@to_info $fd:ident, $at:ident; $($ua:ident:$rt:ident),*) => {
        MapInfo { id: $fd, flags: $at.flags as u32, extra: $at.map_extra,
                  $($ua: $at.$rt,)* ..MapInfo::default() }
    };
    (@from $mp:ident, $at:ident; $($ua:ident:$rt:ident),*) => {
        let mut $at = MapAttr { flags: $mp.flags.into(), $($rt: $mp.$ua,)* ..MapAttr::default() };
    };
}
fn create(map: &mut Map, len: usize) -> i32 {
    let make = |fd, nm: &[u8; 16], at| create_map(fd, cstr(nm).map_or(nm, CStr::to_bytes), at);
    let orig_ty = map.ty;
    if kernel() {
        if map.ty == GPU_KERNEL_SHARED_ARRAY_MAP {
            map.ty = ARRAY_MAP;
        }
        let raw_fd = unsafe { hooks::bpf_attr(CREATE, map, len) };
        return fd::create(raw_fd, |fd| {
            let info = or_return!(query(fd));
            return_if!(is_map(info.id), fd);
            map_fields!(info, attr, from);
            attr.ty = orig_ty.wrapping_add(if orig_ty == map.ty { 1000 } else { 0 });
            attr.kernel_bpf_map_id = info.id as u32;
            let rc = make(info.id, &info.name, attr);
            return_if!(rc < 0, rc);
            fd
        });
    }
    return_if!(orig_ty == 0, -EINVAL);
    map_fields!(map, attr, from);
    attr.map_extra = map.extra;
    // Automatic reservations skip occupied slots through the server's fd hook.
    make(-1, &map.name, attr)
}
// Copy MapInfo or program id back to the validated query buffer in `req`.
// `req.data` must be writable for `req.size` bytes when non-zero (from a validated `Call`).
fn info(req: &Query) -> i32 {
    let fd = req.fd;
    if let Some((attr, name)) = handler_fields(fd, 1, |ent| (ent.attr, ent.name)) {
        return_if!(req.data == 0, -EFAULT);
        let mut out = map_fields!(fd, attr, to_info);
        let flat = name.as_flattened();
        out.name = core::array::from_fn(|idx| if idx < 15 { flat[idx] as u8 } else { 0 });
        let len = size_of::<MapInfo>().min(req.size as usize);
        let src = core::ptr::from_ref(&out).cast::<u8>();
        // SAFETY: `req.data` is a validated caller output buffer of `req.size` bytes.
        if len != 0 {
            unsafe { copy_raw(src, req.data as _, len) };
        }
    } else if is_program(fd) && req.size >= 8 {
        return_if!(req.data == 0, -EFAULT);
        // SAFETY: `req.data` holds at least 8 writable bytes for the program id at offset 4.
        unsafe { copy_raw(fd.to_ne_bytes().as_ptr(), req.data.wrapping_add(4) as _, 4) };
    }
    0
}
// Dispatch single-element map commands using validated user addresses in `elem`.
// `elem.key` and `elem.value` satisfy the buffer contract of `cmd` for map `elem.fd`.
fn single(cmd: i32, elem: &Element) -> i32 {
    let fd = elem.fd;
    // The selected command determines which buffers are readable or writable.
    match cmd {
        UPDATE => return change(fd, elem.key, Some(elem.value), elem.flags),
        DELETE => return change(fd, elem.key, None, 0),
        _ => perf::perf_poll(true),
    }
    if cmd == LOOKUP {
        let len = or_return!(map_value_size(fd)) as usize;
        return unsafe { map_lookup_copy(fd, elem.key as _, elem.value as _, len) };
    }
    let op = if cmd == NEXT_KEY { 4 } else { 3 };
    unsafe { map_apply(fd, op, elem.key as _, elem.value as _, 0, true) as i32 }
}
// Dispatch batched map commands over validated key/value arrays in `req`.
// Batch buffer addresses in `req` are valid for `req.count` entries of map `req.fd`.
fn batch(cmd: i32, req: &mut Batch) -> i32 {
    let fd = req.fd;
    let key_sz = some_or_return!(handler_fields(fd, 1, |ent| ent.attr.key_size), -ENOENT) as usize;
    let val_sz = or_return!(map_value_size(fd)) as usize;
    let missing = req.keys == 0 || (cmd != DELETE_BATCH && req.values == 0);
    return_if!(req.count > 0 && missing, -EFAULT);
    let bad = (cmd == POP_BATCH && req.flags != 0)
        || (matches!(cmd, LOOKUP_BATCH | DELETE_BATCH) && req.elem_flags != 0);
    return_if!(bad, -EINVAL);
    let key_at = |idx: u32| req.keys.wrapping_add((idx as usize * key_sz) as u64);
    let val_at = |idx: u32| req.values.wrapping_add((idx as usize * val_sz) as u64);
    let want = core::mem::take(&mut req.count);
    if matches!(cmd, UPDATE_BATCH | DELETE_BATCH) {
        for idx in 0..want {
            let dst = (cmd == UPDATE_BATCH).then(|| val_at(idx));
            let rc = change(fd, key_at(idx), dst, req.elem_flags);
            return_if!(rc != 0, rc);
            req.count += 1;
        }
        return 0;
    }
    // Snapshot keys before POP. Deletion invalidates the iteration cursor.
    let pop = cmd == POP_BATCH;
    let (mut prev, mut walked, mut end) = (if pop { 0 } else { req.input }, 0, 0);
    for idx in 0..want {
        for _ in 0..4 {
            end = unsafe { map_apply(fd, 4, prev as _, key_at(idx) as _, 0, true) } as i32;
            if end != 0 || pop {
                break;
            }
            end = unsafe { map_lookup_copy(fd, key_at(idx) as _, val_at(idx) as _, val_sz) };
            if end != -ENOENT {
                return_if!(end != 0, end);
                break;
            }
            end = -4; // Retry a disappearing key, then report EINTR.
        }
        if end != 0 {
            break;
        }
        (prev, walked) = (key_at(idx), walked + 1);
    }
    if pop {
        let mut copied = 0;
        for idx in 0..walked {
            let (key, out, val) = (key_at(idx), key_at(copied), val_at(copied));
            let rc = unsafe { map_apply(fd, 3, key as _, val as _, 0, true) } as i32;
            if rc == -ENOENT {
                continue;
            }
            return_if!(rc != 0, rc);
            if idx != copied && key_sz != 0 {
                unsafe { copy_raw::<u8>(key as _, out as _, key_sz) };
            }
            copied += 1;
        }
        req.count = copied;
        return if walked < want { -ENOENT } else { 0 };
    }
    req.count = walked;
    return_if!(walked == 0, end);
    return_if!(req.output == 0, -EFAULT);
    if key_sz != 0 {
        unsafe { core::ptr::copy::<u8>(prev as _, req.output as _, key_sz) };
    }
    end
}
pub(super) fn handle_call(call: Call, tid: u32) -> i32 {
    let (nr, [cmd_raw, ad_raw, sz_raw, ..]) = call.parts();
    return_if!(nr != SYS_BPF, -EINVAL);
    let (cmd, addr, len) = (cmd_raw as i32, ad_raw as u64, sz_raw as usize);
    let host = || call.forward(false) as i32;
    return_if!(cmd == TOKEN && tid != 0, -EINVAL);
    return_if!(!active(), host());
    return_if!(cmd == LINK && tid == 0 && fd::pass_through(), host());
    let mirror = kernel();
    if !mirror {
        program::enter(cmd, addr, len, tid);
    }
    // A failed feature probe must not leave its errno on the next BPF request.
    errno_slot().set(0);
    return_if!(addr == 0 && len != 0, -EFAULT);
    // Reject or forward without inspecting the caller's memory.
    return_if!(cmd == TOKEN, -EINVAL);
    return_if!(cmd == BTF_LOAD, bpftime_reserve_fd());
    let mirrored = matches!(cmd, CREATE | LOAD | ATTACH | TEST_RUN | LINK);
    return_if!(mirror && !mirrored, host());
    return_if!(cmd == FREEZE, 0);
    // Caller-owned bpf_attr storage copied from a validated `Call`.
    let (mut buf, size) = ([0u8; 256], len.min(256));
    match cmd {
        #[cfg(linux_sampler)]
        LOAD | LINK | 33 => {
            // A short selector must not silently become an unrestricted sweep.
            let ok = size == 0 || linux::vm_read(getpid(), addr, &mut buf[..size]);
            return_if!(!ok, -EFAULT);
            if cmd == 33 {
                // BPF_ITER_CREATE
                let word = |sl: &[u8]| u32::from_ne_bytes([sl[0], sl[1], sl[2], sl[3]]);
                let rc = bpftime_bpf_iter::create(word(&buf) as i32, word(&buf[4..]));
                return if rc == -ENOSYS { host() } else { rc };
            }
        }
        CREATE..=LOAD | ATTACH | TEST_RUN | INFO | RAW_TRACE | POP | LOOKUP_BATCH..=LINK => {
            // Short inputs keep their zero tail; unaligned caller addresses are allowed.
            if size != 0 {
                unsafe { copy_raw(addr as _, buf.as_mut_ptr(), size) };
            }
        }
        _ => return host(),
    }
    // Write validated u32 output fields back into the caller's bpf_attr buffer.
    let out = |off: usize, val: u32| {
        let dst = addr.wrapping_add(off as u64) as *mut u32;
        if size >= off + 4 {
            unsafe { dst.write_unaligned(val) };
        }
    };
    // The selected layout fits the zero-filled plain-data storage.
    match cmd {
        CREATE => create(&mut from_buf(&buf), size),
        LOOKUP..=NEXT_KEY | POP => single(cmd, &from_buf(&buf)),
        LOOKUP_BATCH..=DELETE_BATCH => {
            let mut req: Batch = from_buf(&buf);
            let rc = batch(cmd, &mut req);
            out(32, req.count);
            rc
        }
        LOAD => {
            let fd = program::load(&mut from_buf(&buf), size, host);
            // Loading the compiler can change errno on a successful request.
            if fd >= 0 {
                errno_slot().set(0);
            }
            fd
        }
        INFO => info(&from_buf(&buf)),
        TEST_RUN => program::test(&from_buf(&buf), out).unwrap_or_else(host),
        RAW_TRACE => program::raw_trace(&from_buf(&buf), host),
        ATTACH | LINK => program::link_attach(cmd, &mut from_buf(&buf), mirror, host),
        _ => host(),
    }
}
