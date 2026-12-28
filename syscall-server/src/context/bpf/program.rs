// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! BPF program loading, test execution, and raw-tracepoint/link dispatch.
//! Callers pass copied attributes from a validated `Call` frame.
use super::*;
use core::sync::atomic::AtomicI32;

const SRC_SHIFT: u8 = if cfg!(target_endian = "little") { 4 } else { 0 };

unsafe extern "C" {
    fn regcomp(re: Ptr, pattern: Name, flags: i32) -> i32;
    fn regexec(re: Ptr, text: Name, n: usize, m: &mut [i32; 2], flags: i32) -> i32;
    fn regfree(re: Ptr);
}
// Optional providers live beside the preload library. Resolve them only when
// a request actually needs a compiler or a verifier.
#[cfg(any(feature = "llvm-aot", feature = "verifier"))]
fn provider(name: &CStr) -> Ptr {
    use bpftime_attach_common::linux::{dlsym, DlHandle};
    use core::sync::atomic::AtomicPtr;
    static MODULE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    // SAFETY: the winning dlopen reference lives for the process. Only
    // the redundant reference from a concurrent open is released.
    let mut handle = MODULE.load(Acquire);
    if handle.is_null() {
        let so = c"$ORIGIN/libbpftime-syscall-backends.so";
        let module = some_or_return!(unsafe { DlHandle::open(so, 2) }, null_mut());
        handle = module.as_raw();
        match MODULE.compare_exchange(null_mut(), handle, AcqRel, Acquire) {
            Ok(_) => core::mem::forget(module),
            Err(old) => handle = old,
        }
    }
    unsafe { dlsym(handle, name.as_ptr()) }
}
#[cfg(feature = "verifier")]
fn verify_program(kind: i32, code: &[u8]) -> Result<(), i32> {
    let sec = match kind {
        1 => c"uprobe",
        2 => c"kprobe/",
        5 => c"tracepoint",
        _ => return Ok(()),
    };
    let mode = with_config(|cfg| cfg.verifier_mode);
    return_if!(mode == 2, Ok(()));
    type Hf = extern "C" fn(u32, usize, Option<&mut MaybeUninit<i32>>) -> Name;
    type Mf = extern "C" fn(i32, Option<&mut MaybeUninit<[u32; 4]>>) -> bool;
    type Rf = unsafe extern "C" fn(*const u8, usize);
    extern "C" fn helper(grp: u32, idx: usize, out: Option<&mut MaybeUninit<i32>>) -> Name {
        let on =
            with_config(|cfg| helper_groups(cfg).get(grp.wrapping_sub(1) as usize) == Some(&true));
        let entry = some_or_return!(
            on.then(|| helper_entries(grp).get(idx)).flatten(),
            core::ptr::null()
        );
        if let Some(slot) = out {
            slot.write(entry.id as i32);
        }
        entry.name
    }
    extern "C" fn map(fd: i32, out: Option<&mut MaybeUninit<[u32; 4]>>) -> bool {
        let md = some_or_return!(handler_fields(fd, 1, |hdl| hdl.attr), false);
        if let Some(slot) = out {
            slot.write([md.ty as u32, md.key_size, md.value_size, md.max_ents]);
        }
        true
    }
    unsafe extern "C" fn report(ptr: *const u8, len: usize) {
        let lvl = 3 + i32::from(with_config(|cfg| cfg.verifier_mode) == 1);
        log_output::message(lvl, unsafe { core::slice::from_raw_parts(ptr, len) });
    }
    let sym = provider(c"bpftime_verify_program");
    let Some(fun) = (unsafe { symbol!(sym, (*const u64, usize, Name, Hf, Mf, Rf) -> bool) }) else {
        log_output::message(4, b"Verifier unavailable");
        return Err(-38);
    };
    let (ptr, cnt) = (code.as_ptr().cast(), code.len() / 8);
    let ok = unsafe { fun(ptr, cnt, sec.as_ptr(), helper, map, report) };
    (ok || mode != 1).then_some(()).ok_or(-EINVAL)
}
// Match the complete program name. The regex storage stays on the stack;
// libc owns its compiled representation until regfree.
fn matches_not_load(name: &CStr) -> bool {
    // regcomp requires the terminator, which is outside the byte view returned by env.
    let pat = unsafe { bpftime_runtime::sys::os::getenv(c"BPFTIME_NOT_LOAD_PATTERN".as_ptr()) };
    return_if!(pat.is_null() || unsafe { *pat } == 0, false);
    let (mut storage, mut m) = ([0u64; 32], [0; 2]);
    let re = storage.as_mut_ptr().cast();
    return_if!(unsafe { regcomp(re, pat, 1) } != 0, false);
    let rc = unsafe { regexec(re, name.as_ptr(), 1, &mut m, 0) };
    unsafe { regfree(re) };
    rc == 0 && m == [0, name.count_bytes() as i32]
}
fn store_prog(fd: i32, code: &[u8], name: &CStr, ty: i32) -> i32 {
    #[cfg(feature = "llvm-aot")]
    if code.len() >= 8 && with_config(|cfg| cfg.jit_enabled) {
        use core::{ptr::NonNull, slice::from_raw_parts as slice};
        type Bytes = *const u8;
        type Done = unsafe extern "C" fn(Ptr, Bytes, usize, Bytes, usize) -> i32;
        unsafe extern "C" fn done(ctx: Ptr, ins: Bytes, il: usize, obj: Bytes, ol: usize) -> i32 {
            let &(prog_fd, label, prog_ty) = unsafe { &*ctx.cast::<(i32, &[u8], i32)>() };
            let span = |ptr: Bytes, len| NonNull::new(ptr.cast_mut()).filter(|_| len != 0);
            let insns = span(ins, il).map_or(&[][..], |nn| unsafe { slice(nn.as_ptr(), il) });
            let extra = span(obj, ol).map_or(&[][..], |nn| unsafe { slice(nn.as_ptr(), ol) });
            publish_program(prog_fd, insns, label, prog_ty, extra)
        }
        let (cuda, rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
        if device_program(name.to_bytes(), cuda, rocm) == (false, false) {
            let sym = provider(c"bpftime_compile_prog");
            let fun = unsafe { symbol!(sym, (Bytes, usize, Ptr, Done) -> i32) };
            let fun = some_or_return!(fun, -38);
            let mut ctx = (fd, name.to_bytes(), ty);
            let arg = core::ptr::from_mut(&mut ctx).cast();
            return unsafe { fun(code.as_ptr(), code.len(), arg, done) };
        }
    }
    publish_program(fd, code, name.to_bytes(), ty, &[])
}
/// # Safety
/// `arg.code` must be readable for `arg.count` instructions, and `arg.log` writable for
/// `arg.log_size` bytes when non-null (guaranteed by a validated `Call`).
pub(super) fn load(arg: &mut Load, size: usize, host: impl FnOnce() -> i32) -> i32 {
    return_if!(arg.count != 0 && arg.code.is_null(), -EFAULT);
    let mut label = [0; 17];
    label[..16].copy_from_slice(&arg.name);
    let (name, len) = (cstr(&label).unwrap_or(c""), arg.count as usize * 8);
    let b = match len {
        0 => &[],
        _ => unsafe { core::slice::from_raw_parts(arg.code.cast(), len) },
    };
    let imm = |w: &[u8; 8]| i32::from_ne_bytes([w[4], w[5], w[6], w[7]]);
    if kernel() {
        let stub = [0xb7u64, 0x95];
        let fd = if matches_not_load(name) {
            // Only the userspace copy executes the original program in this mode.
            (arg.code, arg.count) = (stub.as_ptr().cast(), 2);
            arg.debug_info.fill(0);
            unsafe { forward(LOAD, core::ptr::from_mut(arg).cast(), size) }
        } else {
            host()
        };
        return fd::create(fd, |fd| {
            let store = |dst: &mut [u8]| {
                dst.copy_from_slice(b);
                for w in dst.as_chunks_mut::<8>().0 {
                    if w[0] == 0x18 && matches!((w[1] >> SRC_SHIFT) & 0xf, 1 | 2) {
                        let id = or_return!(query(imm(w))).id;
                        w[4..8].copy_from_slice(&id.to_ne_bytes());
                    }
                }
                store_prog(fd, dst, name, arg.ty)
            };
            return_if!(len == 0, store(&mut []));
            or_return!(linux::with_anon(len, store))
        });
    }
    #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
    if arg.ty == 26 && arg.attach == 28 && arg.attach_btf_id != 0 && arg.attach_btf_obj_fd == 0 {
        let f =
            |fd| bpftime_bpf_iter::load(fd, arg.attach_btf_id, arg.code as u64, arg.count, name);
        let rc = fd::with_iter_fd(f);
        return_if!(rc != -ENOSYS, rc);
    }
    let vma = |w: &[u8; 8]| w[0] == 0x85 && (w[1] >> SRC_SHIFT) & 0xf == 0 && imm(w) == 180;
    if b.as_chunks::<8>().0.iter().any(vma) {
        return_if!(arg.log.is_null() || arg.log_size == 0, -EINVAL);
        let msg = b"invalid func bpf_find_vma#180\n";
        let k = msg.len().min(arg.log_size as usize - 1);
        unsafe { copy_nonoverlapping(msg.as_ptr(), arg.log, k) };
        unsafe { arg.log.add(k).write(0) };
        return -EINVAL;
    }
    #[cfg(feature = "verifier")]
    or_return!(verify_program(arg.ty, b));
    fd::create(fd::reserve(3), |fd| store_prog(fd, b, name, arg.ty))
}
const RUN_MODE: u8 =
    3 | ((cfg!(feature = "cuda") as u8) << 2) | ((cfg!(feature = "rocm") as u8) << 3);

/// # Safety
/// Non-null input/output buffers in `a` must be valid for their declared lengths
/// (guaranteed by a validated `Call`).
pub(super) fn test(a: &Run, out: impl Fn(usize, u32)) -> Option<i32> {
    return_if!(!is_program(a.fd), None);
    let ctx = a.ctx_len != 0;
    let unused = if ctx { a.data_out } else { a.ctx_out };
    return_if!(a.flags != 0 || !unused.is_null(), Some(-EINVAL));
    let (p, len, dst, cap) = match ctx {
        true => (a.ctx, a.ctx_len, a.ctx_out, a.ctx_capacity),
        false => (a.data, a.data_len, a.data_out, a.data_capacity),
    };
    return_if!(p.is_null() && len != 0, Some(-EFAULT));
    let run = |m: &mut [u8]| {
        (!m.is_empty()).then(|| unsafe { copy_nonoverlapping(p, m.as_mut_ptr(), m.len()) });
        // A zero-size request must still pass a null pointer to the VM.
        let res = unsafe { run_program(a.fd, m, a.repeat.max(1), RUN_MODE) };
        let (rv, time) =
            or_return!(res.map_err(|rc| Some(if rc == -ENOSPC { rc } else { -EINVAL })));
        out(4, rv as u32);
        out(36, time.min(u32::MAX as u64) as u32);
        return_if!(ctx && dst.is_null(), Some(0));
        let copied = if !ctx && cap == 0 { len } else { len.min(cap) };
        if !dst.is_null() && copied != 0 {
            unsafe { copy_nonoverlapping(m.as_ptr(), dst, copied as usize) };
        }
        out(if ctx { 44 } else { 12 }, len);
        Some(if copied < len { -ENOSPC } else { 0 })
    };
    return_if!(len == 0, run(&mut []));
    or_return!(linux::with_anon(len as usize, run).map_err(Some))
}

// A raw tracepoint has no perf event fd. Keep the attachment in the
// ordinary link table so close and program teardown both detach it.
const SYS_ENTER: i32 = -1;
const RAW_TP: i32 = 17;
// Bound the search by attachments made here, not the shared table capacity.
// Always resolve the live link again, including after fd reuse.
static LAST_ENTRY: AtomicI32 = AtomicI32::new(0);
pub(in crate::context) fn entry(fd: i32) -> Option<(i32, i32)> {
    let (prog, target) = handler_fields(fd, 2, |h| (h.ty, h.id))?;
    let matched = match handler_fields(prog, 3, |h| h.ty)? {
        RAW_TP => target == SYS_ENTER,
        5 => handler_fields(target, 4, |h| {
            h.ty == 2 && h.value == utils::BPF_ENTRY as u64
        })?,
        _ => false,
    };
    matched.then_some((prog, target))
}
pub(in crate::context) fn entries() -> impl Iterator<Item = (i32, i32)> {
    (3..=LAST_ENTRY.load(Acquire)).filter_map(entry)
}
pub(in crate::context) fn attach(fd: i32) -> i32 {
    return_if!(fd < 0 || entry(fd).is_none(), fd);
    LAST_ENTRY.fetch_max(fd, Release);
    fd
}
pub(super) fn raw_trace(r: &RawTrace, host: impl FnOnce() -> i32) -> i32 {
    return_if!(unsafe { opt_cstr(r.name) } != Some(c"sys_enter"), host());
    return_if!(handler_fields(r.prog, 3, |h| h.ty) != Some(RAW_TP), -EINVAL);
    attach(create_link(-1, r.prog, SYS_ENTER, 0, 0))
}
pub(super) fn enter(cmd: i32, p: Ptr, n: usize, tid: u32) {
    // An active execution already has a tail-call cache on this thread.
    let state = some_or_return!(thread_state());
    return_if!(!state.cache.get().is_null());
    let enabled = |id| id <= 0 || id == tid as i32 || (tid == 0 && id == identity() as i32);
    // A notification worker runs on behalf of the blocked syscall thread.
    let saved = state.caller.replace(tid);
    for (prog, target) in entries() {
        let raw = target == SYS_ENTER;
        if !raw && !enabled_event_target(target).is_some_and(enabled) {
            continue;
        }
        let top = ZERO_STACK.as_ptr() as u64 + 4096;
        let sp = if raw { top } else { 0 };
        let mut ctx = [sp, BPF as _, cmd as _, p as _, n as _, 0, 0, 0].map(u64::to_ne_bytes);
        let len = if raw { 16 } else { 64 };
        let _ = unsafe { run_program(prog, &mut ctx.as_flattened_mut()[..len], 1, RUN_MODE) };
    }
    state.caller.set(saved);
}
pub(super) fn link_attach(cmd: i32, l: &mut Link, mirror: bool, host: impl FnOnce() -> i32) -> i32 {
    // BPF_PROG_ATTACH reverses the first two fields of BPF_LINK_CREATE.
    let target = if cmd == ATTACH { l.prog } else { l.target };
    return_if!(mirror && !is_perf_event(target), host());
    if cmd == ATTACH {
        return attach(attach_link(-1, target, l.target, None, 0));
    }
    #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
    if !mirror && l.kind == 28 {
        return_if!(l.flags != 0 || l.target != 0, -EINVAL);
        let f = |fd| bpftime_bpf_iter::link(fd, l.prog, l.cookie, l.iter_info_len);
        let rc = fd::with_iter_fd(f);
        return_if!(rc != -ENOSYS, rc);
    }
    // The runtime validates both fds and reads the perf cookie.
    attach(create_link(-1, l.prog, l.target, l.kind as u32, l.cookie))
}
#[cfg(all(test, native_tests))]
use {core::mem::zeroed, hooks::close};
#[cfg(all(test, native_tests))]
mod tests;
