// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! BPF program loading, verifier/AOT policy, test execution, and raw-tracepoint/link dispatch.
//! Callers pass copied attributes from a validated `Call` frame.
use super::*;
use core::slice::from_raw_parts;

const SRC_SHIFT: u8 = if cfg!(target_endian = "little") { 4 } else { 0 };

unsafe extern "C" {
    fn regcomp(re: &mut [u64; 32], pattern: Name, flags: i32) -> i32;
    fn regexec(re: &mut [u64; 32], text: Name, cnt: usize, mat: &mut [i32; 2], flags: i32) -> i32;
    fn regfree(re: &mut [u64; 32]);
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
        let swap = MODULE.compare_exchange(null_mut(), module.as_raw(), AcqRel, Acquire);
        handle = swap.map_or_else(|old| old, |_| core::mem::ManuallyDrop::new(module).as_raw());
    }
    unsafe { dlsym(handle, name.as_ptr()) }
}
// Verify loaded BPF bytecode through the optional verifier backend per runtime verifier_mode.
#[cfg(feature = "verifier")]
fn verify_program(kind: i32, code: &[u8]) -> Result<(), i32> {
    const SECTIONS: [(i32, &CStr); 3] = [(1, c"uprobe"), (2, c"kprobe/"), (5, c"tracepoint")];
    let sec = some_or_return!(SECTIONS.into_iter().find(|row| row.0 == kind), Ok(())).1;
    let mode = with_config(|cfg| cfg.verifier_mode);
    return_if!(mode == 2, Ok(()));
    type Hf = extern "C" fn(u32, usize, Option<&mut MaybeUninit<i32>>) -> Name;
    type Mf = extern "C" fn(i32, Option<&mut MaybeUninit<[u32; 4]>>) -> bool;
    type Rf = unsafe extern "C" fn(*const u8, usize);
    extern "C" fn helper(grp: u32, idx: usize, out: Option<&mut MaybeUninit<i32>>) -> Name {
        let on =
            with_config(|cfg| helper_groups(cfg).get(grp.wrapping_sub(1) as usize) == Some(&true));
        let hit = on.then(|| helper_entries(grp).get(idx)).flatten();
        let ent = some_or_return!(hit, core::ptr::null());
        let _ = out.map(|slot| slot.write(ent.id as i32));
        ent.name
    }
    extern "C" fn map(fd: i32, out: Option<&mut MaybeUninit<[u32; 4]>>) -> bool {
        let at = some_or_return!(handler_fields(fd, 1, |ent| ent.attr), false);
        let _ = out.map(|dst| dst.write([at.ty as u32, at.key_size, at.value_size, at.max_ents]));
        true
    }
    unsafe extern "C" fn report(ptr: *const u8, len: usize) {
        let lvl = 3 + i32::from(with_config(|cfg| cfg.verifier_mode) == 1);
        log_output::message(lvl, unsafe { from_raw_parts(ptr, len) });
    }
    let sym = provider(c"bpftime_verify_program");
    let Some(vf) = (unsafe { symbol!(sym, (*const u64, usize, Name, Hf, Mf, Rf) -> bool) }) else {
        log_output::message(4, b"Verifier unavailable");
        return Err(-ENOSYS);
    };
    let (ptr, cnt, sp) = (code.as_ptr().cast(), code.len() / 8, sec.as_ptr());
    let ok = unsafe { vf(ptr, cnt, sp, helper, map, report) };
    (ok || mode != 1).then_some(()).ok_or(-EINVAL)
}
// Match the complete program name against BPFTIME_NOT_LOAD_PATTERN.
// The regex storage stays on the stack; libc owns its compiled state until regfree.
fn matches_not_load(name: &CStr) -> bool {
    let mut buf = [0u8; 4096];
    let ok = env(c"BPFTIME_NOT_LOAD_PATTERN", |val| join(&mut buf, &[val?]));
    let pat = some_or_return!(ok.and_then(|_| cstr(&buf)).filter(|s| !s.is_empty()), false);
    let (mut storage, mut mat) = ([0u64; 32], [0; 2]);
    let rc = unsafe { regcomp(&mut storage, pat.as_ptr(), 1) };
    return_if!(rc != 0, false);
    let rc = unsafe { regexec(&mut storage, name.as_ptr(), 1, &mut mat, 0) };
    unsafe { regfree(&mut storage) };
    rc == 0 && mat == [0, name.count_bytes() as i32]
}
// Compile through the optional LLVM AOT provider when enabled, or publish directly.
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
// Load a BPF program from validated `arg` buffers (`arg.code` readable for `arg.count`
// instructions, `arg.log` writable for `arg.log_size` bytes when non-zero).
pub(super) fn load(arg: &mut Load, size: usize, host: impl FnOnce() -> i32) -> i32 {
    let mut label = [0; 17];
    label[..16].copy_from_slice(&arg.name);
    let (name, len) = (cstr(&label).unwrap_or(c""), arg.count as usize * 8);
    return_if!(len != 0 && arg.code == 0, -EFAULT);
    // Caller-owned BPF instruction stream validated by the syscall frame.
    let read = || unsafe { from_raw_parts(arg.code as _, len) };
    let bytes = (len != 0).then(read).unwrap_or(&[]);
    let imm = |word: &[u8; 8]| i32::from_ne_bytes([word[4], word[5], word[6], word[7]]);
    if kernel() {
        let fd = if matches_not_load(name) {
            // Only the userspace copy executes the original program in this mode.
            (arg.code, arg.count) = ([0xb7u64, 0x95].as_ptr() as u64, 2);
            arg.debug_info.fill(0);
            unsafe { hooks::bpf_attr(LOAD, arg, size) }
        } else {
            host()
        };
        return fd::create(fd, |fd| {
            let store = |dst: &mut [u8]| {
                dst.copy_from_slice(bytes);
                for word in dst.as_chunks_mut::<8>().0 {
                    if word[0] == 0x18 && matches!((word[1] >> SRC_SHIFT) & 0xf, 1 | 2) {
                        let id = or_return!(query(imm(word))).id;
                        word[4..8].copy_from_slice(&id.to_ne_bytes());
                    }
                }
                store_prog(fd, dst, name, arg.ty)
            };
            return_if!(len == 0, store(&mut []));
            or_return!(linux::with_anon(len, store))
        });
    }
    #[cfg(linux_sampler)]
    if arg.ty == 26 && arg.attach == 28 && arg.attach_btf_id != 0 && arg.attach_btf_obj_fd == 0 {
        let load = |fd| bpftime_bpf_iter::load(fd, arg.attach_btf_id, arg.code, arg.count, name);
        return fd::with_iter_fd(load);
    }
    return_if!(arg.ty == 26 && arg.attach == 28, -ENOSYS);
    let vma = |wd: &[u8; 8]| wd[0] == 0x85 && (wd[1] >> SRC_SHIFT) & 0xf == 0 && imm(wd) == 180;
    if bytes.as_chunks::<8>().0.iter().any(vma) {
        return_if!(arg.log == 0 || arg.log_size == 0, -EINVAL);
        let mut msg = *b"invalid func bpf_find_vma#180\n\0";
        let cut = (msg.len() - 1).min(arg.log_size as usize - 1);
        msg[cut] = 0;
        unsafe { copy_raw(msg.as_ptr(), arg.log as _, cut + 1) };
        return -EINVAL;
    }
    #[cfg(feature = "verifier")]
    or_return!(verify_program(arg.ty, bytes));
    fd::create(bpftime_reserve_fd(), |fd| {
        store_prog(fd, bytes, name, arg.ty)
    })
}
const RUN_MODE: u8 = 3 | (cfg!(feature = "cuda") as u8) << 2 | (cfg!(feature = "rocm") as u8) << 3;

// Execute BPF_PROG_TEST_RUN over validated caller input/output buffers in `req`.
// Non-zero buffer addresses in `req` are valid for their declared byte lengths.
pub(super) fn test(req: &Run, out: impl Fn(usize, u32)) -> Option<i32> {
    return_if!(!is_program(req.fd), None);
    let ctx = req.ctx_len != 0;
    let unused = if ctx { req.data_out } else { req.ctx_out };
    return_if!(req.flags != 0 || unused != 0, Some(-EINVAL));
    let (src, len, dst, cap) = match ctx {
        true => (req.ctx, req.ctx_len, req.ctx_out, req.ctx_capacity),
        false => (req.data, req.data_len, req.data_out, req.data_capacity),
    };
    return_if!(src == 0 && len != 0, Some(-EFAULT));
    let run = |buf: &mut [u8]| {
        (!buf.is_empty()).then(|| unsafe { copy_raw(src as _, buf.as_mut_ptr(), buf.len()) });
        // A zero-size request must still pass a null pointer to the VM.
        let res = unsafe { run_program(req.fd, buf, req.repeat.max(1), RUN_MODE) };
        let (rv, time) =
            or_return!(res.map_err(|rc| Some(if rc == -ENOSPC { rc } else { -EINVAL })));
        out(4, rv as u32);
        out(36, time.min(u32::MAX as u64) as u32);
        return_if!(ctx && dst == 0, Some(0));
        let copied = if !ctx && cap == 0 { len } else { len.min(cap) };
        (dst != 0 && copied != 0)
            .then(|| unsafe { copy_raw(buf.as_ptr(), dst as _, copied as usize) });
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
    let (prog, target) = handler_fields(fd, 2, |ent| (ent.ty, ent.id))?;
    let is_bpf = |ent: &Handler| ent.ty == 2 && ent.value == utils::BPF_ENTRY as u64;
    match handler_fields(prog, 3, |ent| ent.ty)? {
        RAW_TP if target == SYS_ENTER => Some((prog, target)),
        5 if handler_fields(target, 4, is_bpf)? => Some((prog, target)),
        _ => None,
    }
}
pub(in crate::context) fn entries() -> impl Iterator<Item = (i32, i32)> {
    (3..=LAST_ENTRY.load(Acquire)).filter_map(entry)
}
pub(in crate::context) fn attach(fd: i32) -> i32 {
    (fd >= 0 && entry(fd).is_some()).then(|| LAST_ENTRY.fetch_max(fd, Release));
    fd
}
pub(super) fn raw_trace(trace: &RawTrace, host: impl FnOnce() -> i32) -> i32 {
    let prog_type = some_or_return!(handler_fields(trace.prog, 3, |ent| ent.ty), host());
    return_if!(prog_type != RAW_TP, -EINVAL);
    // Page-clamped reads: a terminated shorter name must not touch the next page.
    let (mut buf, mut off) = ([0u8; 10], 0);
    while off < buf.len() {
        let addr = trace.name.wrapping_add(off as u64);
        let n = (buf.len() - off).min(4096 - (addr as usize & 4095));
        let chunk = &mut buf[..n];
        return_if!(!linux::vm_read(getpid(), addr, chunk), -EFAULT);
        return_if!(chunk != &b"sys_enter\0"[off..off + chunk.len()], host());
        off += chunk.len();
    }
    attach(create_link(-1, trace.prog, SYS_ENTER, 0, 0))
}
pub(super) fn enter(cmd: i32, addr: u64, size: usize, tid: u32) {
    // An active execution already has a tail-call cache on this thread.
    let state = some_or_return!(thread_state());
    return_if!(!state.cache.get().is_null());
    let enabled = |id| id <= 0 || id == tid as i32 || (tid == 0 && id == identity() as i32);
    // A notification worker runs on behalf of the blocked syscall thread.
    let saved = state.caller.replace(tid);
    for (prog, target) in entries() {
        let raw_tp = target == SYS_ENTER;
        if raw_tp || enabled_event_target(target).is_some_and(enabled) {
            let sp = u64::from(raw_tp) * (ZERO_STACK.as_ptr() as u64 + 4096);
            let mut ctx = [sp, BPF as _, cmd as _, addr, size as _, 0, 0, 0].map(u64::to_ne_bytes);
            let len = if raw_tp { 16 } else { 64 };
            let _ = unsafe { run_program(prog, &mut ctx.as_flattened_mut()[..len], 1, RUN_MODE) };
        }
    }
    state.caller.set(saved);
}
pub(super) fn link_attach(cmd: i32, link: &mut Link, kern: bool, fwd: impl FnOnce() -> i32) -> i32 {
    // BPF_PROG_ATTACH reverses the first two fields of BPF_LINK_CREATE.
    if cmd == ATTACH {
        return_if!(kern && !is_perf_event(link.prog), fwd());
        return attach(attach_link(-1, link.prog, link.target, None, 0));
    }
    return_if!(kern && !is_perf_event(link.target), fwd());
    #[cfg(linux_sampler)]
    if !kern && link.kind == 28 {
        return_if!(link.flags != 0 || link.target != 0, -EINVAL);
        let iter = |fd| bpftime_bpf_iter::link(fd, link.prog, link.cookie, link.iter_info_len);
        let rc = fd::with_iter_fd(iter);
        return_if!(rc != -ENOSYS, rc);
    }
    // The runtime validates both fds and reads the perf cookie.
    attach(create_link(
        -1,
        link.prog,
        link.target,
        link.kind as u32,
        link.cookie,
    ))
}
#[cfg(all(test, native_tests))]
use {core::mem::zeroed, hooks::close};
#[cfg(all(test, native_tests))]
mod tests;
