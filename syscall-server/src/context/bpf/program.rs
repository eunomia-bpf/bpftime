// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! BPF program loading, test execution, and raw-tracepoint/link dispatch.
//! Callers pass copied attributes from a validated `Call` frame.
use super::*;
use core::ptr::null;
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
    let mode = unsafe { (*bpftime_config()).verifier_mode };
    return_if!(mode == 2, Ok(()));
    type H = unsafe extern "C" fn(u32, usize, *mut i32) -> Name;
    type M = unsafe extern "C" fn(i32, *mut [u32; 4]) -> bool;
    type R = unsafe extern "C" fn(*const u8, usize);
    unsafe extern "C" fn helper(g: u32, i: usize, id: *mut i32) -> Name {
        let c = unsafe { &*bpftime_config() };
        let ok = (g == 1 && c.enable_kernel_helper_group)
            || (g == 2 && c.enable_shm_maps_helper_group)
            || (g == 3 && c.enable_ufunc_helper_group);
        let h = some_or_return!(ok.then(|| helper_entries(g).get(i)).flatten(), null());
        unsafe { id.write(h.id as i32) };
        h.name
    }
    unsafe extern "C" fn map(fd: i32, out: *mut [u32; 4]) -> bool {
        let a = some_or_return!(handler_fields(fd, 1, |h| h.attr), false);
        unsafe { out.write([a.ty as u32, a.key_size, a.value_size, a.max_ents]) };
        true
    }
    unsafe extern "C" fn report(p: *const u8, n: usize) {
        let lvl = 3 + i32::from(unsafe { (*bpftime_config()).verifier_mode } == 1);
        log_output::message(lvl, unsafe { core::slice::from_raw_parts(p, n) });
    }
    let p = provider(c"bpftime_verify_program");
    let Some(f) = (unsafe { symbol!(p, (*const u64, usize, Name, H, M, R) -> bool) }) else {
        log_output::message(4, b"Verifier unavailable");
        return Err(-38);
    };
    let (ptr, n) = (code.as_ptr().cast(), code.len() / 8);
    let ok = unsafe { f(ptr, n, sec.as_ptr(), helper, map, report) };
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
    let (ptr, n) = (code.as_ptr(), code.len() / 8);
    #[cfg(feature = "llvm-aot")]
    type P = unsafe extern "C" fn(i32, *const u8, usize, Name, i32, *const u8, usize) -> i32;
    #[cfg(feature = "llvm-aot")]
    if n != 0 && unsafe { (*bpftime_config()).jit_enabled } {
        let (cuda, rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
        if device_program(name.to_bytes(), cuda, rocm) == (false, false) {
            let p = provider(c"bpftime_compile_prog");
            let f = unsafe { symbol!(p, (i32, *const u8, usize, Name, i32, P) -> i32) };
            let f = some_or_return!(f, -38);
            return unsafe { f(fd, ptr, n, name.as_ptr(), ty, bpftime_publish_prog) };
        }
    }
    unsafe { bpftime_progs_create(fd, ptr, n, name.as_ptr(), ty) }
}
// Return the program result and the average execution time in nanoseconds.
fn execute(fd: i32, mem: Option<&mut [u8]>, repeat: u32) -> Result<(u32, u32), i32> {
    let h = handler_fields(fd, 3, Handler::snapshot).ok_or(-EINVAL)?;
    return_if!(
        h.data().is_null() || h.aux == 0 || h.len / 8 != h.aux,
        Err(-EINVAL)
    );
    let (cpu, tls) = (execution_tls().ok_or(-ENOSPC)?, helper_tls());
    return_if!(tls.is_null(), Err(-ENOSPC));
    // The VM may relocate instructions. Never modify the shared handler.
    let code = MappedRegion::writable(h.len)?;
    unsafe { copy_nonoverlapping(h.data(), code.as_ptr().cast(), h.len) };
    let mut prog: ProgState = unsafe { core::mem::zeroed() };
    prog.owner = (&raw const prog).cast();
    (prog.name, prog.data, prog.count) = (h.name.as_ptr(), code.as_ptr(), h.aux);
    (prog.cuda, prog.rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
    unsafe { rs_prog_init(&mut prog, (*bpftime_config()).vm_name.as_ptr()) };
    prog.fd = fd;
    let (ptr, len) = mem.map_or((null_mut(), 0), |s| (s.as_mut_ptr().cast(), s.len()));
    let mut result = Err(-EINVAL);
    if unsafe { load_program(&mut prog) } >= 0 {
        let (outer, mut head, mut rv, start) = (cpu.enter(false), null(), 0, clock(1));
        let prev = unsafe { core::ptr::replace(&raw mut (*tls).cache, &raw mut head) };
        let run = |_| unsafe { rs_exec(&prog, ptr, len, &mut rv, false, null_mut()) >= 0 };
        let ok = (0..repeat).all(run);
        let dt = (clock(1).wrapping_sub(start) / u64::from(repeat.max(1))).min(u32::MAX as u64);
        unsafe { (*tls).cache = prev };
        unsafe { drop_targets(head.cast()) };
        outer.then(|| cpu.leave());
        result = ok.then_some((rv as u32, dt as u32)).ok_or(-EINVAL);
    }
    rs_prog_unload(&mut prog, true);
    result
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
        let arg = (!m.is_empty()).then_some(&mut *m);
        let (rv, time) = or_return!(execute(a.fd, arg, a.repeat.max(1)).map_err(Some));
        out(4, rv);
        out(36, time);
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
    attach(unsafe { bpftime_link_create(-1, [r.prog, SYS_ENTER, 0].as_mut_ptr().cast()) })
}
pub(super) fn enter(cmd: i32, p: Ptr, n: usize, tid: u32) {
    // An active execution already has a tail-call cache on this thread.
    let tls = helper_tls();
    return_if!(tls.is_null() || !unsafe { (*tls).cache }.is_null());
    let enabled = |id| id <= 0 || id == tid as i32 || (tid == 0 && id == identity() as i32);
    // A notification worker runs on behalf of the blocked syscall thread.
    let saved = unsafe { core::ptr::replace(&raw mut (*tls).caller, tid) };
    for (prog, target) in entries() {
        let raw = target == SYS_ENTER;
        if !raw && !enabled_event_target(target).is_some_and(enabled) {
            continue;
        }
        let top = ZERO_STACK.as_ptr() as u64 + 4096;
        let sp = if raw { top } else { 0 };
        let mut ctx = [sp, BPF as _, cmd as _, p as _, n as _, 0, 0, 0].map(u64::to_ne_bytes);
        let len = if raw { 16 } else { 64 };
        let _ = execute(prog, Some(&mut ctx.as_flattened_mut()[..len]), 1);
    }
    unsafe { (*tls).caller = saved };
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
    attach(unsafe { bpftime_link_create(-1, core::ptr::from_mut(l).cast()) })
}
#[cfg(all(test, native_tests))]
use {core::mem::zeroed, hooks::close};
#[cfg(all(test, native_tests))]
mod tests;
