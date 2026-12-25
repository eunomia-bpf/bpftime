// SPDX-License-Identifier: MIT
use super::*;

syscall_attrs! {
    pub(super) Load {
        ty: i32, count: u32, code: *const Insn, license: Name,
        level: u32, log_size: u32, log: *mut u8, version: u32, flags: u32,
        name: [u8; 16], ifindex: u32, attach: u32, btf: u32,
        // Function and line info (record sizes, pointers and counts).
        debug_info: [u32; 8], attach_btf_id: u32, attach_btf_obj_fd: u32,
    }
    pub(super) Run {
        fd: i32, retval: u32, data_len: u32, data_capacity: u32,
        data: *mut u8, data_out: *mut u8, repeat: u32, duration: u32,
        ctx_len: u32, ctx_capacity: u32, ctx: *mut u8, ctx_out: *mut u8, flags: u32,
    }
}

// Optional providers live beside the preload library. Resolve them only when
// a request actually needs a compiler or a verifier.
#[cfg(any(feature = "llvm-aot", feature = "verifier"))]
fn provider(name: &CStr) -> Ptr {
    use bpftime_attach_common::linux::DlHandle;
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
fn verify(kind: i32, code: &[u8]) -> Result<(), i32> {
    let section = match kind {
        1 => c"uprobe",
        2 => c"kprobe/",
        5 => c"tracepoint",
        _ => return Ok(()),
    };
    let mode = unsafe { (*bpftime_config()).verifier_mode };
    return_if!(mode == 2, Ok(()));
    type Helper = unsafe extern "C" fn(u32, usize, *mut i32) -> Name;
    type Map = unsafe extern "C" fn(i32, *mut [u32; 4]) -> bool;
    type Report = unsafe extern "C" fn(*const u8, usize);
    unsafe extern "C" fn helper(group: u32, i: usize, id: *mut i32) -> Name {
        let cfg = unsafe { &*bpftime_config() };
        let h = match group {
            1 if cfg.enable_kernel_helper_group => helper_entries(1),
            2 if cfg.enable_shm_maps_helper_group => helper_entries(2),
            3 if cfg.enable_ufunc_helper_group => helper_entries(3),
            _ => return null(),
        };
        let h = some_or_return!(h.get(i), null());
        unsafe { id.write(h.id as i32) };
        h.name
    }
    unsafe extern "C" fn map(fd: i32, out: *mut [u32; 4]) -> bool {
        let a = some_or_return!(handler_fields(fd, 1, |h| h.attr), false);
        unsafe { out.write([a.ty as u32, a.key_size, a.value_size, a.max_ents]) };
        true
    }
    unsafe extern "C" fn report(p: *const u8, n: usize) {
        let strict = unsafe { (*bpftime_config()).verifier_mode } == 1;
        let level = if strict { 4 } else { 3 };
        log_output::message(level, unsafe { core::slice::from_raw_parts(p, n) })
    }
    let p = provider(c"bpftime_verify_program");
    let f = unsafe { symbol!(p, (*const u64, usize, Name, Helper, Map, Report) -> bool) };
    let Some(f) = f else {
        log_output::message(4, b"Verifier unavailable");
        return Err(-ENOSYS);
    };
    let (raw, n) = (code.as_ptr().cast(), code.len() / size_of::<Insn>());
    let valid = unsafe { f(raw, n, section.as_ptr(), helper, map, report) };
    (valid || mode != 1).then_some(()).ok_or(-EINVAL)
}

// Match the complete program name. The regex storage stays on the stack;
// libc owns its compiled representation until regfree.
fn matches_name(name: &CStr) -> bool {
    unsafe extern "C" {
        fn regcomp(re: Ptr, pattern: Name, flags: i32) -> i32;
        fn regexec(re: Ptr, text: Name, n: usize, m: &mut [i32; 2], flags: i32) -> i32;
        fn regfree(re: Ptr);
    }
    // regcomp requires the terminator, which is outside the byte view returned by env.
    let mut storage = [0u64; 32];
    let re = storage.as_mut_ptr().cast();
    let pattern = unsafe { getenv(c"BPFTIME_NOT_LOAD_PATTERN".as_ptr()) };
    return_if!(pattern.is_null() || unsafe { *pattern } == 0, false);
    return_if!(unsafe { regcomp(re, pattern, 1) } != 0, false);
    let mut m = [0; 2];
    let rc = unsafe { regexec(re, name.as_ptr(), 1, &mut m, 0) };
    unsafe { regfree(re) };
    rc == 0 && m == [0, name.count_bytes() as i32]
}

fn publish(fd: i32, code: &[u8], name: &CStr, ty: i32) -> i32 {
    let (ptr, n) = (code.as_ptr(), code.len() / size_of::<Insn>());
    #[cfg(feature = "llvm-aot")]
    if n != 0 && unsafe { (*bpftime_config()).jit_enabled } {
        let (cuda, rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
        if bpftime_attach_common::device_program(name.to_bytes(), cuda, rocm) == (false, false) {
            type Pub =
                unsafe extern "C" fn(i32, *const u8, usize, Name, i32, *const u8, usize) -> i32;
            let p = provider(c"bpftime_compile_prog");
            let f = unsafe { symbol!(p, (i32, *const u8, usize, Name, i32, Pub) -> i32) };
            let f = some_or_return!(f, -ENOSYS);
            return unsafe { f(fd, ptr, n, name.as_ptr(), ty, bpftime_publish_prog) };
        }
    }
    unsafe { bpftime_progs_create(fd, ptr, n, name.as_ptr(), ty) }
}

/// # Safety
/// `arg` must point to a valid `Load` attr, `original` must be readable for `n` bytes,
/// `arg.code` must be readable for `arg.count` instructions, and `arg.log` writable for `log_size`.
pub(super) unsafe fn load(arg: *mut Load, original: Ptr, n: usize, size: usize) -> i32 {
    let a = unsafe { &mut *arg };
    let (ty, count, code) = (a.ty, a.count as usize, a.code);
    return_if!(count != 0 && code.is_null(), -EFAULT);
    let slice = |p: *const u8| match count {
        0 => &[][..],
        n => unsafe { core::slice::from_raw_parts(p, n * size_of::<Insn>()) },
    };
    let bytes = slice(code.cast());
    let mut label = [0; 17];
    label[..16].copy_from_slice(&a.name);
    let name = cstr(&label).unwrap_or(c"");
    let mut insns = (0..count).map(|i| unsafe { code.add(i).read_unaligned() });
    if kernel() {
        let fd = if matches_name(name) {
            // Only the userspace copy executes the original program in this mode.
            let stub = [0xb7u64, 0x95];
            (a.code, a.count) = (stub.as_ptr().cast(), 2);
            a.debug_info.fill(0);
            unsafe { forward(LOAD, arg.cast(), size) }
        } else {
            unsafe { forward(LOAD, original, n) }
        };
        return fd::create(fd, |fd| {
            let buf = or_return!(buffer(bytes.len()));
            let dst = buf.as_ref().map_or(null_mut(), MappedRegion::as_ptr);
            for (i, mut insn) in insns.enumerate() {
                if insn.code == 0x18 && matches!(insn.src(), 1 | 2) {
                    insn.imm = or_return!(query(insn.imm)).id;
                }
                unsafe { dst.cast::<Insn>().add(i).write(insn) };
            }
            publish(fd, slice(dst), name, ty)
        });
    }
    #[cfg(all(linux_sampler, feature = "bpftime_kernel_user_map"))]
    if a.ty == 26 && a.attach == 28 && a.attach_btf_id != 0 && a.attach_btf_obj_fd == 0 {
        let rc = fd::with_iter_fd(|fd| {
            bpftime_bpf_iter::load(fd, a.attach_btf_id, a.code as u64, a.count, name)
        });
        return_if!(rc != -ENOSYS, rc);
    }
    if insns.any(|insn| insn.code == 0x85 && insn.src() == 0 && insn.imm == 180) {
        return_if!(a.log.is_null() || a.log_size == 0, -EINVAL);
        let msg = b"invalid func bpf_find_vma#180\n";
        let len = msg.len().min(a.log_size as usize - 1);
        unsafe { copy_nonoverlapping(msg.as_ptr(), a.log, len) };
        unsafe { a.log.add(len).write(0) };
        return -EINVAL;
    }
    #[cfg(feature = "verifier")]
    or_return!(verify(a.ty, bytes));
    fd::with_fd(|fd| publish(fd, bytes, name, a.ty))
}

// Return the program result and the average execution time in nanoseconds.
type RunResult = Result<(u32, u32), i32>;
pub(super) fn execute(fd: i32, mem: Option<&mut [u8]>, repeat: u32) -> RunResult {
    let h = handler_fields(fd, 3, Handler::snapshot).ok_or(-EINVAL)?;
    let insns = h.data();
    let valid = !insns.is_null() && h.aux != 0 && h.len / 8 == h.aux;
    return_if!(!valid, Err(-EINVAL));
    let cpu = execution_tls().ok_or(-ENOSPC)?;
    let tls = helper_tls();
    return_if!(tls.is_null(), Err(-ENOSPC));
    // The VM may relocate instructions. Never modify the shared handler.
    let code = MappedRegion::writable(h.len)?;
    unsafe { copy_nonoverlapping(insns, code.as_ptr().cast(), h.len) };
    let mut prog: ProgState = unsafe { zeroed() };
    prog.owner = (&raw const prog).cast();
    (prog.name, prog.data, prog.count) = (h.name.as_ptr(), code.as_ptr(), h.aux);
    (prog.cuda, prog.rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
    unsafe { rs_prog_init(&mut prog, (*bpftime_config()).vm_name.as_ptr()) };
    prog.fd = fd;
    let (ptr, len) = mem.map_or((null_mut(), 0), |s| (s.as_mut_ptr().cast(), s.len()));
    let result = if unsafe { load_program(&mut prog) } < 0 {
        Err(-EINVAL)
    } else {
        let outer = cpu.enter(false);
        let mut head = null();
        let prev = unsafe { core::ptr::replace(&raw mut (*tls).cache, &raw mut head) };
        let mut retval = 0;
        let start = clock(1);
        let ok = (0..repeat)
            .all(|_| unsafe { rs_exec(&prog, ptr, len, &mut retval, false, null_mut()) >= 0 });
        let elapsed = clock(1).wrapping_sub(start) / u64::from(repeat.max(1));
        unsafe { (*tls).cache = prev };
        unsafe { drop_targets(head.cast()) };
        outer.then(|| cpu.leave());
        ok.then_some((retval as u32, elapsed.min(u32::MAX.into()) as u32))
            .ok_or(-EINVAL)
    };
    unsafe { rs_prog_unload(&mut prog, true) };
    result
}

/// # Safety
/// Non-null input/output buffers in `a` must be valid for their declared lengths.
pub(super) unsafe fn test(a: &Run, out: impl Fn(usize, u32)) -> Option<i32> {
    return_if!(!is_program(a.fd), None);
    let ctx = a.ctx_len != 0;
    let unused = if ctx { a.data_out } else { a.ctx_out };
    return_if!(a.flags != 0 || !unused.is_null(), Some(-EINVAL));
    let (p, len, dst, cap) = if ctx {
        (a.ctx, a.ctx_len, a.ctx_out, a.ctx_capacity)
    } else {
        (a.data, a.data_len, a.data_out, a.data_capacity)
    };
    return_if!(p.is_null() && len != 0, Some(-EFAULT));
    let buf = or_return!(buffer(len as usize).map_err(Some));
    let mem = buf.as_ref().map(|m| unsafe {
        copy_nonoverlapping(p, m.as_ptr(), len as usize);
        core::slice::from_raw_parts_mut(m.as_ptr(), len as usize)
    });
    let (retval, time) = or_return!(execute(a.fd, mem, a.repeat.max(1)).map_err(Some));
    out(4, retval);
    out(36, time);
    return_if!(ctx && dst.is_null(), Some(0));
    let copied = if !ctx && cap == 0 { len } else { len.min(cap) };
    if let Some(m) = buf.as_ref().filter(|_| !dst.is_null() && copied != 0) {
        unsafe { copy_nonoverlapping(m.as_ptr(), dst, copied as usize) }
    }
    out(if ctx { 44 } else { 12 }, len);
    Some(if copied < len { -ENOSPC } else { 0 })
}

#[cfg(all(test, native_tests))]
mod tests;
