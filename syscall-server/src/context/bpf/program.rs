// SPDX-License-Identifier: MIT
use super::*;
use bpftime_vm::Insn;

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

// Match the complete program name. The regex storage stays on the stack;
// libc owns its compiled representation until regfree.
fn matches_name(name: &CStr) -> bool {
    unsafe extern "C" {
        fn getenv(key: Name) -> Name;
        fn regcomp(re: Ptr, pattern: Name, flags: i32) -> i32;
        fn regexec(re: Ptr, text: Name, n: usize, m: &mut [i32; 2], flags: i32) -> i32;
        fn regfree(re: Ptr);
    }
    // regcomp requires the terminator, which is outside the byte view returned by env.
    let mut storage = [0u64; 32];
    let re = storage.as_mut_ptr().cast();
    unsafe {
        let pattern = getenv(c"BPFTIME_NOT_LOAD_PATTERN".as_ptr());
        return_if!(pattern.is_null() || *pattern == 0, false);
        return_if!(regcomp(re, pattern, 1) != 0, false);
        let mut m = [0; 2];
        let rc = regexec(re, name.as_ptr(), 1, &mut m, 0);
        regfree(re);
        rc == 0 && m == [0, name.count_bytes() as i32]
    }
}
unsafe fn publish(fd: i32, code: *const Insn, n: usize, name: &CStr, ty: i32) -> i32 {
    #[cfg(feature = "llvm-aot")]
    if n != 0 && unsafe { (*bpftime_config()).jit_enabled } {
        use bpftime_attach_common::device_program;
        let (cuda, rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
        if device_program(name.to_bytes(), cuda, rocm) == (false, false) {
            return unsafe { backend::compile(fd, code.cast(), n, name, ty) };
        }
    }
    unsafe { bpftime_progs_create(fd, code.cast(), n, name.as_ptr(), ty) }
}
pub(super) unsafe fn load(a: &mut Load, original: Ptr, n: usize, size: usize) -> i32 {
    let (count, code) = (a.count as usize, a.code);
    return_if!(count != 0 && code.is_null(), -EFAULT);
    let mut label = [0; 17];
    label[..16].copy_from_slice(&a.name);
    let name = cstr(&label).unwrap_or(c"");
    let insns = (0..count).map(|i| unsafe { code.add(i).read_unaligned() });
    if kernel() {
        let fd = if matches_name(name) {
            // Only the userspace copy executes the original program in this mode.
            let stub = [0xb7u64, 0x95];
            (a.code, a.count) = (stub.as_ptr().cast(), 2);
            a.debug_info.fill(0);
            unsafe { forward(LOAD, core::ptr::from_mut(a).cast(), size) }
        } else {
            unsafe { forward(LOAD, original, n) }
        };
        return fd::create(fd, |fd| {
            let buf = or_return!(buffer(count * size_of::<Insn>()));
            let dst = buf.as_ref().map_or(null_mut(), MappedRegion::as_ptr);
            for (i, mut insn) in insns.enumerate() {
                if insn.code == 0x18 && matches!(insn.src(), 1 | 2) {
                    insn.imm = or_return!(query(insn.imm)).id;
                }
                unsafe { dst.cast::<Insn>().add(i).write(insn) };
            }
            unsafe { publish(fd, dst.cast(), count, name, a.ty) }
        });
    }
    #[cfg(all(
        feature = "bpftime_kernel_user_map",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    if a.ty == 26 && a.attach == 28 && a.attach_btf_id != 0 && a.attach_btf_obj_fd == 0 {
        let rc = fd::with_fd(|fd| unsafe {
            bpftime_bpf_iter::load(fd, a.attach_btf_id, a.code as u64, a.count, name)
        });
        return_if!(rc != -ENOSYS, rc);
    }
    for insn in insns {
        if insn.code == 0x85 && insn.src() == 0 && insn.imm == 180 {
            if !a.log.is_null() && a.log_size != 0 {
                let msg = b"invalid func bpf_find_vma#180\n";
                let len = msg.len().min(a.log_size as usize - 1);
                unsafe {
                    copy_nonoverlapping(msg.as_ptr(), a.log, len);
                    a.log.add(len).write(0)
                }
            }
            return -EINVAL;
        }
    }
    #[cfg(feature = "verifier")]
    or_return!(unsafe { backend::verify(a.ty, code, count) });
    fd::with_fd(|fd| unsafe { publish(fd, code, count, name, a.ty) })
}

pub(super) unsafe fn execute(
    fd: i32,
    mem: Ptr,
    len: usize,
    repeat: u32,
) -> Result<(u32, u32), i32> {
    let h = handler_fields(fd, 3, |h| h.snapshot()).ok_or(-EINVAL)?;
    let insns = h.data();
    return_if!(
        insns.is_null() || h.aux == 0 || h.len / 8 != h.aux,
        Err(-EINVAL)
    );
    // The VM may relocate instructions. Never modify the shared handler.
    let code = MappedRegion::writable(h.len)?;
    unsafe { copy_nonoverlapping(insns, code.as_ptr().cast(), h.len) };
    let mut prog: ProgState = unsafe { zeroed() };
    prog.owner = (&raw const prog).cast();
    prog.name = h.name.as_ptr();
    (prog.data, prog.count) = (code.as_ptr(), h.aux);
    (prog.cuda, prog.rocm) = (cfg!(feature = "cuda"), cfg!(feature = "rocm"));
    unsafe { rs_prog_init(&mut prog, (*bpftime_config()).vm_name.as_ptr()) };
    prog.fd = fd;
    let result = if unsafe { load_program(&mut prog) } < 0 {
        Err(-EINVAL)
    } else if let (Some(cpu), Some(tls)) = (execution_tls(), core::ptr::NonNull::new(helper_tls()))
    {
        let outer = cpu.enter(false);
        let tls = tls.as_ptr();
        let mut head = null();
        let prev = unsafe { core::ptr::replace(&raw mut (*tls).cache, &raw mut head) };
        let mut retval = 0;
        let start = clock(1);
        let ok = (0..repeat)
            .all(|_| unsafe { rs_exec(&prog, mem, len, &mut retval, false, null_mut()) >= 0 });
        let elapsed = clock(1).wrapping_sub(start) / u64::from(repeat.max(1));
        unsafe {
            (*tls).cache = prev;
            drop_targets(head.cast())
        };
        if outer {
            cpu.leave()
        }
        let time = elapsed.min(u32::MAX.into()) as u32;
        ok.then_some((retval as u32, time)).ok_or(-EINVAL)
    } else {
        Err(-ENOSPC)
    };
    unsafe { rs_prog_unload(&mut prog, true) };
    result
}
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
    let mem = buf.as_ref().map_or(null_mut(), MappedRegion::as_ptr);
    if len != 0 {
        unsafe { copy_nonoverlapping(p, mem, len as usize) }
    }
    let run = unsafe { execute(a.fd, mem.cast(), len as usize, a.repeat.max(1)) };
    let (retval, time) = or_return!(run.map_err(Some));
    out(4, retval);
    out(36, time);
    return_if!(ctx && dst.is_null(), Some(0));
    let copied = if !ctx && cap == 0 { len } else { len.min(cap) };
    if !dst.is_null() && copied != 0 {
        unsafe { copy_nonoverlapping(mem, dst, copied as usize) }
    }
    out(if ctx { 44 } else { 12 }, len);
    Some(if copied < len { -ENOSPC } else { 0 })
}

#[cfg(all(test, native_tests))]
use super::handler_fields as fields;
#[cfg(all(test, native_tests))]
mod tests;
