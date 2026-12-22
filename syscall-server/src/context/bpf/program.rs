// SPDX-License-Identifier: MIT
use super::*;

#[repr(C)]
struct Load {
    ty: i32,
    count: u32,
    code: *const Insn,
    license: Name,
    level: u32,
    log_size: u32,
    log: *mut u8,
    version: u32,
    flags: u32,
    name: [u8; 16],
    ifindex: u32,
    attach: u32,
    btf: u32,
    // Function and line info (record sizes, pointers and counts).
    debug_info: [u32; 8],
    attach_btf_id: u32,
    attach_btf_obj_fd: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Insn {
    op: u8,
    regs: u8,
    offset: i16,
    imm: i32,
}
#[repr(C)]
struct Run {
    fd: i32,
    retval: u32,
    data_len: u32,
    data_capacity: u32,
    data: Ptr,
    data_out: Ptr,
    repeat: u32,
    duration: u32,
    ctx_len: u32,
    ctx_capacity: u32,
    ctx: Ptr,
    ctx_out: Ptr,
    flags: u32,
}

// Match the complete program name. The regex storage stays on the stack;
// libc owns its compiled representation until regfree.
fn matches_name(name: &CStr) -> bool {
    unsafe extern "C" {
        fn regcomp(re: Ptr, pattern: Name, flags: i32) -> i32;
        fn regexec(re: Ptr, text: Name, n: usize, m: *mut [i32; 2], flags: i32) -> i32;
        fn regfree(re: Ptr);
    }
    with_env(c"BPFTIME_NOT_LOAD_PATTERN", |pattern| {
        let Some(pattern) = pattern.filter(|s| !s.is_empty()) else {
            return false;
        };
        let mut storage = [0u64; 32];
        let re = storage.as_mut_ptr().cast();
        // SAFETY: both strings outlive matching. The aligned regex storage
        // is used and released exactly once after a successful compilation.
        unsafe {
            if regcomp(re, pattern.as_ptr(), 1) != 0 {
                return false;
            }
            let mut m = [0; 2];
            let rc = regexec(re, name.as_ptr(), 1, &mut m, 0);
            regfree(re);
            rc == 0 && m == [0, name.count_bytes() as i32]
        }
    })
}
unsafe fn publish(fd: i32, code: Ptr, n: usize, name: &CStr, ty: i32) -> i32 {
    #[cfg(feature = "llvm-aot")]
    if n != 0 && (*bpftime_config()).jit_enabled {
        let label = name.to_bytes();
        if !(cfg!(feature = "cuda") && label.starts_with(b"cuda__")
            || cfg!(feature = "rocm") && label.ends_with(b"__rocm"))
        {
            return backend::compile(fd, code, n, name.as_ptr(), ty);
        }
    }
    bpftime_progs_create(fd, code.cast(), n, name.as_ptr(), ty)
}
pub(super) unsafe fn load(arg: Ptr, original: Ptr, n: usize, size: usize) -> i32 {
    let a = &mut *arg.cast::<Load>();
    let count = a.count as usize;
    let code = a.code;
    if count != 0 && code.is_null() {
        return -EFAULT;
    }
    let mut label = [0; 17];
    label[..16].copy_from_slice(&a.name);
    let name = CStr::from_bytes_until_nul(&label).unwrap_or(c"");
    let insns = (0..count).map(|i| code.add(i).read_unaligned());
    if kernel() {
        let fd = if matches_name(name) {
            // Only the userspace copy executes the original program in this mode.
            let stub = [0xb7u64, 0x95];
            a.code = stub.as_ptr().cast();
            a.count = 2;
            a.debug_info.fill(0);
            forward(LOAD, (a as *mut Load).cast(), size)
        } else {
            forward(LOAD, original, n)
        };
        return fd::create(fd, |fd| {
            let buf = or_return!(Buffer::new(count * size_of::<Insn>()));
            for (i, mut insn) in insns.enumerate() {
                if insn.op == 0x18 && matches!(insn.regs >> 4, 1 | 2) {
                    insn.imm = or_return!(query(insn.imm)).id;
                }
                buf.0.cast::<Insn>().add(i).write(insn);
            }
            publish(fd, buf.0, count, name, a.ty)
        });
    }
    #[cfg(all(
        feature = "bpftime_kernel_user_map",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    if a.ty == 26 && a.attach == 28 && a.attach_btf_id != 0 && a.attach_btf_obj_fd == 0 {
        let rc = fd::with_fd(|fd| {
            bpftime_bpf_iter::load(fd, a.attach_btf_id, a.code as u64, a.count, name)
        });
        if rc != -ENOSYS {
            return rc;
        }
    }
    for insn in insns {
        if insn.op == 0x85 && insn.regs >> 4 == 0 && insn.imm == 180 {
            if !a.log.is_null() && a.log_size != 0 {
                let msg = b"invalid func bpf_find_vma#180\n";
                let len = msg.len().min(a.log_size as usize - 1);
                copy_nonoverlapping(msg.as_ptr(), a.log, len);
                a.log.add(len).write(0);
            }
            return -EINVAL;
        }
    }
    #[cfg(feature = "verifier")]
    or_return!(backend::verify(a.ty, code as Ptr, count));
    fd::with_fd(|fd| publish(fd, code as Ptr, count, name, a.ty))
}

pub(super) unsafe fn execute(
    fd: i32,
    mem: Ptr,
    len: usize,
    repeat: u32,
) -> Result<(u32, u32), i32> {
    let h = bpftime_handler(fd, 3)
        .cast::<Handler>()
        .as_ref()
        .ok_or(-EINVAL)?;
    let insns = bpftime_handler_data(fd, 3);
    if insns.is_null() || h.aux == 0 || h.len / 8 != h.aux {
        return Err(-EINVAL);
    }
    // The VM may relocate instructions. Never modify the shared handler.
    let code = Buffer::new(h.len)?;
    copy_nonoverlapping(insns, code.0.cast(), h.len);
    let mut prog: ProgState = zeroed();
    prog.owner = (&raw const prog).cast();
    prog.name = h.name.as_ptr();
    prog.data = code.0.cast();
    prog.count = h.aux;
    prog.cuda = cfg!(feature = "cuda");
    prog.rocm = cfg!(feature = "rocm");
    bpftime_rs_prog_init(&mut prog, (*bpftime_config()).vm_name.as_ptr());
    prog.fd = fd;
    let result = if bpftime_load_program(&mut prog) < 0 {
        Err(-EINVAL)
    } else {
        let outer = execution_tls().enter(false);
        let tls = helper_tls();
        let mut head = null();
        let prev = core::ptr::replace(&raw mut (*tls).cache, &raw mut head);
        let mut retval = 0;
        let mut rc = 0;
        let start = clock(1);
        for _ in 0..repeat {
            rc = bpftime_rs_exec(&prog, mem, len, &mut retval, false, null_mut());
            if rc < 0 {
                break;
            }
        }
        let elapsed = clock(1).wrapping_sub(start) / u64::from(repeat.max(1));
        (*tls).cache = prev;
        drop_targets(head.cast());
        if outer {
            execution_tls().leave()
        }
        let time = elapsed.min(u32::MAX.into()) as u32;
        (rc >= 0).then_some((retval as u32, time)).ok_or(-EINVAL)
    };
    bpftime_rs_prog_unload(&mut prog, true);
    result
}
pub(super) unsafe fn test(arg: Ptr, out: impl Fn(usize, u32)) -> Option<i32> {
    let a = &*arg.cast::<Run>();
    if !is_program(a.fd) {
        return None;
    }
    let ctx = a.ctx_len != 0;
    if a.flags != 0 || !(if ctx { a.data_out } else { a.ctx_out }).is_null() {
        return Some(-EINVAL);
    }
    let (p, len, dst, cap) = if ctx {
        (a.ctx, a.ctx_len, a.ctx_out, a.ctx_capacity)
    } else {
        (a.data, a.data_len, a.data_out, a.data_capacity)
    };
    if p.is_null() && len != 0 {
        return Some(-EFAULT);
    }
    let buf = or_return!(Buffer::new(len as usize).map_err(Some));
    if len != 0 {
        copy_nonoverlapping(p, buf.0, buf.1)
    }
    let run = execute(a.fd, buf.0, buf.1, a.repeat.max(1));
    let (retval, time) = or_return!(run.map_err(Some));
    out(4, retval);
    out(36, time);
    if ctx && dst.is_null() {
        return Some(0);
    }
    let copied = if !ctx && cap == 0 { len } else { len.min(cap) };
    if !dst.is_null() && copied != 0 {
        copy_nonoverlapping(buf.0, dst, copied as usize)
    }
    out(if ctx { 44 } else { 12 }, len);
    Some(if copied < len { -ENOSPC } else { 0 })
}

#[cfg(all(test, native_tests))]
mod tests;
