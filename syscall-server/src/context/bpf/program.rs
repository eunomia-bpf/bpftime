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
    name: [c_char; 16],
    ifindex: u32,
    attach: u32,
    btf: u32,
    func_size: u32,
    func: u64,
    func_count: u32,
    line_size: u32,
    line: u64,
    line_count: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Insn {
    op: u8,
    regs: u8,
    offset: i16,
    imm: i32,
}
impl Insn {
    fn map(self) -> bool {
        self.op == 0x18 && matches!(self.regs >> 4, 1 | 2)
    }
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
unsafe fn matches_name(name: Name) -> bool {
    unsafe extern "C" {
        fn regcomp(re: Ptr, pattern: Name, flags: i32) -> i32;
        fn regexec(re: Ptr, text: Name, n: usize, m: *mut [i32; 2], flags: i32) -> i32;
        fn regfree(re: Ptr);
    }
    let pattern = getenv(c"BPFTIME_NOT_LOAD_PATTERN".as_ptr());
    if pattern.is_null() || *pattern == 0 {
        return false;
    }
    let mut storage = [0u64; 32];
    let re = storage.as_mut_ptr().cast();
    if regcomp(re, pattern, 1) != 0 {
        return false;
    }
    let mut m = [0; 2];
    let ok = regexec(re, name, 1, &mut m, 0) == 0
        && m == [0, CStr::from_ptr(name).to_bytes().len() as i32];
    regfree(re);
    ok
}
unsafe fn publish(fd: i32, code: Ptr, n: usize, name: Name, ty: i32) -> i32 {
    #[cfg(feature = "llvm")]
    if n != 0 && (*bpftime_config()).jit_enabled {
        let label = CStr::from_ptr(name).to_bytes();
        if !(cfg!(feature = "cuda") && label.starts_with(b"cuda__")
            || cfg!(feature = "rocm") && label.ends_with(b"__rocm"))
        {
            return backend::compile(fd, code, n, name, ty);
        }
    }
    bpftime_progs_create(fd, code, n, name, ty)
}
unsafe fn kernel_load(a: &mut Load, original: Ptr, n: usize, size: usize, name: Name) -> i32 {
    let count = a.count as usize;
    let code = a.code;
    let fd = if matches_name(name) {
        // Only the userspace copy executes the original program in this mode.
        let stub = [0xb7u64, 0x95];
        a.code = stub.as_ptr().cast();
        a.count = 2;
        a.func_size = 0;
        a.func = 0;
        a.func_count = 0;
        a.line_size = 0;
        a.line = 0;
        a.line_count = 0;
        forward(LOAD, (a as *mut Load).cast(), size)
    } else {
        forward(LOAD, original, n)
    };
    fd::create(fd, |fd| {
        let buf = match Buffer::new(count * 8) {
            Ok(b) => b,
            Err(e) => return e,
        };
        for i in 0..count {
            let mut insn = code.add(i).read_unaligned();
            if insn.map() {
                insn.imm = match query(insn.imm) {
                    Ok(info) => info.id,
                    Err(e) => return e,
                }
            }
            buf.0.cast::<Insn>().add(i).write(insn);
        }
        publish(fd, buf.0, count, name, a.ty)
    })
}
pub(super) unsafe fn load(arg: Ptr, original: Ptr, n: usize, size: usize) -> i32 {
    let a = &mut *arg.cast::<Load>();
    if a.count != 0 && a.code.is_null() {
        return -EFAULT;
    }
    let mut name = [0; 17];
    name[..16].copy_from_slice(&a.name);
    let name = name.as_ptr();
    if kernel() {
        return kernel_load(a, original, n, size, name);
    }
    for i in 0..a.count as usize {
        let insn = a.code.add(i).read_unaligned();
        if insn.op == 0x85 && insn.regs >> 4 == 0 && insn.imm == 180 {
            if !a.log.is_null() && a.log_size != 0 {
                let msg = b"invalid func bpf_find_vma#180\n";
                let len = msg.len().min(a.log_size as usize - 1);
                copy_nonoverlapping(msg.as_ptr(), a.log, len);
                *a.log.add(len) = 0;
            }
            return -EINVAL;
        }
    }
    #[cfg(feature = "verifier")]
    if let Err(e) = backend::verify(a.ty, a.code as Ptr, a.count as usize) {
        return e;
    }
    fd::with_fd(|fd| publish(fd, a.code as Ptr, a.count as usize, name, a.ty))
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
    copy_nonoverlapping(insns, code.0, h.len);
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
        let outer = bpftime_enter_bpf_exec(false);
        let tls = bpftime_tls_state();
        let mut head = null();
        let prev = core::ptr::replace(&raw mut (*tls).cache, &raw mut head);
        let mut retval = 0;
        let mut rc = 0;
        let start = bpftime_rs_clock(1);
        for _ in 0..repeat {
            rc = bpftime_rs_exec(&prog, mem, len, &mut retval, false, null_mut());
            if rc < 0 {
                break;
            }
        }
        let elapsed = bpftime_rs_clock(1)
            .wrapping_sub(start)
            .checked_div(repeat.into())
            .unwrap_or(0);
        (*tls).cache = prev;
        bpftime_rs_drop_targets(head);
        if outer {
            bpftime_leave_bpf_exec()
        }
        if rc < 0 {
            Err(-EINVAL)
        } else {
            Ok((retval as u32, elapsed.min(u32::MAX.into()) as u32))
        }
    };
    bpftime_rs_prog_unload(&mut prog, true);
    result
}
pub(super) unsafe fn test(arg: Ptr, out: impl Fn(usize, u32)) -> Option<i32> {
    let a = &*arg.cast::<Run>();
    if bpftime_is_prog_fd(a.fd) == 0 {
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
    let buf = match Buffer::new(len as usize) {
        Ok(b) => b,
        Err(e) => return Some(e),
    };
    if len != 0 {
        copy_nonoverlapping(p, buf.0, buf.1)
    }
    let (retval, time) = match execute(a.fd, buf.0, buf.1, a.repeat.max(1)) {
        Ok(v) => v,
        Err(e) => return Some(e),
    };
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
