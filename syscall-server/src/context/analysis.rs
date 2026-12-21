// SPDX-License-Identifier: MIT
//! Complete the profiler's system_analysis request using synthetic addresses.
use super::*;
fn number(key: &CStr) -> Option<u64> {
    let text = core::str::from_utf8(unsafe { env(key)? })
        .ok()?
        .trim_start();
    let text = text.strip_prefix('+').unwrap_or(text);
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        u64::from_str_radix(text, if text.starts_with('0') { 8 } else { 10 }).ok()
    }
}
pub(super) fn ptregs() -> u64 {
    number(c"BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET").unwrap_or(4096)
}
#[repr(C)]
struct Request {
    address: u64,
    pid: u32,
    error: i32,
    code: [u8; 128],
}
pub(super) unsafe fn complete(fd: i32, value: Ptr) {
    let Ok((attr, name)) = fd::info(fd) else {
        return;
    };
    if (attr.value_size as usize) < size_of::<Request>()
        || name.is_null()
        || CStr::from_ptr(name) != c"system_analysis"
        || !getenv(c"BPFTIME_RUN_WITH_KERNEL".as_ptr()).is_null()
    {
        return;
    }
    let ptr = value.cast::<Request>();
    let mut r = ptr.read_unaligned();
    if r.pid == 0 {
        return;
    }
    let mut tp = None;
    if X86 && number(c"BPFTIME_SYSTEM_ANALYSIS_TPBASE_ADDRESS") == Some(r.address) {
        tp = number(c"BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET").and_then(|n| n.try_into().ok());
    }
    if tp.is_none()
        && ((X86 && r.address == 0xffffffff81200700)
            || (cfg!(target_arch = "aarch64") && r.address == 0xffffffff81200800))
    {
        tp = Some(bpftime_get_current_task_tpbase_offset() as u32);
    }
    if let Some(off) = tp {
        r.code.fill(0);
        if X86 {
            r.code[..3].copy_from_slice(&[0x48, 0x89, 0xb7]);
            r.code[3..7].copy_from_slice(&off.to_ne_bytes());
        } else {
            r.code[..4].copy_from_slice(&(0xf9400000 | (((off / 8) & 0xfff) << 10)).to_ne_bytes());
        }
        r.address = 0;
    } else {
        let off = ptregs();
        if off == 0 || off > u32::MAX.into() || r.address >= 4096 {
            return;
        }
        let base = 1u64 << 20;
        r.code[..8].copy_from_slice(&base.to_ne_bytes());
        r.address = base + off;
    }
    r.pid = 0;
    r.error = 0;
    ptr.write_unaligned(r);
}
