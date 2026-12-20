/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, eunomia-bpf.org. All rights reserved.
 */
//! Env-var configuration. Both PODs mirror the C structs in
//! `bpftime_config.hpp` field by field: no alloc, no panic, no `errno` writes.
use core::ffi::{c_char, CStr};
use core::sync::atomic::{AtomicU32, Ordering};

const LOG_PATH_MAX_LEN: usize = 1024;
const VM_NAME_MAX_LEN: usize = 128;
const DEFAULT_MAX_FD_COUNT: usize = 1024 * 6;
const MIN_MAX_FD_COUNT: u64 = 128;
const MAX_MAX_FD_COUNT: u64 = 1024 * 1024;
const DEFAULT_GPU_GDRCOPY_MAX_PER_KEY_BYTES: u64 = 4096;
// CMake forwards the JIT backend so the Rust default vm_name matches DEFAULT_VM_NAME.
const DEFAULT_VM_NAME: Option<&str> = option_env!("BPFTIME_RS_DEFAULT_VM");

#[repr(C)]
pub(crate) struct AgentBootstrapConfig {
    pub global_shm_name: [u8; 256],
    pub allow_process: [u8; 1024],
    pub deny_process: [u8; 1024],
    pub log_output: [u8; LOG_PATH_MAX_LEN],
    pub host_procfs: [u8; 1024],
    pub system_analysis_tpbase_offset: u64,
    pub has_system_analysis_tpbase_offset: bool,
    pub has_log_output: bool,
    pub enable_agent_ipc: bool,
    pub go_seccomp: bool,
    pub invalid_process_filter: bool,
}
#[repr(C)]
pub(crate) struct RuntimeConfig {
    pub probe_read_window_bytes: u32,
    pub probe_read_lookbehind_bytes: u32,
    pub debug: bool,
    pub jit_enabled: bool,
    pub enable_kernel_helper_group: bool,
    pub enable_ufunc_helper_group: bool,
    pub enable_shm_maps_helper_group: bool,
    pub verifier_mode: i32,
    pub allow_non_buildin_map_types: bool,
    pub enable_frida_fuzzy_backtracer: bool,
    pub shm_memory_size: i32,
    pub max_fd_count: usize,
    pub logger_output_path: [u8; LOG_PATH_MAX_LEN],
    pub vm_name: [u8; VM_NAME_MAX_LEN],
    pub enable_gpu_gdrcopy: bool,
    pub gpu_gdrcopy_max_per_key_bytes: u64,
    pub map_gpu_thread_count: u64,
    pub has_map_gpu_thread_count: bool,
    pub async_tail_call_rules: [u8; 256],
    pub async_tail_call_queue_size: u32,
    pub async_tail_call_stack_size: u32,
}
/// Bounded NUL-terminated copy behind a raw array pointer (raw writes keep the
/// crate panic free); false when the value does not fit.
unsafe fn copy_str<const N: usize>(out: *mut [u8; N], value: &[u8]) -> bool {
    let dst = out as *mut u8;
    if value.len() >= N {
        dst.write(0);
        return false;
    }
    core::ptr::copy_nonoverlapping(value.as_ptr(), dst, value.len());
    dst.add(value.len()).write(0);
    true
}
unsafe fn copy_env<const N: usize>(out: *mut [u8; N], name: &[u8], fb: &[u8]) -> bool {
    copy_str(out, env(name).unwrap_or(fb))
}
unsafe fn present(name: &[u8]) -> bool {
    env(name).is_some()
}
impl RuntimeConfig {
    const ZERO: Self = unsafe { core::mem::zeroed() };
    fn new(default_log_output: &[u8]) -> Self {
        let mut c = Self::ZERO;
        c.probe_read_window_bytes = 512;
        c.probe_read_lookbehind_bytes = 64;
        c.jit_enabled = true;
        c.enable_kernel_helper_group = true;
        c.enable_shm_maps_helper_group = true;
        c.shm_memory_size = 50;
        c.max_fd_count = DEFAULT_MAX_FD_COUNT;
        c.gpu_gdrcopy_max_per_key_bytes = DEFAULT_GPU_GDRCOPY_MAX_PER_KEY_BYTES;
        c.async_tail_call_queue_size = 128;
        c.async_tail_call_stack_size = 16384;
        unsafe {
            copy_str(
                core::ptr::addr_of_mut!(c.logger_output_path),
                default_log_output,
            );
            copy_str(
                core::ptr::addr_of_mut!(c.vm_name),
                DEFAULT_VM_NAME.unwrap_or("").as_bytes(),
            );
        }
        c
    }
}
static mut BOOTSTRAP: AgentBootstrapConfig = unsafe { core::mem::zeroed() };
static mut BOOTSTRAP_READY: bool = false;
use crate::ffi::probe_read_window_config_snapshot;
extern "C" {
    fn getenv(name: *const u8) -> *const u8;
}
unsafe fn env(name: &[u8]) -> Option<&[u8]> {
    let p = getenv(name.as_ptr()) as *const c_char;
    if p.is_null() {
        None
    } else {
        Some(CStr::from_ptr(p).to_bytes())
    }
}
#[forbid(unsafe_code)]
fn fold_digits(bytes: &[u8], radix: u32) -> Option<u64> {
    let mut value = 0u64;
    for &ch in bytes {
        value = value
            .checked_mul(radix as u64)?
            .checked_add((ch as char).to_digit(radix)? as u64)?;
    }
    Some(value)
}
fn parse_u64(name: &[u8], signed: bool) -> Option<u64> {
    let mut p = unsafe { env(name) }?;
    while matches!(p.first(), Some(b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')) {
        p = p.get(1..).unwrap_or(&[]);
    }
    let negative = signed && p.first() == Some(&b'-');
    if negative {
        p = p.get(1..)?;
    }
    let end = p
        .iter()
        .position(|c| !c.is_ascii_digit())
        .unwrap_or(p.len());
    if end == 0 {
        return None;
    } // no digits: keep the default, as from_chars did
    let value = fold_digits(p.get(..end)?, 10)?;
    if signed && value > (i64::MAX as u64 + negative as u64) {
        return None;
    }
    Some(if negative { 0 } else { value })
}
fn num_env(name: &[u8], min: u64, max: u64, signed: bool) -> Option<u64> {
    parse_u64(name, signed).map(|v| v.clamp(min, max))
}
#[forbid(unsafe_code)]
fn parse_c_uint(mut bytes: &[u8]) -> Option<u64> {
    while matches!(
        bytes.first(),
        Some(b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
    ) {
        bytes = bytes.get(1..)?;
    }
    let negative = bytes.first() == Some(&b'-');
    if negative || bytes.first() == Some(&b'+') {
        bytes = bytes.get(1..)?;
    }
    let (radix, digits) = match bytes {
        [b'0', b'x' | b'X', rest @ ..] => (16u32, rest),
        [b'0', rest @ ..] if !rest.is_empty() => (8, rest),
        _ => (10, bytes),
    };
    if digits.is_empty() {
        return None;
    }
    fold_digits(digits, radix).map(|v| if negative { v.wrapping_neg() } else { v })
}
macro_rules! num_field {
    ($f:expr, $n:expr, $lo:expr, $hi:expr $(, $signed:expr)?) => {
        if let Some(v) = num_env($n, $lo, $hi, false $(|| $signed)?) { $f = v as _; }
    };
}
unsafe fn reload_bootstrap() {
    BOOTSTRAP = core::mem::zeroed();
    copy_env(
        core::ptr::addr_of_mut!(BOOTSTRAP.global_shm_name),
        b"BPFTIME_GLOBAL_SHM_NAME\0",
        b"bpftime_maps_shm",
    );
    BOOTSTRAP.invalid_process_filter = !copy_env(
        core::ptr::addr_of_mut!(BOOTSTRAP.allow_process),
        b"BPFTIME_AGENT_ALLOW_PROCESS\0",
        b"",
    );
    BOOTSTRAP.invalid_process_filter |= !copy_env(
        core::ptr::addr_of_mut!(BOOTSTRAP.deny_process),
        b"BPFTIME_AGENT_DENY_PROCESS\0",
        b"",
    );
    BOOTSTRAP.has_log_output = present(b"BPFTIME_LOG_OUTPUT\0");
    copy_env(
        core::ptr::addr_of_mut!(BOOTSTRAP.log_output),
        b"BPFTIME_LOG_OUTPUT\0",
        b"",
    );
    copy_env(
        core::ptr::addr_of_mut!(BOOTSTRAP.host_procfs),
        b"BPFTIME_HOST_PROCFS\0",
        b"",
    );
    if let Some(v) = env(b"BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET\0").and_then(parse_c_uint) {
        BOOTSTRAP.system_analysis_tpbase_offset = v;
        BOOTSTRAP.has_system_analysis_tpbase_offset = true;
    }
    if let Some(ipc) = env(b"BPFTIME_ENABLE_AGENT_IPC\0") {
        BOOTSTRAP.enable_agent_ipc = !ipc.is_empty() && ipc != b"0";
    }
    BOOTSTRAP.go_seccomp = present(b"BPFTIME_GO_SECCOMP\0");
    BOOTSTRAP_READY = true;
}
unsafe fn config_from_env(default_log_output: &[u8]) -> RuntimeConfig {
    let mut c = RuntimeConfig::new(default_log_output);
    // Present HELPER_GROUPS lists the enabled groups; absent enables all built-ins.
    if let Some(groups) = env(b"BPFTIME_HELPER_GROUPS\0") {
        c.enable_kernel_helper_group = false;
        c.enable_ufunc_helper_group = false;
        c.enable_shm_maps_helper_group = false;
        for token in groups.split(|&x| x == b',') {
            match token {
                b"ufunc" => c.enable_ufunc_helper_group = true,
                b"kernel" => c.enable_kernel_helper_group = true,
                b"shm_map" => c.enable_shm_maps_helper_group = true,
                _ => {}
            }
        }
    } else {
        c.enable_ufunc_helper_group = true;
    }
    c.jit_enabled = !present(b"BPFTIME_DISABLE_JIT\0");
    c.allow_non_buildin_map_types = present(b"BPFTIME_ALLOW_EXTERNAL_MAPS\0");
    c.enable_frida_fuzzy_backtracer = present(b"BPFTIME_FRIDA_FUZZY_BACKTRACER\0");
    num_field!(
        c.probe_read_window_bytes,
        b"BPFTIME_PROBE_READ_WINDOW_BYTES\0",
        0,
        512,
        true
    );
    num_field!(
        c.probe_read_lookbehind_bytes,
        b"BPFTIME_PROBE_READ_LOOKBEHIND_BYTES\0",
        0,
        512,
        true
    );
    c.probe_read_lookbehind_bytes = c.probe_read_lookbehind_bytes.min(c.probe_read_window_bytes);
    num_field!(
        c.shm_memory_size,
        b"BPFTIME_SHM_MEMORY_MB\0",
        1,
        10240,
        true
    );
    num_field!(
        c.max_fd_count,
        b"BPFTIME_MAX_FD_COUNT\0",
        MIN_MAX_FD_COUNT,
        MAX_MAX_FD_COUNT
    );
    if present(b"BPFTIME_VM_NAME\0") {
        copy_env(
            core::ptr::addr_of_mut!(c.vm_name),
            b"BPFTIME_VM_NAME\0",
            b"",
        );
    }
    if let Some(level) = env(b"BPFTIME_VERIFIER_LEVEL\0") {
        c.verifier_mode = match level {
            b"STRICT" => 1,
            b"WARNING" => 0,
            b"NO_VERIFY" => 2,
            _ => c.verifier_mode,
        };
    }
    if present(b"BPFTIME_LOG_OUTPUT\0") {
        copy_env(
            core::ptr::addr_of_mut!(c.logger_output_path),
            b"BPFTIME_LOG_OUTPUT\0",
            b"",
        );
    } else if BOOTSTRAP.go_seccomp {
        copy_str(core::ptr::addr_of_mut!(c.logger_output_path), b"console");
    }
    if let Some(flag) = env(b"BPFTIME_GPU_ARRAY_GDRCOPY\0") {
        c.enable_gpu_gdrcopy = flag.first() == Some(&b'1');
    }
    num_field!(
        c.gpu_gdrcopy_max_per_key_bytes,
        b"BPFTIME_GPU_ARRAY_GDRCOPY_MAX_PER_KEY_BYTES\0",
        0,
        1024 * 1024 * 1024
    );
    if let Some(v) = parse_u64(b"BPFTIME_MAP_GPU_THREAD_COUNT\0", false) {
        c.map_gpu_thread_count = v;
        c.has_map_gpu_thread_count = true;
    }
    if let Some(rules) = env(b"BPFTIME_ASYNC_EXEC\0") {
        if !rules.is_empty() {
            copy_str(core::ptr::addr_of_mut!(c.async_tail_call_rules), rules);
        }
    }
    if let Some(v) = num_env(b"BPFTIME_ASYNC_EXEC_QUEUE_SIZE\0", 16, 512, false) {
        let mut p2 = 16u32; // round up to next power of two, capped at 512
        while p2 < v as u32 && p2 < 512 {
            p2 <<= 1;
        }
        c.async_tail_call_queue_size = p2;
    }
    num_field!(
        c.async_tail_call_stack_size,
        b"BPFTIME_ASYNC_EXEC_STACK_SIZE\0",
        0,
        65536
    );
    c
}
pub(crate) fn bpftime_runtime_rs_config_from_env(out: *mut u8, default_log_output: *const u8) {
    unsafe {
        if !BOOTSTRAP_READY {
            reload_bootstrap();
        }
        let default_log_output = if default_log_output.is_null() {
            &[]
        } else {
            CStr::from_ptr(default_log_output.cast()).to_bytes()
        };
        out.cast::<RuntimeConfig>()
            .write(config_from_env(default_log_output));
    }
}
pub(crate) fn bpftime_runtime_rs_bootstrap_reload() {
    unsafe { reload_bootstrap() }
}
pub(crate) fn bpftime_runtime_rs_bootstrap_get() -> *const u8 {
    unsafe {
        if !BOOTSTRAP_READY {
            reload_bootstrap();
        }
        core::ptr::addr_of!(BOOTSTRAP) as *const u8
    }
}
pub(crate) fn bpftime_runtime_rs_probe_window_set(config: *const u8) {
    let c = unsafe { &*config.cast::<RuntimeConfig>() };
    let bytes = c.probe_read_window_bytes.min(512);
    let lookbehind = c.probe_read_lookbehind_bytes.min(bytes);
    unsafe {
        AtomicU32::from_ptr(core::ptr::addr_of_mut!(probe_read_window_config_snapshot))
            .store((bytes + 1) | (lookbehind << 13), Ordering::Relaxed);
    }
}
