// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use crate::ffi::{env, BootstrapConfig, RuntimeConfig};
use core::ffi::{c_char, CStr};
fn present(key: &CStr) -> bool {
    env(key, |v| v.is_some())
}

// Keep arbitrary path bytes. Reject oversized values instead of truncating.
fn copy(out: &mut [c_char], value: &[u8]) -> bool {
    out.fill(0);
    return_if!(value.len() >= out.len(), false);
    for (dst, &src) in out.iter_mut().zip(value) {
        *dst = src as c_char;
    }
    true
}
fn read(key: &CStr, out: &mut [c_char]) -> bool {
    env(key, |v| copy(out, v.unwrap_or_default()))
}
fn override_string(key: &CStr, out: &mut [c_char]) -> bool {
    env(key, |v| {
        if let Some(s) = v {
            copy(out, s);
        }
        v.is_some()
    })
}
fn trim(mut s: &[u8]) -> &[u8] {
    while let [b' ' | 9..=13, rest @ ..] = s {
        s = rest;
    }
    s
}

// Like strtoull(base 0), including sign and full consumption, without errno.
fn offset(s: &[u8]) -> Option<u64> {
    let s = trim(s);
    let digits = match s {
        [b'+' | b'-', rest @ ..] => rest,
        _ => s,
    };
    let (base, digits) = match digits {
        [b'0', b'x' | b'X', rest @ ..] => (16, rest),
        [b'0', ..] => (8, digits),
        _ => (10, digits),
    };
    return_if!(digits.starts_with(b"+"), None);
    let n = u64::from_str_radix(core::str::from_utf8(digits).ok()?, base).ok()?;
    Some(if s.starts_with(b"-") {
        n.wrapping_neg()
    } else {
        n
    })
}
pub(crate) fn bootstrap(c: &mut BootstrapConfig) {
    env(c"BPFTIME_GLOBAL_SHM_NAME", |v| {
        copy(&mut c.global_shm_name, v.unwrap_or(b"bpftime_maps_shm"))
    });
    c.invalid_process_filter = !read(c"BPFTIME_AGENT_ALLOW_PROCESS", &mut c.allow_process);
    c.invalid_process_filter |= !read(c"BPFTIME_AGENT_DENY_PROCESS", &mut c.deny_process);
    c.has_log_output = env(c"BPFTIME_LOG_OUTPUT", |v| {
        copy(&mut c.log_output, v.unwrap_or_default());
        v.is_some()
    });
    read(c"BPFTIME_HOST_PROCFS", &mut c.host_procfs);
    let tp = env(c"BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET", |v| offset(v?));
    c.system_analysis_tpbase_offset = tp.unwrap_or_default();
    c.has_system_analysis_tpbase_offset = tp.is_some();
    c.enable_agent_ipc = env(c"BPFTIME_ENABLE_AGENT_IPC", |v| {
        !matches!(v, None | Some(b"" | b"0"))
    });
    c.go_seccomp = present(c"BPFTIME_GO_SECCOMP");
}
pub(crate) fn defaults(vm: &[u8], log: &[u8]) -> RuntimeConfig {
    let tp = if cfg!(target_arch = "x86_64") {
        0x14d0
    } else {
        0x8c0
    };
    let mut c = RuntimeConfig {
        probe_read_window_bytes: 512,
        probe_read_lookbehind_bytes: 64,
        debug: false,
        jit_enabled: true,
        enable_kernel_helper_group: true,
        enable_ufunc_helper_group: false,
        enable_shm_maps_helper_group: true,
        verifier_mode: 0,
        allow_non_buildin_map_types: false,
        enable_frida_fuzzy_backtracer: false,
        shm_memory_size: 50,
        max_fd_count: 6144,
        logger_output_path: [0; 1024],
        vm_name: [0; 128],
        enable_gpu_gdrcopy: false,
        gpu_gdrcopy_max_per_key_bytes: 4096,
        map_gpu_thread_count: 0,
        has_map_gpu_thread_count: false,
        async_tail_call_rules: [0; 256],
        async_tail_call_queue_size: 128,
        async_tail_call_stack_size: 16384,
        // Standalone fallback. Unknown pid and tgid lie outside the image.
        task_offsets: 0xffff_ffff_0000_1000 | (tp << 16),
    };
    copy(&mut c.vm_name, vm);
    copy(&mut c.logger_output_path, log);
    c
}

// Parse the signed decimal prefix before clamping. Reject overflow.
fn decimal<T: core::str::FromStr>(value: &[u8]) -> Option<T> {
    let s = trim(value);
    let sign = usize::from(matches!(s.first(), Some(b'+' | b'-')));
    let digits = s
        .get(sign..)?
        .iter()
        .take_while(|d| d.is_ascii_digit())
        .count();
    core::str::from_utf8(s.get(..sign + digits)?)
        .ok()?
        .parse()
        .ok()
}
fn number<T: core::str::FromStr>(key: &CStr) -> Option<T> {
    env(key, |v| decimal(v?))
}
#[test]
fn signed_decimal_prefix() {
    assert_eq!(decimal::<u64>(b"+42"), Some(42));
    assert_eq!(decimal::<i64>(b" +42bytes"), Some(42));
    assert_eq!(decimal::<i64>(b"+-42"), None);
}
pub(crate) fn apply(c: &mut RuntimeConfig) {
    env(c"BPFTIME_HELPER_GROUPS", |v| {
        let enabled = |name: &[u8]| v.is_none_or(|s| s.split(|&b| b == b',').any(|t| t == name));
        c.enable_kernel_helper_group = enabled(b"kernel");
        c.enable_ufunc_helper_group = enabled(b"ufunc");
        c.enable_shm_maps_helper_group = enabled(b"shm_map");
    });
    c.jit_enabled = !present(c"BPFTIME_DISABLE_JIT");
    c.allow_non_buildin_map_types = present(c"BPFTIME_ALLOW_EXTERNAL_MAPS");
    c.enable_frida_fuzzy_backtracer = present(c"BPFTIME_FRIDA_FUZZY_BACKTRACER");
    if let Some(n) = number::<i64>(c"BPFTIME_PROBE_READ_WINDOW_BYTES") {
        c.probe_read_window_bytes = n.clamp(0, 512) as u32;
    }
    let pre = number::<i64>(c"BPFTIME_PROBE_READ_LOOKBEHIND_BYTES")
        .unwrap_or(c.probe_read_lookbehind_bytes.into());
    c.probe_read_lookbehind_bytes = pre.clamp(0, c.probe_read_window_bytes.into()) as u32;
    if let Some(n) = number::<i64>(c"BPFTIME_SHM_MEMORY_MB") {
        c.shm_memory_size = n.clamp(1, 10240) as i32;
    }
    if let Some(n) = number::<u64>(c"BPFTIME_MAX_FD_COUNT") {
        c.max_fd_count = n.clamp(128, 1048576) as usize;
    }
    override_string(c"BPFTIME_VM_NAME", &mut c.vm_name);
    c.verifier_mode = env(c"BPFTIME_VERIFIER_LEVEL", |v| match v {
        Some(b"STRICT") => 1,
        Some(b"NO_VERIFY") => 2,
        _ => 0,
    });
    c.enable_gpu_gdrcopy = env(c"BPFTIME_GPU_ARRAY_GDRCOPY", |v| {
        matches!(v, Some([b'1', ..]))
    });
    if let Some(n) = number::<u64>(c"BPFTIME_GPU_ARRAY_GDRCOPY_MAX_PER_KEY_BYTES") {
        // Zero disables the per-key size limit.
        c.gpu_gdrcopy_max_per_key_bytes = n.min(1 << 30);
    }
    if let Some(n) = number::<u64>(c"BPFTIME_MAP_GPU_THREAD_COUNT") {
        c.map_gpu_thread_count = n;
        c.has_map_gpu_thread_count = true;
    }
    // Comma-separated [!]<glob_or_#index>[:nth]. Zero or omitted on a name
    // selects entry, 1..32 selects a tail call, and ! excludes a match.
    read(c"BPFTIME_ASYNC_EXEC", &mut c.async_tail_call_rules);
    if let Some(n) = number::<u64>(c"BPFTIME_ASYNC_EXEC_QUEUE_SIZE") {
        c.async_tail_call_queue_size = n.clamp(16, 512).next_power_of_two() as u32;
    }
    if let Some(n) = number::<u64>(c"BPFTIME_ASYNC_EXEC_STACK_SIZE") {
        c.async_tail_call_stack_size = n.min(65536) as u32;
    }
    env(c"BPFTIME_LOG_OUTPUT", |v| {
        if let Some(path) = v.filter(|s| !s.is_empty()) {
            copy(&mut c.logger_output_path, path);
        }
    });
}
