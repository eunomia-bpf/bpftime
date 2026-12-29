// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use crate::env;
use core::ffi::{c_char, CStr};
record! { BootstrapConfig {
    global_shm_name: [c_char; 256], allow_process: [c_char; 1024], deny_process: [c_char; 1024],
    log_output: [c_char; 1024], host_procfs: [c_char; 1024], has_log_output: bool,
    go_seccomp: bool, invalid_process_filter: bool,
} }
record! { RuntimeConfig {
    probe_read_window_bytes: u32 = 512, probe_read_lookbehind_bytes: u32 = 64,
    debug: bool = false, jit_enabled: bool = true,
    enable_kernel_helper_group: bool = true, enable_ufunc_helper_group: bool = false,
    enable_shm_maps_helper_group: bool = true, verifier_mode: u32 = 0,
    allow_non_buildin_map_types: bool = false, enable_frida_fuzzy_backtracer: bool = false,
    external_btf: bool = false, shm_memory_size: i32 = 50, max_fd_count: usize = 6144,
    logger_output_path: [c_char; 1024] = [0; 1024], vm_name: [c_char; 128] = [0; 128],
    enable_gpu_gdrcopy: bool = false, gpu_gdrcopy_max_per_key_bytes: u64 = 4096,
    map_gpu_thread_count: u64 = 0, has_map_gpu_thread_count: bool = false,
    async_tail_call_rules: [c_char; 256] = [0; 256],
    async_tail_call_queue_size: u32 = 128, async_tail_call_stack_size: u32 = 16384,
} }
/// Return the three helper-group enable flags in loader registration order.
pub fn helper_groups(cfg: &RuntimeConfig) -> [bool; 3] {
    [
        cfg.enable_kernel_helper_group,
        cfg.enable_shm_maps_helper_group,
        cfg.enable_ufunc_helper_group,
    ]
}

fn present(key: &CStr) -> bool {
    env(key, |v| v.is_some())
}

// Keep arbitrary path bytes. Reject oversized values instead of truncating.
pub(crate) fn copy(out: &mut [c_char], value: &[u8]) -> bool {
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
pub fn bootstrap(c: &mut BootstrapConfig) {
    let shm = |v: Option<&[u8]>| copy(&mut c.global_shm_name, v.unwrap_or(b"bpftime_maps_shm"));
    env(c"BPFTIME_GLOBAL_SHM_NAME", shm);
    c.invalid_process_filter = !read(c"BPFTIME_AGENT_ALLOW_PROCESS", &mut c.allow_process)
        | !read(c"BPFTIME_AGENT_DENY_PROCESS", &mut c.deny_process);
    c.has_log_output = env(c"BPFTIME_LOG_OUTPUT", |v| {
        copy(&mut c.log_output, v.unwrap_or_default());
        v.is_some()
    });
    read(c"BPFTIME_HOST_PROCFS", &mut c.host_procfs);
    c.go_seccomp = present(c"BPFTIME_GO_SECCOMP");
}
pub(crate) fn defaults(vm: &[u8], log: &[u8]) -> RuntimeConfig {
    let mut c = RuntimeConfig::default();
    copy(&mut c.vm_name, vm);
    copy(&mut c.logger_output_path, log);
    c
}

// Parse the signed decimal prefix before clamping. Reject overflow.
fn decimal<T: core::str::FromStr>(mut s: &[u8]) -> Option<T> {
    while let [b' ' | 9..=13, rest @ ..] = s {
        s = rest;
    }
    let sign = usize::from(matches!(s.first(), Some(b'+' | b'-')));
    let digits = s
        .get(sign..)?
        .iter()
        .take_while(|b| b.is_ascii_digit())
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
pub fn apply(c: &mut RuntimeConfig) {
    env(c"BPFTIME_HELPER_GROUPS", |v| {
        let on = |name: &[u8]| v.is_none_or(|s| s.split(|&b| b == b',').any(|t| t == name));
        c.enable_kernel_helper_group = on(b"kernel");
        c.enable_ufunc_helper_group = on(b"ufunc");
        c.enable_shm_maps_helper_group = on(b"shm_map");
    });
    c.jit_enabled = !present(c"BPFTIME_DISABLE_JIT");
    c.allow_non_buildin_map_types = present(c"BPFTIME_ALLOW_EXTERNAL_MAPS");
    c.enable_frida_fuzzy_backtracer = present(c"BPFTIME_FRIDA_FUZZY_BACKTRACER");
    macro_rules! opt {
        ($($k:literal, $t:ty => |$n:ident| $e:expr;)*) => {
            $(if let Some($n) = number::<$t>($k) { $e; })*
        };
    }
    opt! {
        c"BPFTIME_PROBE_READ_WINDOW_BYTES", i64 => |n| c.probe_read_window_bytes = n.clamp(0, 512) as u32;
        c"BPFTIME_SHM_MEMORY_MB", i64 => |n| c.shm_memory_size = n.clamp(1, 10240) as i32;
        c"BPFTIME_MAX_FD_COUNT", u64 => |n| c.max_fd_count = n.clamp(128, 1048576) as usize;
        // Zero disables the per-key size limit.
        c"BPFTIME_GPU_ARRAY_GDRCOPY_MAX_PER_KEY_BYTES", u64 => |n| c.gpu_gdrcopy_max_per_key_bytes = n.min(1 << 30);
        c"BPFTIME_MAP_GPU_THREAD_COUNT", u64 => |n| (c.map_gpu_thread_count, c.has_map_gpu_thread_count) = (n, true);
        c"BPFTIME_ASYNC_EXEC_QUEUE_SIZE", u64 => |n| c.async_tail_call_queue_size = n.clamp(16, 512).next_power_of_two() as u32;
        c"BPFTIME_ASYNC_EXEC_STACK_SIZE", u64 => |n| c.async_tail_call_stack_size = n.min(65536) as u32;
    }
    let pre = number::<i64>(c"BPFTIME_PROBE_READ_LOOKBEHIND_BYTES")
        .unwrap_or(c.probe_read_lookbehind_bytes.into());
    c.probe_read_lookbehind_bytes = pre.clamp(0, c.probe_read_window_bytes.into()) as u32;
    env(c"BPFTIME_VM_NAME", |v| v.map(|s| copy(&mut c.vm_name, s)));
    c.verifier_mode = env(c"BPFTIME_VERIFIER_LEVEL", |v| match v {
        Some(b"STRICT") => 1,
        Some(b"NO_VERIFY") => 2,
        _ => 0,
    });
    c.enable_gpu_gdrcopy = env(c"BPFTIME_GPU_ARRAY_GDRCOPY", |v| {
        matches!(v, Some([b'1', ..]))
    });
    // Comma-separated [!]<glob_or_#index>[:nth]. Zero or omitted on a name
    // selects entry, 1..32 selects a tail call, and ! excludes a match.
    read(c"BPFTIME_ASYNC_EXEC", &mut c.async_tail_call_rules);
    env(c"BPFTIME_LOG_OUTPUT", |v| {
        v.filter(|s| !s.is_empty())
            .map(|s| copy(&mut c.logger_output_path, s))
    });
}
