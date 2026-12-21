// SPDX-License-Identifier: MIT
use super::*;
use core::arch::asm;

// Read-only view of the BootstrapConfig ABI returned by agent_config.
#[repr(C)]
pub(super) struct BootstrapConfig {
    global_shm_name: [c_char; 256],
    allow_process: [c_char; 1024],
    deny_process: [c_char; 1024],
    log_output: [c_char; 1024],
    host_procfs: [c_char; 1024],
    system_analysis_tpbase_offset: u64,
    has_system_analysis_tpbase_offset: bool,
    has_log_output: bool,
    pub(super) enable_agent_ipc: bool,
    go_seccomp: bool,
    invalid_process_filter: bool,
}
extern "C" {
    pub(super) fn agent_config() -> *const BootstrapConfig;
    fn set_agent_logger(output: Args);
    fn bpftime_attach_ctx_init_from_handlers(ctx: Ptr, failed: &mut i32) -> i32;
    pub(super) fn dlsym(handle: Ptr, symbol: Args) -> Ptr;
}
// The Darwin initializer can run before the runtime snapshots the environment.
#[cfg(target_os = "macos")]
pub(super) unsafe fn preload_ready() -> bool {
    extern "C" {
        fn bpftime_rs_bootstrap_config(cfg: *mut BootstrapConfig);
        fn bpftime_rs_shm_exists(name: Args) -> bool;
    }
    let cfg = agent_config();
    bpftime_rs_bootstrap_config(cfg.cast_mut());
    !skip_agent(null()) && bpftime_rs_shm_exists((*cfg).global_shm_name.as_ptr())
}

pub(super) unsafe fn configure_logger(sink: Args) {
    if sink.is_null() && state() != IDLE {
        return;
    }
    let c = &*agent_config();
    let output = if c.has_log_output {
        c.log_output.as_ptr()
    } else {
        null()
    };
    let explicit = !sink.is_null() && *sink != 0;
    set_agent_logger(if explicit { sink } else { output });
}
pub(super) unsafe fn bytes<'a>(p: Args) -> &'a [u8] {
    p.as_ref().map_or(&[], |_| CStr::from_ptr(p).to_bytes())
}
pub(super) unsafe fn skip_agent(argv: Args) -> bool {
    let cfg = &*agent_config();
    let allow = bytes(cfg.allow_process.as_ptr());
    let deny = bytes(cfg.deny_process.as_ptr());
    if cfg.invalid_process_filter || (allow.is_empty() && deny.is_empty()) {
        return cfg.invalid_process_filter;
    }

    #[cfg(target_os = "linux")]
    let mut path = [0u8; 4096];
    #[cfg(target_os = "linux")]
    let (argv, exe) = {
        extern "C" {
            static program_invocation_short_name: Args;
        }
        let n = read_exe(path.as_mut_ptr());
        let default = program_invocation_short_name;
        let argv = if argv.is_null() { default } else { argv };
        (argv, path.get(..n).unwrap_or_default())
    };
    #[cfg(target_os = "macos")]
    let (argv, exe) = {
        extern "C" {
            fn getprogname() -> Args;
        }
        (if argv.is_null() { getprogname() } else { argv }, &[][..])
    };
    filtered(deny, allow, bytes(argv), exe)
}

pub(super) fn basename(path: &[u8]) -> &[u8] {
    path.rsplit(|&b| b == b'/').next().unwrap_or_default()
}

fn filtered(deny: &[u8], allow: &[u8], argv: &[u8], exe: &[u8]) -> bool {
    let exe = exe.strip_suffix(b" (deleted)").unwrap_or(exe);
    let names = [basename(argv), basename(exe)];
    let matches = |list: &[u8]| {
        list.split(|&b| b == b',').any(|mut token| {
            while let [b' ' | b'\t', rest @ ..] = token {
                token = rest;
            }
            while let [rest @ .., b' ' | b'\t'] = token {
                token = rest;
            }
            !token.is_empty() && names.contains(&token)
        })
    };
    matches(deny) || !allow.is_empty() && !matches(allow)
}

#[test]
fn process_filter() {
    let skip =
        |deny: &[u8], allow: &[u8]| filtered(deny, allow, b"/bin/sh", b"/bin/dash (deleted)");
    assert!(!skip(b"", b""));
    assert!(!skip(b"", b" sh , ,"));
    assert!(!skip(b"", b"bash,\tdash"));
    assert!(skip(b"dash", b"sh"));
    assert!(skip(b"sh", b"dash"));
    assert!(skip(b"", b"ash"));
}

// Address the existing callback flag and loader recursion depth with initial-exec TLS.
#[cfg(target_os = "linux")]
macro_rules! tls {
    ($name:literal) => {{
        let ptr: usize;
        #[cfg(target_arch = "x86_64")]
        asm!(concat!("mov {0}, [rip + ", $name, "@GOTTPOFF]"), "add {0}, fs:[0]", out(reg) ptr);
        #[cfg(target_arch = "aarch64")]
        asm!(concat!("adrp {0}, :gottprel:", $name),
             concat!("ldr {0}, [{0}, :gottprel_lo12:", $name, "]"),
             "mrs {1}, tpidr_el0", "add {0}, {0}, {1}", out(reg) ptr, out(reg) _);
        #[cfg(target_arch = "riscv64")]
        asm!(concat!("la.tls.ie {0}, ", $name), "add {0}, {0}, tp", out(reg) ptr);
        ptr as *mut u8
    }}
}
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    " .balign 4",
    "loader_nesting: .zero 4",
    ".popsection"
);

pub(super) unsafe fn loader_depth(delta: i32) -> i32 {
    #[cfg(target_os = "linux")]
    {
        let p = tls!("loader_nesting").cast::<i32>();
        p.replace((*p).wrapping_add(delta))
    }
    #[cfg(target_os = "macos")]
    {
        let _ = delta;
        0
    }
}
pub(super) unsafe fn attach_handlers(ctx: Ptr) -> i32 {
    #[cfg(target_os = "linux")]
    let flag = tls!("current_thread_attach_callbacks_suppressed");
    #[cfg(target_os = "macos")]
    let flag: *mut u8;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    asm!("adrp x0, _current_thread_attach_callbacks_suppressed@TLVPPAGE",
         "ldr x0, [x0, _current_thread_attach_callbacks_suppressed@TLVPPAGEOFF]",
         "ldr x8, [x0]", "blr x8", out("x0") flag, clobber_abi("C"));
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    asm!("mov rdi, [rip + _current_thread_attach_callbacks_suppressed@TLVP]",
         "call [rdi]", out("rax") flag, clobber_abi("C"));
    let old = flag.replace(1);
    let mut failed = 0;
    let rc = bpftime_attach_ctx_init_from_handlers(ctx, &mut failed);
    flag.write(old);
    match rc {
        ..0 => rc,
        _ => failed,
    }
}

pub(super) const CONTROL: Args = c"bpftime_agent_control".as_ptr();
pub(super) unsafe fn delegate_to_resident(data: Args) -> bool {
    #[cfg(target_os = "linux")]
    if forward_refresh(data) {
        return true;
    }
    configure_logger(null());
    let other = |p: Ptr| !p.is_null() && p != bpftime_agent_control as Ptr;
    let control = dlsym(usize::MAX as Ptr, CONTROL);
    #[cfg(target_os = "linux")]
    let control = if other(control) { control } else { resident() };
    if !other(control) {
        return false;
    }
    core::mem::transmute::<Ptr, unsafe extern "C" fn(Args)>(control)(data);
    true
}
