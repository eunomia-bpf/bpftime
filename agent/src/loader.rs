// SPDX-License-Identifier: MIT
use super::*;

extern "C" {
    pub(super) fn dlsym(handle: Ptr, symbol: Args) -> Ptr;
    #[cfg(target_os = "linux")]
    static program_invocation_short_name: Args;
    #[cfg(target_os = "macos")]
    fn getprogname() -> Args;
}
pub(super) fn next(symbol: &CStr) -> Ptr {
    unsafe { dlsym(usize::MAX as Ptr, symbol.as_ptr()) }
}
// The Darwin initializer can run before the runtime snapshots the environment.
#[cfg(target_os = "macos")]
pub(super) fn preload_ready() -> bool {
    let cfg = agent_config();
    unsafe {
        bootstrap(&mut *cfg.cast_mut());
        !skip_agent(None) && bpftime_rs_shm_status((*cfg).global_shm_name.as_ptr()) == 0
    }
}

pub(super) unsafe fn bytes<'a>(p: Args) -> &'a [u8] {
    p.as_ref().map_or(&[], |_| CStr::from_ptr(p).to_bytes())
}
pub(super) fn skip_agent(argv: Option<&CStr>) -> bool {
    let cfg = unsafe { &*agent_config() };
    let [allow, deny] =
        [cfg.allow_process.as_ptr(), cfg.deny_process.as_ptr()].map(|p| unsafe { bytes(p) });
    if cfg.invalid_process_filter || (allow.is_empty() && deny.is_empty()) {
        return cfg.invalid_process_filter;
    }
    #[cfg(target_os = "linux")]
    let mut path = [0u8; 4096];
    #[cfg(target_os = "linux")]
    let exe = read_exe(&mut path);
    #[cfg(target_os = "macos")]
    let exe = &[];
    #[cfg(target_os = "linux")]
    let default = || unsafe { bytes(program_invocation_short_name) };
    #[cfg(target_os = "macos")]
    let default = || unsafe { bytes(getprogname()) };
    let name = argv.map_or_else(default, CStr::to_bytes);
    filtered(deny, allow, name, exe)
}

#[forbid(unsafe_code)]
fn filtered(deny: &[u8], allow: &[u8], argv: &[u8], exe: &[u8]) -> bool {
    let exe = exe.strip_suffix(b" (deleted)").unwrap_or(exe);
    let names = [argv, exe].map(|s| s.rsplit(|&b| b == b'/').next().unwrap_or_default());
    let matches = |list: &[u8]| {
        list.split(|&b| b == b',').any(|token| {
            let nonblank = |b: &u8| !matches!(b, b' ' | b'\t');
            let Some(start) = token.iter().position(nonblank) else {
                return false;
            };
            let end = token.iter().rposition(nonblank).unwrap_or(start);
            names.contains(&&token[start..=end])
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

#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".pushsection .tbss,\"awT\",%nobits",
    " .balign 4",
    "loader_nesting: .zero 4",
    ".popsection"
);

pub(super) fn loader_depth(delta: i32) -> i32 {
    #[cfg(target_os = "linux")]
    unsafe {
        let p = tls!("loader_nesting", i32);
        p.replace((*p).wrapping_add(delta))
    }
    #[cfg(target_os = "macos")]
    {
        let _ = delta;
        0
    }
}
pub(super) const CONTROL: &CStr = c"bpftime_agent_control";
type Control = unsafe extern "C" fn(Args);
pub(super) fn resident_control() -> Option<Control> {
    let other = |p: Ptr| !p.is_null() && p != bpftime_agent_control as Ptr;
    let control = next(CONTROL);
    #[cfg(target_os = "linux")]
    let control = if other(control) { control } else { resident() };
    // Only the matching control symbol from another loaded object is callable.
    other(control).then(|| unsafe { core::mem::transmute::<Ptr, Control>(control) })
}
