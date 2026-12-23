// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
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
    return_if!(p.is_null(), &[]);
    unsafe { CStr::from_ptr(p) }.to_bytes()
}
pub(super) fn skip_agent(argv: Option<&CStr>) -> bool {
    let cfg = unsafe { &*agent_config() };
    let [allow, deny] =
        [cfg.allow_process.as_ptr(), cfg.deny_process.as_ptr()].map(|p| unsafe { bytes(p) });
    if cfg.invalid_process_filter || (allow.is_empty() && deny.is_empty()) {
        return cfg.invalid_process_filter;
    }
    #[cfg(target_os = "linux")]
    let default = || unsafe { bytes(program_invocation_short_name) };
    #[cfg(target_os = "macos")]
    let default = || unsafe { bytes(getprogname()) };
    let name = argv.map_or_else(default, CStr::to_bytes);
    #[cfg(target_os = "linux")]
    return filtered(deny, allow, name, read_exe(&mut [0; 4096]));
    #[cfg(target_os = "macos")]
    filtered(deny, allow, name, &[])
}

fn filtered(deny: &[u8], allow: &[u8], argv: &[u8], exe: &[u8]) -> bool {
    let exe = exe.strip_suffix(b" (deleted)").unwrap_or(exe);
    let names = [argv, exe].map(|s| s.rsplit(|&b| b == b'/').next().unwrap_or_default());
    let matches = |list: &[u8]| {
        list.split(|&b| b == b',').any(|token| {
            let nonblank = |b: &u8| !matches!(b, b' ' | b'\t');
            let start = some_or_return!(token.iter().position(nonblank), false);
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
    ".globl loader_nesting",
    ".hidden loader_nesting",
    "loader_nesting: .zero 4",
    ".popsection"
);

#[cfg(target_os = "linux")]
#[inline(always)]
pub(super) fn enter_loader() -> (impl Drop, bool) {
    use core::cell::Cell;
    struct Scope(&'static Cell<i32>);
    impl Drop for Scope {
        fn drop(&mut self) {
            self.0.set(self.0.get().wrapping_sub(1));
        }
    }
    // Static TLS lives for the calling thread. The Cell keeps the guard on that thread.
    let depth = unsafe { &*tls!("loader_nesting", Cell<i32>) };
    let old = depth.replace(depth.get().wrapping_add(1));
    (Scope(depth), old == 0)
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
