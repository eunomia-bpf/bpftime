//! Adapt PTX before computing its cache key. Preserve target modifiers and
//! leave the version alone on architectures that need no upgrade.
use std::ffi::{c_char, CStr, CString};
use std::ptr;

fn replace(ptx: &mut Vec<u8>, directive: &[u8], value: &[u8]) {
    let Some(pos) = ptx.windows(directive.len()).position(|w| w == directive) else {
        return;
    };
    let mut start = pos + directive.len();
    while matches!(ptx.get(start), Some(b' ' | b'\t')) {
        start += 1;
    }
    let end = ptx[start..]
        .iter()
        .position(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b','))
        .map_or(ptx.len(), |n| start + n);
    if start != end {
        ptx.splice(start..end, value.iter().copied());
    }
}
fn rewrite(mut ptx: Vec<u8>, sm: &[u8]) -> Vec<u8> {
    if sm.is_empty() {
        return ptx;
    }
    let arch = sm
        .strip_prefix(b"sm_")
        .unwrap_or_default()
        .iter()
        .copied()
        .take_while(u8::is_ascii_digit)
        .fold(0u32, |n, d| {
            n.saturating_mul(10).saturating_add((d - b'0') as u32)
        });
    let version = match arch {
        120.. => Some(b"8.7"),
        103.. => Some(b"8.8"),
        100.. => Some(b"8.5"),
        _ => None,
    };
    if let Some(v) = version {
        replace(&mut ptx, b".version", v)
    }
    replace(&mut ptx, b".target", sm);
    ptx
}
#[no_mangle]
unsafe extern "C" fn nv_rewrite(ptx: *const c_char, sm: *const c_char) -> *mut c_char {
    let input = CStr::from_ptr(ptx).to_bytes();
    let arch = CStr::from_ptr(sm).to_bytes();
    CString::new(rewrite(input.to_vec(), arch)).map_or(ptr::null_mut(), CString::into_raw)
}
#[no_mangle]
unsafe extern "C" fn nv_string_free(p: *mut c_char) {
    drop(CString::from_raw(p))
}

extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuCtxGetDevice(dev: *mut i32) -> i32;
    fn cuDeviceGet(dev: *mut i32, index: i32) -> i32;
    fn cuDeviceGetAttribute(out: *mut i32, attr: i32, dev: i32) -> i32;
    fn cuModuleLoadDataEx(
        module: *mut usize,
        image: *const u8,
        count: u32,
        opts: *const i32,
        vals: *mut usize,
    ) -> i32;
    fn cuModuleUnload(module: usize) -> i32;
    fn cuModuleGetGlobal_v2(
        ptr: *mut u64,
        len: *mut usize,
        module: usize,
        name: *const c_char,
    ) -> i32;
    fn cuMemcpyHtoD_v2(dst: u64, src: *const u8, n: usize) -> i32;
}
#[no_mangle]
unsafe extern "C" fn nv_compute_capability() -> i32 {
    const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    const COMPUTE_CAPABILITY_MINOR: i32 = 76;
    let (mut dev, mut major, mut minor) = (0, 0, 0);
    if cuCtxGetDevice(&mut dev) != 0 && (cuInit(0) != 0 || cuDeviceGet(&mut dev, 0) != 0)
        || cuDeviceGetAttribute(&mut major, COMPUTE_CAPABILITY_MAJOR, dev) != 0
        || cuDeviceGetAttribute(&mut minor, COMPUTE_CAPABILITY_MINOR, dev) != 0
    {
        return 0;
    }
    10 * major + minor
}

unsafe fn copy_global(module: usize, name: &CStr, data: *const u8, len: usize) -> bool {
    let (mut ptr, mut bytes) = (0, 0);
    !data.is_null()
        && cuModuleGetGlobal_v2(&mut ptr, &mut bytes, module, name.as_ptr()) == 0
        && bytes <= len
        && cuMemcpyHtoD_v2(ptr, data, bytes) == 0
}
#[no_mangle]
unsafe extern "C" fn nv_load_module(
    elf: *const u8,
    shared: usize,
    maps: *const u8,
    len: usize,
) -> *mut () {
    let mut module = 0;
    if cuModuleLoadDataEx(&mut module, elf, 0, ptr::null(), ptr::null_mut()) != 0 {
        return ptr::null_mut();
    }
    if shared != 0
        && !(copy_global(
            module,
            c"constData",
            (&raw const shared).cast(),
            size_of::<usize>(),
        ) && copy_global(module, c"map_info", maps, len))
    {
        cuModuleUnload(module);
        return ptr::null_mut();
    }
    module as *mut ()
}

#[test]
fn keeps_modifiers_and_upgrades_version() {
    let input = b".version 8.1\n.target\tsm_61, texmode_independent\n";
    for (arch, ver) in [
        ("sm_86", "8.1"),
        ("sm_100a", "8.5"),
        ("sm_103", "8.8"),
        ("sm_120", "8.7"),
    ] {
        assert_eq!(
            rewrite(input.to_vec(), arch.as_bytes()),
            format!(".version {ver}\n.target\t{arch}, texmode_independent\n").as_bytes()
        );
    }
}

#[test]
fn rewrites_ptx_with_non_utf8_line_info() {
    let input = c".version 8.1\n.target sm_61\n.file 1 \"/tmp/caf\xe9.cu\"\n";
    unsafe {
        let output = nv_rewrite(input.as_ptr(), c"sm_120".as_ptr());
        assert!(!output.is_null());
        assert_eq!(
            CString::from_raw(output).as_bytes(),
            b".version 8.7\n.target sm_120\n.file 1 \"/tmp/caf\xe9.cu\"\n"
        );
    }
}
