//! Loadable PTX compiler. One invocation owns the native handle. The host
//! borrows either its program or its diagnostic until recompile or destroy.
use std::ffi::{c_char, CStr, CString};

extern "C" {
    fn setlocale(category: i32, locale: *const c_char) -> *mut c_char;
    fn nvPTXCompilerCreate(out: &mut usize, len: usize, ptx: *const c_char) -> i32;
    fn nvPTXCompilerDestroy(handle: &mut usize) -> i32;
    fn nvPTXCompilerCompile(handle: usize, count: i32, args: *const *const c_char) -> i32;
    fn nvPTXCompilerGetErrorLogSize(handle: usize, size: &mut usize) -> i32;
    fn nvPTXCompilerGetErrorLog(handle: usize, out: *mut u8) -> i32;
    fn nvPTXCompilerGetCompiledProgramSize(handle: usize, size: &mut usize) -> i32;
    fn nvPTXCompilerGetCompiledProgram(handle: usize, out: *mut u8) -> i32;
}

struct Handle(usize);
impl Drop for Handle {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe { nvPTXCompilerDestroy(&mut self.0) };
        }
    }
}

type Output = Result<Vec<u8>, CString>;

// The caller supplies count valid argument strings. Pair each size query
// with its matching reader on the same private, immutable compilation.
unsafe fn compile(ptx: &CStr, args: *const *const c_char, count: i32) -> Output {
    let mut h = Handle(0);
    let created = nvPTXCompilerCreate(&mut h.0, ptx.count_bytes(), ptx.as_ptr()) == 0;
    let mut n = 0;
    if h.0 == 0 {
        return Err(CString::default());
    }
    if !created || nvPTXCompilerCompile(h.0, count, args) != 0 {
        if nvPTXCompilerGetErrorLogSize(h.0, &mut n) != 0 || n == 0 {
            return Err(CString::default());
        }
        let mut log = vec![0; n];
        if nvPTXCompilerGetErrorLog(h.0, log.as_mut_ptr()) != 0 {
            return Err(CString::default());
        }
        log.truncate(log.iter().position(|&c| c == 0).unwrap_or(n));
        return Err(CString::new(log).unwrap_or_default());
    }
    if nvPTXCompilerGetCompiledProgramSize(h.0, &mut n) != 0 || n == 0 {
        return Err(CString::default());
    }
    let mut elf = vec![0; n];
    if nvPTXCompilerGetCompiledProgram(h.0, elf.as_mut_ptr()) != 0 {
        return Err(CString::default());
    }
    Ok(elf)
}

#[no_mangle]
pub extern "C" fn nv_attach_impl_create_compiler() -> Box<Output> {
    const LC_ALL: i32 = 6; // Linux
    static INIT_LOCALE: std::sync::Once = std::sync::Once::new();
    // Early character classification can fault before locale initialization.
    INIT_LOCALE.call_once(|| unsafe {
        setlocale(LC_ALL, c"".as_ptr());
    });
    Box::new(Ok(Vec::new()))
}

#[no_mangle]
pub extern "C" fn nv_attach_impl_destroy_compiler(_output: Option<Box<Output>>) {}

/// # Safety
/// Provide a NUL-terminated source and count argument strings. Discard
/// previous borrowed outputs before compiling again.
#[no_mangle]
pub unsafe extern "C" fn nv_attach_impl_compile(
    output: Option<&mut Output>,
    ptx: *const c_char,
    args: *const *const c_char,
    count: i32,
) -> i32 {
    let Some(out) = output else { return -1 };
    if ptx.is_null() || count < 0 || (count > 0 && args.is_null()) {
        *out = Ok(Vec::new());
        return -1;
    }
    *out = compile(CStr::from_ptr(ptx), args, count);
    if out.is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub extern "C" fn nv_attach_impl_get_error_log(output: Option<&Output>) -> *const c_char {
    match output {
        Some(Err(log)) => log.as_ptr(),
        _ => c"".as_ptr(),
    }
}

#[no_mangle]
pub extern "C" fn nv_attach_impl_get_compiled_program(
    output: Option<&Output>,
    data: Option<&mut *const u8>,
    len: Option<&mut usize>,
) -> i32 {
    let (Some(out), Some(data), Some(len)) = (output, data, len) else {
        return -1;
    };
    let bytes = out.as_deref().unwrap_or_default();
    *data = bytes.as_ptr();
    *len = bytes.len();
    0
}
