//! Existing loadable PTX compiler ABI. Output slices live until the next
//! compile or destroy. The native compiler itself is scoped to one invocation.
use std::ffi::{c_char, CStr};

type GetSize = unsafe extern "C" fn(usize, *mut usize) -> i32;
type GetData = unsafe extern "C" fn(usize, *mut u8) -> i32;
extern "C" {
    fn setlocale(category: i32, locale: *const c_char) -> *mut c_char;
    fn nvPTXCompilerCreate(out: *mut usize, len: usize, ptx: *const c_char) -> i32;
    fn nvPTXCompilerDestroy(handle: *mut usize) -> i32;
    fn nvPTXCompilerCompile(handle: usize, count: i32, args: *const *const c_char) -> i32;
    fn nvPTXCompilerGetErrorLogSize(handle: usize, size: *mut usize) -> i32;
    fn nvPTXCompilerGetErrorLog(handle: usize, out: *mut u8) -> i32;
    fn nvPTXCompilerGetInfoLogSize(handle: usize, size: *mut usize) -> i32;
    fn nvPTXCompilerGetInfoLog(handle: usize, out: *mut u8) -> i32;
    fn nvPTXCompilerGetCompiledProgramSize(handle: usize, size: *mut usize) -> i32;
    fn nvPTXCompilerGetCompiledProgram(handle: usize, out: *mut u8) -> i32;
}
struct Handle(usize);
impl Drop for Handle {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe {
                nvPTXCompilerDestroy(&mut self.0);
            }
        }
    }
}
impl Handle {
    unsafe fn read(&self, size: GetSize, read: GetData) -> Vec<u8> {
        let mut n = 0;
        if self.0 == 0 || size(self.0, &mut n) != 0 || n == 0 {
            return vec![];
        }
        let mut v = vec![0; n];
        if read(self.0, v.as_mut_ptr()) != 0 {
            v.clear()
        }
        v
    }
}

#[derive(Default)]
pub struct Output {
    error: Vec<u8>,
    info: Vec<u8>,
    elf: Vec<u8>,
}
#[no_mangle]
pub extern "C" fn nv_attach_impl_create_compiler() -> *mut Output {
    const LC_ALL: i32 = 6; // Linux
    static INIT_LOCALE: std::sync::Once = std::sync::Once::new();
    // Early character classification can fault before locale initialization.
    INIT_LOCALE.call_once(|| unsafe {
        setlocale(LC_ALL, c"".as_ptr());
    });
    Box::into_raw(Box::default())
}
/// # Safety
/// Pass null or transfer sole ownership of a live handle from
/// `nv_attach_impl_create_compiler`. Discard all borrowed outputs first.
#[no_mangle]
pub unsafe extern "C" fn nv_attach_impl_destroy_compiler(ptr: *mut Output) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr))
    }
}
/// # Safety
/// Use an exclusive live handle, NUL-terminated `ptx` and `count` pointers
/// to NUL-terminated strings in `args`. This invalidates prior outputs.
#[no_mangle]
pub unsafe extern "C" fn nv_attach_impl_compile(
    ptr: *mut Output,
    ptx: *const c_char,
    args: *const *const c_char,
    count: i32,
) -> i32 {
    let Some(out) = ptr.as_mut() else { return -1 };
    *out = Output::default();
    if ptx.is_null() || count < 0 || (count > 0 && args.is_null()) {
        return -1;
    }
    let mut h = Handle(0);
    if nvPTXCompilerCreate(&mut h.0, CStr::from_ptr(ptx).count_bytes(), ptx) != 0
        || nvPTXCompilerCompile(h.0, count, args) != 0
    {
        out.error = h.read(nvPTXCompilerGetErrorLogSize, nvPTXCompilerGetErrorLog);
        out.error.push(0);
        return -1;
    }
    out.elf = h.read(
        nvPTXCompilerGetCompiledProgramSize,
        nvPTXCompilerGetCompiledProgram,
    );
    out.info = h.read(nvPTXCompilerGetInfoLogSize, nvPTXCompilerGetInfoLog);
    out.info.push(0);
    if out.elf.is_empty() {
        -1
    } else {
        0
    }
}
fn log(bytes: Option<&Vec<u8>>) -> *const c_char {
    bytes
        .filter(|b| !b.is_empty())
        .map_or(c"".as_ptr(), |b| b.as_ptr().cast())
}
/// # Safety
/// Pass null or a live compiler handle. Read the borrowed log only until
/// the next compile or destruction of the handle.
#[no_mangle]
pub unsafe extern "C" fn nv_attach_impl_get_info_log(p: *const Output) -> *const c_char {
    log(p.as_ref().map(|out| &out.info))
}
/// # Safety
/// Pass null or a live compiler handle. Read the borrowed log only until
/// the next compile or destruction of the handle.
#[no_mangle]
pub unsafe extern "C" fn nv_attach_impl_get_error_log(p: *const Output) -> *const c_char {
    log(p.as_ref().map(|out| &out.error))
}
/// # Safety
/// Use an exclusive live handle and distinct writable `data` and `len` slots.
/// The returned bytes are borrowed until the next compile or destruction.
#[no_mangle]
pub unsafe extern "C" fn nv_attach_impl_get_compiled_program(
    p: *mut Output,
    data: *mut *mut u8,
    len: *mut usize,
) -> i32 {
    let (Some(out), Some(dest), Some(size)) = (p.as_mut(), data.as_mut(), len.as_mut()) else {
        return -1;
    };
    *dest = out.elf.as_mut_ptr();
    *size = out.elf.len();
    0
}
