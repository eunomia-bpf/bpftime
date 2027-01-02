#![allow(unsafe_code)]
//! Sole unsafe FFI boundary for CUDA driver/runtime, GDRCopy, PTX compiler,
//! kernel-map syscalls, dynamic loader, and inline-hook ABI bridges.
//! Scalar/output-only calls are `safe` in `unsafe extern "C"`; handle/pointer
//! calls stay private behind opaque typed Rust handles and `&Context` bridges.
use crate::{device::Handle, mailbox::Mailbox, maps};
pub(crate) use bpftime_attach_common::linux::{for_each_module, with_dynamic_symbol};
use bpftime_attach_common::linux::{
    getpagesize, run_cli_subcommand, DlHandle, MappedRegion, OwnedFd,
};
use bpftime_attach_common::raw::dlsym_scope;
use bpftime_runtime::{
    log_emit, register_map_backend, return_if, some_or_return, state_mapping, sys, trace_printk,
    BoundedLock, BoundedOnce, MapOp, MapResult,
};
use core::borrow::Borrow;
use core::ffi::{c_char, c_void, CStr};
use core::mem::{size_of_val, transmute, transmute_copy, DropGuard};
use core::num::NonZeroUsize;
use core::ptr::{with_exposed_provenance, with_exposed_provenance_mut, NonNull};
use core::slice::{from_raw_parts, from_raw_parts_mut};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
    fn pthread_key_create(key: *mut u32, dtor: Option<unsafe extern "C" fn(*mut c_void)>) -> i32;
    fn pthread_getspecific(key: u32) -> *mut c_void;
    fn pthread_setspecific(key: u32, value: *const c_void) -> i32;
    fn pthread_create(
        thread: *mut usize,
        attr: *const c_void,
        start: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        arg: *mut c_void,
    ) -> i32;
    fn pthread_join(thread: usize, retval: *mut *mut c_void) -> i32;
    fn pthread_self() -> usize;
    fn pthread_equal(first: usize, second: usize) -> i32;
    fn nanosleep(request: *const [i64; 2], remaining: *mut [i64; 2]) -> i32;
    fn pread(fd: i32, buf: *mut c_void, count: usize, offset: i64) -> isize;
}

type Sym = NonNull<c_char>;
type PtrBuf = NonNull<u8>;

pub(crate) struct Buf<T> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
}
unsafe impl<T: Send> Send for Buf<T> {}
unsafe impl<T: Sync> Sync for Buf<T> {}

impl<T> Buf<T> {
    pub(crate) const fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
        }
    }
    pub(crate) fn with_capacity(cap: usize) -> Option<Self> {
        let mut out = Self::new();
        out.reserve(cap)?;
        Some(out)
    }
    fn reserve(&mut self, add: usize) -> Option<()> {
        let need = self.len.checked_add(add)?;
        return_if!(need <= self.cap, Some(()));
        let mut cap = self.cap.max(1);
        while cap < need {
            cap = cap.checked_mul(2)?;
        }
        let bytes = cap.checked_mul(size_of::<T>())?;
        let prev = if self.cap == 0 {
            core::ptr::null_mut()
        } else {
            self.ptr.as_ptr().cast()
        };
        let raw = unsafe { realloc(prev, bytes) };
        self.ptr = NonNull::new(raw.cast())?;
        self.cap = cap;
        Some(())
    }
    pub(crate) fn push(&mut self, value: T) -> Option<()> {
        self.insert(self.len, value)
    }
    pub(crate) fn extend(&mut self, values: &[T]) -> Option<()>
    where
        T: Copy,
    {
        self.reserve(values.len())?;
        unsafe {
            self.ptr
                .as_ptr()
                .add(self.len)
                .copy_from_nonoverlapping(values.as_ptr(), values.len());
        }
        self.len += values.len();
        Some(())
    }
    pub(crate) fn append(&mut self, other: &mut Self) -> Option<()> {
        self.reserve(other.len)?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                other.ptr.as_ptr(),
                self.ptr.as_ptr().add(self.len),
                other.len,
            );
        }
        self.len += other.len;
        other.len = 0;
        Some(())
    }
    pub(crate) fn insert(&mut self, idx: usize, value: T) -> Option<()> {
        return_if!(idx > self.len, None);
        self.reserve(1)?;
        unsafe {
            let dst = self.ptr.as_ptr().add(idx);
            core::ptr::copy(dst, dst.add(1), self.len - idx);
            dst.write(value);
        }
        self.len += 1;
        Some(())
    }
    pub(crate) fn remove(&mut self, idx: usize) -> Option<T> {
        return_if!(idx >= self.len, None);
        unsafe {
            let dst = self.ptr.as_ptr().add(idx);
            let value = dst.read();
            core::ptr::copy(dst.add(1), dst, self.len - idx - 1);
            self.len -= 1;
            Some(value)
        }
    }
    pub(crate) fn truncate(&mut self, len: usize) {
        return_if!(len >= self.len);
        let count = self.len - len;
        self.len = len;
        unsafe {
            core::ptr::drop_in_place(core::ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr().add(len),
                count,
            ));
        }
    }
}
impl<T> Default for Buf<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> Drop for Buf<T> {
    fn drop(&mut self) {
        self.truncate(0);
        if self.cap != 0 {
            unsafe { free(self.ptr.as_ptr().cast()) };
        }
    }
}
impl<T> core::ops::Deref for Buf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}
impl<T> core::ops::DerefMut for Buf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}
impl<T> Borrow<[T]> for Buf<T> {
    fn borrow(&self) -> &[T] {
        self
    }
}
impl<T> AsRef<[T]> for Buf<T> {
    fn as_ref(&self) -> &[T] {
        self
    }
}

pub(crate) type Bytes = Buf<u8>;
impl Bytes {
    pub(crate) fn from_slice(bytes: &[u8]) -> Option<Self> {
        let mut out = Self::with_capacity(bytes.len())?;
        out.extend(bytes)?;
        Some(out)
    }
    pub(crate) fn with_len(len: usize) -> Option<Self> {
        let mut out = Self::new();
        out.resize(len, 0)?;
        Some(out)
    }
    pub(crate) fn concat(parts: &[&[u8]]) -> Option<Self> {
        let len = parts
            .iter()
            .try_fold(0usize, |acc, part| acc.checked_add(part.len()))?;
        let mut out = Self::with_capacity(len)?;
        for part in parts {
            out.extend(part)?;
        }
        Some(out)
    }
    pub(crate) fn resize(&mut self, len: usize, value: u8) -> Option<()> {
        if len <= self.len {
            self.truncate(len);
            return Some(());
        }
        self.reserve(len - self.len)?;
        unsafe {
            self.ptr
                .as_ptr()
                .add(self.len)
                .write_bytes(value, len - self.len)
        };
        self.len = len;
        Some(())
    }
    pub(crate) fn try_clone(&self) -> Option<Self> {
        Self::from_slice(self)
    }
}
impl PartialEq for Bytes {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl Eq for Bytes {}
impl PartialOrd for Bytes {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Bytes {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        (**self).cmp(&**other)
    }
}

pub(crate) struct CStrBuf(Bytes);
impl CStrBuf {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut raw = Bytes::with_capacity(bytes.len().checked_add(1)?)?;
        raw.extend(bytes)?;
        if raw.last() != Some(&0) {
            raw.push(0)?;
        }
        CStr::from_bytes_with_nul(&raw).ok()?;
        Some(Self(raw))
    }
}
impl core::ops::Deref for CStrBuf {
    type Target = CStr;
    fn deref(&self) -> &CStr {
        unsafe { CStr::from_bytes_with_nul_unchecked(&self.0) }
    }
}

pub(crate) struct Table<K, V>(Buf<(K, V)>);
impl<K: Ord, V> Default for Table<K, V> {
    fn default() -> Self {
        Self::new()
    }
}
impl<K: Ord, V> Table<K, V> {
    pub(crate) const fn new() -> Self {
        Self(Buf::new())
    }
    fn pos<Q: Ord + ?Sized>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
    {
        self.0
            .binary_search_by(|(candidate, _)| candidate.borrow().cmp(key))
    }
    pub(crate) fn get<Q: Ord + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.0.get(self.pos(key).ok()?).map(|(_, val)| val)
    }
    pub(crate) fn get_mut<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        let idx = self.pos(key).ok()?;
        self.0.get_mut(idx).map(|(_, val)| val)
    }
    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<Option<V>> {
        match self.pos(&key) {
            Ok(idx) => Some(
                self.0
                    .get_mut(idx)
                    .map(|(_, slot)| core::mem::replace(slot, value)),
            ),
            Err(idx) => self.0.insert(idx, (key, value)).map(|()| None),
        }
    }
    pub(crate) fn remove<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        self.0.remove(self.pos(key).ok()?).map(|(_, val)| val)
    }
    pub(crate) fn values(&self) -> impl Iterator<Item = &V> {
        self.0.iter().map(|(_, val)| val)
    }
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&K, &mut V) -> bool) {
        let mut idx = 0;
        while idx < self.0.len() {
            if self.0.get_mut(idx).is_some_and(|(k, v)| keep(k, v)) {
                idx += 1;
            } else {
                let _ = self.0.remove(idx);
            }
        }
    }
}
impl<K, V> core::ops::Deref for Table<K, V> {
    type Target = [(K, V)];
    fn deref(&self) -> &[(K, V)] {
        &self.0
    }
}

struct SharedInner<T> {
    strong: AtomicUsize,
    value: T,
}
pub(crate) struct Shared<T>(NonNull<SharedInner<T>>);
unsafe impl<T: Send + Sync> Send for Shared<T> {}
unsafe impl<T: Send + Sync> Sync for Shared<T> {}
impl<T> Shared<T> {
    pub(crate) fn try_new(value: T) -> Option<Self> {
        let ptr =
            NonNull::new(unsafe { malloc(size_of::<SharedInner<T>>()) }.cast::<SharedInner<T>>())?;
        unsafe {
            ptr.as_ptr().write(SharedInner {
                strong: AtomicUsize::new(1),
                value,
            })
        };
        Some(Self(ptr))
    }
    #[cfg(all(test, not(native)))]
    pub(crate) fn strong_count(&self) -> usize {
        unsafe { self.0.as_ref().strong.load(Ordering::Acquire) }
    }
}
impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        unsafe { self.0.as_ref().strong.fetch_add(1, Ordering::AcqRel) };
        Self(self.0)
    }
}
impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        if unsafe { self.0.as_ref().strong.fetch_sub(1, Ordering::AcqRel) } == 1 {
            unsafe {
                core::ptr::drop_in_place(&mut (*self.0.as_ptr()).value);
                free(self.0.as_ptr().cast());
            }
        }
    }
}
impl<T> core::ops::Deref for Shared<T> {
    type Target = T;
    fn deref(&self) -> &T {
        unsafe { &self.0.as_ref().value }
    }
}

// Reuse Linux OwnedFd / sys::linux wrappers for files, directories, and process spawn.
pub(crate) fn pread_exact(fd: &OwnedFd, offset: usize, dst: &mut [u8]) -> bool {
    let mut done = 0;
    while done < dst.len() {
        let tail = some_or_return!(dst.get_mut(done..), false);
        let off = some_or_return!(
            offset.checked_add(done).and_then(|v| i64::try_from(v).ok()),
            false
        );
        let count = unsafe { pread(fd.as_raw(), tail.as_mut_ptr().cast(), tail.len(), off) };
        if count < 0 && sys::host_errno() == sys::abi::EINTR as i32 {
            continue;
        }
        return_if!(count <= 0, false);
        done += count as usize;
    }
    true
}
pub(crate) fn file_size(fd: &OwnedFd) -> Option<usize> {
    Some(sys::linux::stat(fd.as_raw(), c"")?[5] as usize)
}
pub(crate) struct PatchProbe<'a> {
    pub program: &'a [u8],
    pub kernels: &'a [u8],
    pub attach_type: i32,
    pub words: &'a [u64],
}

pub(crate) struct PatchResponse {
    pub cubins: Buf<Bytes>,
    pub changed: Buf<Bytes>,
    pub entries: Buf<Bytes>,
}

static LATE_PTX_DIR: BoundedLock<Option<Bytes>> = BoundedLock::new(None);
static DISABLE_CUOBJDUMP: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_late_ptx(dir: Option<&[u8]>, disable_cuobjdump: bool) {
    let dir = dir
        .filter(|value| !value.is_empty())
        .and_then(Bytes::from_slice);
    let _ = LATE_PTX_DIR.try_lock(|slot| *slot = dir);
    DISABLE_CUOBJDUMP.store(disable_cuobjdump, Ordering::Release);
}

pub(crate) fn late_ptx_dir() -> Option<Bytes> {
    LATE_PTX_DIR
        .try_read(|slot| slot.as_ref().and_then(Bytes::try_clone))
        .flatten()
        .or_else(|| {
            bpftime_runtime::env(c"BPFTIME_CUDA_LATE_PTX_DIR", |value| {
                value
                    .filter(|bytes| !bytes.is_empty())
                    .and_then(Bytes::from_slice)
            })
        })
}

pub(crate) fn cuobjdump_disabled() -> bool {
    DISABLE_CUOBJDUMP.load(Ordering::Acquire)
}

fn push_u32(out: &mut Bytes, value: u32) -> Option<()> {
    out.extend(&value.to_le_bytes())
}

fn push_bytes(out: &mut Bytes, value: &[u8]) -> Option<()> {
    push_u32(out, value.len().try_into().ok()?)?;
    out.extend(value)
}

fn read_u32(data: &[u8], pos: &mut usize) -> Option<usize> {
    let end = pos.checked_add(4)?;
    let value = u32::from_le_bytes(data.get(*pos..end)?.try_into().ok()?) as usize;
    *pos = end;
    Some(value)
}

fn read_section(data: &[u8], pos: &mut usize) -> Option<Buf<Bytes>> {
    let count = read_u32(data, pos)?;
    return_if!(count > data.len().checked_sub(*pos)? / 4, None);
    let mut items = Buf::with_capacity(count)?;
    for _ in 0..count {
        let len = read_u32(data, pos)?;
        let end = pos.checked_add(len)?;
        items.push(Bytes::from_slice(data.get(*pos..end)?)?)?;
        *pos = end;
    }
    Some(items)
}

pub(crate) fn run_cuda_patch(
    sm_arch: u32,
    mode: u8,
    payload: &[u8],
    probes: &[PatchProbe<'_>],
) -> Option<PatchResponse> {
    const MAX_RESPONSE: usize = 256 << 20;
    let mut request = Bytes::with_capacity(payload.len().saturating_add(1024))?;
    push_u32(&mut request, sm_arch)?;
    request.push(mode)?;
    push_bytes(&mut request, payload)?;
    push_u32(&mut request, probes.len().try_into().ok()?)?;
    for probe in probes {
        push_bytes(&mut request, probe.program)?;
        push_bytes(&mut request, probe.kernels)?;
        push_u32(&mut request, probe.attach_type as u32)?;
        push_u32(&mut request, probe.words.len().try_into().ok()?)?;
        for word in probe.words {
            request.extend(&word.to_le_bytes())?;
        }
    }
    let mut response = Bytes::new();
    let mut on_stdout = |chunk: &[u8]| {
        response
            .len()
            .checked_add(chunk.len())
            .is_some_and(|total| total <= MAX_RESPONSE)
            && response.extend(chunk).is_some()
    };
    let status = run_cli_subcommand(
        &[c"cuda-patch"],
        60_000_000_000,
        |send| send(&request),
        Some(&mut on_stdout),
        None,
    );
    let Ok(wait_status) = status else {
        log(4, b"Failed to spawn bpftime cuda-patch worker");
        return None;
    };
    if wait_status & 0x7f != 0 || ((wait_status >> 8) & 0xff) != 0 {
        log(4, b"bpftime cuda-patch worker exited abnormally");
        return None;
    }
    let mut pos = 0;
    let parsed = (|| {
        let cubins = read_section(&response, &mut pos)?;
        let changed = read_section(&response, &mut pos)?;
        let entries = read_section(&response, &mut pos)?;
        (pos == response.len()).then_some(PatchResponse {
            cubins,
            changed,
            entries,
        })
    })();
    if parsed.is_none() {
        log(4, b"Malformed bpftime cuda-patch response");
    }
    parsed
}

static TLS_KEY: BoundedOnce<u32> = BoundedOnce::new();
const TLS_STACK_CAPACITY: usize = 16;
extern "C" fn tls_free(ptr: *mut c_void) {
    unsafe { free(ptr) };
}
#[derive(Default)]
struct TlsState {
    entered: bool,
    len: usize,
    overflow: usize,
    stack: [[usize; 3]; TLS_STACK_CAPACITY],
}
fn tls_state() -> Option<&'static mut TlsState> {
    let key = *TLS_KEY.get_or_try_init(|| {
        let mut key = 0;
        (unsafe { pthread_key_create(&mut key, Some(tls_free)) } == 0).then_some(key)
    })?;
    if let Some(mut cur) = NonNull::new(unsafe { pthread_getspecific(key) }.cast::<TlsState>()) {
        return Some(unsafe { cur.as_mut() });
    }
    let mut state = NonNull::new(unsafe { malloc(size_of::<TlsState>()) }.cast::<TlsState>())?;
    unsafe {
        state.as_ptr().write(TlsState::default());
        if pthread_setspecific(key, state.as_ptr().cast()) != 0 {
            free(state.as_ptr().cast());
            return None;
        }
        Some(state.as_mut())
    }
}
pub(crate) fn tls_enter() -> bool {
    let state = some_or_return!(tls_state(), false);
    return_if!(state.entered, false);
    state.entered = true;
    true
}
pub(crate) fn tls_clear() {
    if let Some(state) = tls_state() {
        state.entered = false;
    }
}
pub(crate) fn tls_push(val: [usize; 3]) -> bool {
    let state = some_or_return!(tls_state(), false);
    let Some(slot) = state.stack.get_mut(state.len) else {
        state.overflow += 1;
        return false;
    };
    *slot = val;
    state.len += 1;
    true
}
pub(crate) fn tls_pop() -> Option<[usize; 3]> {
    let state = tls_state()?;
    if state.overflow > 0 {
        state.overflow -= 1;
        return None;
    }
    state.len = state.len.checked_sub(1)?;
    state.stack.get(state.len).copied()
}

pub(crate) struct Thread(usize);
impl Thread {
    pub(crate) fn spawn<F: FnOnce() + Send + 'static>(run: F) -> Option<Self> {
        let raw = unsafe { malloc(size_of::<F>()) };
        let closure = NonNull::new(raw.cast::<F>())?;
        unsafe { closure.as_ptr().write(run) };
        let mut handle = 0;
        if unsafe { pthread_create(&mut handle, core::ptr::null(), thread_run::<F>, raw) } != 0 {
            unsafe {
                core::ptr::drop_in_place(closure.as_ptr());
                free(raw);
            }
            return None;
        }
        Some(Self(handle))
    }
    pub(crate) fn join(self) -> i32 {
        unsafe { pthread_join(self.0, core::ptr::null_mut()) }
    }
    pub(crate) fn is_current(&self) -> bool {
        unsafe { pthread_equal(self.0, pthread_self()) != 0 }
    }
}
unsafe extern "C" fn thread_run<F: FnOnce() + Send>(arg: *mut c_void) -> *mut c_void {
    unsafe {
        arg.cast::<F>().read()();
        free(arg);
    }
    core::ptr::null_mut()
}
pub(crate) fn sleep_ms(ms: i64) {
    let req = [ms / 1000, (ms % 1000) * 1_000_000];
    unsafe {
        let _ = nanosleep(&req, core::ptr::null_mut());
    }
}

// SAFETY: scalar/output-only C functions that cannot dereference forged handles or caller buffers.
unsafe extern "C" {
    pub(crate) safe fn cuInit(flags: u32) -> i32;
    pub(crate) safe fn cuDeviceGetCount(count: &mut i32) -> i32;
    pub(crate) safe fn cuDeviceGet(dev: &mut i32, index: i32) -> i32;
    pub(crate) safe fn cuCtxGetDevice(dev: &mut i32) -> i32;
    pub(crate) safe fn cuDeviceGetAttribute(out: &mut i32, attr: i32, dev: i32) -> i32;
    pub(crate) safe fn cuCtxCreate_v2(ctx: &mut usize, flags: u32, dev: i32) -> i32;
    pub(crate) safe fn cuDevicePrimaryCtxRetain(ctx: &mut usize, dev: i32) -> i32;
    pub(crate) safe fn cuDevicePrimaryCtxRelease_v2(dev: i32) -> i32;
    pub(crate) safe fn cuCtxGetCurrent(ctx: &mut usize) -> i32;
    pub(crate) safe fn cuCtxPopCurrent_v2(ctx: &mut usize) -> i32;
    pub(crate) safe fn cuCtxSynchronize() -> i32;
    pub(crate) safe fn cuStreamCreate(stream: &mut usize, flags: u32) -> i32;
    pub(crate) safe fn cuMemAlloc_v2(ptr: &mut u64, size: usize) -> i32;
    pub(crate) safe fn cuEventCreate(event: &mut usize, flags: u32) -> i32;
    pub(crate) safe fn cudaHostAlloc(host: &mut usize, bytes: usize, flags: u32) -> i32;
    pub(crate) safe fn cudaSetDeviceFlags(flags: u32) -> i32;
    pub(crate) safe fn cudaGetLastError() -> i32;
}

// Handle- and pointer-consuming FFI entrypoints stay private behind sound Rust wrappers.
// Grouped by driver context/memory, module/event, PTX compiler, and libc helpers.
extern "C" {
    fn cuCtxSetCurrent(ctx: usize) -> i32;
    fn cuCtxPushCurrent_v2(ctx: usize) -> i32;
    fn cuStreamSynchronize(stream: usize) -> i32;
    fn cuMemsetD8_v2(ptr: u64, value: u8, len: usize) -> i32;
    fn cuIpcGetMemHandle(out: &mut Handle, ptr: u64) -> i32;
    fn cuIpcOpenMemHandle_v2(out: &mut u64, handle: Handle, flags: u32) -> i32;
    fn cuMemcpy(dst: u64, src: u64, len: usize) -> i32;
    fn cuMemcpyAsync(dst: u64, src: u64, len: usize, stream: usize) -> i32;
    fn cuMemHostRegister_v2(base: usize, len: usize, flags: u32) -> i32;
    fn cuMemHostGetDevicePointer_v2(out: &mut u64, host: usize, flags: u32) -> i32;
    fn cuModuleLoadData(module: &mut usize, image: PtrBuf) -> i32;
    fn cuModuleGetGlobal_v2(ptr: &mut u64, len: &mut usize, module: usize, name: Sym) -> i32;
    fn cuModuleGetFunction(out: &mut usize, module: usize, name: Sym) -> i32;
    fn cuLaunchKernel(
        func: usize,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: usize,
        args: usize,
        extra: usize,
    ) -> i32;
    fn cuEventQuery(event: usize) -> i32;
    fn cudaHostGetDevicePointer(out: &mut usize, base: usize, flags: u32) -> i32;
    fn cudaHostRegister(ptr: usize, bytes: usize, flags: u32) -> i32;
    fn cudaHostUnregister(base: usize) -> i32;
    fn cuPointerGetAttribute(out: PtrBuf, attr: i32, ptr: u64) -> i32;
}
// Teardown-only driver/runtime symbols are omitted in CPU unit tests (which do not link CUDA).
#[cfg(any(not(test), native))]
extern "C" {
    fn cuStreamDestroy_v2(stream: usize) -> i32;
    fn cuMemFree_v2(ptr: u64) -> i32;
    fn cuIpcCloseMemHandle(ptr: u64) -> i32;
    fn cuMemHostUnregister(base: usize) -> i32;
    fn cudaFreeHost(host: usize) -> i32;
    fn cuModuleUnload(module: usize) -> i32;
    fn cuEventDestroy_v2(event: usize) -> i32;
}

fn cstr(val: &CStr) -> Sym {
    NonNull::from(val.to_bytes_with_nul()).cast()
}
fn ptr<T, U>(val: &[T]) -> NonNull<U> {
    NonNull::from(val).cast()
}
// CUDA out parameters are meaningful only when the driver returns CUDA_SUCCESS (0).
pub(crate) fn output<T: Default>(query: impl FnOnce(&mut T) -> i32) -> Option<T> {
    let mut value = T::default();
    (query(&mut value) == 0).then_some(value)
}
fn handle(call: impl FnOnce(&mut usize) -> i32) -> Option<usize> {
    output(call).filter(|&val| val != 0)
}
pub(crate) fn log(level: i32, text: &[u8]) {
    log_emit(level, text);
}

// SHM slab header accessors stay inside the FFI boundary.
pub(crate) trait ShmHeader {}
impl ShmHeader for maps::Map {}
impl ShmHeader for maps::RingHeader {}
pub(crate) fn shm_prefix<T: ShmHeader>(storage: &[AtomicU8]) -> Option<(&T, &[AtomicU8])> {
    let (sz, raw) = (size_of::<T>(), storage.as_ptr().cast::<T>());
    let tail = storage.get(sz..)?;
    raw.is_aligned().then(|| (unsafe { &*raw }, tail))
}
pub(crate) fn init_map(buf: &mut [u8], build: impl FnOnce() -> Result<maps::Map, i32>) -> i32 {
    let raw = buf.as_mut_ptr().cast::<maps::Map>();
    return_if!(buf.len() < size_of::<maps::Map>() || !raw.is_aligned(), -22);
    build().map_or_else(
        |err| err,
        |map| {
            unsafe { raw.write(map) };
            0
        },
    )
}

// Dynamic loader and C++ symbol demangling.
// SAFETY: caller guarantees exported symbol matches ABI `T` and keeps its library loaded.
unsafe fn sym_as<T: Copy>(ptr: Option<NonNull<c_void>>) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<usize>()) };
    ptr.map(|raw| unsafe { transmute_copy(&raw) })
}
type DemangleFn =
    unsafe extern "C" fn(*const c_char, *mut c_void, *mut usize, *mut i32) -> *mut c_char;
static DEMANGLE: BoundedOnce<Option<DemangleFn>> = BoundedOnce::new();

// __cxa_demangle is resolved at runtime so the injected runtime does not link libstdc++.
pub(crate) fn demangle(name: &CStr) -> Option<CStrBuf> {
    let demangle =
        DEMANGLE.get_or_init(|| unsafe { sym_as(dlsym_scope(false, c"__cxa_demangle")) })?;
    let demangle_fn = demangle.as_ref().copied()?;
    let raw = unsafe {
        demangle_fn(
            name.as_ptr(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        )
    };
    let raw = NonNull::new(raw)?;
    let _free = DropGuard::new(raw, |raw| unsafe { free(raw.as_ptr().cast()) });
    let text = unsafe { CStr::from_ptr(raw.as_ptr()) }.to_bytes();
    CStrBuf::from_bytes(text)
}

// Private raw CUDA memory/pinning helpers — never exposed with raw caller addresses.
fn cuda_copy(dst: u64, src: u64, len: usize, stream: Option<usize>, sync: bool) -> bool {
    let ok = match stream {
        Some(st) => unsafe { cuMemcpyAsync(dst, src, len, st) == 0 },
        None => unsafe { cuMemcpy(dst, src, len) == 0 },
    };
    ok && (!sync || stream.is_none_or(|st| unsafe { cuStreamSynchronize(st) == 0 }))
}
fn dev_ptr(host: usize, runtime_api: bool) -> u64 {
    if !runtime_api {
        return output(|out| unsafe { cuMemHostGetDevicePointer_v2(out, host, 0) }).unwrap_or(0);
    }
    let hit = output(|out| unsafe { cudaHostGetDevicePointer(out, host, 0) });
    hit.filter(|&addr| addr != 0).unwrap_or_else(|| {
        cudaGetLastError();
        0
    }) as u64
}

// Opaque driver-issued CUDA context and device-buffer handles (owning stream and teardown).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct CudaCtx(usize);
impl CudaCtx {
    pub(crate) fn current() -> Option<Self> {
        let mut ctx = 0;
        (cuCtxGetCurrent(&mut ctx) == 0 && ctx != 0).then_some(Self(ctx))
    }
    pub(crate) fn open(dev: i32, primary: bool) -> Option<Self> {
        let res = handle(|out| {
            if primary {
                cuDevicePrimaryCtxRetain(out, dev)
            } else {
                cuCtxCreate_v2(out, 0, dev)
            }
        });
        res.map(Self)
    }
    pub(crate) fn set(ctx: Option<Self>) -> bool {
        unsafe { cuCtxSetCurrent(ctx.map_or(0, |item| item.0)) == 0 }
    }
    pub(crate) fn push(self) -> Option<impl Drop> {
        (unsafe { cuCtxPushCurrent_v2(self.0) } == 0)
            .then(|| DropGuard::new((), |_| _ = cuCtxPopCurrent_v2(&mut 0)))
    }
}

// Device allocation or IPC import `(base, len, stream, imported)` with bounds-checked transfers.
#[cfg_attr(all(test, not(native)), allow(dead_code))]
pub(crate) struct CudaBuf(u64, usize, usize, bool);
#[cfg(any(not(test), native))]
impl Drop for CudaBuf {
    fn drop(&mut self) {
        if self.2 != 0 {
            unsafe { cuStreamDestroy_v2(self.2) };
        }
        if self.3 {
            unsafe { cuIpcCloseMemHandle(self.0) };
        } else {
            unsafe { cuMemFree_v2(self.0) };
        }
    }
}
impl CudaBuf {
    pub(crate) fn alloc(len: usize) -> Option<(Self, Handle)> {
        let base = output(|out| cuMemAlloc_v2(out, len)).filter(|&addr| addr != 0)?;
        let buf = Self(base, len, 0, false);
        return_if!(unsafe { cuMemsetD8_v2(base, 0, len) } != 0, None);
        Some((buf, output(|ipc| unsafe { cuIpcGetMemHandle(ipc, base) })?))
    }
    pub(crate) fn open_ipc(ipc: Handle, len: usize, with_stream: bool) -> Option<Self> {
        let base = output(|out| unsafe { cuIpcOpenMemHandle_v2(out, ipc, 1) })?;
        let mut buf = (base != 0).then_some(Self(base, len, 0, true))?;
        // A blocking default-stream copy can deadlock with an active kernel.
        if with_stream {
            buf.2 = handle(|out| cuStreamCreate(out, 1))?;
        }
        Some(buf)
    }
    pub(crate) fn base(&self) -> u64 {
        self.0
    }
    pub(crate) fn copy(&self, off: usize, src: Option<&[u8]>, dst: &mut [u8]) -> bool {
        let len = src.map_or(dst.len(), <[u8]>::len);
        return_if!(off.checked_add(len).is_none_or(|end| end > self.1), false);
        let addr = some_or_return!(self.0.checked_add(off as u64), false);
        let (to, from) = src.map_or((dst.as_mut_ptr() as u64, addr), |buf| {
            (addr, buf.as_ptr() as u64)
        });
        cuda_copy(to, from, len, (self.2 != 0).then_some(self.2), true)
    }
}

// External kernel BPF map handle: owns fd, optional atomic mmap, and lazy CUDA registration.
fn bpf_syscall(cmd: usize, attr: &mut [u64]) -> i32 {
    unsafe { sys!(SYS_BPF, cmd, attr.as_mut_ptr(), size_of_val(attr)) as i32 }
}
pub(crate) struct KernelMap(OwnedFd, Option<(MappedRegion, usize)>, BoundedOnce<bool>);
impl Drop for KernelMap {
    fn drop(&mut self) {
        #[cfg(any(not(test), native))]
        if let (Some((map, _)), Some(true)) = (&self.1, self.2.get()) {
            unsafe { cuMemHostUnregister(map.as_ptr() as usize) };
        }
    }
}
impl KernelMap {
    // Own the newly opened fd before any fallible query; read-only fds fall back to syscalls.
    pub(crate) fn open(id: u32, size: usize, count: usize) -> Result<Self, i32> {
        let raw = bpf_syscall(14, &mut [u64::from(id), 0]);
        let fd = unsafe { OwnedFd::from_raw(raw) }.ok_or(raw)?;
        let mut info = [0u32; 6];
        let mut req = [u64::from(raw as u32) | (24 << 32), info.as_mut_ptr() as u64];
        let rc = bpf_syscall(15, &mut req);
        let ok = rc >= 0 && info[2] == 4 && info[3] as usize == size && info[4] as usize == count;
        return_if!(!ok, Err(if rc < 0 { rc } else { -22 }));
        let page = getpagesize() as usize;
        let bytes = size
            .checked_next_multiple_of(8)
            .and_then(|step| step.checked_mul(count)?.checked_next_multiple_of(page))
            .ok_or(-7)?;
        let map = MappedRegion::shared(&fd, bytes, 3, 0).ok();
        let mapped = map.map(|region| (region, bytes));
        Ok(Self(fd, mapped, BoundedOnce::new()))
    }
    #[cfg(test)]
    pub(crate) fn from_file_for_test(file: std::fs::File, len: usize) -> Option<(Self, usize)> {
        use std::os::fd::IntoRawFd;
        let fd = unsafe { OwnedFd::from_raw(file.into_raw_fd()) }?;
        let map = MappedRegion::shared(&fd, len, 3, 0).ok()?;
        let base = map.as_ptr() as usize;
        Some((Self(fd, Some((map, len)), BoundedOnce::new()), base))
    }
    // Register the mapping once via Driver API; failed registrations stop retrying.
    pub(crate) fn device_address(&self) -> u64 {
        let (map, len) = some_or_return!(self.1.as_ref(), 0);
        let base = map.as_ptr() as usize;
        let reg = || unsafe { cuMemHostRegister_v2(base, *len, 3) == 0 };
        return_if!(!self.2.get_or_init(reg).copied().unwrap_or(false), 0);
        dev_ptr(base, false)
    }
    // Read or mutate one external kernel-map entry via mmap when mapped, or via bpf() syscalls.
    pub(crate) fn access<'a>(&self, dst: &'a [AtomicU8], idx: u32, op: MapOp<'_>) -> MapResult<'a> {
        let size = dst.len();
        if let Some((map, len)) = &self.1 {
            let off = (idx as usize).checked_mul(size).ok_or(-22)?;
            return_if!(off.checked_add(size).is_none_or(|end| end > *len), Err(-22));
            let slot = unsafe { from_raw_parts(map.as_ptr().wrapping_add(off).cast(), size) };
            match op {
                MapOp::Update(Some(src), _) => {
                    sys::store_bytes(slot, Some(src.get(..size).ok_or(-22)?))
                }
                MapOp::Delete => sys::store_bytes(slot, None),
                _ => {}
            }
            return Ok(slot);
        }
        return_if!(cfg!(all(test, not(native))), Err(-95));
        let (cmd, val, flags) = match op {
            MapOp::Lookup => (1, dst.as_ptr() as u64, 0),
            MapOp::Update(Some(src), fl) if src.len() >= size => (2, src.as_ptr() as u64, fl),
            MapOp::Delete => (3, 0, 0),
            _ => return Err(-22),
        };
        let key = NonNull::from(&idx).as_ptr() as u64;
        let mut req = [self.0.as_raw() as u32 as u64, key, val, flags];
        let rc = bpf_syscall(cmd, &mut req);
        (rc >= 0).then_some(dst).ok_or(i64::from(rc))
    }
}

// Optional GDRCopy library table (typed `gdrapi.h` signatures) and BAR mapping RAII handle.
struct GdrLib {
    _lib: DlHandle,
    open: extern "C" fn() -> usize,
    close: unsafe extern "C" fn(usize) -> i32,
    pin: unsafe extern "C" fn(usize, u64, usize, u64, u32, &mut usize) -> i32,
    pin_v2: Option<unsafe extern "C" fn(usize, u64, usize, u32, &mut usize) -> i32>,
    unpin: unsafe extern "C" fn(usize, usize) -> i32,
    map: unsafe extern "C" fn(usize, usize, &mut usize, usize) -> i32,
    unmap: unsafe extern "C" fn(usize, usize, usize, usize) -> i32,
    info: unsafe extern "C" fn(usize, usize, &mut [u64; 6]) -> i32,
    copy: unsafe extern "C" fn(usize, PtrBuf, usize, usize) -> i32,
}
// Zero-initialized `.bss` cache for the optional `libgdrapi` shared library.
static GDR_LIB: BoundedOnce<Option<GdrLib>> = BoundedOnce::new();
fn gdr_lib() -> Option<&'static GdrLib> {
    let load = |path| {
        let lib = unsafe { DlHandle::open(path, 1) }?;
        // SAFETY: `libgdrapi` exports match `gdrapi.h` while `_lib` stays loaded.
        Some(GdrLib {
            open: unsafe { sym_as(lib.sym(c"gdr_open")) }?,
            close: unsafe { sym_as(lib.sym(c"gdr_close")) }?,
            pin: unsafe { sym_as(lib.sym(c"gdr_pin_buffer")) }?,
            pin_v2: unsafe { sym_as(lib.sym(c"gdr_pin_buffer_v2")) },
            unpin: unsafe { sym_as(lib.sym(c"gdr_unpin_buffer")) }?,
            map: unsafe { sym_as(lib.sym(c"gdr_map")) }?,
            unmap: unsafe { sym_as(lib.sym(c"gdr_unmap")) }?,
            info: unsafe { sym_as(lib.sym(c"gdr_get_info")) }?,
            copy: unsafe { sym_as(lib.sym(c"gdr_copy_from_mapping")) }?,
            _lib: lib,
        })
    };
    let init = || load(c"libgdrapi.so").or_else(|| load(c"libgdrapi.so.2"));
    GDR_LIB.get_or_init(init)?.as_ref()
}
// Tuple fields: `(api, ctx, handle, bar, len, offset)`.
pub(crate) struct GdrRegion(&'static GdrLib, usize, usize, usize, usize, usize);
// Unmap BAR, unpin device memory, then close the GDRCopy context in reverse order.
impl Drop for GdrRegion {
    fn drop(&mut self) {
        let api = self.0;
        if self.3 != 0 {
            let _ = unsafe { (api.unmap)(self.1, self.2, self.3, self.4) };
        }
        if self.2 != 0 {
            let _ = unsafe { (api.unpin)(self.1, self.2) };
        }
        unsafe { (api.close)(self.1) };
    }
}
impl GdrRegion {
    pub(crate) fn open(buf: &CudaBuf) -> Option<Self> {
        let (api, base, len) = (gdr_lib()?, buf.0, buf.1);
        let ctx = NonZeroUsize::new((api.open)())?.get();
        let mut reg = Self(api, ctx, 0, 0, len, 0);
        let v2 = api
            .pin_v2
            .and_then(|pin| output(|out| unsafe { pin(ctx, base, len, 0, out) }));
        reg.2 = v2.or_else(|| output(|out| unsafe { (api.pin)(ctx, base, len, 0, 0, out) }))?;
        reg.3 = handle(|bar| unsafe { (api.map)(ctx, reg.2, bar, len) })?;
        let info = output(|out| unsafe { (api.info)(ctx, reg.2, out) })?;
        reg.5 = base.checked_sub(info[0])? as usize;
        (reg.5.checked_add(len)? <= info[1] as usize).then_some(reg)
    }
    pub(crate) fn copy(&self, off: usize, dst: &mut [u8]) -> bool {
        return_if!(off > self.4 || dst.len() > self.4 - off, false);
        let (va, len) = (self.3 + self.5 + off, dst.len());
        unsafe { (self.0.copy)(self.2, NonNull::from(dst).cast(), va, len) == 0 }
    }
}

// Pinned zeroed host mailbox allocation and global SHM CUDA registration helpers.
pub(crate) struct Pinned(usize);
impl Pinned {
    pub(crate) fn alloc_zeroed() -> Option<(Self, usize)> {
        let raw = handle(|out| cudaHostAlloc(out, size_of::<Mailbox>(), 2))?;
        let pinned = Self(raw);
        unsafe { with_exposed_provenance_mut::<Mailbox>(raw).write_bytes(0, 1) };
        let device = dev_ptr(raw, true) as usize;
        (device != 0).then_some((pinned, device))
    }
    pub(crate) fn get(&self) -> &Mailbox {
        unsafe { &*with_exposed_provenance(self.0) }
    }
}
#[cfg(any(not(test), native))]
impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { _ = cudaFreeHost(self.0) };
    }
}
// Fault and pin (or unpin) the process SHM segment so GPU kernels can dereference host maps.
pub(crate) fn shm_pin(register: bool) -> Option<usize> {
    let (base, len) = state_mapping()?;
    let addr = base as usize;
    if !register {
        return unsafe { cudaHostUnregister(addr) == 0 }.then_some(0);
    }
    (0..len)
        .step_by(4096)
        .for_each(|off| _ = unsafe { base.add(off).read_volatile() });
    if cudaSetDeviceFlags(8) == 708 {
        cudaGetLastError();
    }
    let ok = unsafe { cudaHostRegister(addr, len, 3) == 0 };
    ok.then(|| dev_ptr(addr, true) as usize).or_else(|| {
        cudaGetLastError();
        None
    })
}
pub(crate) fn slice_device_ptr(storage: &[AtomicU8], translate: bool) -> u64 {
    let addr = storage.as_ptr() as usize;
    if translate {
        dev_ptr(addr, false)
    } else {
        addr as u64
    }
}
pub(crate) fn map_op(op: i32, fd: i32, key: &[AtomicU8], val: &[AtomicU8], flags: u64) -> u64 {
    let (kp, raw) = (key.as_ptr().cast(), val.as_ptr().cast_mut().cast());
    let vp = if op == 2 { raw } else { core::ptr::null_mut() };
    match op {
        1 => unsafe { bpftime_runtime::map_lookup(fd, kp, i32::MIN, &mut 0) as u64 },
        2 | 3 => unsafe {
            bpftime_runtime::map_apply(fd, (op - 1) as u32, kp, vp, flags, false) as u64
        },
        _ => 0,
    }
}
pub(crate) fn is_device_ptr(addr: u64) -> bool {
    let mut ty = 0u32;
    let ok = unsafe { cuPointerGetAttribute(NonNull::from(&mut ty).cast(), 2, addr) == 0 };
    ok && matches!(ty, 2 | 4)
}
#[cfg(all(test, native))]
pub(crate) fn has_cuda_ctx(addr: u64) -> bool {
    unsafe { cuPointerGetAttribute(NonNull::from(&mut 0usize).cast(), 1, addr) == 0 }
}
pub(crate) fn trace_printk_buf(fmt: &[AtomicU8], len: u64, args: [u64; 3]) -> u64 {
    unsafe { trace_printk(fmt.as_ptr() as u64, len, args[0], args[1], args[2]) }
}

// Loaded CUDA modules and their exported functions and globals.
// CPU tests use synthetic handles and do not link the driver.
pub(crate) struct Module(pub(crate) usize);
#[cfg(any(not(test), native))]
impl Drop for Module {
    fn drop(&mut self) {
        unsafe { cuModuleUnload(self.0) };
    }
}
fn launch_raw(func: usize, dims: [u32; 7], st: usize, args: usize, ext: usize) -> i32 {
    let [gx, gy, gz, bx, by, bz, sh] = dims;
    unsafe { cuLaunchKernel(func, gx, gy, gz, bx, by, bz, sh, st, args, ext) }
}
impl Module {
    // Only compiler-produced cubins reach this loader. The driver copies
    // both globals synchronously while the slices are still borrowed.
    pub(crate) fn load(image: &[u8], mailbox: usize, maps: &[maps::Info]) -> Option<Self> {
        return_if!(image.is_empty(), None);
        // Copy only the extent exported by the loaded module.
        let Some(raw) = handle(|out| unsafe { cuModuleLoadData(out, ptr(image)) }) else {
            return {
                log(4, b"Cannot load patched CUDA module");
                None
            };
        };
        let module = Self(raw);
        if mailbox != 0 {
            let copy = |name: &CStr, src: u64, len: usize| {
                let (dst, cap) = module.global(name)?;
                (cap <= len && cuda_copy(dst, src, cap, None, false)).then_some(())
            };
            let mailbox_ptr = NonNull::from(&mailbox).as_ptr() as u64;
            copy(c"constData", mailbox_ptr, size_of_val(&mailbox))?;
            copy(c"map_info", maps.as_ptr() as u64, size_of_val(maps))?;
        }
        Some(module)
    }
    pub(crate) fn launch_direct(&self, name: &CStr, dims: &[i32; 7]) -> bool {
        let [runs, gx, gy, gz, bx, by, bz] = dims.map(|val| val as u32);
        let step = |func| launch_raw(func, [gx, gy, gz, bx, by, bz, 0], 0, 0, 0) == 0;
        let run = |func| (0..runs).all(|_| step(func) && cuCtxSynchronize() == 0);
        self.function(name).is_some_and(run)
    }
    pub(crate) fn function(&self, name: &CStr) -> Option<usize> {
        handle(|out| unsafe { cuModuleGetFunction(out, self.0, cstr(name)) })
    }
    pub(crate) fn global(&self, name: &CStr) -> Option<(u64, usize)> {
        output(|(base, len)| unsafe { cuModuleGetGlobal_v2(base, len, self.0, cstr(name)) })
    }
}

// Each handle is constructed only after a successful acquisition.
// CPU tests use synthetic handles and do not link the driver.
pub(crate) struct Event(usize);
#[cfg(any(not(test), native))]
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cuEventDestroy_v2(self.0) };
    }
}
impl Event {
    pub(crate) fn pending(&self) -> bool {
        unsafe { cuEventQuery(self.0) == 600 }
    }
}

// Linux inline-hook and CUDA driver symbol/launch/graph-redirection FFI boundary.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) mod hook {
    use super::*;
    use verihook::{Context, Handler, Hook, HookConfig, IH_LIVE};

    // Read register or live stack arguments directly from the intercepted call frame.
    // On x86-64 [rsp] holds the return address so stack args start at sp+8; on aarch64 at sp+0.
    pub(crate) fn arg(ctx: &Context, idx: usize) -> usize {
        const REGS: usize = if cfg!(target_arch = "x86_64") { 6 } else { 8 };
        const BASE: usize = if cfg!(target_arch = "x86_64") { 8 } else { 0 };
        if let Some(&reg) = ctx.args.get(idx).filter(|_| idx < REGS) {
            return reg as usize;
        }
        let off = BASE + idx.saturating_sub(REGS) * size_of::<usize>();
        let addr = some_or_return!((ctx.sp as usize).checked_add(off), 0);
        unsafe { with_exposed_provenance::<usize>(addr).read_unaligned() }
    }

    extern "C" {
        fn cudaStreamIsCapturing(stream: usize, status: &mut i32) -> i32;
        fn cuEventRecord(event: usize, stream: usize) -> i32;
    }

    type GetNameFn = unsafe extern "C" fn(&mut Option<NonNull<c_char>>, usize) -> i32;
    type GraphAddFn = unsafe extern "C" fn(usize, usize, usize, usize, NonNull<()>) -> i32;
    type GraphExecSetFn = unsafe extern "C" fn(usize, usize, NonNull<()>) -> i32;
    type GraphNodeSetFn = unsafe extern "C" fn(usize, NonNull<()>) -> i32;
    type NameQuery<'a> = &'a dyn Fn(usize, usize) -> Option<&'static [u8]>;

    static CUDA_SYMS: BoundedOnce<[Option<GetNameFn>; 2]> = BoundedOnce::new();
    fn query_name(func: usize, kern: usize) -> Option<&'static [u8]> {
        let syms = CUDA_SYMS.get()?;
        let (getter, target) = match (func, kern) {
            (0, 0) => return None,
            (0, id) => (syms[1]?, id),
            (id, _) => (syms[0]?, id),
        };
        // CUDA lends the queried name for the lifetime of the function.
        let name = output(|out| unsafe { getter(out, target) }).flatten()?;
        Some(unsafe { CStr::from_ptr(name.as_ptr()) }.to_bytes())
    }
    // Resolve and attach all CUDA registration/launch/graph hooks; roll back on required failures.
    pub(crate) fn attach_all<H: Handler<(&'static CStr, u8)>>(
        specs: &'static [(&'static CStr, u8)],
    ) -> Option<Buf<Hook<H, (&'static CStr, u8)>>> {
        // Keep global exports available through detach, including rollback.
        let _ = CUDA_SYMS.get_or_init(|| {
            core::mem::forget(unsafe { DlHandle::open(c"libcuda.so.1", 0x102) });
            [c"cuFuncGetName", c"cuKernelGetName"]
                .map(|nm| unsafe { sym_as(dlsym_scope(false, nm)) })
        });
        let mut hooks = Buf::with_capacity(specs.len())?;
        for spec in specs {
            let (name, kind) = *spec;
            let mut addr = dlsym_scope(kind == 0, name).map_or(0, |p| p.addr().get());
            if addr == 0 && kind != 0 {
                // Fall back to already-loaded RTLD_LOCAL objects (e.g. Python CUDA extensions).
                for_each_module(|_, path| {
                    return_if!(path.is_empty(), false);
                    // RTLD_LAZY (1) | RTLD_NOLOAD (4) borrows an already-loaded object.
                    let found = unsafe { DlHandle::open(path, 5) }.and_then(|dl| dl.sym(name));
                    addr = found.map_or(0, |p| p.addr().get());
                    addr != 0
                });
            }
            if addr != 0 {
                let mut cfg = HookConfig::default();
                (cfg.entry, cfg.leave, cfg.flags) = (true, matches!(kind, 0 | 6..=8), IH_LIVE);
                match unsafe { Hook::attach(addr, spec, cfg) } {
                    Ok(item) => {
                        let _ = hooks.push(item);
                    }
                    // Duplicate target aliases (e.g. _ptsz) return -EEXIST (-17).
                    Err((part, rc)) => {
                        if let Some(item) = part {
                            let _ = hooks.push(item);
                        }
                        if kind < 10 && rc != -17 {
                            for hooked in hooks.iter_mut() {
                                let _ = hooked.detach();
                            }
                            return None;
                        }
                    }
                }
            }
        }
        Some(hooks)
    }
    // Forward intercepted `cudaMemcpy{To,From}Symbol{,Async}` using the live call frame's buffer.
    pub(crate) fn symbol_copy(ctx: &Context, kind: u8, base: u64, len: usize) -> i32 {
        let (write, off, copy_kind) = (kind < 18, arg(ctx, 3), arg(ctx, 4) as i32);
        let other = arg(ctx, usize::from(write)) as u64;
        let cnt = arg(ctx, 2).min(len.saturating_sub(off));
        let stream = (kind & 1 == 1).then(|| arg(ctx, 5));
        // Unified cuMemcpy covers HtoD, DtoH, DtoD, and default directions.
        let valid = matches!((copy_kind, write), (1 | 4, true) | (2 | 4, false) | (3, _));
        let dev = base.checked_add(off as u64).filter(|_| valid && cnt != 0);
        let dev = some_or_return!(dev, 999);
        let (dst, src) = if write { (dev, other) } else { (other, dev) };
        if cuda_copy(dst, src, cnt, stream, false) {
            0
        } else {
            999
        }
    }
    // Re-invoke `cuLaunchKernel` under verihook ENTRY_GUARD with the intercepted call's parameters.
    pub(crate) fn relaunch(
        ctx: &Context,
        driver: bool,
        resolve: impl FnOnce(NameQuery<'_>) -> Option<usize>,
    ) -> Option<(i32, usize, Option<Event>)> {
        let at = |idx| arg(ctx, idx);
        let (dims, stream, args, extra) = if driver {
            let drv = core::array::from_fn(|idx| at(idx + 1) as u32);
            (drv, at(8), at(9), at(10))
        } else {
            let (grid, blk) = (at(1), at(3));
            let raw = [grid, grid >> 32, at(2), blk, blk >> 32, at(4), at(6)];
            (raw.map(|val| val as u32), at(7), at(5), 0)
        };
        let cap = (!driver).then(|| output(|st| unsafe { cudaStreamIsCapturing(stream, st) }));
        return_if!(cap.flatten().is_some_and(|val| val != 0), None);
        let rc = launch_raw(resolve(&query_name)?, dims, stream, args, extra);
        let ev = (rc == 0)
            .then(|| handle(|out| cuEventCreate(out, 2)).map(Event))
            .flatten();
        let ev = ev.filter(|event| unsafe { cuEventRecord(event.0, stream) == 0 });
        Some((rc, stream, ev))
    }
    pub(crate) fn redirect_graph_call<Node: Copy>(
        ctx: &Context,
        param_arg: usize,
        rewrite: impl FnOnce(&mut Node, NameQuery<'_>) -> bool,
    ) -> Option<i32> {
        let node_ptr = NonNull::new(with_exposed_provenance_mut::<Node>(arg(ctx, param_arg)))?;
        let mut node = unsafe { node_ptr.read() };
        return_if!(!rewrite(&mut node, &query_name), None);
        let (ip, dst) = (ctx.ip as usize, NonNull::from(&node).cast());
        let get = |idx| arg(ctx, idx);
        // Under verihook ENTRY_GUARD, calling `ctx.ip` jumps straight to the original function.
        Some(match param_arg {
            4 => unsafe { transmute::<usize, GraphAddFn>(ip)(get(0), get(1), get(2), get(3), dst) },
            2 => unsafe { transmute::<usize, GraphExecSetFn>(ip)(get(0), get(1), dst) },
            _ => unsafe { transmute::<usize, GraphNodeSetFn>(ip)(get(0), dst) },
        })
    }
}
// Map-only static consumers link with -u bpftime_nv_init to pull this slot.
// Ordinary unit tests link without the CUDA driver.
#[cfg(any(not(test), native))]
#[used]
#[export_name = "bpftime_nv_init"]
#[cfg_attr(target_os = "linux", link_section = ".init_array.00102")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
static REGISTER: extern "C" fn() = {
    extern "C" fn init() {
        register();
    }
    init
};

pub fn register() -> bool {
    register_map_backend(true, &crate::maps::BACKEND)
}

#[cfg(test)]
mod ffi_tests {
    use super::*;

    #[test]
    fn tls_overflow_consumes_one_failed_push() {
        while tls_pop().is_some() {}
        for index in 0..TLS_STACK_CAPACITY {
            assert!(tls_push([index, 0, 0]));
        }
        assert!(!tls_push([99, 0, 0]));
        assert!(tls_pop().is_none());
        assert_eq!(tls_pop(), Some([TLS_STACK_CAPACITY - 1, 0, 0]));
        assert_eq!(tls_pop(), Some([TLS_STACK_CAPACITY - 2, 0, 0]));
        while tls_pop().is_some() {}
    }
}
