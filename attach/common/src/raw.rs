// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]

use core::{ffi::*, ptr::*};

extern "C" {
    pub fn dlsym(handle: crate::Addr, name: crate::Str) -> crate::Addr;
}
pub fn dlsym_scope(next: bool, name: &CStr) -> Option<NonNull<c_void>> {
    let handle = without_provenance_mut(usize::from(next).wrapping_neg());
    NonNull::new(unsafe { dlsym(handle, name.as_ptr()) })
}

#[cfg(target_os = "linux")]
mod linux_raw {
    use crate::{elf, Addr, Str};
    pub use bpftime_runtime::{elf::symbol, linux::*};
    use bpftime_runtime::{with_attach_writer, AttachGuard, Callback, Dispatch, Points};
    use core::ptr::{from_ref, with_exposed_provenance_mut, without_provenance_mut, NonNull};
    use core::{ffi::*, mem::transmute, num::NonZeroUsize, sync::atomic::*};
    use Ordering::*;

    pub type Hook = Option<extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64>;

    pub fn call_hook(hook: Hook, [nr, a0, a1, a2, a3, a4, a5, ip, sp, bp]: [i64; 10]) -> i64 {
        hook.map_or(-ENOSYS, |func| func(nr, a0, a1, a2, a3, a4, a5, ip, sp, bp))
    }
    /// Atomic syscall hook slot accepting only typed `Hook` function pointers.
    pub struct AtomicHook(AtomicUsize);
    impl AtomicHook {
        pub const fn empty() -> Self {
            Self(AtomicUsize::new(0))
        }
        pub fn store(&self, hook: Hook) {
            self.0.store(hook.map_or(0, |func| func as usize), Release);
        }
        pub fn call(&self, call: [i64; 10]) -> i64 {
            // SAFETY: `store` only writes 0 (`None`) or a live `Hook` code address.
            let hook = unsafe { transmute::<usize, Hook>(self.0.load(Acquire)) };
            call_hook(hook, call)
        }
    }
    type Alt = fn(usize, i32) -> Option<usize>;
    /// Owns `Points<usize>` and an atomic index into its `Dispatch` nodes.
    pub struct SlotTable<const N: usize, const CAP: usize>(Points<usize>, [AtomicPtr<Dispatch>; N]);
    impl<const N: usize, const CAP: usize> SlotTable<N, CAP> {
        pub const fn empty() -> Self {
            let slots = [const { AtomicPtr::new(without_provenance_mut(0)) }; N];
            Self(Points::new(), slots)
        }
        pub fn get(&self, idx: usize) -> Option<&Dispatch> {
            let slot = self.1.get(idx)?;
            // SAFETY: `self.1` only holds null or `Dispatch` pointers owned by `self.0`.
            unsafe { slot.load(Acquire).as_ref() }
        }
        fn set(&self, pair: [Option<usize>; 2], disp: Option<&Dispatch>) {
            let ptr = disp.map_or(without_provenance_mut(0), |item| from_ref(item).cast_mut());
            pair.into_iter().flatten().for_each(|i| {
                if let Some(slot) = self.1.get(i) {
                    slot.store(ptr, Release);
                }
            });
        }
        pub fn attach(
            &self,
            wr: &mut AttachGuard,
            (key, abi): (usize, i32),
            cb: Callback,
            alt: Alt,
        ) -> Result<i32, i32> {
            let full = self.0.link_count(wr) >= CAP;
            crate::return_if!(full, Err(-ENOSPC));
            let arm = |slot: &mut usize, disp: &Dispatch, _: Option<i32>| {
                *slot = key;
                self.set([Some(key), alt(key, abi)], Some(disp));
                (0, false)
            };
            self.0.attach(wr, (0, key as i32), abi, cb, arm)
        }
        pub fn detach(&self, wr: &mut AttachGuard, id: i32, alt: Alt) -> i32 {
            self.0.detach(wr, id, |key, abi, last| {
                self.set([last.then_some(*key), alt(*key, abi)], None);
                0
            })
        }
    }
    impl<const N: usize, const CAP: usize> Drop for SlotTable<N, CAP> {
        fn drop(&mut self) {
            let _ = with_attach_writer(|wr| {
                let null = without_provenance_mut(0);
                self.1.iter().for_each(|slot| slot.store(null, Release));
                // SAFETY: `&mut self` excludes all readers holding `&Dispatch` from `get`.
                let _ = unsafe { self.0.clear(wr, None, |_| {}) };
                unsafe { self.0.reclaim(wr) };
            });
        }
    }
    /// # Safety
    /// The pointer must be null or a live syscall hook with the trampoline ABI.
    #[inline]
    pub unsafe fn invoke(ptr: Addr, call: &[i64; 10]) -> i64 {
        call_hook(unsafe { transmute::<Addr, Hook>(ptr) }, *call)
    }

    type PhdrCb = unsafe extern "C" fn(&elf::Module, usize, Addr) -> i32;
    extern "C" {
        pub fn dlopen(path: Str, flags: i32) -> Addr;
        pub fn dlmopen(ns: isize, path: Str, flags: i32) -> Addr;
        fn dlclose(handle: Addr) -> i32;
        pub fn dladdr(addr: Addr, info: &mut elf::DlInfo) -> i32;
        pub fn dl_iterate_phdr(visit: PhdrCb, data: Addr) -> i32;
    }
    // Visit loaded shared objects under the loader lock; returning `true` stops iteration.
    pub fn for_each_module<F: FnMut(&elf::Module, &CStr) -> bool>(mut cb: F) {
        extern "C" fn visit<F: FnMut(&elf::Module, &CStr) -> bool>(
            item: &elf::Module,
            _: usize,
            data: Addr,
        ) -> i32 {
            // The loader supplies a NUL-terminated name or a null/empty main image.
            let path =
                unsafe { item.name.as_ref().map(|_| CStr::from_ptr(item.name)) }.unwrap_or(c"");
            i32::from(unsafe { &mut *data.cast::<F>() }(item, path))
        }
        unsafe { dl_iterate_phdr(visit::<F>, NonNull::from(&mut cb).as_ptr().cast()) };
    }
    // Copy loader-owned storage before taking the runtime lock.
    pub fn with_dynamic_symbol<T>(addr: usize, read: impl FnOnce(&CStr) -> T) -> Option<T> {
        let (raw, mut info) = (with_exposed_provenance_mut(addr), elf::DlInfo::default());
        // dladdr fills info and owns the returned NUL-terminated name.
        let ok = addr != 0 && unsafe { dladdr(raw, &mut info) } != 0;
        crate::return_if!(!ok || info.addr != raw || info.name.is_null(), None);
        let name = unsafe { CStr::from_ptr(info.name) };
        (!name.is_empty()).then(|| read(name))
    }

    /// Rust cannot dereference a null pointer, even when page zero is mapped.
    /// # Safety
    /// `page` must be writable for `count` NOP bytes and the entire jump sequence.
    #[cfg(target_arch = "x86_64")]
    pub unsafe fn write_page(page: *mut u8, count: usize, jump: &[u8; 13]) {
        unsafe {
            core::arch::asm!("rep stosb", "mov rcx, 13", "rep movsb",
            inout("rdi") page => _, inout("rcx") count => _,
            in("al") 0x90u8, inout("rsi") jump.as_ptr() => _, options(nostack))
        };
    }
    // Non-null handle keeps Option<DlHandle> pointer-sized and automatically Send + Sync.
    pub struct DlHandle(NonZeroUsize);
    impl DlHandle {
        /// # Safety
        /// The library must be safe to initialize here and unload on any thread.
        pub unsafe fn open(path: &CStr, flags: i32) -> Option<Self> {
            NonZeroUsize::new(unsafe { dlopen(path.as_ptr(), flags) }.expose_provenance()).map(Self)
        }
        pub fn as_raw(&self) -> Addr {
            with_exposed_provenance_mut(self.0.get())
        }
        pub fn sym(&self, name: &CStr) -> Option<NonNull<c_void>> {
            NonNull::new(unsafe { super::dlsym(self.as_raw(), name.as_ptr()) })
        }
    }
    impl Drop for DlHandle {
        fn drop(&mut self) {
            unsafe { dlclose(self.as_raw()) };
        }
    }

    #[repr(C, align(16))]
    struct SpawnActions([usize; 32]);
    #[repr(C)]
    struct PollFd(i32, i16, i16);
    extern "C" {
        fn socketpair(domain: i32, kind: i32, protocol: i32, fds: &mut [i32; 2]) -> i32;
        fn poll(fds: *mut PollFd, count: usize, timeout_ms: i32) -> i32;
        fn send(fd: i32, buf: *const c_void, len: usize, flags: i32) -> isize;
        fn recv(fd: i32, buf: *mut c_void, len: usize, flags: i32) -> isize;
        fn shutdown(fd: i32, how: i32) -> i32;
        fn nanosleep(req: &[i64; 2], rem: *mut [i64; 2]) -> i32;
        fn waitpid(pid: i32, status: &mut i32, options: i32) -> i32;
        fn posix_spawn_file_actions_init(act: *mut SpawnActions) -> i32;
        fn posix_spawn_file_actions_destroy(act: *mut SpawnActions) -> i32;
        fn posix_spawn_file_actions_adddup2(act: *mut SpawnActions, fd: i32, dst: i32) -> i32;
        fn posix_spawn_file_actions_addopen(
            act: *mut SpawnActions,
            fd: i32,
            path: Str,
            flags: i32,
            mode: u32,
        ) -> i32;
        fn posix_spawnp(
            pid: &mut i32,
            file: Str,
            act: *const SpawnActions,
            attr: *const c_void,
            argv: *const Str,
            envp: *const Str,
        ) -> i32;
        static environ: *const Str;
    }

    fn resolve_cli_path(storage: &mut [u8; 4096]) -> Option<usize> {
        use bpftime_runtime::{env, maps::join, sys::abi::AT_FDCWD};
        if let Some(len) = env(c"BPFTIME_CLI_PATH", |val| {
            join(storage, &[val.filter(|slice| !slice.is_empty())?])
        }) {
            if CStr::from_bytes_with_nul(storage.get(..=len).unwrap_or(&[])).is_ok() {
                return Some(len);
            }
        }
        let mut info = elf::DlInfo::default();
        if unsafe { dladdr(resolve_cli_path as *const () as Addr, &mut info) } != 0
            && !info.file.is_null()
        {
            let file = unsafe { CStr::from_ptr(info.file) }.to_bytes();
            if let Some(slash) = file.iter().rposition(|byte| *byte == b'/') {
                let dir = file.get(..=slash).unwrap_or(&[]);
                for suffix in [b"bpftime".as_slice(), b"../bpftime".as_slice()] {
                    if let Some(len) = join(storage, &[dir, suffix]) {
                        let raw = storage.get(..=len).unwrap_or(&[]);
                        if CStr::from_bytes_with_nul(raw)
                            .is_ok_and(|path| stat_at(AT_FDCWD as i32, path, 0).is_ok())
                        {
                            return Some(len);
                        }
                    }
                }
            }
        }
        None
    }

    fn poll_fds(fds: &mut [PollFd], deadline: u64) -> Option<i32> {
        use bpftime_runtime::{clock, sys};
        loop {
            let ms =
                i32::try_from(deadline.checked_sub(clock(sys::abi::CLOCK_MONOTONIC))? / 1_000_000)
                    .ok()?;
            let rc = unsafe { poll(fds.as_mut_ptr(), fds.len(), ms) };
            crate::return_if!(rc > 0, Some(rc));
            crate::return_if!(rc == 0 || sys::host_errno() != sys::abi::EINTR as i32, None);
        }
    }

    fn wait_reap(pid: i32, deadline: u64) -> Option<i32> {
        use bpftime_runtime::{clock, sys};
        loop {
            let mut status = 0;
            let rc = unsafe { waitpid(pid, &mut status, sys::abi::WNOHANG) };
            crate::return_if!(rc == pid, Some(status));
            if rc < 0 {
                crate::return_if!(sys::host_errno() != sys::abi::EINTR as i32, None);
                continue;
            }
            crate::return_if!(clock(sys::abi::CLOCK_MONOTONIC) >= deadline, None);
            let _ = unsafe { nanosleep(&[0, 10_000_000], core::ptr::null_mut()) };
        }
    }

    fn make_socketpair() -> Option<(OwnedFd, OwnedFd)> {
        let mut fds = [-1i32; 2];
        crate::return_if!(
            unsafe { socketpair(1, 1 | 0o2000000, 0, &mut fds) } != 0,
            None
        );
        Some((unsafe { OwnedFd::from_raw(fds[0]) }?, unsafe {
            OwnedFd::from_raw(fds[1])
        }?))
    }

    fn read_chunk(
        fd: i32,
        chunk: &mut [u8; 4096],
        open: &mut bool,
        mut on_data: impl FnMut(&[u8]) -> bool,
    ) -> bool {
        let got = unsafe { recv(fd, chunk.as_mut_ptr().cast(), chunk.len(), 0) };
        if got == 0 {
            *open = false;
            return true;
        }
        if got < 0 {
            return bpftime_runtime::sys::host_errno() == bpftime_runtime::sys::abi::EINTR as i32;
        }
        usize::try_from(got)
            .ok()
            .and_then(|len| chunk.get(..len))
            .is_some_and(&mut on_data)
    }

    pub type ChunkSink<'a> = &'a mut dyn FnMut(&[u8]) -> bool;
    pub type ErrSink<'a> = &'a mut dyn FnMut(&[u8]);

    /// Run a sibling `bpftime` CLI subcommand without `LD_PRELOAD` and with bounded deadlines.
    pub fn run_cli_subcommand(
        args: &[&CStr],
        timeout_ns: u64,
        write_req: impl FnOnce(ChunkSink<'_>) -> bool,
        mut on_stdout: Option<ChunkSink<'_>>,
        mut on_stderr: Option<ErrSink<'_>>,
    ) -> Result<i32, i32> {
        use bpftime_runtime::{clock, sys, sys::abi};
        use core::mem::{align_of, size_of, DropGuard, MaybeUninit};
        let err_io = -abi::EIO;
        crate::return_if!(args.len() > 6, Err(-(abi::EINVAL as i32)));
        let deadline = clock(abi::CLOCK_MONOTONIC).saturating_add(timeout_ns);
        let mut path_buf = [0u8; 4096];
        let cli = resolve_cli_path(&mut path_buf)
            .and_then(|len| CStr::from_bytes_with_nul(path_buf.get(..=len)?).ok())
            .unwrap_or(c"bpftime");
        let mut argv = [core::ptr::null::<c_char>(); 8];
        if let Some(slot) = argv.get_mut(0) {
            *slot = cli.as_ptr();
        }
        for (slot, arg) in argv.iter_mut().skip(1).zip(args.iter()) {
            *slot = arg.as_ptr();
        }
        let (io_parent, io_child) = make_socketpair().ok_or(err_io)?;
        let err_pair = if on_stderr.is_some() {
            Some(make_socketpair().ok_or(err_io)?)
        } else {
            None
        };
        let mut actions_raw = MaybeUninit::<SpawnActions>::uninit();
        crate::return_if!(
            unsafe { posix_spawn_file_actions_init(actions_raw.as_mut_ptr()) } != 0,
            Err(err_io)
        );
        let mut actions = DropGuard::new(unsafe { actions_raw.assume_init() }, |mut act| unsafe {
            let _ = posix_spawn_file_actions_destroy(&mut act);
        });
        let dup_ok = unsafe {
            posix_spawn_file_actions_adddup2(&mut *actions, io_child.as_raw(), 0) == 0
                && posix_spawn_file_actions_adddup2(&mut *actions, io_child.as_raw(), 1) == 0
                && match &err_pair {
                    Some((_, err_child)) => {
                        posix_spawn_file_actions_adddup2(&mut *actions, err_child.as_raw(), 2) == 0
                    }
                    None => {
                        posix_spawn_file_actions_addopen(
                            &mut *actions,
                            2,
                            c"/dev/null".as_ptr(),
                            abi::O_WRONLY,
                            0o600,
                        ) == 0
                    }
                }
        };
        crate::return_if!(!dup_ok, Err(err_io));

        let (table, mut env_count) = (unsafe { environ }, 0usize);
        while !table.is_null() && !unsafe { *table.add(env_count) }.is_null() {
            env_count += 1;
        }
        let scratch_len = (env_count + 2)
            .checked_mul(size_of::<Str>())
            .and_then(|n| n.checked_add(align_of::<Str>()))
            .ok_or(err_io)?;
        let mut pid = 0i32;
        let spawn_rc = sys::os::with_scratch(scratch_len, |scratch| {
            let aligned = scratch
                .get_mut(scratch.as_ptr().align_offset(align_of::<Str>())..)
                .unwrap_or(&mut []);
            let envp = unsafe {
                core::slice::from_raw_parts_mut(
                    aligned.as_mut_ptr().cast::<Str>(),
                    aligned.len() / size_of::<Str>(),
                )
            };
            let mut out = 0usize;
            for idx in 0..env_count {
                let entry = unsafe { *table.add(idx) };
                if !unsafe { CStr::from_ptr(entry) }
                    .to_bytes()
                    .starts_with(b"LD_PRELOAD=")
                {
                    if let Some(slot) = envp.get_mut(out) {
                        *slot = entry;
                        out += 1;
                    }
                }
            }
            let Some(end) = envp.get_mut(out) else {
                return err_io;
            };
            *end = core::ptr::null();
            let rc = unsafe {
                posix_spawnp(
                    &mut pid,
                    cli.as_ptr(),
                    &*actions,
                    core::ptr::null(),
                    argv.as_ptr(),
                    envp.as_ptr(),
                )
            };
            if rc == 0 {
                0
            } else {
                -rc.abs().max(1)
            }
        });
        drop(actions);
        drop(io_child);
        let err_parent = err_pair.map(|(parent, _child)| parent);
        let spawn_code = spawn_rc?;
        crate::return_if!(spawn_code < 0, Err(spawn_code));

        let child = DropGuard::new(pid, |child_pid| {
            let _ = kill(child_pid, 9);
            let _ = wait_reap(
                child_pid,
                clock(abi::CLOCK_MONOTONIC).saturating_add(5_000_000_000),
            );
        });
        let mut send_chunk = |mut data: &[u8]| -> bool {
            while !data.is_empty() {
                let mut pfd = [PollFd(io_parent.as_raw(), abi::POLLOUT as i16, 0)];
                crate::return_if!(poll_fds(&mut pfd, deadline).is_none(), false);
                let sent = unsafe {
                    send(
                        io_parent.as_raw(),
                        data.as_ptr().cast(),
                        data.len(),
                        abi::MSG_NOSIGNAL,
                    )
                };
                if sent < 0 {
                    crate::return_if!(sys::host_errno() != abi::EINTR as i32, false);
                    continue;
                }
                let Some(rest) = usize::try_from(sent)
                    .ok()
                    .and_then(|count| data.get(count..))
                else {
                    return false;
                };
                data = rest;
            }
            true
        };
        crate::return_if!(!write_req(&mut send_chunk), Err(err_io));
        let _ = unsafe { shutdown(io_parent.as_raw(), 1) };

        let (mut out_open, mut err_open, mut chunk) =
            (on_stdout.is_some(), err_parent.is_some(), [0u8; 4096]);
        let err_fd = err_parent.as_ref().map_or(-1, OwnedFd::as_raw);
        while out_open || err_open {
            let mut pfds = [
                PollFd(
                    if out_open { io_parent.as_raw() } else { -1 },
                    abi::POLLIN as i16,
                    0,
                ),
                PollFd(if err_open { err_fd } else { -1 }, abi::POLLIN as i16, 0),
            ];
            crate::return_if!(poll_fds(&mut pfds, deadline).is_none(), Err(err_io));
            if out_open && pfds[0].2 != 0 {
                let ok = read_chunk(io_parent.as_raw(), &mut chunk, &mut out_open, |slice| {
                    on_stdout.as_deref_mut().is_none_or(|cb| cb(slice))
                });
                crate::return_if!(!ok, Err(err_io));
            }
            if err_open
                && pfds[1].2 != 0
                && !read_chunk(err_fd, &mut chunk, &mut err_open, |slice| {
                    if let Some(cb) = on_stderr.as_deref_mut() {
                        cb(slice);
                    }
                    true
                })
            {
                err_open = false;
            }
        }
        let status = wait_reap(pid, deadline).ok_or(err_io)?;
        let _ = DropGuard::dismiss(child);
        Ok(status)
    }

    pub type Argv = Option<NonNull<Option<NonNull<c_char>>>>;
    pub type Main = unsafe extern "C" fn(i32, Argv, Argv) -> i32;
    pub type Start = unsafe extern "C" fn(Option<Main>, i32, Argv, Addr, Addr, Addr, Addr) -> i32;

    // Both ends of the trampoline use the same ten-word C ABI.
    #[macro_export]
    macro_rules! syscall_entry {
        ($(#[$attr:meta])* $name:ident($call:ident) $body:block) => {
            $(#[$attr])*
            extern "C" fn $name(nr: i64, a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64,
                                ip: i64, sp: i64, bp: i64) -> i64 {
                let $call = [nr, a0, a1, a2, a3, a4, a5, ip, sp, bp];
                $body
            }
        };
    }

    /// Resolve RTLD_NEXT in the interposing object. The server prepares before
    /// libc startup. The other libraries defer initialization until host main.
    /// Nullable `Option<Main>` avoids null-fn UB if `bpftime_hooked_main` runs
    /// before `__libc_start_main` stores the entry point or if null is passed.
    #[macro_export]
    macro_rules! preload_main {
        ($lookup:path $(, before = $prepare:expr)?
         $(, main = $original:ident, $skip:expr, $init:expr)?) => {
            $(static $original: core::sync::atomic::AtomicPtr<core::ffi::c_void> =
                core::sync::atomic::AtomicPtr::new(core::ptr::without_provenance_mut(0));)?
            #[allow(unused_imports)]
            const _: () = {
                use core::{ffi::CStr, mem::transmute, sync::atomic::Ordering::*};
                use $crate::{raw::{Argv, Main, Start}, some_or_return, Addr};
                $(#[no_mangle]
                unsafe extern "C" fn bpftime_hooked_main(argc: i32, argv: Argv, envp: Argv) -> i32 {
                    let main = unsafe { transmute::<Addr, Option<Main>>($original.load(Acquire)) };
                    main.map_or(-1, |entry| { $init; unsafe { entry(argc, argv, envp) } })
                })?
                #[no_mangle]
                unsafe extern "C" fn __libc_start_main(main: Option<Main>, argc: i32, argv: Argv,
                    init: Addr, fini: Addr, rtld: Addr, stack: Addr) -> i32 {
                    let sym = unsafe { $lookup(usize::MAX as Addr, c"__libc_start_main".as_ptr()) };
                    let start = some_or_return!(unsafe { transmute::<Addr, Option<Start>>(sym) }, -1);
                    $($prepare;)?
                    $(let main = main.map(|orig| {
                        $original.store(orig as Addr, Release);
                        let arg0 = unsafe { argv.filter(|_| argc > 0).and_then(|ptr| *ptr.as_ref())
                            .map(|ptr| CStr::from_ptr(ptr.as_ptr())) };
                        if $skip(arg0) { orig } else { bpftime_hooked_main }
                    });)?
                    unsafe { start(main, argc, argv, init, fini, rtld, stack) }
                }
            };
        };
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn page_zero_layout() {
        assert_eq!(size_of::<Option<DlHandle>>(), size_of::<Addr>());
        let mut page = [0; 4096];
        let jump = [0x50, 0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8, 0xff, 0xe0];
        unsafe { write_page(page.as_mut_ptr(), 512, &jump) };
        assert_eq!(&page[..512], &[0x90; 512]);
        assert_eq!(&page[512..525], &jump);
        assert_eq!(page[525], 0);
    }
}
#[cfg(target_os = "linux")]
pub use linux_raw::*;

#[cfg(feature = "uprobe")]
pub trait UprobeRead: Sized {
    fn read_uprobe(arg: Option<u32>) -> Option<u64>;
    const HELPERS: bpftime_runtime::HelperList = &[
        (183, c"bpf_get_func_arg", uprobe_helper::<Self, 183>),
        (184, c"bpf_get_func_ret_id", uprobe_helper::<Self, 184>),
        (186, c"bpf_get_retval", uprobe_helper::<Self, 186>),
    ];
}

#[cfg(feature = "uprobe")]
extern "C" fn uprobe_helper<Reader: UprobeRead, const ID: u32>(
    _: u64,
    arg0: u64,
    arg1: u64,
    _: u64,
    _: u64,
) -> u64 {
    use bpftime_runtime::sys::{EINVAL, ENOTSUP};
    let req = (ID == 183).then_some(arg0 as u32);
    let out = if ID == 183 { arg1 } else { arg0 };
    let invalid = ID == 183 || (ID == 184 && out == 0);
    let miss = if invalid { -EINVAL } else { -ENOTSUP };
    let value = crate::some_or_return!(Reader::read_uprobe(req), miss as u64);
    crate::return_if!(ID == 186, value);
    crate::return_if!(!bpftime_runtime::valid_buffer(out, 8), -EINVAL as u64);
    // SAFETY: `valid_buffer` verified a non-null 8-byte output range supplied by the eBPF caller.
    unsafe { core::ptr::with_exposed_provenance_mut::<u64>(out as usize).write_unaligned(value) };
    0
}
