// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux x86-64 startup for the launcher's own static child.
use super::{call, frida_injector_new_inprocess, with_frida, Handle, Injector, Text};
use crate::{child_env, clear_forwarding, exit_code, inherited, spawn, spawn_error, Vars};
use bpftime_attach_common::{elf, maps};
use bpftime_runtime::{return_if, some_or_return};
use std::sync::atomic::{
    AtomicBool, AtomicPtr,
    Ordering::{Acquire, Release},
};
use std::{
    env::{self, var_os},
    ffi::{c_void, CStr, CString, OsStr},
    fs,
    io::{self, Read},
    os::unix::{
        ffi::OsStrExt,
        fs::{FileExt, MetadataExt, OpenOptionsExt},
        process::{CommandExt, ExitStatusExt},
    },
    path::{Path, PathBuf},
    process::{Command, ExitStatus},
    ptr::null_mut,
    sync::mpsc,
};

type Result<T> = std::result::Result<T, &'static str>;
type Regs = [usize; 27];
const SETREGS: i32 = 13;
const SETREGSET: i32 = 0x4205;
const SIGTRAP: i32 = 5;
// Linux user_regs_struct, indexed in machine words.
const RIP: usize = 16;
const EFLAGS: usize = 18;
const RSP: usize = 19;
const FS_BASE: usize = 21;

// Linux iovec consists of a pointer and a size, both one word on x86-64.
#[repr(C)]
struct Iovec(*mut Regs, usize);

// Non-Copy ownership of one boxed job across the GLib callback boundary.
#[repr(transparent)]
struct Task(Handle);
unsafe extern "C" {
    fn __errno_location() -> *mut i32;
    fn __real_ptrace(req: i32, ...) -> i64;
    safe fn getpagesize() -> i32;
    safe fn gnu_dev_makedev(major: u32, minor: u32) -> u64;
    safe fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
    fn access(path: Text, mode: i32) -> i32;
    fn getenv(name: Text) -> Text;
    fn frida_get_main_context() -> Handle;
    fn _frida_g_main_context_iteration(ctx: Handle, block: i32) -> i32;
    fn _frida_g_main_context_invoke(ctx: Handle, cb: extern "C" fn(Task) -> i32, data: Task);
    fn _frida_g_signal_connect_data(
        obj: Handle,
        name: Text,
        cb: extern "C" fn(Handle, u32, &AtomicBool),
        data: &AtomicBool,
        destroy: Handle,
        flags: u32,
    ) -> u64;
}

fn check(ok: bool, msg: &'static str) -> Result<()> {
    ok.then_some(()).ok_or(msg)
}

// Keep pointer-bearing requests paired with the buffer the kernel expects.
enum Request<'a> {
    Get(&'a mut Regs),
    Set(&'a Regs),
    Xstate(&'a mut [u8], bool),
    Peek(usize),
    Signal(&'a mut [i32; 32]),
    Poke(usize, usize),
    Continue,
    Detach(usize),
}
use Request::{Continue, Detach, Get, Peek, Poke, Set, Signal, Xstate};
fn pt(pid: i32, request: Request) -> Option<usize> {
    // Each arm supplies the storage for its own request. Only PEEKDATA
    // may return -1 without an error.
    let call = |op, addr: usize, data: usize| unsafe { __real_ptrace(op, pid, addr, data) };
    let rc = match request {
        Get(r) => call(12, 0, r.as_mut_ptr() as usize),
        Set(r) => call(SETREGS, 0, r.as_ptr() as usize),
        Signal(info) => call(0x4202, 0, info.as_mut_ptr() as usize),
        Poke(addr, value) => call(5, addr, value),
        Continue => call(7, 0, 0),
        Detach(sig) => call(17, 0, sig),
        Peek(addr) => unsafe {
            let errno = __errno_location();
            *errno = 0;
            let v = call(2, addr, 0);
            return (v != -1 || *errno == 0).then_some(v as usize);
        },
        Xstate(buf, restore) => {
            let mut area = io::IoSliceMut::new(buf);
            let op = if restore { SETREGSET } else { 0x4204 };
            return (call(op, 514, &raw mut area as usize) == 0).then_some(area.len());
        }
    };
    (rc == 0).then_some(0)
}

fn regs(pid: i32) -> Option<Regs> {
    let mut r = [0; 27];
    pt(pid, Get(&mut r)).map(|_| r)
}

fn wait(pid: i32) -> Result<ExitStatus> {
    let mut status = 0;
    while waitpid(pid, &mut status, 0) != pid {
        let kind = io::Error::last_os_error().kind();
        check(kind == io::ErrorKind::Interrupted, "cannot wait for child")?;
    }
    let status = ExitStatus::from_raw(status);
    if status.stopped_signal().is_none() {
        clear_forwarding();
    }
    Ok(status)
}

struct Image {
    file: fs::Metadata,
    path: PathBuf,
    base: usize,
    value: usize,
    // PT_LOAD memory range and end of file-backed data.
    loads: Vec<elf::Program>,
}

fn load(path: &Path, name: Option<&CStr>) -> Option<Image> {
    // O_NONBLOCK | O_NOCTTY: never stall on a special file.
    let mut opts = fs::File::options();
    let mut f = opts.read(true).custom_flags(0o4400).open(path).ok()?;
    let file = f.metadata().ok()?;
    file.is_file().then_some(())?;
    let mut h = [0; 64];
    f.read_exact_at(&mut h, 0).ok()?;
    let (entry, offset, count) = elf::executable(&h)?;
    let mut headers = vec![[0; size_of::<elf::Phdr>()]; count];
    f.read_exact_at(headers.as_flattened_mut(), offset).ok()?;
    let mut loads = Vec::new();
    for ph in headers.iter().map(elf::program) {
        (ph.offset.checked_add(ph.filesz)? <= file.len() as usize).then_some(())?;
        return_if!(ph.kind == 3 && name.is_none(), None); // PT_INTERP uses ordinary preload.
        if ph.kind == 1 {
            (ph.filesz <= ph.memsz).then_some(())?;
            ph.vaddr.checked_add(ph.memsz)?;
            loads.push(ph);
        }
    }
    let first = loads.iter().rfind(|ph| ph.offset == 0)?;
    let value = if let Some(name) = name {
        let mut data = Vec::new();
        f.read_to_end(&mut data).ok()?;
        elf::lookup(&data, name.to_bytes_with_nul(), true)?
    } else {
        entry
    };
    Some(Image {
        file,
        path: path.canonicalize().unwrap_or_default(),
        base: first.vaddr & !(getpagesize() as usize - 1),
        value,
        loads,
    })
}

fn read_maps(pid: i32) -> Result<Vec<u8>> {
    fs::read(format!("/proc/{pid}/maps")).map_err(|_| "cannot read child mappings")
}

// Overlay mounts can disagree on device number. Require the canonical path then.
fn resolve(data: &[u8], img: &Image, size: usize, perm: i32) -> Result<Option<usize>> {
    let same = |v: &maps::Vma, path: &[u8]| {
        let [ino, major, minor] = v.id;
        ino == img.file.ino()
            && (gnu_dev_makedev(major as u32, minor as u32) == img.file.dev()
                || !path.is_empty() && path == img.path.as_os_str().as_bytes())
    };
    let err = "cannot read child mappings";
    let lines = data.strip_suffix(b"\n").ok_or(err)?.split(|&b| b == b'\n');
    // Validate the entire snapshot even after locating the first matching mapping.
    let mut bias = None;
    for line in lines {
        let (v, path) = maps::parse(line).ok_or(err)?;
        if bias.is_none() && v.offset == 0 && same(&v, path) {
            bias = (v.lo as usize).checked_sub(img.base);
        }
    }
    let bias = some_or_return!(bias, Ok(None));
    let err = "injection address is outside its mapped extent";
    let v = img.value;
    let addr = bias.checked_add(v).ok_or(err)?;
    let page = getpagesize() as usize;
    let (m, path) = maps::find(data, addr).ok_or(err)?;
    check(
        m.has(addr, size) && bpftime_attach_common::maps::prot(m.perms) & perm != 0,
        err,
    )?;
    let file = same(&m, path);
    let valid = img.loads.iter().any(|ph| {
        let end = ph.vaddr + ph.filesz;
        let fits = v >= ph.vaddr && size <= (ph.vaddr + ph.memsz).saturating_sub(v);
        fits && (file
            || v >= end && m.id[0] == 0 && m.lo as usize / page >= (bias + end).div_ceil(page))
    });
    valid.then_some(Some(addr)).ok_or(err)
}

struct Bootstrap {
    pid: i32,
    images: Images,
    injector: Injector,
    failed: AtomicBool,
    finished: AtomicBool,
}
static ACTIVE: AtomicPtr<Bootstrap> = AtomicPtr::new(null_mut());

// Keep the new TCB when the bootstrap restores the exec-stop FS=0.
// The Linux x86-64 ABI passes these four arguments in registers.
#[no_mangle]
unsafe extern "C" fn __wrap_ptrace(req: i32, pid: i32, addr: Handle, data: Handle) -> i64 {
    let active = unsafe { ACTIVE.load(Acquire).as_ref() };
    if let Some(job) = active.filter(|j| j.pid == pid && !data.is_null()) {
        // SETREGSET carries NT_PRSTATUS in an iovec, SETREGS takes it directly.
        let regs_to_set = unsafe {
            let area = data.cast::<Iovec>();
            match req {
                SETREGS => data.cast::<Regs>().as_mut(),
                SETREGSET if addr as usize == 1 && (*area).1 >= size_of::<Regs>() => {
                    (*area).0.as_mut()
                }
                _ => None,
            }
        };
        if let Some(r) = regs_to_set.filter(|r| r[FS_BASE] == 0) {
            if let Some(now) = regs(pid).filter(|v| v[FS_BASE] != 0) {
                if let Err(e) = set_env(job, 0) {
                    eprintln!("bpftime: bootstrap: {e}");
                    job.failed.store(true, Release);
                    unsafe { *__errno_location() = 5 }; // EIO
                    return -1;
                }
                r[FS_BASE] = now[FS_BASE];
            }
        }
    }
    unsafe { __real_ptrace(req, pid, addr, data) }
}

fn set_env(job: &Bootstrap, value: usize) -> Result<Vec<u8>> {
    let maps = read_maps(job.pid)?;
    if let Some(addr) = resolve(&maps, &job.images.libc, 8, 2)? {
        pt(job.pid, Poke(addr, value)).ok_or("cannot set injected libc environment")?;
    } else {
        check(value == 0, "injected libc is absent")?;
    }
    Ok(maps)
}

fn start(job: &Bootstrap) -> Result<()> {
    extern "C" fn finished(_: Handle, _: u32, flag: &AtomicBool) {
        flag.store(true, Release);
    }
    // The injector and flag live until the synchronous bootstrap completes.
    let obj = job.injector.0;
    let name = c"uninjected".as_ptr();
    unsafe { _frida_g_signal_connect_data(obj, name, finished, &job.finished, null_mut(), 0) };
    ACTIVE.store(std::ptr::from_ref(job).cast_mut(), Release);
    let entry = c"bpftime_static_loader_bootstrap";
    let result = call(&job.injector, job.pid, entry, &job.images.path);
    while result.is_ok() && !job.failed.load(Acquire) && !job.finished.load(Acquire) {
        unsafe { _frida_g_main_context_iteration(frida_get_main_context(), 1) };
    }
    ACTIVE.store(null_mut(), Release);
    if let Err(e) = &result {
        eprintln!("bpftime: injection: {e}")
    }
    let ok = result.is_ok() && !job.failed.load(Acquire);
    check(ok, "static library bootstrap failed")
}

#[derive(Default)]
struct Saved {
    orig: Option<Regs>,
    xstate: Vec<u8>,
    code: Option<(usize, usize)>,
    stack: Option<(usize, usize)>,
    signal: usize,
    // Once continued, only a new stop permits restoration.
    resumed: Option<Result<ExitStatus>>,
}

fn restore(saved: &mut Saved, pid: i32) {
    // Capture errno immediately on the first failure, but still attempt
    // every remaining restore step and detach (#1626).
    let mut failure = None;
    let mut apply = |step: &str, request| {
        let ok = pt(pid, request).is_some();
        if !ok {
            failure.get_or_insert_with(|| format!("{step}: {}", io::Error::last_os_error()));
        }
        ok
    };
    if let Some((a, v)) = saved.code {
        apply("PTRACE_POKEDATA (code)", Poke(a, v));
    }
    if let Some((a, v)) = saved.stack {
        apply("PTRACE_POKEDATA (stack)", Poke(a, v));
    }
    if !saved.xstate.is_empty() {
        let state = Xstate(&mut saved.xstate, true);
        apply("PTRACE_SETREGSET (NT_X86_XSTATE)", state);
    }
    let mut back = [0; 27];
    if let Some(orig) = &saved.orig {
        if apply("PTRACE_SETREGS", Set(orig)) && apply("PTRACE_GETREGS", Get(&mut back)) {
            // The fixed EFLAGS bit may differ from the exec stop.
            back[EFLAGS] = (back[EFLAGS] & !2) | (orig[EFLAGS] & 2);
            if back != *orig {
                failure.get_or_insert_with(|| "register readback mismatch".into());
            }
        }
    }
    if pt(pid, Detach(saved.signal)).is_none() {
        failure.get_or_insert_with(|| format!("PTRACE_DETACH: {}", io::Error::last_os_error()));
    }
    if let Some(step) = failure {
        eprintln!("bpftime: could not restore static startup state: {step}")
    }
}

fn initialize(saved: &mut Saved, job: &Bootstrap, argc: usize, envc: usize) -> Result<()> {
    let pid = job.pid;
    let orig = regs(pid).ok_or("cannot save initial registers")?;
    saved.orig = Some(orig);

    let mut state = vec![0; 65536]; // NT_X86_XSTATE
    let len = pt(pid, Xstate(&mut state, false))
        .filter(|n| (512..state.len()).contains(n))
        .ok_or("cannot save complete initial extended registers")?;
    state.truncate(len);
    saved.xstate = state;
    let maps = read_maps(pid)?;
    let entry = orig[RIP];
    let target = resolve(&maps, &job.images.program, 1, 4)?;
    let valid = entry != 0 && orig[FS_BASE] == 0 && target == Some(entry);
    check(valid, "unexpected static executable entry state")?;

    // Check argc, argv, envp and the scratch word below the red zone.
    let bad = "invalid initial stack or child state";
    let words = argc + envc + 3;
    let rsp = orig[RSP];
    let scratch = (rsp.checked_sub(144).ok_or(bad)? & !15) + 8;
    let (stack, _) = maps::find(&maps, scratch).ok_or(bad)?;
    let valid = bpftime_attach_common::maps::prot(stack.perms) & 3 == 3
        && stack.has(scratch, 8)
        && stack.has(rsp, words * 8);
    check(valid && pt(pid, Peek(rsp)) == Some(argc), bad)?;
    check(pt(pid, Peek(rsp + (words - 1) * 8)) == Some(0), bad)?;
    let code = entry & !7;
    let text = pt(pid, Peek(code)).ok_or(bad)?;
    let stack = pt(pid, Peek(scratch)).ok_or(bad)?;
    start(job)?;
    let maps = set_env(job, rsp + (argc + 2) * 8)?;
    let bad = "invalid injected entry or thread state";
    let start = resolve(&maps, &job.images.server, 1, 4)?.ok_or(bad)?;
    check(start != 0, bad)?;
    let mut call = regs(pid).ok_or(bad)?;
    check(pt(pid, Peek(code)) == Some(text) && call[FS_BASE] != 0, bad)?;

    // Return to an int3 at the original entry after the constructor.
    let mut trap = text.to_ne_bytes();
    trap[entry - code] = 0xcc;
    pt(pid, Poke(code, usize::from_ne_bytes(trap))).ok_or("cannot set startup return trap")?;
    saved.code = Some((code, text));
    pt(pid, Poke(scratch, entry)).ok_or("cannot set startup return address")?;
    saved.stack = Some((scratch, stack));
    call[RIP] = start;
    call[RSP] = scratch;
    call[10] = 0; // rax
    call[13..15].fill(0); // rsi and rdi
    call[15] = usize::MAX; // orig_rax
    let activated = pt(pid, Set(&call)).and_then(|_| pt(pid, Continue));
    activated.ok_or("cannot activate static loader")?;
    let status = wait(pid);
    saved.resumed = Some(status);
    let bad = "static loader entry did not return normally";
    let sig = status?.stopped_signal().ok_or(bad)?;
    saved.resumed = None;
    let mut info = [0i32; 32];
    // PTRACE_GETSIGINFO: forward externally delivered signals.
    if pt(pid, Signal(&mut info)).is_some() && info[2] <= 0 {
        saved.signal = sig as usize
    }
    check(sig == SIGTRAP && saved.signal == 0, bad)?;
    check(regs(pid).is_some_and(|r| r[RIP] == entry + 1), bad)
}

pub(crate) struct Images {
    program: Image,
    server: Image,
    libc: Image,
    path: CString,
}

fn execute(mut cmd: Command, envc: usize, images: Images) -> Result<i32> {
    let (mut child, forward) = match spawn(&mut cmd) {
        Ok(pair) => pair,
        Err(e) => return Ok(spawn_error(&cmd, e)),
    };
    let argc = cmd.get_args().len() + 1;
    let pid = child.id() as i32;
    let status = wait(pid)?;
    let sig = some_or_return!(status.stopped_signal(), Ok(exit_code(status)));
    let job = Bootstrap {
        pid,
        images,
        injector: unsafe { frida_injector_new_inprocess() },
        failed: false.into(),
        finished: false.into(),
    };
    let mut saved = Saved::default();
    let stop = check(sig == SIGTRAP, "unexpected exec stop");
    if let Err(e) = stop.and_then(|_| initialize(&mut saved, &job, argc, envc)) {
        eprintln!("bpftime: static loader: {e}; resuming application")
    }
    match saved.resumed {
        None => restore(&mut saved, pid),
        Some(Ok(status)) => return Ok(exit_code(status)),
        Some(Err(_)) => (), // No confirmed stop. Fall through to the ordinary wait.
    }
    let status = child.wait();
    drop(forward);
    let status = status.map_err(|_| "cannot wait for application")?;
    Ok(exit_code(status))
}

fn executable(name: &OsStr) -> Option<PathBuf> {
    return_if!(name.as_bytes().contains(&b'/'), Some(name.into()));
    let path = var_os("PATH").unwrap_or_else(|| "/bin:/usr/bin".into());
    env::split_paths(&path).map(|dir| dir.join(name)).find(|p| {
        CString::new(p.as_os_str().as_bytes()).is_ok_and(|s| unsafe { access(s.as_ptr(), 1) == 0 })
    })
}

pub(crate) fn images(cmd: &Command, server_path: &Path) -> Option<Images> {
    let program = load(&executable(cmd.get_program())?, None)?;
    let path = CString::new(server_path.as_os_str().as_bytes()).ok()?;
    let libraries = || {
        let mut dl = elf::DlInfo::default();
        // dladdr supplies a borrowed, NUL-terminated filename on success.
        let name = unsafe {
            (elf::dladdr(getenv as Handle, &mut dl) != 0 && !dl.file.is_null()).then_some(())?;
            OsStr::from_bytes(CStr::from_ptr(dl.file).to_bytes())
        };
        Some(Images {
            program,
            server: load(server_path, Some(c"bpftime_syscall_server_main"))?,
            libc: load(Path::new(name), Some(c"__environ"))?,
            path,
        })
    };
    libraries().or_else(|| {
        eprintln!("bpftime: static loader: using ordinary startup");
        None
    })
}

pub(crate) fn run(mut cmd: Command, images: Images, mut vars: Vars) -> i32 {
    // Omit LD_PRELOAD so unsetenv cannot compact envp before auxv.
    let mut entries = inherited();
    entries.retain(|e| !e.as_bytes().starts_with(b"LD_PRELOAD="));
    if var_os("BPFTIME_LOG_OUTPUT").is_none() {
        entries.push(c"BPFTIME_LOG_OUTPUT=".to_owned());
    }
    vars.push(("BPFTIME_GO_SECCOMP", "1".into()));
    let envc = child_env(&mut cmd, entries, &vars);
    unsafe {
        cmd.pre_exec(|| {
            __real_ptrace(0, 0i32, null_mut::<c_void>(), null_mut::<c_void>()); // PTRACE_TRACEME
            Ok(())
        });
    }
    // The same thread must own the stopped child and its bootstrap.
    type Job = (Command, usize, Images, mpsc::Sender<Result<i32>>);
    extern "C" fn dispatch(task: Task) -> i32 {
        let (cmd, envc, images, tx) = *unsafe { Box::from_raw(task.0.cast::<Job>()) };
        let _ = tx.send(execute(cmd, envc, images));
        0
    }
    let (tx, rx) = mpsc::channel();
    let job: Box<Job> = Box::new((cmd, envc, images, tx));
    let result = with_frida(|| {
        // Returning zero consumes the boxed task exactly once.
        let task = Task(Box::into_raw(job).cast());
        unsafe { _frida_g_main_context_invoke(frida_get_main_context(), dispatch, task) };
        rx.recv().unwrap_or(Err("startup callback failed"))
    });
    result.unwrap_or_else(|e| {
        eprintln!("bpftime: static loader: {e}");
        1
    })
}
