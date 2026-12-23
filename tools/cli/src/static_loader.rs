// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
//! Linux x86-64 startup for the launcher's own static child.
use super::*;
use bpftime_attach_common::{elf, maps};
use bpftime_runtime::some_or_return;
use frida::*;
use std::{io::Read, ptr::null_mut, sync::mpsc};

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

#[repr(C)]
struct Iovec(usize, usize);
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
    #[link_name = "process_vm_writev"]
    fn vm_write(pid: i32, src: &Iovec, n: usize, dst: &Iovec, m: usize, flags: usize) -> isize;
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
use Request::*;
fn pt(pid: i32, request: Request) -> Option<usize> {
    // Each arm supplies the storage for its own request. Only PEEKDATA
    // may return -1 without an error.
    let call = |op, addr: usize, data: usize| unsafe {
        __real_ptrace(op, pid, addr as Handle, data as Handle)
    };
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
            let mut area = Iovec(buf.as_mut_ptr() as usize, buf.len());
            let op = if restore { SETREGSET } else { 0x4204 };
            return (call(op, 514, &raw mut area as usize) == 0).then_some(area.1);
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
        let interrupted = io::Error::last_os_error().kind() == io::ErrorKind::Interrupted;
        check(interrupted, "cannot wait for child")?;
    }
    Ok(ExitStatus::from_raw(status))
}

struct Image {
    file: fs::Metadata,
    path: PathBuf,
    base: usize,
    value: usize,
    // PT_LOAD memory range and end of file-backed data.
    loads: Vec<(std::ops::Range<usize>, usize)>,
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
    let mut base = None;
    for ph in headers.iter().map(elf::program) {
        (ph.offset.checked_add(ph.filesz)? <= file.len() as usize).then_some(())?;
        return_if!(ph.kind == 3 && name.is_none(), None); // PT_INTERP uses ordinary preload.
        if ph.kind == 1 {
            (ph.filesz <= ph.memsz).then_some(())?;
            let start = ph.vaddr;
            let end = start.checked_add(ph.memsz)?;
            loads.push((start..end, start + ph.filesz));
            if ph.offset == 0 {
                base = Some(start & !(getpagesize() as usize - 1));
            }
        }
    }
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
        base: base?,
        value,
        loads,
    })
}

type Region<'a> = (maps::Vma, &'a [u8]);
fn read_maps(pid: i32, data: &mut Vec<u8>) -> Result<Vec<Region<'_>>> {
    let err = "cannot read child mappings";
    data.clear();
    let mut file = fs::File::open(format!("/proc/{pid}/maps")).map_err(|_| err)?;
    file.read_to_end(data).map_err(|_| err)?;
    data.strip_suffix(b"\n")
        .ok_or(err)?
        .split(|&b| b == b'\n')
        .map(|line| maps::parse(line).ok_or(err))
        .collect()
}

// Overlay mounts can disagree on device number. Require the canonical path then.
fn resolve(maps: &[Region], img: &Image, size: usize, perm: usize) -> Result<Option<usize>> {
    let same = |(vma, path): &Region| {
        let [ino, major, minor] = vma.id;
        ino == img.file.ino()
            && (gnu_dev_makedev(major as u32, minor as u32) == img.file.dev()
                || !path.is_empty() && *path == img.path.as_os_str().as_bytes())
    };
    let first = |r: &&Region| r.0.offset == 0 && same(r) && r.0.lo as usize >= img.base;
    let base = some_or_return!(maps.iter().find(first), Ok(None));
    let err = "injection address is outside its mapped extent";
    let bias = base.0.lo as usize - img.base;
    let v = img.value;
    let addr = bias.checked_add(v).ok_or(err)?;
    let page = getpagesize() as usize;
    let valid = img.loads.iter().any(|(range, file_end)| {
        range.contains(&v)
            && size <= range.end - v
            && maps.iter().any(|r @ (m, _)| {
                m.has(addr, size)
                    && m.perms[perm] != b'-'
                    && (same(r)
                        || m.id[0] == 0
                            && v >= *file_end
                            && m.lo as usize / page >= (bias + file_end).div_ceil(page))
            })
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
            let regset = req == SETREGSET && addr as usize == 1 && (*area).1 >= size_of::<Regs>();
            match req {
                SETREGS => data.cast::<Regs>().as_mut(),
                _ if regset => ((*area).0 as Handle).cast::<Regs>().as_mut(),
                _ => None,
            }
        };
        if let Some(r) = regs_to_set.filter(|r| r[FS_BASE] == 0) {
            if let Some(now) = regs(pid).filter(|v| v[FS_BASE] != 0) {
                if let Err(e) = set_env(job, 0, &mut Vec::new()) {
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

fn set_env<'a>(job: &Bootstrap, value: usize, data: &'a mut Vec<u8>) -> Result<Vec<Region<'a>>> {
    let maps = read_maps(job.pid, data)?;
    if let Some(addr) = resolve(&maps, &job.images.libc, 8, 1)? {
        let src = Iovec(&raw const value as usize, 8);
        if unsafe { vm_write(job.pid, &src, 1, &Iovec(addr, 8), 1, 0) } != 8 {
            return Err("cannot set injected libc environment");
        }
    } else if value != 0 {
        return Err("injected libc is absent");
    }
    Ok(maps)
}

fn start(job: &Bootstrap) -> Result<()> {
    extern "C" fn finished(_: Handle, _: u32, flag: &AtomicBool) {
        flag.store(true, Release);
    }
    // The injector and flag live until the synchronous bootstrap completes.
    let injector = &job.injector;
    let name = c"uninjected".as_ptr();
    let obj = injector.handle();
    unsafe { _frida_g_signal_connect_data(obj, name, finished, &job.finished, null_mut(), 0) };
    ACTIVE.store(std::ptr::from_ref(job).cast_mut(), Release);
    let entry = c"bpftime_static_loader_bootstrap";
    let result = call(injector, job.pid, entry, &job.images.path);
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
    reaped: Option<ExitStatus>,
    running: bool,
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
    if let Some(ref orig) = saved.orig {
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
    let mut data = Vec::new();
    let maps = read_maps(pid, &mut data)?;
    let entry = orig[RIP];
    let target = resolve(&maps, &job.images.program, 1, 2)?;
    let valid = entry != 0 && orig[FS_BASE] == 0 && target == Some(entry);
    check(valid, "unexpected static executable entry state")?;
    // Check argc, argv, envp and the scratch word below the red zone.
    let bad = "invalid initial stack or child state";
    let words = argc + envc + 3;
    let rsp = orig[RSP];
    let scratch = (rsp.checked_sub(144).ok_or(bad)? & !15) + 8;
    let valid = maps
        .iter()
        .any(|(v, _)| v.perms.starts_with(b"rw") && v.has(scratch, 8) && v.has(rsp, words * 8));
    check(valid && pt(pid, Peek(rsp)) == Some(argc), bad)?;
    check(pt(pid, Peek(rsp + (words - 1) * 8)) == Some(0), bad)?;
    let code = entry & !7;
    let text = pt(pid, Peek(code)).ok_or(bad)?;
    let stack = pt(pid, Peek(scratch)).ok_or(bad)?;
    start(job)?;
    let maps = set_env(job, rsp + (argc + 2) * 8, &mut data)?;
    let bad = "invalid injected entry or thread state";
    let start = resolve(&maps, &job.images.server, 1, 2)?.ok_or(bad)?;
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
    saved.running = true;
    let status = wait(pid)?;
    let bad = "static loader entry did not return normally";
    let Some(sig) = status.stopped_signal() else {
        saved.reaped = Some(status);
        return Err(bad);
    };
    saved.running = false;
    let mut info = [0i32; 32];
    // PTRACE_GETSIGINFO: forward externally delivered signals.
    if pt(pid, Signal(&mut info)).is_some() && info[2] <= 0 {
        saved.signal = sig as usize
    }
    check(sig == SIGTRAP && saved.signal == 0, bad)?;
    check(regs(pid).is_some_and(|r| r[RIP] == entry + 1), bad)
}

pub struct Images {
    program: Image,
    server: Image,
    libc: Image,
    path: CString,
}

fn execute(mut cmd: Command, envc: usize, images: Images) -> Result<i32> {
    let (mut child, _forward) = match spawn(&mut cmd) {
        Ok(child) => child,
        Err(e) => return Ok(spawn_error(&cmd, e)),
    };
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
    let argc = cmd.get_args().len() + 1;
    if let Err(e) = stop.and_then(|_| initialize(&mut saved, &job, argc, envc)) {
        eprintln!("bpftime: static loader: {e}; resuming application")
    }
    if !saved.running {
        restore(&mut saved, pid);
    }
    let status = saved.reaped.map_or_else(|| child.wait(), Ok);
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

pub fn images(cmd: &Command, server_path: &Path) -> Option<Images> {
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

pub fn run(mut cmd: Command, images: Images, mut vars: Vars) -> i32 {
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
