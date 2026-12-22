// SPDX-License-Identifier: MIT
//! Linux x86-64 startup for the launcher's own static child.
use super::*;
use frida::*;
use std::{io::Read, ptr::null_mut, sync::mpsc};

type Result<T> = std::result::Result<T, &'static str>;
type Regs = [usize; 27];
const SETREGS: i32 = 13;
const POKEDATA: i32 = 5;
const SETREGSET: i32 = 0x4205;
const SIGTRAP: i32 = 5;
// Linux user_regs_struct, indexed in machine words.
const RIP: usize = 16;
const EFLAGS: usize = 18;
const RSP: usize = 19;
const FS_BASE: usize = 21;

#[repr(C)]
struct Iovec(usize, usize);
type Callback = unsafe extern "C" fn(Handle) -> i32;
type Handler = unsafe extern "C" fn(Handle, u32, Handle);
unsafe extern "C" {
    fn __errno_location() -> *mut i32;
    fn __real_ptrace(req: i32, ...) -> i64;
    safe fn getpagesize() -> i32;
    safe fn gnu_dev_makedev(major: u32, minor: u32) -> u64;
    safe fn waitpid(pid: i32, status: &mut i32, flags: i32) -> i32;
    fn access(path: Text, mode: i32) -> i32;
    fn getenv(name: Text) -> Text;
    fn process_vm_writev(
        pid: i32,
        src: &Iovec,
        n: usize,
        dst: &Iovec,
        m: usize,
        flags: usize,
    ) -> isize;
    fn dladdr(addr: Handle, info: *mut [Text; 4]) -> i32;
    fn frida_get_main_context() -> Handle;
    fn frida_injector_new_inprocess() -> Handle;
    fn _frida_g_main_context_iteration(ctx: Handle, block: i32) -> i32;
    fn _frida_g_main_context_invoke(ctx: Handle, cb: Callback, data: Handle);
    fn _frida_g_signal_connect_data(
        obj: Handle,
        name: Text,
        cb: Handler,
        data: Handle,
        destroy: Handle,
        flags: u32,
    ) -> u64;
}

fn check(ok: bool, msg: &'static str) -> Result<()> {
    ok.then_some(()).ok_or(msg)
}
unsafe fn pt(req: i32, pid: i32, addr: usize, data: usize) -> i64 {
    __real_ptrace(req, pid, addr as Handle, data as Handle)
}
fn regs(pid: i32) -> Option<Regs> {
    let mut r = [0; 27]; // PTRACE_GETREGS
    (unsafe { pt(12, pid, 0, r.as_mut_ptr() as usize) } == 0).then_some(r)
}
fn set_regs(pid: i32, regs: &Regs) -> bool {
    unsafe { pt(SETREGS, pid, 0, regs.as_ptr() as usize) == 0 }
}
fn poke(pid: i32, addr: usize, value: usize) -> bool {
    unsafe { pt(POKEDATA, pid, addr, value) == 0 }
}
fn peek(pid: i32, addr: usize) -> Option<usize> {
    // PTRACE_PEEKDATA can legitimately return -1.
    unsafe {
        let errno = __errno_location();
        *errno = 0;
        let v = pt(2, pid, addr, 0);
        (v != -1 || *errno == 0).then_some(v as usize)
    }
}
fn wait(pid: i32) -> Result<ExitStatus> {
    let mut status = 0;
    while waitpid(pid, &mut status, 0) != pid {
        let interrupted = io::Error::last_os_error().kind() == io::ErrorKind::Interrupted;
        check(interrupted, "cannot wait for child")?;
    }
    Ok(ExitStatus::from_raw(status))
}
fn xstate(pid: i32, buf: &mut [u8], restore: bool) -> Option<usize> {
    let mut area = Iovec(buf.as_mut_ptr() as usize, buf.len());
    let req = if restore { SETREGSET } else { 0x4204 }; // PTRACE_GETREGSET
    (unsafe { pt(req, pid, 514, &raw mut area as usize) } == 0).then_some(area.1)
}

struct Image {
    file: fs::Metadata,
    path: PathBuf,
    base: usize,
    value: usize,
    // PT_LOAD virtual address, file end and memory end.
    loads: Vec<(usize, usize, usize)>,
}

fn word(b: &[u8], i: usize) -> Option<usize> {
    Some(usize::from_le_bytes(*b.get(i..)?.first_chunk()?))
}

// Only defined dynamic symbols, including libc's __environ data object.
fn symbol(data: &[u8], name: &CStr) -> Option<usize> {
    let index = |b: &[u8]| u32::from_le_bytes(*b.first_chunk().unwrap()) as usize;
    let name = name.to_bytes_with_nul();
    let count = u16::from_le_bytes(*data.get(60..)?.first_chunk()?) as usize;
    let table = data.get(word(data, 40)?..)?.get(..count * 64)?;
    let headers = table.as_chunks::<64>().0;
    let section = |h: &[u8; 64]| data.get(word(h, 24)?..)?.get(..word(h, 32)?);
    for h in headers.iter().filter(|h| index(&h[4..]) == 11) {
        let link = headers.get(index(&h[40..]))?;
        (word(h, 56)? == 24 && index(&link[4..]) == 3).then_some(())?;
        let names = section(link)?;
        for sym in section(h)?.as_chunks::<24>().0 {
            if sym[6..8] != [0, 0] && names.get(index(sym)..)?.starts_with(name) {
                return word(sym, 8);
            }
        }
    }
    None
}

fn load(path: &Path, name: Option<&CStr>) -> Option<Image> {
    // O_NONBLOCK | O_NOCTTY: never stall on a special file.
    let mut opts = fs::File::options();
    let mut f = opts.read(true).custom_flags(0o4400).open(path).ok()?;
    let file = f.metadata().ok()?;
    file.is_file().then_some(())?;
    let mut h = [0; 64];
    f.read_exact_at(&mut h, 0).ok()?;
    let half = |i| u16::from_le_bytes([h[i], h[i + 1]]) as usize;
    if !h.starts_with(b"\x7fELF\x02\x01")
        || !matches!((half(16), half(18), half(54)), (2 | 3, 62, 56))
    {
        return None;
    }
    let mut headers = vec![0; half(56) * 56];
    f.read_exact_at(&mut headers, word(&h, 32)? as u64).ok()?;
    let mut loads = Vec::new();
    let mut base = None;
    for ph in headers.as_chunks::<56>().0 {
        let (offset, size) = (word(ph, 8)?, word(ph, 32)?);
        (offset.checked_add(size)? <= file.len() as usize).then_some(())?;
        match u32::from_le_bytes(*ph.first_chunk()?) {
            3 if name.is_none() => return None, // PT_INTERP uses ordinary preload.
            1 => (),
            _ => continue,
        }
        let start = word(ph, 16)?;
        let end = start.checked_add(size)?;
        let bss = word(ph, 40)?.checked_sub(size)?;
        loads.push((start, end, end.checked_add(bss)?));
        if offset == 0 {
            base = Some(start & !(getpagesize() as usize - 1))
        }
    }
    let value = if let Some(name) = name {
        (half(58) == 64).then_some(())?;
        let mut data = Vec::new();
        f.read_to_end(&mut data).ok()?;
        symbol(&data, name)?
    } else {
        word(&h, 24)?
    };
    Some(Image {
        file,
        path: path.canonicalize().unwrap_or_default(),
        base: base?,
        value,
        loads,
    })
}

struct Region {
    lo: usize,
    hi: usize,
    offset: usize,
    perms: [u8; 4],
    dev: u64,
    ino: u64,
    path: Vec<u8>,
}
impl Region {
    fn has(&self, addr: usize, size: usize) -> bool {
        (self.lo..self.hi).contains(&addr) && size <= self.hi - addr
    }
}
fn region(line: &[u8]) -> Option<Region> {
    let mut fields = line.splitn(6, |&b| b == b' ');
    let hex = |v: &[u8]| usize::from_str_radix(std::str::from_utf8(v).ok()?, 16).ok();
    let mut range = fields.next()?.split(|&b| b == b'-');
    let lo = hex(range.next()?)?;
    let hi = hex(range.next()?)?;
    let perms = fields.next()?.try_into().ok()?;
    let offset = hex(fields.next()?)?;
    let mut dev = fields.next()?.split(|&b| b == b':');
    let dev = gnu_dev_makedev(hex(dev.next()?)? as u32, hex(dev.next()?)? as u32);
    (lo < hi).then_some(Region {
        lo,
        hi,
        perms,
        offset,
        dev,
        ino: std::str::from_utf8(fields.next()?).ok()?.parse().ok()?,
        path: fields.next()?.trim_ascii_start().to_vec(),
    })
}
fn read_maps(pid: i32) -> Result<Vec<Region>> {
    let err = "cannot read child mappings";
    let data = fs::read(format!("/proc/{pid}/maps")).map_err(|_| err)?;
    data.strip_suffix(b"\n")
        .ok_or(err)?
        .split(|&b| b == b'\n')
        .map(|line| region(line).ok_or(err))
        .collect()
}

// Overlay mounts can disagree on device number. Require the canonical path then.
fn resolve(maps: &[Region], img: &Image, size: usize, perm: usize) -> Result<Option<usize>> {
    let same = |r: &Region| {
        r.ino == img.file.ino()
            && (r.dev == img.file.dev()
                || !r.path.is_empty() && r.path == img.path.as_os_str().as_bytes())
    };
    let Some(base) = maps
        .iter()
        .find(|r| r.offset == 0 && same(r) && r.lo >= img.base)
    else {
        return Ok(None);
    };
    let err = "injection address is outside its mapped extent";
    let bias = base.lo - img.base;
    let v = img.value;
    let addr = bias.checked_add(v).ok_or(err)?;
    let page = getpagesize() as usize;
    for &(start, file_end, end) in &img.loads {
        if !(start..end).contains(&v) || size > end - v {
            continue;
        }
        for r in maps {
            if r.has(addr, size)
                && r.perms[perm] != b'-'
                && (same(r)
                    || r.ino == 0
                        && v >= file_end
                        && r.lo / page >= (bias + file_end).div_ceil(page))
            {
                return Ok(Some(addr));
            }
        }
    }
    Err(err)
}

struct Bootstrap {
    pid: i32,
    libc: Image,
    injector: Injector,
    failed: AtomicBool,
    finished: AtomicBool,
}
static ACTIVE: AtomicPtr<Bootstrap> = AtomicPtr::new(null_mut());

// Keep the new TCB when the bootstrap restores the exec-stop FS=0.
// The Linux x86-64 ABI passes these four arguments in registers.
#[no_mangle]
unsafe extern "C" fn __wrap_ptrace(req: i32, pid: i32, addr: Handle, data: Handle) -> i64 {
    let active = ACTIVE.load(Acquire).as_ref();
    if let Some(job) = active.filter(|j| j.pid == pid && !data.is_null()) {
        let area = data.cast::<Iovec>();
        let state = match req {
            SETREGS => data,
            SETREGSET if addr as usize == 1 && (*area).1 >= size_of::<Regs>() => {
                (*area).0 as Handle
            }
            _ => null_mut(),
        };
        if let Some(r) = state.cast::<Regs>().as_mut().filter(|r| r[FS_BASE] == 0) {
            if let Some(now) = regs(pid).filter(|v| v[FS_BASE] != 0) {
                if let Err(e) = environment(job, 0) {
                    eprintln!("bpftime: bootstrap: {e}");
                    job.failed.store(true, Release);
                    *__errno_location() = 5; // EIO
                    return -1;
                }
                r[FS_BASE] = now[FS_BASE];
            }
        }
    }
    __real_ptrace(req, pid, addr, data)
}

fn environment(job: &Bootstrap, value: usize) -> Result<Vec<Region>> {
    let maps = read_maps(job.pid)?;
    if let Some(addr) = resolve(&maps, &job.libc, 8, 1)? {
        let src = Iovec(&raw const value as usize, 8);
        if unsafe { process_vm_writev(job.pid, &src, 1, &Iovec(addr, 8), 1, 0) } != 8 {
            return Err("cannot set injected libc environment");
        }
    } else if value != 0 {
        return Err("injected libc is absent");
    }
    Ok(maps)
}

unsafe fn start(job: &Bootstrap, path: &CStr, env: usize) -> Result<Vec<Region>> {
    unsafe extern "C" fn finished(_: Handle, _: u32, data: Handle) {
        (*data.cast::<Bootstrap>()).finished.store(true, Release);
    }
    let injector = &job.injector;
    let ptr = std::ptr::from_ref(job).cast_mut();
    let name = c"uninjected".as_ptr();
    _frida_g_signal_connect_data(injector.0, name, finished, ptr.cast(), null_mut(), 0);
    ACTIVE.store(ptr, Release);
    let result = call(injector, job.pid, c"bpftime_static_loader_bootstrap", path);
    while result.is_ok() && !job.failed.load(Acquire) && !job.finished.load(Acquire) {
        _frida_g_main_context_iteration(frida_get_main_context(), 1);
    }
    ACTIVE.store(null_mut(), Release);
    if let Err(e) = &result {
        eprintln!("bpftime: injection: {e}")
    }
    let ok = result.is_ok() && !job.failed.load(Acquire);
    check(ok, "static library bootstrap failed")?;
    environment(job, env)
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

fn restore(mut saved: Saved, pid: i32) {
    // Capture errno immediately on the first failure, but still attempt
    // every remaining restore step and detach (#1626).
    let mut failure = None;
    let mut record = |step: &str, ok: bool| {
        if !ok {
            failure.get_or_insert_with(|| format!("{step}: {}", io::Error::last_os_error()));
        }
    };
    for (word, step) in [
        (saved.code, "PTRACE_POKEDATA (code)"),
        (saved.stack, "PTRACE_POKEDATA (stack)"),
    ] {
        if let Some((addr, v)) = word {
            record(step, poke(pid, addr, v))
        }
    }
    if !saved.xstate.is_empty() {
        let ok = xstate(pid, &mut saved.xstate, true).is_some();
        record("PTRACE_SETREGSET (NT_X86_XSTATE)", ok);
    }
    if let Some(orig) = saved.orig {
        if !set_regs(pid, &orig) {
            record("PTRACE_SETREGS", false)
        } else if let Some(mut back) = regs(pid) {
            // The fixed EFLAGS bit may differ from the exec stop.
            back[EFLAGS] = (back[EFLAGS] & !2) | (orig[EFLAGS] & 2);
            if back != orig {
                failure.get_or_insert_with(|| "register readback mismatch".into());
            }
        } else {
            record("PTRACE_GETREGS", false)
        }
    }
    if unsafe { pt(17, pid, 0, saved.signal) } != 0 {
        failure.get_or_insert_with(|| format!("PTRACE_DETACH: {}", io::Error::last_os_error()));
    }
    if let Some(step) = failure {
        eprintln!("bpftime: could not restore static startup state: {step}")
    }
}

fn initialize(saved: &mut Saved, launch: &Launch, job: &Bootstrap) -> Result<()> {
    let pid = job.pid;
    let orig = regs(pid).ok_or("cannot save initial registers")?;
    saved.orig = Some(orig);
    let mut state = vec![0; 65536]; // NT_X86_XSTATE
    let len = xstate(pid, &mut state, false)
        .filter(|n| (512..state.len()).contains(n))
        .ok_or("cannot save complete initial extended registers")?;
    state.truncate(len);
    saved.xstate = state;
    let maps = read_maps(pid)?;
    let entry = orig[RIP];
    let target = resolve(&maps, &launch.program, 1, 2)?;
    let valid = entry != 0 && orig[FS_BASE] == 0 && target == Some(entry);
    check(valid, "unexpected static executable entry state")?;
    // Check argc, argv, envp and the scratch word below the red zone.
    let bad = "invalid initial stack or child state";
    let argc = launch.cmd.get_args().len() + 1;
    let words = argc + launch.envc + 3;
    let rsp = orig[RSP];
    let scratch = (rsp.checked_sub(144).ok_or(bad)? & !15) + 8;
    let valid = maps
        .iter()
        .any(|r| r.perms.starts_with(b"rw") && r.has(scratch, 8) && r.has(rsp, words * 8));
    check(valid && peek(pid, rsp) == Some(argc), bad)?;
    check(peek(pid, rsp + (words - 1) * 8) == Some(0), bad)?;
    let code = entry & !7;
    let text = peek(pid, code).ok_or(bad)?;
    let stack = peek(pid, scratch).ok_or(bad)?;
    let maps = unsafe { start(job, &launch.path, rsp + (argc + 2) * 8) }?;
    let bad = "invalid injected entry or thread state";
    let start = resolve(&maps, &launch.server, 1, 2)?
        .filter(|v| *v != 0)
        .ok_or(bad)?;
    let mut call = regs(pid).ok_or(bad)?;
    check(peek(pid, code) == Some(text) && call[FS_BASE] != 0, bad)?;
    // Return to an int3 at the original entry after the constructor.
    let mut trap = text.to_ne_bytes();
    trap[entry - code] = 0xcc;
    let patched = poke(pid, code, usize::from_ne_bytes(trap));
    check(patched, "cannot set startup return trap")?;
    saved.code = Some((code, text));
    let pushed = poke(pid, scratch, entry);
    check(pushed, "cannot set startup return address")?;
    saved.stack = Some((scratch, stack));
    call[RIP] = start;
    call[RSP] = scratch;
    call[10] = 0; // rax
    call[13..15].fill(0); // rsi and rdi
    call[15] = usize::MAX; // orig_rax
    let resumed = set_regs(pid, &call) && unsafe { pt(7, pid, 0, 0) } == 0;
    check(resumed, "cannot activate static loader")?;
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
    if unsafe { pt(0x4202, pid, 0, info.as_mut_ptr() as usize) } == 0 && info[2] <= 0 {
        saved.signal = sig as usize
    }
    check(sig == SIGTRAP && saved.signal == 0, bad)?;
    check(regs(pid).is_some_and(|r| r[RIP] == entry + 1), bad)
}

struct Launch {
    cmd: Command,
    envc: usize,
    program: Image,
    server: Image,
    path: CString,
}

fn execute(mut launch: Launch, libc: Image) -> Result<i32> {
    unsafe {
        launch.cmd.pre_exec(|| {
            pt(0, 0, 0, 0); // PTRACE_TRACEME
            Ok(())
        });
    }
    let mut child = match spawn(&mut launch.cmd) {
        Ok(c) => c,
        Err(e) => return Ok(spawn_error(&launch.cmd, e)),
    };
    let pid = child.id() as i32;
    let status = wait(pid)?;
    let Some(sig) = status.stopped_signal() else {
        return Ok(exit_code(status));
    };
    let job = Bootstrap {
        pid,
        libc,
        injector: Injector(unsafe { frida_injector_new_inprocess() }),
        failed: false.into(),
        finished: false.into(),
    };
    let mut saved = Saved::default();
    let stop = check(sig == SIGTRAP, "unexpected exec stop");
    if let Err(e) = stop.and_then(|_| initialize(&mut saved, &launch, &job)) {
        eprintln!("bpftime: static loader: {e}; resuming application")
    }
    if let Some(done) = saved.reaped {
        return Ok(exit_code(done));
    }
    if !saved.running {
        restore(saved, pid)
    }
    child
        .wait()
        .map(exit_code)
        .map_err(|_| "cannot wait for application")
}

fn executable(name: &OsStr) -> Option<PathBuf> {
    if name.as_bytes().contains(&b'/') {
        return Some(name.into());
    }
    let path = var_os("PATH").unwrap_or_else(|| "/bin:/usr/bin".into());
    env::split_paths(&path).map(|dir| dir.join(name)).find(|p| {
        CString::new(p.as_os_str().as_bytes()).is_ok_and(|s| unsafe { access(s.as_ptr(), 1) == 0 })
    })
}

pub fn run(
    cmd: &mut Command,
    server_path: &Path,
    vars: &mut Vec<(&'static str, OsString)>,
) -> Option<i32> {
    let program = load(&executable(cmd.get_program())?, None)?;
    let libraries = || {
        let mut dl = [std::ptr::null(); 4];
        let path = unsafe {
            (dladdr(getenv as Handle, &mut dl) != 0 && !dl[0].is_null()).then_some(())?;
            OsStr::from_bytes(CStr::from_ptr(dl[0]).to_bytes())
        };
        let server = load(server_path, Some(c"bpftime_syscall_server_main"))?;
        Some((server, load(Path::new(path), Some(c"__environ"))?))
    };
    let Some((server, libc)) = libraries() else {
        eprintln!("bpftime: static loader: using ordinary startup");
        return None;
    };
    let path = CString::new(server_path.as_os_str().as_bytes()).ok()?;
    // Omit LD_PRELOAD so unsetenv cannot compact envp before auxv.
    let mut entries = inherited();
    entries.retain(|e| !e.as_bytes().starts_with(b"LD_PRELOAD="));
    if var_os("BPFTIME_LOG_OUTPUT").is_none() {
        entries.push(c"BPFTIME_LOG_OUTPUT=".to_owned());
    }
    vars.push(("BPFTIME_GO_SECCOMP", "1".into()));
    let launch = Launch {
        envc: child_env(cmd, entries, vars),
        cmd: std::mem::replace(cmd, Command::new("")),
        program,
        server,
        path,
    };
    // The same thread must own the stopped child and its bootstrap.
    type Task = (Launch, Image, mpsc::Sender<Result<i32>>);
    unsafe extern "C" fn dispatch(data: Handle) -> i32 {
        let (launch, libc, tx) = *Box::from_raw(data.cast::<Task>());
        let result = execute(launch, libc);
        CHILD.store(0, Relaxed);
        let _ = tx.send(result);
        0
    }
    let (tx, rx) = mpsc::channel();
    let task: Box<Task> = Box::new((launch, libc, tx));
    unsafe {
        frida_init();
        let ctx = frida_get_main_context();
        _frida_g_main_context_invoke(ctx, dispatch, Box::into_raw(task).cast());
    }
    let result = rx.recv().unwrap_or(Err("startup callback failed"));
    unsafe { frida_deinit() }
    Some(result.unwrap_or_else(|e| {
        eprintln!("bpftime: static loader: {e}");
        1
    }))
}
