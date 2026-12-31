// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Linux x86-64 startup for the launcher's own static child (no PT_INTERP).
use super::*;
use bpftime_runtime::elf;
use bpftime_runtime::sys::abi::{O_NOCTTY, O_NONBLOCK, SIGTRAP};
use bpftimetool::ffi::*;
use std::{io::Read, result::Result, sync::atomic::Ordering};

fn warn(msg: &str) {
    eprintln!("bpftime: static loader: {msg}");
}
fn unexpected(pid: i32) -> Option<ExitStatus> {
    warn("unexpected exec stop; resuming application");
    _ = pt(pid, 17, 0, 0);
    None
}

fn wait_child(pid: i32) -> Result<ExitStatus, &'static str> {
    let st = ExitStatus::from_raw(wait_status(pid).ok_or("cannot wait for child")?);
    if st.stopped_signal().is_none() {
        CHILD.store(0, Ordering::Relaxed);
    }
    Ok(st)
}

// Detect a static x86-64 executable (no PT_INTERP) paired with a valid syscall-server image.
pub(crate) fn images(cmd: &Command, server: &Path) -> Option<CString> {
    // O_NONBLOCK | O_NOCTTY: never stall on FIFOs or device nodes.
    let mut opt = fs::File::options();
    opt.read(true).custom_flags(O_NONBLOCK | O_NOCTTY);
    let reg = |it: &Path| {
        opt.open(it)
            .ok()
            .filter(|fh| fh.metadata().is_ok_and(|md| md.is_file()))
    };
    let prog = cmd.get_program();
    let path = if prog.as_bytes().contains(&b'/') {
        PathBuf::from(prog)
    } else {
        let sp = env::var_os("PATH").unwrap_or_else(|| "/bin:/usr/bin".into());
        env::split_paths(&sp)
            .map(|dir| dir.join(prog))
            .find(|it| fs::metadata(it).is_ok_and(|md| md.is_file() && md.mode() & 0o111 != 0))?
    };
    let (file, mut hdr) = (reg(&path)?, [0; 64]);
    file.read_exact_at(&mut hdr, 0).ok()?;
    let (_, phoff, phnum) = elf::executable(&hdr)?;
    let mut phs = vec![[0; size_of::<elf::Phdr>()]; phnum];
    file.read_exact_at(phs.as_flattened_mut(), phoff).ok()?;
    return_if!(phs.iter().map(elf::program).any(|ph| ph.kind == 3), None); // PT_INTERP
    let mut img = Vec::new();
    let ok = reg(server).is_some_and(|mut fh| fh.read_to_end(&mut img).is_ok())
        && !elf::wrong_arch(&img)
        && elf::lookup(&img, b"bpftime_syscall_server_main\0", true).is_some();
    if !ok {
        warn("using ordinary startup");
        return None;
    }
    CString::new(server.as_os_str().as_bytes()).ok()
}

// Bootstrap the server into the stopped child and invoke its entry under ptrace so any
// fault is caught in the parent without installing signal handlers in the child.
fn activate(pid: i32, argc: usize, server: &CString) -> Result<Option<ExitStatus>, &'static str> {
    let (mut orig, mut fwd) = ([0usize; 27], 0usize);
    return_if!(!pt_regs(pid, false, &mut orig), Ok(unexpected(pid)));
    let mut xs = vec![0u8; 65536];
    let xn = pt_xstate(pid, &mut xs, false).unwrap_or(0);
    xs.truncate(if (512..65536).contains(&xn) { xn } else { 0 });
    let (entry, code) = (orig[16], orig[16] & !7);
    let sp = orig[19].checked_sub(144).map(|at| (at & !15) + 8);
    let both = |at| Some((at, peek(pid, 2, code)?, peek(pid, 2, at)?));
    if let Some((slot, oc, os)) = sp.and_then(both) {
        let pre = format!("@{}:{slot}:", orig[19].saturating_add((argc + 2) * 8));
        let req = CString::new([pre.as_bytes(), server.as_bytes()].concat())
            .map_err(|_| "static loader request contains NUL")?;
        _ = pt(pid, 5, slot, 0);
        ACTIVE_PID.store(pid, Ordering::Release);
        let res = frida_inject(pid, bootstrap_bytes(), &req, true);
        ACTIVE_PID.store(0, Ordering::Release);
        _ = res.inspect_err(|err| eprintln!("bpftime: injection: {err}"));
        let (mut call, start) = ([0usize; 27], peek(pid, 2, slot).unwrap_or(0));
        if start != 0 && pt_regs(pid, false, &mut call) && call[21] != 0 {
            let mut trap = oc.to_ne_bytes();
            trap[entry - code] = 0xcc;
            for (reg, val) in [(16, start), (19, slot), (10, 0), (15, usize::MAX)] {
                call[reg] = val;
            }
            call[13..15].fill(0);
            let armed = pt(pid, 5, code, usize::from_ne_bytes(trap)) && pt(pid, 5, slot, entry);
            if armed && pt_regs(pid, true, &mut call) && pt(pid, 7, 0, 0) {
                let stop = wait_child(pid)?;
                let Some(sig) = stop.stopped_signal() else {
                    return Ok(Some(stop));
                };
                let (mut info, mut after) = ([0i32; 32], [0usize; 27]);
                if pt_siginfo(pid, &mut info) && info[2] <= 0 {
                    fwd = sig as usize;
                }
                let ok = sig == SIGTRAP && fwd == 0 && pt_regs(pid, false, &mut after);
                if !ok || after[16] != entry + 1 {
                    warn("static loader entry did not return normally");
                }
            }
            _ = pt(pid, 5, code, oc);
        }
        _ = pt(pid, 5, slot, os);
    }
    if !xs.is_empty() {
        let _ = pt_xstate(pid, &mut xs, true);
    }
    // Restore initial exec-stop registers (including FS_BASE=0) and XSTATE before resuming.
    _ = pt_regs(pid, true, &mut orig);
    _ = pt(pid, 17, 0, fwd); // PTRACE_DETACH
    Ok(None)
}

pub(crate) fn run(mut cmd: Command, keep: bool, server: CString, mut vars: Vars) -> i32 {
    // Omit LD_PRELOAD so unsetenv cannot compact envp before auxv.
    let mut entries = inherited();
    entries.retain(|it| !it.as_bytes().starts_with(b"LD_PRELOAD="));
    if env::var_os("BPFTIME_LOG_OUTPUT").is_none() {
        entries.push(c"BPFTIME_LOG_OUTPUT=".to_owned());
    }
    vars.push(("BPFTIME_GO_SECCOMP", "1".into()));
    spawn_setup(&mut cmd, merge_env(entries, &vars), keep, 2);
    // The same GLib main thread must own the stopped child and its in-process bootstrap.
    let work = move || -> Result<i32, &'static str> {
        let Ok(mut child) = spawn(&mut cmd) else {
            return Ok(spawn_error(&cmd, std::io::Error::last_os_error()));
        };
        let (argc, pid) = (cmd.get_args().len() + 1, child.id() as i32);
        let st = wait_child(pid)?;
        let Some(sig) = st.stopped_signal() else {
            return Ok(exit_code(st));
        };
        let ex = if sig == 5 {
            activate(pid, argc, &server)?
        } else {
            unexpected(pid)
        };
        let wait = || child.wait().map_err(|_| "cannot wait for application");
        Ok(exit_code(ex.map_or_else(wait, Ok)?))
    };
    frida_on_main(work)
        .and_then(|res| res)
        .unwrap_or_else(|err| {
            warn(err);
            1
        })
}
