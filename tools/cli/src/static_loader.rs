// SPDX-License-Identifier: MIT
//! Linux x86-64 startup for the launcher's own static child (no PT_INTERP).
use super::{bootstrap_bytes, on_main_thread};
use crate::{exit_code, inherited, merge_env, spawn, spawn_error, Vars, CHILD};
use bpftime_runtime::{elf, return_if};
use bpftimetool::ffi::{frida_inject, peek, pt, spawn_setup, wait_status, ACTIVE_PID};
use std::os::unix::{ffi::OsStrExt, fs::*, process::ExitStatusExt};
use std::{env, ffi::CString, fs, io::Read, path::*, process::*, sync::atomic::Ordering};

fn warn(msg: &str) {
    eprintln!("bpftime: static loader: {msg}");
}
fn unexpected(pid: i32) -> Option<ExitStatus> {
    warn("unexpected exec stop; resuming application");
    _ = pt(pid, 17, 0, 0);
    None
}

fn xstate(pid: i32, buf: &mut [u8], set: bool) -> Option<usize> {
    let (op, mut iov) = (0x4204 + i32::from(set), std::io::IoSliceMut::new(buf));
    pt(pid, op, 0x202, &raw mut iov as usize).then_some(iov.len())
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
    opt.read(true).custom_flags(0o4400);
    let reg = |p: &Path| {
        opt.open(p)
            .ok()
            .filter(|f| f.metadata().is_ok_and(|m| m.is_file()))
    };
    let prog = cmd.get_program();
    let path = if prog.as_bytes().contains(&b'/') {
        PathBuf::from(prog)
    } else {
        let sp = env::var_os("PATH").unwrap_or_else(|| "/bin:/usr/bin".into());
        env::split_paths(&sp)
            .map(|d| d.join(prog))
            .find(|c| fs::metadata(c).is_ok_and(|m| m.is_file() && m.mode() & 0o111 != 0))?
    };
    let (file, mut hdr) = (reg(&path)?, [0; 64]);
    file.read_exact_at(&mut hdr, 0).ok()?;
    let (_, phoff, phnum) = elf::executable(&hdr)?;
    let mut phs = vec![[0; size_of::<elf::Phdr>()]; phnum];
    file.read_exact_at(phs.as_flattened_mut(), phoff).ok()?;
    return_if!(phs.iter().map(elf::program).any(|ph| ph.kind == 3), None); // PT_INTERP
    let mut raw = Vec::new();
    let ok = reg(server).is_some_and(|mut f| f.read_to_end(&mut raw).is_ok())
        && raw.starts_with(elf::MAGIC)
        && !elf::wrong_arch(&raw)
        && elf::lookup(&raw, b"bpftime_syscall_server_main\0", true).is_some();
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
    if !pt(pid, 12, 0, orig.as_mut_ptr() as usize) {
        return Ok(unexpected(pid));
    }
    let mut xs = vec![0u8; 65536];
    let xn = xstate(pid, &mut xs, false).unwrap_or(0);
    xs.truncate(if (512..65536).contains(&xn) { xn } else { 0 });
    let (entry, code) = (orig[16], orig[16] & !7);
    let sp = orig[19].checked_sub(144).map(|s| (s & !15) + 8);
    let both = |s| Some((s, peek(pid, 2, code)?, peek(pid, 2, s)?));
    if let Some((slot, oc, os)) = sp.and_then(both) {
        let pre = format!("@{}:{slot}:", orig[19].saturating_add((argc + 2) * 8));
        let req = CString::new([pre.as_bytes(), server.as_bytes()].concat()).unwrap();
        _ = pt(pid, 5, slot, 0);
        ACTIVE_PID.store(pid, Ordering::Release);
        let r = frida_inject(pid, bootstrap_bytes(), &req, true);
        ACTIVE_PID.store(0, Ordering::Release);
        r.err().inspect(|e| eprintln!("bpftime: injection: {e}"));
        let (mut call, start) = ([0usize; 27], peek(pid, 2, slot).unwrap_or(0));
        if start != 0 && pt(pid, 12, 0, call.as_mut_ptr() as usize) && call[21] != 0 {
            let mut trap = oc.to_ne_bytes();
            trap[entry - code] = 0xcc;
            (call[16], call[19], call[10], call[15]) = (start, slot, 0, usize::MAX);
            call[13..15].fill(0);
            let armed = pt(pid, 5, code, usize::from_ne_bytes(trap)) && pt(pid, 5, slot, entry);
            if armed && pt(pid, 13, 0, call.as_ptr() as usize) && pt(pid, 7, 0, 0) {
                let stop = wait_child(pid)?;
                let Some(sig) = stop.stopped_signal() else {
                    return Ok(Some(stop));
                };
                let (mut info, mut after) = ([0i32; 32], [0usize; 27]);
                if pt(pid, 0x4202, 0, info.as_mut_ptr() as usize) && info[2] <= 0 {
                    fwd = sig as usize;
                }
                let ap = after.as_mut_ptr() as usize;
                if sig != 5 || fwd != 0 || !pt(pid, 12, 0, ap) || after[16] != entry + 1 {
                    warn("static loader entry did not return normally");
                }
            }
            _ = pt(pid, 5, code, oc);
        }
        _ = pt(pid, 5, slot, os);
    }
    (!xs.is_empty()).then(|| xstate(pid, &mut xs, true));
    // Restore initial exec-stop registers (including FS_BASE=0) and XSTATE before resuming.
    _ = pt(pid, 13, 0, orig.as_ptr() as usize);
    _ = pt(pid, 17, 0, fwd); // PTRACE_DETACH
    Ok(None)
}

pub(crate) fn run(mut cmd: Command, keep: bool, server: CString, mut vars: Vars) -> i32 {
    // Omit LD_PRELOAD so unsetenv cannot compact envp before auxv.
    let mut entries = inherited();
    entries.retain(|e| !e.as_bytes().starts_with(b"LD_PRELOAD="));
    if env::var_os("BPFTIME_LOG_OUTPUT").is_none() {
        entries.push(c"BPFTIME_LOG_OUTPUT=".to_owned());
    }
    vars.push(("BPFTIME_GO_SECCOMP", "1".into()));
    spawn_setup(&mut cmd, merge_env(entries, &vars), keep, 2);
    // The same GLib main thread must own the stopped child and its in-process bootstrap.
    let work = move || -> Result<i32, &'static str> {
        let Ok((mut child, _g)) = spawn(&mut cmd) else {
            return Ok(spawn_error(&cmd, std::io::Error::last_os_error()));
        };
        let (argc, pid) = (cmd.get_args().len() + 1, child.id() as i32);
        let st = wait_child(pid)?;
        let Some(sig) = st.stopped_signal() else {
            return Ok(exit_code(st));
        };
        let ex = match sig {
            5 => activate(pid, argc, &server)?,
            _ => unexpected(pid),
        };
        let wait = || child.wait().map_err(|_| "cannot wait for application");
        Ok(exit_code(ex.map_or_else(wait, Ok)?))
    };
    on_main_thread(work).unwrap_or_else(|e| {
        warn(e);
        1
    })
}
