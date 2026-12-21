// SPDX-License-Identifier: MIT
use crate::wire::*;
use std::{
    fs,
    io::{self, Read},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}
fn alive(pid: i32) -> bool {
    pid > 0
        && (unsafe { kill(pid, 0) } == 0 || io::Error::last_os_error().raw_os_error() == Some(1))
}
fn text(path: impl AsRef<Path>) -> String {
    fs::read_to_string(path)
        .unwrap_or_default()
        .trim_end_matches(['\r', '\n'])
        .to_owned()
}
pub fn inspect(op: &str, r: &Value) -> Reply {
    if matches!(op, "fetch_elf" | "synth_elf") {
        let path = r.text("path", "")?;
        if path.is_empty() {
            return Err(INVALID);
        }
        let data = fetch(path).ok_or(2)?;
        return Ok((
            format!(r#"{{"ok":true,"canonical_path":{}}}"#, quote(path)),
            data,
        ));
    }
    let pid = r.num("pid", 0)?;
    if op == "proc_maps" {
        let m = maps(pid);
        if m.is_empty() {
            return Err(2);
        }
        return ok(&format!(r#","maps":{}"#, quote(&m)));
    }
    let alive = alive(pid);
    let (exe, comm, status) = if alive {
        process(pid)
    } else {
        Default::default()
    };
    ok(&format!(
        r#","alive":{alive},"exe":{},"comm":{},"status":{}"#,
        quote(&exe),
        quote(&comm),
        quote(&status)
    ))
}
fn fetch(path: &str) -> Option<Vec<u8>> {
    #[cfg(target_os = "macos")]
    if path.starts_with("/bpftime-dyld/") {
        return crate::macho::loaded(path);
    }
    let nonblock = if cfg!(target_os = "linux") { 0x800 } else { 4 };
    let mut f = fs::OpenOptions::new()
        .read(true)
        .custom_flags(nonblock)
        .open(path)
        .ok()?;
    let m = f.metadata().ok()?;
    if !m.is_file() || !(4..=MAX as u64).contains(&m.len()) {
        return None;
    }
    let mut bytes = vec![0; m.len() as usize];
    f.read_exact(&mut bytes).ok()?;
    #[cfg(target_os = "linux")]
    return bytes.starts_with(b"\x7fELF").then_some(bytes);
    #[cfg(target_os = "macos")]
    crate::macho::disk(&bytes)
}
#[cfg(target_os = "linux")]
fn process(pid: i32) -> (String, String, String) {
    let base = format!("/proc/{pid}");
    let exe = fs::read_link(format!("{base}/exe")).unwrap_or_default();
    let mut comm = text(format!("{base}/comm"));
    if comm.is_empty() {
        comm = exe
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    }
    (
        exe.to_string_lossy().into_owned(),
        comm,
        text(format!("{base}/status")),
    )
}
#[cfg(target_os = "linux")]
fn maps(pid: i32) -> String {
    text(format!("/proc/{pid}/maps"))
}
#[cfg(target_os = "linux")]
pub fn refresh(pid: i32) {
    use std::{
        io::Write,
        net::Shutdown,
        os::{
            linux::net::SocketAddrExt,
            unix::net::{SocketAddr, UnixStream},
        },
        time::Duration,
    };
    let Ok(addr) = SocketAddr::from_abstract_name(format!("bpftime-agent-{pid}")) else {
        return;
    };
    if let Ok(mut s) = UnixStream::connect_addr(&addr) {
        if s.set_read_timeout(Some(Duration::from_secs(2))).is_ok()
            && s.write_all(b"refresh ").is_ok()
        {
            let _ = s.shutdown(Shutdown::Write);
            let _ = s.read(&mut [0; 64]);
        }
    }
}
#[cfg(target_os = "linux")]
pub fn translate(module: &str, offset: u64) -> Result<(String, u64)> {
    Ok((module.into(), offset))
}
#[cfg(target_os = "macos")]
pub use crate::macho::translate;
#[cfg(target_os = "macos")]
pub fn refresh(_: i32) {}
#[cfg(target_os = "macos")]
fn process(pid: i32) -> (String, String, String) {
    extern "C" {
        fn proc_pidpath(pid: i32, p: *mut u8, n: u32) -> i32;
    }
    let mut path = [0; 4096];
    unsafe {
        proc_pidpath(pid, path.as_mut_ptr(), 4096);
    }
    let exe = std::ffi::CStr::from_bytes_until_nul(&path)
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let comm = Path::new(&exe)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    (exe, comm, String::new())
}
#[cfg(target_os = "macos")]
fn maps(pid: i32) -> String {
    use std::{env, path::PathBuf};
    let Some(dir) = env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
    else {
        return String::new();
    };
    text(dir.join(format!("bpftime/maps-{pid}.txt")))
        .lines()
        .map(|line| {
            let mut out = line.to_owned();
            if let Some(i) = line
                .find("/usr/lib/")
                .or_else(|| line.find("/System/Library/"))
            {
                out.insert_str(i, "/bpftime-dyld");
            }
            out
        })
        .collect::<Vec<_>>()
        .join("\n")
}
