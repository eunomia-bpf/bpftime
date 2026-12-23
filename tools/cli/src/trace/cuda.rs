// SPDX-License-Identifier: MIT
use super::*;
use bpftime_host::cuobjdump;

#[allow(unsafe_code)]
unsafe extern "C" {
    fn mkdtemp(template: *mut c_char) -> *mut c_char;
    fn umask(mode: u32) -> u32;
}

pub fn prepare(pid: i32, ids: Option<(u32, u32)>, data: &str) -> (String, Option<Directory>) {
    let dir = extract(pid, ids);
    let data = match &dir {
        Some(dir) => format!("{data};cuda_late_ptx_dir={}", dir.0.display()),
        None => format!("{data};cuda_disable_cuobjdump=1"),
    };
    (data, dir)
}

pub struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[allow(unsafe_code)]
fn extract(pid: i32, ids: Option<(u32, u32)>) -> Option<Directory> {
    let exe = fs::read_link(format!("/proc/{pid}/exe")).ok()?;
    let argv = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    let candidates = argv
        .split(|&c| c == 0)
        .map(|s| Path::new(OsStr::from_bytes(s)))
        .filter(|p| !p.as_os_str().as_bytes().starts_with(b"-") && *p != exe && p.is_file());
    let mut template = *b"/tmp/bpftime-late-ptx.XXXXXX\0";
    std::ptr::NonNull::new(unsafe { mkdtemp(template.as_mut_ptr().cast()) })?;
    let dir = Directory(OsStr::from_bytes(&template[..template.len() - 1]).into());
    if let Some((uid, gid)) = ids {
        std::os::unix::fs::chown(&dir.0, Some(uid), Some(gid)).ok()?;
    }
    let get = |key: &str| var_os(key).filter(|s| !s.is_empty());
    let dump = cuobjdump::extractor(get, Path::exists);
    let files = || cuobjdump::files(&dir.0).filter(|e| e.file_name() != ".ptx");
    for path in std::iter::once(exe.as_path()).chain(candidates) {
        for f in files() {
            let _ = fs::remove_file(f.path());
        }
        let mut cmd = Command::new(&dump);
        cmd.args(["--extract-ptx", "all"]).arg(path);
        cmd.current_dir(&dir.0).env("LD_PRELOAD", "");
        unsafe {
            cmd.pre_exec(|| {
                umask(0o077);
                Ok(())
            });
        }
        if cmd.status().is_ok_and(|s| s.success()) {
            let count = files().count();
            if count > 0 {
                let name = dir.0.display();
                log!("info", "trace: extracted {count} PTX file(s) to {name}");
                return Some(dir);
            }
        }
    }
    None
}
