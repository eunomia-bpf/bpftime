// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use super::*;
use std::os::unix::fs::DirBuilderExt;
use std::sync::{Mutex, OnceLock};

struct Output {
    path: PathBuf,
    file: fs::File,
}

fn open(path: &Path) -> Option<fs::File> {
    #[cfg(target_os = "linux")]
    const FLAGS: i32 = 0o4000 | 0o400000;
    #[cfg(target_os = "macos")]
    const FLAGS: i32 = 0x4 | 0x100;
    let parent = path.parent()?;
    let mut dirs = fs::DirBuilder::new();
    dirs.recursive(true).mode(0o755).create(parent).ok()?;
    let mut opts = fs::File::options();
    opts.append(true).create(true).custom_flags(FLAGS);
    let file = opts.open(path).ok()?;
    file.try_lock().ok()?;
    let meta = file.metadata().ok()?;
    let current = path.symlink_metadata().ok()?;
    (meta.is_file() && meta.ino() == current.ino() && meta.dev() == current.dev()).then_some(file)
}

fn write(out: &mut Output, line: &str) -> Option<()> {
    let Output { file, path } = out;
    let limit = (5u64 << 20).checked_sub(line.len() as u64)?;
    if file.metadata().ok()?.len() > limit {
        let first = path.with_added_extension("1");
        match fs::rename(&first, path.with_added_extension("2")) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return None,
            _ => (),
        }
        fs::rename(&*path, first).ok()?;
        *file = open(path)?;
        (file.metadata().ok()?.len() <= limit).then_some(())?;
    }
    file.write_all(line.as_bytes()).ok()
}

static FILE: Mutex<Option<Output>> = Mutex::new(None);
static LEVEL: OnceLock<OsString> = OnceLock::new();

fn destination(path: Option<OsString>, default: &str) -> OsString {
    path.filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.into())
}

fn output() -> OsString {
    destination(
        var_os("BPFTIME_LOG_OUTPUT"),
        option_env!("DEFAULT_LOGGER_OUTPUT_PATH").unwrap_or_default(),
    )
}

pub fn setup(vars: &[(&str, OsString)]) -> Option<()> {
    // Use the same override as the child without changing the process environment.
    let spec = vars
        .iter()
        .find_map(|(key, value)| (*key == "SPDLOG_LEVEL").then(|| value.clone()))
        .or_else(|| var_os("SPDLOG_LEVEL"))
        .filter(|v| !v.is_empty())
        .or_else(|| var_os("BPFTIME_LOG_LEVEL"))
        .unwrap_or_default();
    let _ = LEVEL.set(spec);
    let path = output();
    let path = match path.as_bytes() {
        b"" | b"console" => return None,
        [b'~', rest @ ..] if rest.starts_with(b"/") => {
            let mut home = var_os("HOME").filter(|v| !v.is_empty())?;
            home.push(OsStr::from_bytes(rest));
            home
        }
        [b'~', ..] => return None,
        _ => path,
    };
    (path.len() <= 4093).then_some(())?;
    let path = PathBuf::from(path);
    let file = open(&path)?;
    *FILE.lock().ok()? = Some(Output { file, path });
    Some(())
}

fn enabled(spec: impl AsRef<OsStr>, logger: &str, level: &str) -> bool {
    let (mut global, mut local) = ("", None);
    let spec = spec.as_ref().to_string_lossy();
    for item in spec.split(',') {
        match item.split_once('=') {
            Some((name, value)) if name.trim().eq_ignore_ascii_case(logger) => local = Some(value),
            None => global = item,
            _ => {}
        }
    }
    match local.unwrap_or(global).trim().to_ascii_lowercase().as_str() {
        "off" | "critical" => false,
        "error" | "err" => level == "error",
        "warn" | "warning" => level != "info",
        _ => true,
    }
}

macro_rules! log {
    ($level:literal, $($arg:tt)*) => {
        crate::log::emit($level, format_args!($($arg)*))
    };
}
pub fn emit(level: &str, msg: impl std::fmt::Display) {
    let spec = LEVEL.get().map(OsString::as_os_str).unwrap_or_default();
    let line = format_args!("[{level}] {msg}\n");
    if output() == "console" {
        if enabled(spec, "stderr", level) {
            let _ = io::stderr().write_fmt(line);
        }
    } else if enabled(spec, "bpftime_logger", level) {
        let mut slot = FILE.lock().unwrap_or_else(|e| e.into_inner());
        slot.take_if(|out| write(out, &line.to_string()).is_none());
    }
}

#[cfg(test)]
mod tests;
