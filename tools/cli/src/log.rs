// SPDX-License-Identifier: MIT
use super::*;
use std::os::unix::fs::DirBuilderExt;
use std::sync::Mutex;

struct Output {
    path: PathBuf,
    file: fs::File,
}

fn open(path: &Path) -> Option<fs::File> {
    #[cfg(target_os = "linux")]
    const FLAGS: i32 = 0o4000 | 0o400000;
    #[cfg(target_os = "macos")]
    const FLAGS: i32 = 0x4 | 0x100;
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o755)
        .create(path.parent()?)
        .ok()?;
    let file = fs::File::options()
        .append(true)
        .create(true)
        .custom_flags(FLAGS)
        .open(path)
        .ok()?;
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

pub fn setup() -> Option<()> {
    let path = var_os("BPFTIME_LOG_OUTPUT")?;
    let path = match path.as_bytes() {
        b"" | b"console" => return None,
        [b'~', b'/', ..] => {
            let mut home = var_os("HOME").filter(|v| !v.is_empty())?;
            home.push(OsStr::from_bytes(&path.as_bytes()[1..]));
            home
        }
        [b'~', ..] => return None,
        _ => path,
    };
    (path.len() <= 4093).then_some(())?;
    let path = PathBuf::from(path);
    *FILE.lock().ok()? = Some(Output {
        file: open(&path)?,
        path,
    });
    Some(())
}

fn enabled(spec: impl AsRef<OsStr>, logger: &str, level: &str) -> bool {
    let mut global = "";
    let mut local = None;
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
    let spec = var_os("SPDLOG_LEVEL").unwrap_or_default();
    if var_os("BPFTIME_LOG_OUTPUT").is_some_and(|d| d == "console") {
        if enabled(&spec, "stderr", level) {
            let _ = writeln!(io::stderr(), "[{level}] {msg}");
        }
    } else if enabled(&spec, "bpftime_logger", level) {
        let mut slot = FILE.lock().unwrap_or_else(|e| e.into_inner());
        slot.take_if(|out| write(out, &format!("[{level}] {msg}\n")).is_none());
    }
}

#[cfg(test)]
mod tests;
