// SPDX-License-Identifier: MIT
mod host;
#[cfg(any(target_os = "macos", test))]
mod macho;
mod platform;
mod wire;
use bpftime_runtime_rs as rt;
use std::{
    env,
    fs::{DirBuilder, File, OpenOptions},
    io::{self, Read, Write},
    net::{IpAddr, Shutdown, TcpListener, TcpStream},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn stop(_: i32) {
    STOP.store(true, Ordering::Relaxed)
}
extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn geteuid() -> u32;
}
fn validate(s: &str) -> io::Result<String> {
    if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(s.into())
    } else {
        Err(io::Error::other("expected 64 hex digits"))
    }
}
fn token(path: Option<PathBuf>) -> io::Result<String> {
    if let Some(v) = env::var_os("BPFTIME_REMOTE_TOKEN") {
        return validate(&v.to_string_lossy());
    }
    let path = match path {
        Some(p) => p,
        None => PathBuf::from(env::var_os("HOME").ok_or(io::ErrorKind::NotFound)?)
            .join(".bpftime/remote.token"),
    };
    #[cfg(target_os = "linux")]
    let flags = 0x20000 | 0x800; // O_NOFOLLOW | O_NONBLOCK
    #[cfg(target_os = "macos")]
    let flags = 0x100 | 4;
    let existing = || {
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(flags)
            .open(&path)?;
        let m = f.metadata()?;
        if !m.is_file() || m.uid() != unsafe { geteuid() } || m.mode() & 0o077 != 0 || m.len() > 66
        {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let mut v = String::new();
        f.take(67).read_to_string(&mut v)?;
        validate(v.trim_end_matches(['\r', '\n']))
    };
    match existing() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        other => return other,
    }
    if let Some(parent) = path.parent() {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)?;
    }
    let mut bytes = [0; 32];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    let secret: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path.as_path())
    {
        Ok(mut f) => {
            f.write_all(secret.as_bytes())?;
            Ok(secret)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => existing(),
        Err(e) => Err(e),
    }
}
fn authenticate(secret: &str, r: &wire::Value) -> bool {
    if !matches!(r.text("op", ""), Ok("hello" | "subscribe_events")) {
        return false;
    }
    let Ok(candidate) = r.text("token", "") else {
        return false;
    };
    candidate.len() == secret.len()
        && candidate
            .bytes()
            .zip(secret.bytes())
            .fold(0, |d, (a, b)| d | std::hint::black_box(a ^ b))
            == 0
}
fn serve(mut s: TcpStream, secret: &str, name: &str) -> io::Result<()> {
    s.set_nodelay(true)?;
    let mut session = host::Session::default();
    let mut deadline = Some(Instant::now() + Duration::from_secs(5));
    while !STOP.load(Ordering::Relaxed) {
        let (json, mut blob) = wire::recv(&mut s, deadline)?;
        let req = wire::parse(&json);
        if deadline.take().is_some() {
            if !req.as_ref().is_ok_and(|r| authenticate(secret, r)) {
                return wire::send(&mut s, r#"{"ok":false,"error":"unauthorized"}"#, &[]);
            }
            s.set_read_timeout(None)?;
        }
        let Ok(r) = req else { break };
        let Ok(op) = r.text("op", "") else { break };
        if r.text("token", "").is_err() || r.num::<i32>("pid", -1).is_err() {
            break;
        }
        let response = match op {
            "hello" => wire::ok(&format!(
                r#","os":"{}","arch":"{}","num_cpus":{},"host_pid":{},"shm_name":{}"#,
                if cfg!(target_os = "macos") {
                    "darwin"
                } else {
                    "linux"
                },
                if cfg!(target_arch = "aarch64") {
                    "arm64"
                } else {
                    env::consts::ARCH
                },
                rt::bpftime_possible_cpus(),
                std::process::id(),
                wire::quote(name)
            )),
            "subscribe_events" => return host::stream(&mut s),
            "proc_check" | "proc_maps" | "fetch_elf" | "synth_elf" => platform::inspect(op, &r),
            _ => session.dispatch(op, &r, &mut blob),
        };
        match response {
            Ok((json, data)) => wire::send(&mut s, &json, &data)?,
            Err(code) => {
                let msg = match op {
                    "fetch_elf" | "synth_elf" => "cannot read module",
                    _ => "request failed",
                };
                wire::send(
                    &mut s,
                    &format!(r#"{{"ok":false,"err":{code},"msg":"{msg}"}}"#),
                    &[],
                )?;
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut ip: IpAddr = "127.0.0.1".parse()?;
    let mut port = 49512u16;
    let mut path = None;
    let mut allow_any = false;
    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or("missing option value");
        match a.as_str() {
            "-p" | "--port" => port = value()?.parse()?,
            "--bind" => ip = value()?.parse()?,
            "--allow-any" => allow_any = true,
            "--token-file" => path = Some(value()?.into()),
            _ => return Err("unknown option".into()),
        }
    }
    if let Ok(s) = env::var("BPFTIME_REMOTE_PORT") {
        port = s.parse()?
    }
    if !ip.is_loopback() && !allow_any {
        return Err("non-loopback bind requires --allow-any and a protected transport".into());
    }
    if !ip.is_loopback() {
        eprintln!("Warning: plaintext protocol. Use an encrypted private transport.")
    }
    let secret = token(path)?;
    let listener = TcpListener::bind((ip, port))?;
    listener.set_nonblocking(true)?;
    let name = env::var("BPFTIME_GLOBAL_SHM_NAME")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("bpftime_remote_{}", std::process::id()));
    if name.len() >= 256 {
        return Err("shared memory name too long".into());
    }
    env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
    unsafe {
        for sig in [2, 15] {
            if signal(sig, stop) == usize::MAX {
                return Err(io::Error::last_os_error().into());
            }
        }
        rt::bpftime_initialize_global_shm(4); // SHM_CREATE_ONLY
        if !rt::bpftime_global_shm_is_initialized() {
            return Err("cannot create shared memory".into());
        }
    }
    println!("{}", listener.local_addr()?);
    let result = thread::scope(|scope| {
        let mut peers: Vec<(TcpStream, thread::ScopedJoinHandle<'_, ()>)> = vec![];
        let result = loop {
            if STOP.load(Ordering::Relaxed) {
                break Ok(());
            }
            while let Some(i) = peers.iter().position(|(_, job)| job.is_finished()) {
                let _ = peers.swap_remove(i).1.join();
            }
            match listener.accept() {
                Ok((s, _)) => {
                    if peers.len() >= 64 {
                        continue;
                    }
                    let Ok(control) = s.try_clone() else { continue };
                    if let Ok(job) = thread::Builder::new().spawn_scoped(scope, || {
                        let _ = serve(s, &secret, &name);
                    }) {
                        peers.push((control, job));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => break Err(e),
            }
        };
        STOP.store(true, Ordering::Relaxed);
        for (s, _) in &peers {
            let _ = s.shutdown(Shutdown::Both);
        }
        for (_, job) in peers {
            let _ = job.join();
        }
        result
    });
    unsafe {
        rt::bpftime_destroy_global_shm();
        rt::bpftime_remove_global_shm();
    }
    Ok(result?)
}
