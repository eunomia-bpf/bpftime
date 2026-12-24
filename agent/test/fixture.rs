// SPDX-License-Identifier: MIT
use super::*;
use std::{ffi::OsStr, ops::Deref, path::PathBuf, process::Command};

pub const PRELOAD: &str = env!("PRELOAD");
pub const DENY: &str = "BPFTIME_AGENT_DENY_PROCESS";
pub const ALLOW: &str = "BPFTIME_AGENT_ALLOW_PROCESS";
const IPC: &str = "BPFTIME_ENABLE_AGENT_IPC";

pub fn named_session(label: &str) -> impl Deref<Target = PathBuf> {
    let name = format!("bpftime-{label}-{}", process::id());
    env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
    DropGuard::new(PathBuf::from("/dev/shm").join(name), |_| unsafe {
        bpftime_destroy_global_shm();
        bpftime_remove_global_shm();
    })
}

pub fn session() -> impl Deref<Target = PathBuf> {
    let shm = named_session("preload");
    unsafe { bpftime_initialize_global_shm(0) };
    assert!(bpftime_global_shm_is_initialized());
    shm
}

pub fn preloaded(exe: &str, library: impl AsRef<OsStr>) -> Command {
    let mut cmd = Command::new(exe);
    cmd.env("LD_PRELOAD", library);
    for key in [DENY, ALLOW, "BPFTIME_USED", IPC] {
        cmd.env_remove(key);
    }
    cmd
}

#[cfg(feature = "uprobes")]
pub mod ipc {
    use super::*;
    use std::io::{self, BufRead, BufReader, Write};
    use std::net::Shutdown;
    use std::os::fd::OwnedFd;
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::{SocketAddr, UnixStream};
    use std::time::Duration;

    pub const HELPER: &str = env!("HELPER");
    pub const TARGET: &str = env!("TARGET_LIB");

    fn reader(stream: UnixStream, seconds: u64) -> BufReader<UnixStream> {
        let timeout = Duration::from_secs(seconds);
        stream.set_read_timeout(Some(timeout)).unwrap();
        BufReader::new(stream)
    }

    fn reply(socket: &mut BufReader<UnixStream>) -> String {
        let mut line = String::new();
        socket.read_line(&mut line).unwrap();
        line
    }

    pub struct Helper {
        process: process::Child,
        socket: BufReader<UnixStream>,
    }

    impl Helper {
        pub fn launch(ipc: Option<&str>) -> Self {
            let mut cmd = preloaded(HELPER, PRELOAD);
            cmd.envs(ipc.map(|enabled| (IPC, enabled)));
            Self::start(cmd, TARGET)
        }

        pub fn start(mut cmd: Command, path: impl AsRef<OsStr>) -> Self {
            // Keep the child's input open across the original parent's exit.
            let (local, remote) = UnixStream::pair().unwrap();
            let remote = OwnedFd::from(remote);
            cmd.stdin(remote.try_clone().unwrap()).stdout(remote);
            let process = cmd.arg(path).spawn().unwrap();
            let socket = reader(local, 10);
            let mut child = Self { process, socket };
            assert_eq!(reply(&mut child.socket), "ready\n");
            child
        }

        pub fn command(&mut self, byte: u8) -> String {
            self.socket.get_mut().write_all(&[byte]).unwrap();
            reply(&mut self.socket)
        }

        pub fn step(&mut self, command: u8) {
            assert_eq!(self.command(command), "done\n");
        }

        pub fn wait(&mut self) {
            let status = self.process.wait().unwrap();
            assert!(status.success(), "{status}");
        }

        pub fn finish(mut self) {
            assert!(self.command(b'q').is_empty());
            self.wait();
        }

        pub fn connect(&self) -> io::Result<UnixStream> {
            let name = format!("bpftime-agent-{}", self.process.id());
            UnixStream::connect_addr(&SocketAddr::from_abstract_name(name)?)
        }

        pub fn request(&self, command: &[u8]) {
            let mut stream = self.connect().unwrap();
            stream.write_all(command).unwrap();
            stream.shutdown(Shutdown::Write).unwrap();
            assert_eq!(reply(&mut reader(stream, 2)), "ok\n");
        }
    }

    impl Drop for Helper {
        fn drop(&mut self) {
            let _ = self.process.kill();
            let _ = self.process.wait();
        }
    }
}
