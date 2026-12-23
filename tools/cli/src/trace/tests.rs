// SPDX-License-Identifier: MIT
use super::*;

#[test]
fn ipc_failures() {
    #[cfg(target_os = "linux")]
    {
        let socket = ipc_socket().unwrap();
        let timeout = Some(std::time::Duration::from_secs(10));
        assert_eq!(socket.write_timeout().unwrap(), timeout);
        assert_eq!(socket.read_timeout().unwrap(), timeout);
    }
    let (stream, peer) = UnixStream::pair().unwrap();
    // Configure SO_NOSIGPIPE while the peer is still connected.
    #[cfg(target_os = "macos")]
    #[allow(unsafe_code)]
    unsafe {
        extern "C" {
            fn setsockopt(fd: i32, level: i32, opt: i32, val: &i32, len: u32) -> i32;
        }
        assert_eq!(setsockopt(stream.as_raw_fd(), 0xffff, 0x1022, &1, 4), 0);
    }
    drop(peer);
    let err = send_request(&stream, b"detach").unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
}
