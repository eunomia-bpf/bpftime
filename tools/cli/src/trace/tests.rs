// SPDX-License-Identifier: MIT
use super::*;

#[test]
fn ipc_failures() {
    let (stream, peer) = UnixStream::pair().unwrap();
    #[cfg(target_os = "linux")]
    {
        configure_socket(&stream).unwrap();
        let timeout = Some(std::time::Duration::from_secs(10));
        assert_eq!(stream.write_timeout().unwrap(), timeout);
        assert_eq!(stream.read_timeout().unwrap(), timeout);
    }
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
    assert_eq!(
        send_request(&stream, b"detach").unwrap_err().kind(),
        io::ErrorKind::BrokenPipe
    );
}
