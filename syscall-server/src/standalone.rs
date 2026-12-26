// SPDX-License-Identifier: MIT
use bpftime_runtime::*;
use core::ffi::CStr;
use core::{ffi::c_void, ptr::null_mut};
#[cfg_attr(all(test, not(feature = "context")), allow(dead_code))]
mod local_epoll;
#[cfg_attr(test, allow(dead_code, unused_imports))]
#[cfg_attr(target_os = "macos", allow(dead_code))]
#[macro_use]
mod sys;
use sys::*;
#[cfg_attr(test, allow(dead_code, reason = "preload-only test helpers"))]
mod log_output;
pub use log_output::{bpftime_setup_cli_logging, message};
pub type LogFile = log_output::Output<0>;

type Ptr = *mut c_void;
const EBADF: i32 = 9;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;

#[cfg(target_os = "linux")]
fn native<T: From<i32> + PartialEq>(rc: T) -> T {
    return_if!(rc == (-1).into(), (-host_errno().max(1)).into());
    rc
}

#[cfg(target_os = "linux")]
#[cfg_attr(test, derive(Default, Clone, Copy, PartialEq))]
#[repr(C)]
#[cfg_attr(target_arch = "x86_64", repr(packed))]
struct Event {
    events: u32,
    data: u64,
}

type Path = [u8; 4096];
fn env<T>(key: &CStr, read: impl FnOnce(Option<&[u8]>) -> T) -> T {
    bpftime_runtime::env(key, |v| read(v.filter(|s| !s.is_empty())))
}

#[test]
fn concurrent_init_waits_for_setup() {
    use core::sync::atomic::AtomicU32;
    use std::{sync::mpsc, thread, time::Duration};
    for ready in [true, false] {
        let state = AtomicU32::new(0);
        thread::scope(|scope| {
            let (tx, rx) = mpsc::channel();
            let setup = || {
                let state = &state;
                scope.spawn(move || {
                    let contended = || {
                        tx.send(None).unwrap();
                        false
                    };
                    let result = init_once(state, contended, || panic!("duplicate setup"));
                    tx.send(Some(result)).unwrap();
                });
                assert_eq!(rx.recv().unwrap(), None);
                assert_eq!(
                    rx.recv_timeout(Duration::from_millis(50)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                );
                ready
            };
            assert_eq!(init_once(&state, || false, setup), ready);
            assert_eq!(rx.recv().unwrap(), Some(ready));
        });
    }
}
