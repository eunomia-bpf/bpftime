// SPDX-License-Identifier: MIT
use super::*;
use crate::context::tests::*;
use std::{ffi::CString, fs};

unsafe fn bpf<T>(cmd: i32, a: &mut T) -> i32 {
    let arg = ptr(a) as i64;
    call(BPF, [cmd.into(), arg, size_of::<T>() as i64, 0, 0, 0])
}
const fn ins(op: u8, regs: u8, offset: i16, imm: i32) -> Insn {
    Insn {
        op,
        regs,
        offset,
        imm,
    }
}
const EXIT: Insn = ins(0x95, 0, 0, 0);
fn prog(ty: i32, code: &[Insn]) -> i32 {
    unsafe {
        check(bpf(
            LOAD,
            &mut Load {
                ty,
                count: code.len() as u32,
                code: code.as_ptr(),
                license: c"GPL".as_ptr(),
                ..zeroed()
            },
        ))
    }
}
fn map(ty: i32, key: u32, value: u32, max: u32, inner: i32, flags: u32) -> i32 {
    unsafe {
        check(bpf(
            CREATE,
            &mut Map {
                ty,
                key,
                value,
                max,
                inner,
                flags,
                ..zeroed()
            },
        ))
    }
}
unsafe fn link(prog: i32, target: i32) -> i32 {
    bpf(
        LINK,
        &mut Link {
            prog,
            target,
            kind: 41,
            ..zeroed()
        },
    )
}
fn ptr<T>(v: &mut T) -> Ptr {
    core::ptr::from_mut(v).cast()
}

#[test]
fn reserved_handles() {
    session(|| unsafe {
        let tmp = || {
            fs::read_dir("/tmp")
                .unwrap()
                .flatten()
                .map(|e| e.file_name())
                .filter(|p| p.as_encoded_bytes().starts_with(b"bpftime-mock."))
                .collect::<std::collections::BTreeSet<_>>()
        };
        let before = tmp();
        let btf = bpf(BTF_LOAD, &mut [0u64; 16]);
        reserved(btf);
        release(btf);
        let fd = map(2, 4, 8, 1, 0, 0);
        reserved(fd);
        let mut info = MapInfo { btf: 1, ..zeroed() };
        let mut query = Query {
            fd,
            size: size_of::<MapInfo>() as u32,
            data: ptr(&mut info),
        };
        assert_eq!(bpf(INFO, &mut query), 0);
        assert_eq!(info.btf, 0);
        release(fd);
        const EDOM: i32 = 33;
        for cmd in [UPDATE, DELETE, POP, NEXT_KEY] {
            *__errno_location() = EDOM;
            fail(bpf(cmd, &mut Element { fd, ..zeroed() }), ENOENT);
        }
        *__errno_location() = EDOM;
        fail(bpf(UPDATE_BATCH, &mut Batch { fd, ..zeroed() }), ENOENT);
        let code = [ins(0xb7, 0, 0, 0), EXIT];
        for ty in [2, 7, 5] {
            let p = prog(ty, &code);
            reserved(p);
            assert_eq!(
                bpftime_handler(p, 3).cast::<Handler>().as_ref().unwrap().ty,
                ty
            );
            release(p);
        }
        let count = fd_count();
        assert_eq!(link(-1, -1), -1);
        bpftime_fd_hooks(None, None, Some(bpftime_is_epoll_handler));
        let m = bpftime_maps_create(-1, c"slot".as_ptr(), array(1));
        let p = bpftime_progs_create(-1, code.as_ptr().cast(), 2, c"prog".as_ptr(), 2);
        assert!(m >= 3 && p >= 3 && m != p);
        assert_eq!(fd_count(), count);
        bpftime_close(m);
        bpftime_close(p);
        assert_eq!(fd_count(), count);
        assert!(tmp().is_subset(&before));
    })
}
#[test]
fn uprobe_links() {
    session(|| unsafe {
        let p = prog(2, &[ins(0xb7, 0, 0, 0), EXIT]);
        let path = CString::new(std::format!("/{}", "x".repeat(2046))).unwrap();
        let fd = uprobe(&path, getpid());
        reserved(fd);
        assert!(
            bpftime_handler(fd, 4)
                .cast::<Handler>()
                .as_ref()
                .unwrap()
                .spill
                >= 0
        );
        assert_eq!(CStr::from_ptr(bpftime_handler_name(fd)), path.as_c_str());
        let count = fd_count();
        let attach = |prog: i32| call(IOCTL, [fd.into(), 0x40042408, prog.into(), 0, 0, 0]);
        fail(attach(-1), ENOENT);
        assert_eq!(fd_count(), count);
        assert_eq!(attach(p), 0);
        assert_eq!(fd_count(), count + 1);
        let owned = (3..bpftime_capacity() as i32)
            .find(|&i| !bpftime_handler(i, 2).is_null())
            .unwrap();
        reserved(owned);
        assert!(!bpftime_handler(owned, 0).is_null());
        let visible = link(p, fd);
        reserved(visible);
        release(fd);
        reserved(visible);
        release(visible);
        assert_eq!(fd_count(), count - 1);
        assert_eq!(fcntl(owned, 1), -1);
        assert!(bpftime_handler(owned, 0).is_null() && bpftime_handler(fd, 4).is_null());
        release(p);
        let long = CString::new(std::format!("/{}", "x".repeat(2047))).unwrap();
        fail(uprobe(&long, getpid()), 36);
        assert_eq!(fd_count(), count - 2);
    })
}

#[test]
fn low_fds_and_startup_failure() {
    isolated(&["low", "invalid"], |case| unsafe {
        if case == "invalid" {
            std::env::set_var("BPFTIME_GLOBAL_SHM_NAME", "x".repeat(300));
            let mut attr = Map {
                ty: 2,
                value: 4,
                max: 1,
                ..zeroed()
            };
            let arg = ptr(&mut attr) as i64;
            let rc = raw(BPF, 0, arg, size_of::<Map>() as i64, 0, 0, 0);
            assert!(rc < 0);
            fail(bpf(CREATE, &mut attr), -rc as i32);
            assert!(!active());
            return;
        }
        assert!(active());
        close::call(0);
        close::call(1);
        let fd = bpf(BTF_LOAD, &mut [0u64; 16]);
        reserved(fd);
        assert_eq!((fcntl(0, 1), fcntl(1, 1)), (-1, -1));
        release(fd);
        let m = bpftime_maps_create(-1, c"low".as_ptr(), array(1));
        assert!(m >= 3);
        release(m);
        let fd = call(fd::MEMFD, [c"low".as_ptr() as i64, 0, 0, 0, 0, 0]);
        assert!(fd >= 3 && fcntl(fd, 1) >= 0);
        assert!(backing(fd).contains("memfd:"));
        release(fd);
        std::process::exit(0)
    })
}
#[test]
fn inner_map_ownership() {
    session(|| unsafe {
        let mut inner = map(2, 4, 4, 2, 0, 0);
        let count = fd_count();
        let mut key = [0u8; 512];
        let mut invalid = -1;
        let mut op = Element {
            fd: map(12, 4, 4, 1, inner, 0),
            key: ptr(&mut key),
            value: ptr(&mut invalid),
            flags: 0,
        };
        for flag in [1, 2, 4, 1 << 32] {
            op.flags = flag;
            fail(bpf(UPDATE, &mut op), EINVAL);
        }
        release(op.fd);
        op = Element {
            fd: map(13, 512, 4, 2, inner, 1 << 4),
            key: ptr(&mut key),
            value: ptr(&mut inner),
            flags: 0,
        };
        assert_eq!(bpf(UPDATE, &mut op), 0);
        fail(bpf(LOOKUP, &mut op), 1);
        op.value = op.key;
        fail(bpf(NEXT_KEY, &mut op), 1);
        op.value = ptr(&mut inner);
        assert_eq!(bpf(UPDATE, &mut op), 0);
        assert_eq!(fd_count(), count + 2);
        assert_eq!(bpf(DELETE, &mut op), 0);
        assert_eq!(fd_count(), count + 1);
        for i in 0..2 {
            key[511] = i;
            op.key = ptr(&mut key);
            assert_eq!(bpf(UPDATE, &mut op), 0);
        }
        release(op.fd);
        assert_eq!(fd_count(), count);
        release(inner);
    })
}

#[test]
fn prog_test_run_buffers() {
    session(|| unsafe {
        let read = prog(2, &[ins(0x79, 0x10, 0, 0), ins(7, 0, 0, 1), EXIT]);
        let write = prog(2, &[ins(0x7a, 1, 0, 7), ins(0xb7, 0, 0, 0), EXIT]);
        for ctx in [false, true] {
            let mut input = 41u64;
            let mut run = Run {
                fd: read,
                repeat: 5,
                ..zeroed()
            };
            if ctx {
                (run.ctx, run.ctx_len) = (ptr(&mut input), 8)
            } else {
                (run.data, run.data_len) = (ptr(&mut input), 8)
            }
            assert_eq!(bpf(TEST_RUN, &mut run), 0);
            assert_eq!(run.retval, 42);
            if ctx {
                let mut out = 0u64;
                run.data_out = ptr(&mut out);
                run.data_capacity = 8;
                fail(bpf(TEST_RUN, &mut run), EINVAL);
                run.data_out = null_mut();
                run.flags = 1;
                fail(bpf(TEST_RUN, &mut run), EINVAL);
            }
            assert_eq!(input, 41);
            for cap in [16, 8, 0] {
                if cap == 0 && !ctx {
                    continue;
                }
                let mut input = [1u64, 2];
                let mut out = [0u64; 2];
                let mut r = Run {
                    fd: write,
                    retval: 99,
                    ..zeroed()
                };
                let buffers = (ptr(&mut input), 16, ptr(&mut out), cap);
                if ctx {
                    (r.ctx, r.ctx_len, r.ctx_out, r.ctx_capacity) = buffers
                } else {
                    (r.data, r.data_len, r.data_out, r.data_capacity) = buffers
                }
                let rc = bpf(TEST_RUN, &mut r);
                if cap == 16 {
                    assert_eq!(rc, 0)
                } else {
                    fail(rc, ENOSPC)
                }
                assert_eq!(if ctx { r.ctx_capacity } else { r.data_capacity }, 16);
                assert_eq!(r.retval, 0);
                assert_eq!(
                    out,
                    [if cap > 0 { 7 } else { 0 }, if cap == 16 { 2 } else { 0 }]
                );
                assert_eq!(input, [1, 2]);
            }
        }
        release(read);
        release(write);
    })
}

#[test]
fn tail_call_cache() {
    session(|| unsafe {
        let fd = map(3, 4, 4, 8, 0, 0);
        let hop = |index| {
            prog(
                2,
                &[
                    ins(0x79, 0x10, 0, 0),
                    ins(7, 0, 0, 1),
                    ins(0x7b, 1, 0, 0),
                    ins(0x18, 0x12, 0, fd),
                    zeroed(),
                    ins(0xb7, 3, 0, index),
                    ins(0x85, 0, 0, 12),
                    ins(0xb7, 0, 0, 0),
                    EXIT,
                ],
            )
        };
        let entry = hop(0);
        let mut targets = [hop(1), hop(2), hop(3), hop(4), -1];
        let set = |mut k: i32, v: &mut i32| {
            assert_eq!(
                bpf(
                    UPDATE,
                    &mut Element {
                        fd,
                        key: ptr(&mut k),
                        value: ptr(v),
                        flags: 0
                    }
                ),
                0
            )
        };
        for (i, p) in targets[..4].iter_mut().enumerate() {
            set(i as i32, p)
        }
        for (delta, repeat, want) in [(1, 1000, 6000), (10, 1, 15)] {
            targets[4] = prog(
                2,
                &[
                    ins(0x79, 0x10, 0, 0),
                    ins(7, 0, 0, delta),
                    ins(0x7b, 1, 0, 0),
                    EXIT,
                ],
            );
            set(4, &mut targets[4]);
            let mut input = [0u64; 16];
            let mut out = [0u64; 16];
            let mut run = Run {
                fd: entry,
                repeat,
                ctx: ptr(&mut input),
                ctx_len: 128,
                ctx_out: ptr(&mut out),
                ctx_capacity: 128,
                ..zeroed()
            };
            assert_eq!(bpf(TEST_RUN, &mut run), 0);
            assert_eq!((run.retval, out[0]), (want, want.into()));
            release(targets[4]);
        }
        for p in targets[..4].iter().copied().chain([entry, fd]) {
            release(p)
        }
    })
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn syscall_entry_layouts() {
    session(|| unsafe {
        let text = if X86 {
            0xffffffff81200700u64
        } else {
            0xffffffff81200800
        };
        for (bytes, addr, request, error, code) in [
            (144, 0, 8, 12, 16),
            (152, 0, 12, 16, 20),
            (152, 16, 4, 12, 24),
        ] {
            for raw in [false, true] {
                let attr = MapAttr {
                    value_size: bytes,
                    ..array(1)
                };
                let fd = check(bpftime_maps_create(-1, c"system_analysis".as_ptr(), attr));
                // Lookup key zero, read task->stack or kernel text and acknowledge the request.
                let p = prog(
                    if raw { 17 } else { 5 },
                    &[
                        ins(0x79, 0x17, 0, 0),
                        ins(0x62, 10, -4, 0),
                        ins(0xbf, 0xa2, 0, 0),
                        ins(7, 2, 0, -4),
                        ins(0x18, 0x11, 0, fd),
                        zeroed(),
                        ins(0x85, 0, 0, 1),
                        ins(0x15, 0, 13, 0),
                        ins(0xbf, 6, 0, 0),
                        if raw {
                            ins(0x85, 0, 0, 35)
                        } else {
                            ins(0xb7, 0, 0, 0)
                        },
                        ins(0x79, 0x63, addr, 0),
                        ins(0x15, 0, 2, 0),
                        ins(0xf, 3, 0, 0),
                        ins(0x7b, 0x76, addr, 0),
                        ins(0xbf, 0x61, 0, 0),
                        ins(7, 1, 0, code),
                        if bytes == 144 {
                            ins(0xb7, 2, 0, 128)
                        } else {
                            ins(0x61, 0x62, 8, 0)
                        },
                        ins(0x85, 0, 0, 113),
                        ins(0x63, 6, error, 0),
                        ins(0x62, 6, request, 0),
                        ins(0xb7, 0, 0, 0),
                        EXIT,
                    ],
                );
                let attached = check(if raw {
                    bpf(RAW_TRACE, &mut [c"sys_enter".as_ptr() as u64, p as u64])
                } else {
                    let mut event = [0u64; 16];
                    event[0] = 2;
                    event[1] = 0x40000000 + 2 * (BPF as u64 + 1);
                    let perf = check(call(
                        PERF_EVENT_OPEN,
                        [event.as_mut_ptr() as i64, -1, 0, -1, 0, 0],
                    ));
                    link(p, perf)
                });
                if addr != 0 {
                    release(p)
                }
                let mut key = 0u32;
                let mut value = [0u32; 38];
                let address = if raw {
                    (*bpftime_config()).task_offsets & 0xffff
                } else {
                    text
                };
                if addr != 0 {
                    value[0] = if raw { 2 } else { 1 }
                }
                let addr = addr as usize / 4;
                value[addr..addr + 2].copy_from_slice(&[address as u32, (address >> 32) as u32]);
                if bytes == 152 {
                    value[2] = 8
                }
                let request = request as usize / 4;
                value[error as usize / 4] = u32::MAX;
                let mut lookup = |v: &mut [u32; 38]| {
                    v[request] = getpid() as u32;
                    let mut op = Element {
                        fd,
                        key: ptr(&mut key),
                        value: ptr(v),
                        flags: 0,
                    };
                    assert_eq!(
                        bpftime_map_update_elem(fd, op.key.cast(), op.value.cast(), 0),
                        0
                    );
                    assert_eq!(bpf(LOOKUP, &mut op), 0);
                };
                lookup(&mut value);
                assert_eq!((value[request], value[error as usize / 4]), (0, 0));
                let read = |i: usize| u64::from(value[i]) | (u64::from(value[i + 1]) << 32);
                let data = read(code as usize / 4);
                assert_ne!(data, 0);
                if raw {
                    assert_eq!(read(addr), data + 4096)
                } else {
                    assert_eq!(data, probe(text, 8))
                }
                release(attached);
                lookup(&mut value);
                assert_eq!(value[request], getpid() as u32);
                if addr == 0 {
                    release(p)
                }
                assert!(bpftime_handler(p, 3).is_null());
                release(fd);
            }
        }
    })
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
unsafe fn probe(addr: u64, n: isize) -> u64 {
    let mut out = 0u64;
    assert_eq!(
        bpftime_runtime_rs::probe(&raw mut out as usize, n as usize, addr as usize),
        0
    );
    out
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn published_task_offsets() {
    isolated(&["loader"], |_| unsafe {
        bpftime_initialize_global_shm(0);
        let lib = std::env::var("BPFTIME_TEST_LIB").unwrap();
        let path = std::path::Path::new(&lib).with_file_name("bpftime-runtime-options-test-helper");
        assert!(std::process::Command::new(path)
            .env("LD_PRELOAD", lib)
            .status()
            .unwrap()
            .success());
        let offsets = (*bpftime_config()).task_offsets;
        if offsets >> 32 != u32::MAX as u64 {
            let task = current_task();
            assert_ne!(task, 0);
            let read = |shift: u32, n| probe(task + ((offsets >> shift) & 65535), n);
            assert_eq!(
                read(32, 4),
                raw(if X86 { 186 } else { 178 }, 0, 0, 0, 0, 0, 0) as u64
            );
            assert_eq!(read(48, 4), getpid() as u64);
            let tp: u64;
            #[cfg(target_arch = "x86_64")]
            core::arch::asm!("mov {},fs:[0]",out(reg)tp,options(nostack,readonly));
            #[cfg(target_arch = "aarch64")]
            core::arch::asm!("mrs {},tpidr_el0",out(reg)tp,options(nostack,nomem));
            assert_eq!(read(16, 8), tp);
            let stack = read(0, 8);
            assert_ne!(stack, 0);
            assert_eq!(*((stack + 4096) as *const u64), 0);
        }
        bpftime_destroy_global_shm();
        bpftime_remove_global_shm();
    })
}
