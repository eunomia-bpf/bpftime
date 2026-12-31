// SPDX-License-Identifier: MIT
use super::*;
use crate::context::tests::*;
use bpftime_vm::{insn as ins, Insn};
use std::{ffi::CString, fs};

unsafe fn bpf<T>(cmd: i32, attr: &mut T) -> i32 {
    let arg = ptr(attr) as i64;
    unsafe { call(SYS_BPF, [cmd.into(), arg, size_of::<T>() as i64, 0, 0, 0]) }
}
const EXIT: Insn = ins(0x95, 0, 0, 0);
fn prog(ty: i32, code: &[Insn]) -> i32 {
    let mut attr = Load {
        ty,
        count: code.len() as u32,
        code: code.as_ptr() as u64,
        license: c"GPL".as_ptr() as u64,
        ..Load::default()
    };
    check(unsafe { bpf(LOAD, &mut attr) })
}
fn map(ty: i32, key: u32, value: u32, max: u32, inner: i32, flags: u32) -> i32 {
    let mut attr = Map {
        ty,
        key,
        value,
        max,
        inner,
        flags,
        ..Map::default()
    };
    check(unsafe { bpf(CREATE, &mut attr) })
}
fn link(prog: i32, target: i32) -> i32 {
    let mut attr = Link {
        prog,
        target,
        kind: 41,
        ..Link::default()
    };
    unsafe { bpf(LINK, &mut attr) }
}
fn ptr<T>(val: &mut T) -> u64 {
    core::ptr::from_mut(val) as u64
}
fn element<K, V>(fd: i32, key: &mut K, value: &mut V) -> Element {
    Element {
        fd,
        key: ptr(key),
        value: ptr(value),
        flags: 0,
    }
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
            assert_eq!(handler_fields(p, 3, |h| h.ty), Some(ty));
            release(p);
        }
        let count = fd_count();
        assert_eq!(link(-1, -1), -1);
        bpftime_fd_hooks(None, None, Some(local_epoll::is_epoll));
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
fn unsupported_trace_iter_is_not_published() {
    session(|| unsafe {
        let code = [ins(0xb7, 0, 0, 0), EXIT];
        let mut attr = Load {
            ty: 26,
            attach: 28,
            count: code.len() as u32,
            code: code.as_ptr() as u64,
            license: c"GPL".as_ptr() as u64,
            ..Load::default()
        };
        let published = || {
            live_fds()
                .filter(|fd| handler_fields(*fd, 3, |hdr| hdr.ty == 26).unwrap_or(false))
                .count()
        };
        let before = (fd_count(), published());
        for btf in [0, u32::MAX] {
            attr.attach_btf_id = btf;
            fail(bpf(LOAD, &mut attr), ENOSYS);
            assert_eq!((fd_count(), published()), before);
        }
        let fd = prog(2, &code);
        assert_eq!(handler_fields(fd, 3, |hdr| hdr.ty), Some(2));
        release(fd);
    });
}
#[test]
fn uprobe_links() {
    session(|| unsafe {
        let p = prog(2, &[ins(0xb7, 0, 0, 0), EXIT]);
        let path = CString::new(std::format!("/{}", "x".repeat(2046))).unwrap();
        let fd = uprobe(&path, getpid());
        reserved(fd);
        assert!(handler_fields(fd, 4, |h| h.spill).unwrap() >= 0);
        assert!(handler_fields(fd, 4, |handler| handler.label_cstr() == path.as_c_str()).unwrap());
        let count = fd_count();
        let attach = |prog: i32| call(SYS_IOCTL, [fd.into(), 0x40042408, prog.into(), 0, 0, 0]);
        fail(attach(-1), ENOENT);
        assert_eq!(fd_count(), count);
        assert_eq!(attach(p), 0);
        assert_eq!(fd_count(), count + 1);
        let owned = (3..bpftime_capacity() as i32)
            .find(|&idx| has_handler(idx, 2))
            .unwrap();
        reserved(owned);
        assert!(has_handler(owned, 0));
        let visible = link(p, fd);
        reserved(visible);
        release(fd);
        reserved(visible);
        release(visible);
        assert_eq!(fd_count(), count - 1);
        assert_eq!(fcntl(owned, 1), -1);
        assert!(!has_handler(owned, 0) && !has_handler(fd, 4));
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
            let rc = raw(SYS_BPF, 0, arg, size_of::<Map>() as i64, 0, 0, 0);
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
        let fd = call(SYS_MEMFD_CREATE, [c"low".as_ptr() as i64, 0, 0, 0, 0, 0]);
        assert!(fd >= 3 && fcntl(fd, 1) >= 0);
        assert!(backing(fd).contains("memfd:"));
        release(fd);
        deny_syscall(SYS_PERF_EVENT_OPEN);
        let open_sw = |cfg| {
            let mut attr = [0u64; 16];
            (attr[0], attr[1]) = (1 | (128 << 32), cfg);
            let args = [attr.as_ptr() as i64, 0, -1, -1, 0, 0];
            check(call(SYS_PERF_EVENT_OPEN, args))
        };
        let (dummy, clk) = (open_sw(9), open_sw(0));
        assert!(dummy >= 3 && is_perf_event(dummy) && clk >= 3 && is_perf_event(clk));
        for (req, arg) in [(0x2403, 0), (0x2403, 1), (0x40042409, 0), (0x40042409, 1)] {
            assert_eq!(call(SYS_IOCTL, [dummy.into(), req, arg, 0, 0, 0]), 0);
        }
        assert!(call(SYS_IOCTL, [clk.into(), 0x2403, 0, 0, 0, 0]) < 0);
        [dummy, clk].into_iter().for_each(release);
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
        let array = map(12, 4, 4, 1, inner, 0);
        let mut op = element(array, &mut key, &mut invalid);
        for flag in [1, 2, 4, 1 << 32] {
            op.flags = flag;
            fail(bpf(UPDATE, &mut op), EINVAL);
        }
        release(op.fd);
        let hash = map(13, 512, 4, 2, inner, 1 << 4);
        op = element(hash, &mut key, &mut inner);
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
                run.data_out = 0;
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
                    Insn::default(),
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
            assert_eq!(bpf(UPDATE, &mut element(fd, &mut k, v)), 0);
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
                        Insn::default(),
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
                    event[1] = 0x40000000 + 2 * (SYS_BPF as u64 + 1);
                    let perf = check(call(
                        SYS_PERF_EVENT_OPEN,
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
                    core::mem::offset_of!(TaskStruct, stack) as u64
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
                    let mut op = element(fd, &mut key, v);
                    assert_eq!(
                        bpftime_map_update_elem(fd, op.key as *const u8, op.value as *const u8, 0),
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
                } else if X86 {
                    assert_eq!(data >> 24, btf::FSBASE as u64);
                } else {
                    assert_eq!(((data >> 10) & 4095) * 8, btf::TP_VALUE as u64);
                }
                release(attached);
                lookup(&mut value);
                assert_eq!(value[request], getpid() as u32);
                if addr == 0 {
                    release(p)
                }
                assert!(!has_handler(p, 3));
                release(fd);
            }
        }
    })
}

#[test]
fn raw_tracepoint_names_are_checked() {
    session(|| unsafe {
        let prog_fd = prog(17, &[ins(0xb7, 0, 0, 0), EXIT]);
        for name in [0, 1] {
            fail(bpf(RAW_TRACE, &mut [name, prog_fd as u64]), EFAULT);
        }
        let link_fd = check(bpf(
            RAW_TRACE,
            &mut [c"sys_enter".as_ptr() as u64, prog_fd as u64],
        ));
        release(link_fd);
        let page = linux::getpagesize() as usize;
        let mem = linux::MappedRegion::writable(page * 2).unwrap();
        let guard = mem.as_ptr().add(page);
        assert_eq!(linux::mprotect(guard.cast(), page, 0), 0);
        for name in [&b"sys_enter\0"[..], &b"s\0"[..]] {
            let ptr = guard.sub(name.len());
            core::ptr::copy_nonoverlapping(name.as_ptr(), ptr, name.len());
            let mut request = [ptr as u64, prog_fd as u64];
            if name == b"sys_enter\0" {
                release(check(bpf(RAW_TRACE, &mut request)));
            } else {
                let rc = crate::sys::raw_syscall(
                    SYS_BPF,
                    RAW_TRACE.into(),
                    request.as_ptr() as i64,
                    16,
                    0,
                    0,
                    0,
                );
                assert!(rc < 0);
                fail(bpf(RAW_TRACE, &mut request), -rc as i32);
            }
        }
        // An unterminated matching prefix that ends at the guard page faults.
        let ptr = guard.sub(5);
        core::ptr::copy_nonoverlapping(b"sys_e".as_ptr(), ptr, 5);
        let mut request = [ptr as u64, prog_fd as u64];
        fail(bpf(RAW_TRACE, &mut request), EFAULT);
        // A matching name across two mapped pages succeeds in two clamped reads.
        core::ptr::copy_nonoverlapping(b"sys_".as_ptr(), guard.sub(4), 4);
        assert_eq!(linux::mprotect(guard.cast(), page, 3), 0);
        core::ptr::copy_nonoverlapping(b"enter\0".as_ptr(), guard, 6);
        let ptr = guard.sub(4);
        let mut request = [ptr as u64, prog_fd as u64];
        release(check(bpf(RAW_TRACE, &mut request)));
        assert_eq!(linux::mprotect(guard.cast(), page, 3), 0);
        release(prog_fd);
    });
}
