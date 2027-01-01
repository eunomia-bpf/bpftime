// SPDX-License-Identifier: MIT
use super::*;

unsafe extern "C" {
    fn fclose(file: Ptr) -> i32;
    fn fileno(file: Ptr) -> i32;
    fn fread(buf: *mut u8, size: usize, n: usize, file: Ptr) -> usize;
    fn msync(p: Ptr, n: usize, flags: i32) -> i32;
}
unsafe fn stream(file: Ptr, expected: &[u8]) {
    assert!(!file.is_null() && unsafe { fileno(file) } >= 0);
    let mut buf = [0; 64];
    let n = unsafe { fread(buf.as_mut_ptr(), 1, buf.len(), file) };
    assert_eq!(&buf[..n], expected);
    assert_eq!(unsafe { fclose(file) }, 0);
}
fn update(fd: i32, key: u32, value: u64) {
    unsafe {
        let k = (&raw const key).cast();
        let v = (&raw const value).cast();
        assert_eq!(bpftime_map_update_elem(fd, k, v, 0), 0);
        assert_eq!(lookup(fd, key), value);
    }
}
unsafe fn lookup(fd: i32, key: u32) -> u64 {
    assert!(is_map(fd));
    let ptr = unsafe { bpftime_runtime::map_lookup(fd, (&raw const key).cast(), -1, &mut 0) };
    assert!(!ptr.is_null());
    unsafe { ptr.cast::<u64>().read_unaligned() }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn dup3_equal_fd() {
    session(|| unsafe {
        let fd = make_map(array(4));
        update(fd, 1, 0x1122334455667788);
        *__errno_location() = 33;
        assert_eq!(maps_dup(fd, fd), -EINVAL);
        assert_eq!(*__errno_location(), 33);
        assert_eq!(lookup(fd, 1), 0x1122334455667788);
        update(fd, 1, 0x8877665544332211);
        update(fd, 0, 42);
        let other = check(fcntl(2, 0, 3));
        assert_eq!(maps_dup(fd, other), other);
        assert_eq!(lookup(other, 0), 42);
        release(other);
        assert_eq!(lookup(fd, 0), 42);
        release(fd);
    })
}
#[test]
fn memfd() {
    session(|| unsafe {
        let make = |flags| {
            let fd = check(call(MEMFD, [c"data".as_ptr() as i64, flags, 0, 0, 0, 0]));
            assert!(backing(fd).contains("memfd:"));
            let f = File::from_raw_fd(fd);
            f.set_len(4096).expect("ok");
            f
        };
        let mut file = make(0);
        let fd = file.as_raw_fd();
        fail(fcntl(fd, 1033, 2), 1);
        file.write_all(b"payload").expect("write");
        file.rewind().expect("ok");
        let mut buf = [0; 7];
        file.read_exact(&mut buf).expect("ok");
        assert_eq!(&buf, b"payload");
        let p = mmap::call(null_mut(), 4096, 3, 1, fd, 0);
        assert_ne!(p, MAP_FAILED);
        assert_eq!(p.cast::<u8>().read(), b'p');
        p.cast::<u8>().add(1).write(b'b');
        assert_eq!(munmap::call(p, 4096), 0);
        let m = make_map(array(1));
        assert!(!is_map(fd));
        assert_eq!(
            call(DUP3, [m.into(), file.into_raw_fd().into(), 0, 0, 0, 0]),
            fd
        );
        update(fd, 0, 0x1122334455667788);
        release(m);
        release(fd);
        assert!(!is_map(fd));
        let sealed = make(2).into_raw_fd();
        assert_eq!(fcntl(sealed, 1033, 2), 0);
        assert_ne!(check(fcntl(sealed, 1034)) & 2, 0);
        release(sealed);
        let clo = make(1).into_raw_fd();
        assert_eq!(fcntl(clo, 1), 1);
        release(clo);
    })
}
#[test]
fn mappings() {
    session(|| unsafe {
        let page = getpagesize() as i64;
        let map = |fd: i32, n, prot, off| hooks::dispatch(MMAP, [0, n, prot, 1, fd.into(), off], 0);
        let unmap = |p, n| assert_eq!(call(MUNMAP, [p, n, 0, 0, 0, 0]), 0);
        let array_page = |fd| {
            let addr = map(fd, page, 3, 0);
            assert!(addr > 0);
            assert_eq!(addr, bpftime_get_array_map_raw_data(fd) as i64);
            addr
        };
        let fd = make_map(array(4));
        let p = array_page(fd);
        assert_eq!(array_page(fd), p);
        unmap(p, page);
        unmap(p, page);
        fail(call(MUNMAP, [p, 0, 0, 0, 0, 0]), EINVAL);
        update(fd, 1, 0x55aa55aa55aa55aa);
        assert_eq!(*(p as *const u64).add(1), 0x55aa55aa55aa55aa);
        release(fd);
        let rb = ring();
        let consumer = map(rb, page, 3, 0);
        let producer = map(rb, 3 * page, 1, page);
        assert_eq!(consumer, ring_view(rb).tail.cast::<u8>() as i64);
        assert_eq!(producer, ring_view(rb).head.cast::<u8>() as i64);
        unmap(consumer, page);
        unmap(producer, 3 * page);
        release(rb);
        let sw = check(probe_event(-1, 0, b"", 0, 1, 0));
        let perf = map(sw, 2 * page, 3, 0);
        assert!(perf > 0);
        unmap(perf, 2 * page);
        release(sw);
        let pages: Vec<_> = (0..300)
            .map(|_| {
                let fd = make_map(array(4));
                (fd, array_page(fd))
            })
            .collect();
        let start = std::sync::Barrier::new(8);
        thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    start.wait();
                    for _ in 0..200 {
                        for &(fd, addr) in &pages[..32] {
                            assert_eq!(map(fd, page, 1, 0), addr);
                            unmap(addr, page)
                        }
                    }
                });
            }
        });
        for &(_, p) in &pages {
            unmap(p, page)
        }
        assert_eq!(*(pages[299].1 as *const u64), 0);
        for (fd, _) in pages {
            release(fd)
        }
        for no_segment in [false, true] {
            if no_segment {
                bpftime_destroy_global_shm();
                assert_eq!(bpftime_mode(), 0);
                assert!(state_mapping().is_none());
                bpftime_remove_global_shm();
                bpftime_initialize_global_shm(2);
                assert!(bpftime_global_shm_is_initialized());
            }
            let anon = mmap::call(null_mut(), page as usize, 3, 0x22, -1, 0);
            assert_ne!(anon, MAP_FAILED);
            unmap(anon as i64, page);
            fail(msync(anon, page as usize, 1), ENOMEM)
        }
    })
}

fn redirected(path: &CStr) -> Option<String> {
    let mut out = [0; 4096];
    utils::redirect(path, false, &mut out)?;
    Some(cstr(&out)?.to_str().ok()?.to_string())
}
unsafe fn open_at(path: &CStr) -> File {
    let fd = unsafe {
        call(
            OPENAT,
            [AT_FDCWD, path.as_ptr() as i64, CLOEXEC.into(), 0, 0, 0],
        )
    };
    unsafe { File::from_raw_fd(check(fd)) }
}
#[test]
fn synthetic_files() {
    isolated(&["directory"], |_| unsafe {
        assert!(active());
        let path = c"/sys/bus/event_source/devices/uprobe/type";
        let first = redirected(path).expect("item");
        assert_eq!(first, redirected(path).expect("item"));
        let dir = std::path::Path::new(&first).parent().expect("dir");
        assert_eq!(fs::read_dir(dir).expect("dir").count(), 1);
        let st = fs::metadata(&first).expect("stat");
        assert!(st.is_file());
        assert_eq!(st.mode() & 0o777, 0o400);
        let expected = utils::UPROBE.read().to_string();
        let data = expected.as_bytes();
        assert_eq!(fs::read(&first).expect("read"), data);
        let mut file = open_at(path);
        let mut buf = [0; 32];
        for _ in 0..2 {
            let fd = file.as_raw_fd().into();
            let n = raw(READ, fd, buf.as_mut_ptr() as i64, 32, 0, 0, 0);
            assert_eq!(n, data.len() as i64);
            assert_eq!(&buf[..n as usize], data);
            file.rewind().expect("ok");
        }
        assert_eq!(file.metadata().expect("stat").len(), data.len() as u64);
        assert_eq!(file.read_at(&mut buf, 0).expect("ok"), data.len());
        assert_eq!(&buf[..data.len()], data);
        let p = mmap::call(null_mut(), data.len(), 1, 2, file.as_raw_fd(), 0);
        assert_ne!(p, MAP_FAILED);
        assert_eq!(
            core::slice::from_raw_parts(p.cast::<u8>(), data.len()),
            data
        );
        assert_eq!(munmap::call(p, data.len()), 0);
        release(file.into_raw_fd());
        let open_args = [AT_FDCWD, path.as_ptr() as i64, 0, 0, 0, 0];
        let fd = check(hooks::dispatch(OPENAT, open_args, 0) as i32);
        assert_eq!(
            raw(READ, fd.into(), buf.as_mut_ptr() as i64, 32, 0, 0, 0),
            data.len() as i64
        );
        assert_eq!(&buf[..data.len()], data);
        release(fd);
        stream(hooks::open_stream(Some(path), Some(c"re")), data);
        let name = CString::new(first.as_str()).expect("cstr");
        let mut stx = [0u32; 64];
        let p = name.as_ptr() as i64;
        let out = stx.as_mut_ptr() as i64;
        assert_eq!(raw(STATX, AT_FDCWD, p, 0, 0xfff, out, 0), 0);
        assert!(stx[0] & 2 != 0 && stx[7] & 0xf000 == 0x8000);
        assert_eq!(raw(ACCESS, AT_FDCWD, name.as_ptr() as i64, 4, 0, 0, 0), 0);
        let other = redirected(c"/sys/bus/event_source/devices/kprobe/type").expect("ok");
        assert_eq!(std::path::Path::new(&other).parent(), Some(dir));
        assert_eq!(fs::read_dir(dir).expect("dir").count(), 2);
        let btf_path = c"/sys/kernel/btf/vmlinux";
        let kall = c"/proc/kallsyms";
        for (key, path) in [
            ("BPFTIME_BTF_PATH", btf_path),
            ("BPFTIME_KALLSYMS_PATH", kall),
        ] {
            env::set_var(key, &first);
            assert_eq!(redirected(path).as_ref(), Some(&first));
            env::set_var(key, "");
        }
        assert_ne!(redirected(kall).as_ref(), Some(&first));
        let btf_out = redirected(btf_path).expect("read");
        assert_eq!(fs::read(&btf_out).expect("read"), btf::VMLINUX);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| assert_eq!(redirected(btf_path).as_deref(), Some(btf_out.as_str())));
            }
        });
        let btf_dir = redirected(c"/sys/kernel/btf").expect("ok");
        assert_eq!(btf_dir, redirected(c"/sys/kernel/btf/").expect("ok"));
        assert_eq!(fs::read_dir(&btf_dir).expect("dir").count(), 0);
        assert!(!std::path::Path::new(
            &redirected(c"/sys/kernel/btf/acpi_cpufreq").expect("redirected")
        )
        .exists());
        env::set_var("BPFTIME_RUN_WITH_KERNEL", "1");
        assert!(redirected(btf_path).is_none());
        assert!(redirected(c"/sys/kernel/btf").is_none());
        assert!(redirected(c"/sys/kernel/btf/acpi_cpufreq").is_none());
        env::set_var("BPFTIME_BTF_PATH", &first);
        assert_eq!(redirected(btf_path).as_ref(), Some(&first));
        std::eprintln!("{}", dir.display());
    })
}
#[test]
fn tracefs_event_lists() {
    session(|| unsafe {
        for base in ["/sys/kernel/tracing", "/sys/kernel/debug/tracing"] {
            for probe in ["kprobe_events", "uprobe_events"] {
                let path = format!("{base}/{probe}");
                let name = CString::new(path.as_str()).expect("cstr");
                if File::open(&path).is_ok() {
                    assert!(utils::content(&name, false, &mut [0; 32]).is_none());
                    continue;
                }
                let mut file = open_at(&name);
                assert_eq!(file.read(&mut [0]).expect("read"), 0);
                assert_eq!(fcntl(file.as_raw_fd(), 1), 1);
                stream(hooks::open_stream(Some(&name), Some(c"re")), b"");
                let native = io(Io::Open(&name, (CLOEXEC | 1).into(), 0));
                let args = [
                    AT_FDCWD,
                    name.as_ptr() as i64,
                    (CLOEXEC | 1).into(),
                    0,
                    0,
                    0,
                ];
                let fd = hooks::dispatch(OPENAT, args, 0) as i32;
                if native < 0 {
                    fail(posix(fd), -native as i32)
                } else {
                    release(check(fd));
                    release(native as i32)
                }
            }
        }
    })
}

#[test]
fn backing_paths() {
    session(|| unsafe {
        use super::super::resolve_map_files;
        for proc_fd in [false, true] {
            let file = File::open("/proc/self/exe").expect("open");
            let real = backing(file.as_raw_fd());
            let path = if proc_fd {
                format!("/proc/self/fd/{}", file.as_raw_fd())
            } else {
                real.clone()
            };
            let fd = check(uprobe(&CString::new(path).expect("cstr"), getpid()));
            drop(file);
            let pair = handler_fields(fd, 4, |hdr| (hdr.id, hdr.value)).expect("sock");
            assert_eq!(pair, (getpid(), 16));
            assert!(handler_fields(fd, 0, |slot| slot.label_cstr().to_bytes()
                == real.as_bytes())
            .expect("ok"));
            release(fd);
        }
        let name = format!("/tmp/bpftime-map-{}", getpid());
        let data = b"mapped\n";
        let mut f = File::create_new(&name).expect("create");
        f.write_all(data).expect("write");
        let page = getpagesize() as usize;
        let p = mmap::call(null_mut(), page, 1, 2, f.as_raw_fd(), 0);
        assert_ne!(p, MAP_FAILED);
        let addr = p as usize;
        let mut out = [[0; 4096]; 2];
        for pid in ["self".to_string(), getpid().to_string()] {
            let path = format!("/proc/{pid}/map_files/{addr:x}-{:x}", addr + page);
            if let Err(e) = File::open(&path) {
                assert!(matches!(e.raw_os_error(), Some(1 | 13)))
            }
            let path = CString::new(path).expect("cstr");
            let link = maps::link(path.as_bytes()).expect("ok");
            let (logical, accessible) = resolve_map_files(link, &mut out).expect("resolve");
            assert_eq!(logical.to_bytes(), name.as_bytes());
            let a = fs::metadata(accessible.to_str().expect("utf8")).expect("utf8");
            let b = f.metadata().expect("stat");
            assert_eq!((a.dev(), a.ino()), (b.dev(), b.ino()));
            let fd = check(io(Io::Open(accessible, 0, 0)) as i32);
            let mut buf = Vec::new();
            File::from_raw_fd(fd).read_to_end(&mut buf).expect("ok");
            assert_eq!(buf, data);
            stream(fopen::call(accessible.as_ptr(), c"re".as_ptr()), data);
            stream(hooks::open_stream(Some(&path), Some(c"re")), data);
            if pid == "self" {
                continue;
            }
            // Deny readlinkat in this child so the uprobe must use /proc/<pid>/maps.
            deny_syscall(READLINKAT);
            let id = check(uprobe(&path, -1));
            assert!(handler_fields(id, 0, |slot| slot.label_cstr().to_bytes()
                == name.as_bytes())
            .expect("ok"));
            release(id);
        }
        for bad in [c"/etc/hostname", c"/proc/999999/map_files/1-2"] {
            assert!(maps::link(bad.to_bytes())
                .is_none_or(|link| resolve_map_files(link, &mut out).is_none()));
        }
        assert_eq!(munmap::call(p, page), 0);
        fs::remove_file(name).expect("rm");
    })
}
#[test]
fn tracepoint_ids() {
    #[export_name = "process_attach_callbacks_suppressed"]
    static SUPPRESSED: AtomicBool = AtomicBool::new(false);
    use bpftime_syscall_trace::{bpftime_trace_register, parse, synthetic, trace, Probe};
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    unsafe fn dispatch(probe: &Probe) {
        fn count(p: usize, _: &mut [u8]) -> Result<u64, i32> {
            unsafe { *(p as *mut i32) += 1 };
            Ok(0)
        }
        let ctx = bpftime_attach_ctx_create();
        assert!(!ctx.is_null());
        assert_eq!(bpftime_trace_register(ctx), 0);
        let t = trace();
        let mut calls = 0i32;
        let id = check(t.attach(2, *probe, Callback::Fn(count, (&raw mut calls) as usize)));
        let mut args = [0; 10];
        args[0] = READ;
        t.dispatch(&args, || -38);
        assert_eq!(calls, 1);
        assert_eq!(t.detach(id), 0);
        close_context(ctx);
    }

    let base = 0x40000000;
    let read = base + 2 * (READ as i32 + 1);
    let start = std::sync::Barrier::new(16);
    thread::scope(|s| {
        for _ in 0..16 {
            s.spawn(|| {
                start.wait();
                assert_eq!(synthetic("syscalls/sys_enter_read"), read);
            });
        }
    });
    for (id, nr) in [(base, -1), (read, READ as i32)] {
        for exit in [0, 1] {
            let probe = parse(&(id + exit).to_string()).expect("utf8");
            assert_eq!((probe.nr, probe.enter), (nr, exit == 0));
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if nr >= 0 {
                unsafe { dispatch(&probe) }
            }
        }
    }
    for bad in [
        "",
        "not-an-id",
        "2147483647",
        "2147483648",
        "999999999999999999999999999999",
    ] {
        assert_eq!(parse(bad).err().expect("parse"), -EINVAL)
    }
    let id = |root: &str, event: &str| {
        let path =
            CString::new(format!("/sys/kernel/{root}tracing/events/{event}/id")).expect("cstr");
        let mut buf = [0; 32];
        let n = utils::content(&path, false, &mut buf)?;
        assert_eq!(buf[n - 1], b'\n');
        core::str::from_utf8(&buf[..n - 1])
            .expect("ok")
            .parse::<i32>()
            .ok()
    };
    PROBE.store(-1, Relaxed);
    let enter = "syscalls/sys_enter_read";
    for event in [
        enter,
        "raw_syscalls/sys_enter",
        "raw_syscalls/sys_exit",
        "sched/sched_process_fork",
        "sched/sched_process_exec",
        "sched/sched_process_exit",
        "syscalls/sys_enter_nonexistent_bpftime",
    ] {
        let mut expected = synthetic(event);
        if expected == 0 {
            let path = format!("/sys/kernel/tracing/events/{event}/id");
            expected = 1024
                + (path
                    .bytes()
                    .fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619))
                    % 100000000) as i32;
            assert!(expected < base);
        }
        for root in ["", "debug/"] {
            assert_eq!(id(root, event), Some(expected))
        }
    }
    let (r, mut w) = std::io::pipe().expect("pipe");
    w.write_all(b"123\n").expect("write");
    drop(w);
    PROBE.store(r.as_raw_fd(), Relaxed);
    assert_eq!(id("", enter), None);
    PROBE.store(-2, Relaxed);
}

#[test]
fn trace_callbacks_refresh_snapshots_and_preserve_errno() {
    use bpftime_syscall_trace::{
        bpftime_trace_end, bpftime_trace_register, bpftime_trace_start, install_syscall_hook,
        trace, Hook, Probe,
    };
    bpftime_attach_common::syscall_entry! { success(_args) { 0 } }
    fn probe(data: usize, _: &mut [u8]) -> Result<u64, i32> {
        let src = data as *mut u64;
        let mut dst = 0u64;
        let addr = (&raw mut dst) as usize;
        let read = |p| unsafe { bpftime_runtime::probe(addr, 8, p) };
        if read(src as usize) == 0 && dst == unsafe { *src } && read(1) == -i64::from(EFAULT) {
            unsafe { *src += 1 };
        }
        Ok(0)
    }
    return_if!(option_env!("BPFTIME_CHECK_READ") == Some("0"));
    session(|| unsafe {
        let ctx = bpftime_attach_ctx_create();
        assert_eq!(bpftime_trace_register(ctx), 0);
        let t = trace();
        let mut hook: Hook = Some(success);
        install_syscall_hook(&mut hook);
        bpftime_trace_start();
        let mut value = 1u64;
        let cb = Callback::Fn(probe, (&raw mut value) as usize);
        for enter in [true, false] {
            // Native syscall probe: number, entry flag, event and ABI.
            let spec = Probe {
                enter,
                ..Probe::default()
            };
            assert!(t.attach(2, spec, cb) >= 0);
        }
        let saved = *__errno_location();
        assert_eq!(hook.expect("ok")(0, 0, 0, 0, 0, 0, 0, 0, 0, 0), 0);
        assert_eq!(*__errno_location(), saved);
        assert_eq!(value, 3);
        bpftime_trace_end();
        close_context(ctx);
    });
}
