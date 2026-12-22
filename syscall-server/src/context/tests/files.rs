// SPDX-License-Identifier: MIT
use super::*;

unsafe extern "C" {
    fn fclose(file: Ptr) -> i32;
    fn fileno(file: Ptr) -> i32;
    fn fread(buf: *mut u8, size: usize, n: usize, file: Ptr) -> usize;
    fn msync(p: Ptr, n: usize, flags: i32) -> i32;
}
unsafe fn stream(file: Ptr, expected: &[u8]) {
    assert!(!file.is_null() && fileno(file) >= 0);
    let mut buf = [0; 64];
    let n = fread(buf.as_mut_ptr(), 1, buf.len(), file);
    assert_eq!(&buf[..n], expected);
    assert_eq!(fclose(file), 0);
}
fn update(fd: i32, key: u32, value: u64) {
    unsafe {
        let k = (&raw const key).cast_mut().cast();
        assert_eq!(
            bpftime_map_update_elem(fd, k, (&raw const value).cast_mut().cast(), 0),
            0
        );
        assert_eq!(lookup(fd, key), value);
    }
}
unsafe fn lookup(fd: i32, key: u32) -> u64 {
    assert!(is_map(fd));
    let p = bpftime_map_lookup_elem_with_origin(fd, (&raw const key).cast_mut().cast(), true);
    assert!(!p.is_null());
    p.cast::<u64>().read_unaligned()
}

#[test]
#[cfg(target_arch = "x86_64")]
fn dup3_equal_fd() {
    session(|| unsafe {
        let fd = make_map(array(4));
        update(fd, 1, 0x1122334455667788);
        *__errno_location() = 33;
        assert_eq!(bpftime_maps_dup(fd, fd), -EINVAL);
        assert_eq!(*__errno_location(), 33);
        assert_eq!(lookup(fd, 1), 0x1122334455667788);
        update(fd, 1, 0x8877665544332211);
        update(fd, 0, 42);
        let other = check(fcntl(2, 0, 3));
        assert_eq!(bpftime_maps_dup(fd, other), other);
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
            let fd = check(call(
                fd::MEMFD,
                [c"data".as_ptr() as i64, flags, 0, 0, 0, 0],
            ));
            assert!(backing(fd).contains("memfd:"));
            let f = File::from_raw_fd(fd);
            f.set_len(4096).unwrap();
            f
        };
        let mut file = make(0);
        let fd = file.as_raw_fd();
        fail(fcntl(fd, 1033, 2), 1);
        file.write_all(b"payload").unwrap();
        file.rewind().unwrap();
        let mut buf = [0; 7];
        file.read_exact(&mut buf).unwrap();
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
        let map = |fd: i32, n, prot, off| hooks::dispatch(MMAP, [0, n, prot, 1, fd.into(), off]);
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
        assert_eq!(consumer, bpftime_get_ringbuf_consumer_page(rb) as i64);
        assert_eq!(producer, bpftime_get_ringbuf_producer_page(rb) as i64);
        unmap(consumer, page);
        unmap(producer, 3 * page);
        release(rb);
        let sw = check(bpftime_add_software_perf_event_at(-1, 0, 0, 0));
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
    Some(
        CStr::from_bytes_until_nul(&out)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string(),
    )
}
unsafe fn open_at(path: &CStr) -> File {
    let fd = call(
        OPENAT,
        [AT_FDCWD, path.as_ptr() as i64, CLOEXEC.into(), 0, 0, 0],
    );
    File::from_raw_fd(check(fd))
}
#[test]
fn synthetic_files() {
    isolated(&["directory"], |_| unsafe {
        assert!(active());
        let path = c"/sys/bus/event_source/devices/uprobe/type";
        let first = redirected(path).unwrap();
        assert_eq!(first, redirected(path).unwrap());
        let dir = std::path::Path::new(&first).parent().unwrap();
        assert_eq!(fs::read_dir(dir).unwrap().count(), 1);
        let st = fs::metadata(&first).unwrap();
        assert!(st.is_file());
        assert_eq!(st.mode() & 0o777, 0o400);
        let expected = utils::determine_uprobe_perf_type().to_string();
        let data = expected.as_bytes();
        assert_eq!(fs::read(&first).unwrap(), data);
        let mut file = open_at(path);
        let mut buf = [0; 32];
        for _ in 0..2 {
            let fd = file.as_raw_fd().into();
            let n = raw(READ, fd, buf.as_mut_ptr() as i64, 32, 0, 0, 0);
            assert_eq!(n, data.len() as i64);
            assert_eq!(&buf[..n as usize], data);
            file.rewind().unwrap();
        }
        assert_eq!(file.metadata().unwrap().len(), data.len() as u64);
        assert_eq!(file.read_at(&mut buf, 0).unwrap(), data.len());
        assert_eq!(&buf[..data.len()], data);
        let p = mmap::call(null_mut(), data.len(), 1, 2, file.as_raw_fd(), 0);
        assert_ne!(p, MAP_FAILED);
        assert_eq!(
            core::slice::from_raw_parts(p.cast::<u8>(), data.len()),
            data
        );
        assert_eq!(munmap::call(p, data.len()), 0);
        release(file.into_raw_fd());
        let fd = check(hooks::open_file(None, path.as_ptr(), 0, 0));
        assert_eq!(
            raw(READ, fd.into(), buf.as_mut_ptr() as i64, 32, 0, 0, 0),
            data.len() as i64
        );
        assert_eq!(&buf[..data.len()], data);
        release(fd);
        stream(hooks::bpftime_fopen(path.as_ptr(), c"re".as_ptr()), data);
        let name = CString::new(first.as_str()).unwrap();
        let mut stx = [0u32; 64];
        let p = name.as_ptr() as i64;
        let out = stx.as_mut_ptr() as i64;
        assert_eq!(raw(STATX, AT_FDCWD, p, 0, 0xfff, out, 0), 0);
        assert!(stx[0] & 2 != 0 && stx[7] & 0xf000 == 0x8000);
        assert_eq!(raw(ACCESS, AT_FDCWD, name.as_ptr() as i64, 4, 0, 0, 0), 0);
        let other = redirected(c"/sys/bus/event_source/devices/kprobe/type").unwrap();
        assert_eq!(std::path::Path::new(&other).parent(), Some(dir));
        assert_eq!(fs::read_dir(dir).unwrap().count(), 2);
        for (key, path) in [
            ("BPFTIME_BTF_PATH", c"/sys/kernel/btf/vmlinux"),
            ("BPFTIME_KALLSYMS_PATH", c"/proc/kallsyms"),
        ] {
            env::set_var(key, &first);
            assert_eq!(redirected(path).as_ref(), Some(&first));
            env::set_var(key, "");
            let result = redirected(path);
            if key == "BPFTIME_BTF_PATH" {
                assert!(result.is_none())
            }
            assert_ne!(result.as_ref(), Some(&first));
        }
        std::eprintln!("{}", dir.display());
    })
}
#[test]
fn tracefs_event_lists() {
    session(|| unsafe {
        for base in ["/sys/kernel/tracing", "/sys/kernel/debug/tracing"] {
            for probe in ["kprobe_events", "uprobe_events"] {
                let path = format!("{base}/{probe}");
                let name = CString::new(path.as_str()).unwrap();
                if File::open(&path).is_ok() {
                    assert!(utils::content(&name, &mut [0; 32]).is_none());
                    continue;
                }
                let mut file = open_at(&name);
                assert_eq!(file.read(&mut [0]).unwrap(), 0);
                assert_eq!(fcntl(file.as_raw_fd(), 1), 1);
                stream(hooks::bpftime_fopen(name.as_ptr(), c"re".as_ptr()), b"");
                let native = raw(
                    OPENAT,
                    AT_FDCWD,
                    name.as_ptr() as i64,
                    (CLOEXEC | 1).into(),
                    0,
                    0,
                    0,
                );
                let fd = hooks::open_file(None, name.as_ptr(), CLOEXEC | 1, 0);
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
        for proc_fd in [false, true] {
            let file = File::open("/proc/self/exe").unwrap();
            let real = backing(file.as_raw_fd());
            let path = if proc_fd {
                format!("/proc/self/fd/{}", file.as_raw_fd())
            } else {
                real.clone()
            };
            let fd = check(uprobe(&CString::new(path).unwrap(), getpid()));
            drop(file);
            let h = bpftime_handler(fd, 4).cast::<Handler>().as_ref().unwrap();
            assert_eq!((h.id, h.value), (getpid(), 16));
            assert_eq!(
                CStr::from_ptr(bpftime_handler_name(fd)).to_bytes(),
                real.as_bytes()
            );
            release(fd);
        }
        let name = format!("/tmp/bpftime-map-{}", getpid());
        let data = b"mapped\n";
        let mut f = File::create_new(&name).unwrap();
        f.write_all(data).unwrap();
        let page = getpagesize() as usize;
        let p = mmap::call(null_mut(), page, 1, 2, f.as_raw_fd(), 0);
        assert_ne!(p, MAP_FAILED);
        let addr = p as usize;
        for pid in ["self".to_string(), getpid().to_string()] {
            let path = format!("/proc/{pid}/map_files/{addr:x}-{:x}", addr + page);
            if let Err(e) = File::open(&path) {
                assert!(matches!(e.raw_os_error(), Some(1 | 13)))
            }
            let path = CString::new(path).unwrap();
            let mut out = zeroed();
            rootless_map_files::resolve(maps::parse(path.as_bytes()).unwrap(), &mut out).unwrap();
            let text = |s: &Path| {
                CStr::from_bytes_until_nul(s)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string()
            };
            assert_eq!(text(&out.logical), name);
            let a = fs::metadata(text(&out.accessible)).unwrap();
            let b = f.metadata().unwrap();
            assert_eq!((a.dev(), a.ino()), (b.dev(), b.ino()));
            let fd = check(rootless_map_files::open_backing(path.as_ptr(), 0, 0));
            let mut buf = Vec::new();
            File::from_raw_fd(fd).read_to_end(&mut buf).unwrap();
            assert_eq!(buf, data);
            stream(
                rootless_map_files::fopen_map_files(path.as_ptr(), c"re".as_ptr()),
                data,
            );
            if pid == "self" {
                continue;
            }
            // Deny readlinkat in this child so the uprobe must use /proc/<pid>/maps.
            let code = [
                0x20u64,
                (READLINKAT as u64) << 32 | 0x01000015,
                0x0005000100000006,
                0x7fff000000000006,
            ];
            let prog = [4, code.as_ptr() as u64];
            let prctl = if X86 { 157 } else { 167 };
            assert_eq!(raw(prctl, 38, 1, 0, 0, 0, 0), 0);
            assert_eq!(raw(prctl, 22, 2, prog.as_ptr() as i64, 0, 0, 0), 0);
            let id = check(uprobe(&path, -1));
            assert_eq!(
                CStr::from_ptr(bpftime_handler_name(id)).to_bytes(),
                name.as_bytes()
            );
            release(id);
        }
        for bad in [c"/etc/hostname", c"/proc/999999/map_files/1-2"] {
            assert!(rootless_map_files::open_backing(bad.as_ptr(), 0, 0) < 0)
        }
        assert_eq!(munmap::call(p, page), 0);
        fs::remove_file(name).unwrap();
    })
}
#[test]
fn tracepoint_ids() {
    #[export_name = "process_attach_callbacks_suppressed"]
    static SUPPRESSED: AtomicBool = AtomicBool::new(false);
    use bpftime_syscall_trace::{syscall_ffi::*, Probe};
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    unsafe fn dispatch(probe: &Probe) {
        type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
        unsafe extern "C" fn count(p: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
            *p.cast::<i32>() += 1;
            0
        }
        let ctx = bpftime_attach_ctx_create();
        assert!(!ctx.is_null());
        assert_eq!(bpftime_trace_register(ctx), 0);
        let t = bpftime_backend(ctx, 2);
        assert!(!t.is_null());
        let mut calls = 0i32;
        let mut link = (count as Run, (&raw mut calls).cast::<c_void>());
        let id = check(bpftime_trace_attach(
            &*t.cast(),
            2,
            Some(probe),
            (&raw mut link).cast(),
        ));
        let mut args = [0; 10];
        args[0] = READ;
        bpftime_trace_dispatch(&*t.cast(), &args);
        assert_eq!(calls, 1);
        assert_eq!(bpftime_trace_detach(t, id), 0);
        bpftime_ctx_destroy(ctx);
    }

    let parse = |s: &str, out: *mut Probe| unsafe { bpftime_trace_parse(s, out.as_mut()) };
    let base = 0x40000000;
    let read = base + 2 * (READ as i32 + 1);
    let start = std::sync::Barrier::new(16);
    thread::scope(|s| {
        for _ in 0..16 {
            s.spawn(|| {
                start.wait();
                assert_eq!(parse("syscalls/sys_enter_read", null_mut()), read);
            });
        }
    });
    for (id, nr) in [(base, -1), (read, READ as i32)] {
        for exit in [0, 1] {
            let mut probe = Probe::default();
            assert_eq!(parse(&(id + exit).to_string(), &mut probe), 0);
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
        assert_eq!(parse(bad, &mut Probe::default()), -EINVAL)
    }
    let id = |root: &str, event: &str| {
        let path = CString::new(format!("/sys/kernel/{root}tracing/events/{event}/id")).unwrap();
        let mut buf = [0; 32];
        let n = utils::content(&path, &mut buf)?;
        assert_eq!(buf[n - 1], b'\n');
        core::str::from_utf8(&buf[..n - 1])
            .unwrap()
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
        let mut expected = parse(event, null_mut());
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
    let (r, mut w) = std::io::pipe().unwrap();
    w.write_all(b"123\n").unwrap();
    drop(w);
    PROBE.store(r.as_raw_fd(), Relaxed);
    assert_eq!(id("", enter), None);
    PROBE.store(-2, Relaxed);
}

#[test]
fn trace_callbacks_refresh_snapshots_and_preserve_errno() {
    type Run = unsafe extern "C" fn(Ptr, Ptr, usize, *mut u64) -> i32;
    use bpftime_syscall_trace::{syscall_ffi::*, Probe};
    extern "C" fn success(
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
        _: i64,
    ) -> i64 {
        0
    }
    unsafe extern "C" fn probe(data: Ptr, _: Ptr, _: usize, _: *mut u64) -> i32 {
        let src = data.cast::<u64>();
        let mut dst = 0u64;
        let addr = (&raw mut dst) as usize;
        let read = |p| bpftime_probe_read(addr, 8, p, 0, 0);
        if read(src as usize) == 0 && dst == *src && read(1) == -i64::from(EFAULT) {
            *src += 1;
        }
        0
    }
    if option_env!("BPFTIME_CHECK_READ") == Some("0") {
        return;
    }
    session(|| unsafe {
        let ctx = bpftime_attach_ctx_create();
        assert_eq!(bpftime_trace_register(ctx), 0);
        let t = bpftime_backend(ctx, 2);
        ORIGINAL.store(success as *mut (), Relaxed);
        bpftime_trace_start();
        let mut value = 1u64;
        let mut cb = (probe as Run, (&raw mut value).cast::<c_void>());
        for enter in [true, false] {
            // Native syscall probe: number, entry flag, event and ABI.
            let spec = Probe {
                enter,
                ..Probe::default()
            };
            assert!(bpftime_trace_attach(&*t.cast(), 2, Some(&spec), (&raw mut cb).cast()) >= 0);
        }
        let saved = *__errno_location();
        assert_eq!(bpftime_trace_dispatch(&*t.cast(), &[0; 10]), 0);
        assert_eq!(*__errno_location(), saved);
        assert_eq!(value, 3);
        bpftime_ctx_destroy(ctx);
    });
}
