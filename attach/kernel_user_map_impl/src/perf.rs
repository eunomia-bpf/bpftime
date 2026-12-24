// SPDX-License-Identifier: MIT
use crate::maps::*;
use bpftime_attach_common::{linux, linux::*, Addr as Ptr, Str};
use bpftime_runtime::return_if;
use bpftime_vm::{insn as I, Insn};
use core::ptr::null_mut;
use core::sync::atomic::{Ordering::*, *};
unsafe extern "C" {
    safe fn sysconf(name: i32) -> i64;
    pub(super) fn bpf_map_create(ty: i32, name: Str, k: u32, v: u32, n: u32, opts: Ptr) -> i32;
    fn bpf_btf_load(data: &Btf, size: usize, opts: Ptr) -> i32;
    fn bpf_prog_load(t: i32, n: Str, l: Str, p: *const Insn, len: usize, o: &mut LoadOpts) -> i32;
    fn user_ring_buffer__new(fd: i32, opts: Ptr) -> Ptr;
    fn user_ring_buffer__free(rb: Ptr);
    fn user_ring_buffer__reserve(rb: Ptr, size: u32) -> *mut u8;
    fn user_ring_buffer__submit(rb: Ptr, data: *mut u8);
    fn ioctl(fd: i32, request: usize, ...) -> i32;
}
type Registry = [(AtomicI32, AtomicPtr<core::ffi::c_void>); 64];
const fn empty() -> Registry {
    [const { (AtomicI32::new(0), AtomicPtr::new(null_mut())) }; 64]
}
static RINGS: Registry = empty();
// Write-once keys. Failed creations are retryable in place.
type Ring = Result<Ptr, i32>;
fn ring(slots: &Registry, key: i32, make: impl FnOnce() -> Ring, free: impl FnOnce(Ptr)) -> Ring {
    return_if!(key <= 0, Err(-EPERM));
    for (id, handle) in slots {
        let old = id.load(Acquire);
        let claim = || id.compare_exchange(0, key, AcqRel, Acquire);
        if old != key && (old != 0 || claim().is_err_and(|v| v != key)) {
            continue;
        }
        let rb = handle.load(Acquire);
        return_if!(!rb.is_null(), Ok(rb));
        let rb = make()?;
        if let Err(winner) = handle.compare_exchange(null_mut(), rb, AcqRel, Acquire) {
            free(rb);
            return Ok(winner);
        }
        return Ok(rb);
    }
    Err(-ENOMEM)
}

#[test]
fn cold_registry_converges_and_releases_losers() {
    extern crate std;
    use core::sync::atomic::AtomicUsize;
    let made = AtomicUsize::new(0);
    let freed = AtomicUsize::new(0);
    let make = || Ok((made.fetch_add(1, Relaxed) + 1) as Ptr);
    let free = |_| {
        freed.fetch_add(1, Relaxed);
    };
    let registry = empty();
    std::thread::scope(|scope| {
        let workers = [(); 16].map(|_| {
            scope.spawn(|| {
                let first = ring(&registry, 42, make, free).unwrap();
                for _ in 0..2000 {
                    assert_eq!(ring(&registry, 42, make, free), Ok(first));
                }
                first as usize
            })
        });
        let mut values = workers.into_iter().map(|h| h.join().unwrap());
        let first = values.next().unwrap();
        assert!(values.all(|v| v == first));
        free(first as Ptr);
    });
    let registry = empty();
    for k in [0, -1] {
        assert_eq!(ring(&registry, k, make, free), Err(-EPERM));
    }
    assert_eq!(ring(&registry, 7, || Err(-ENOMEM), free), Err(-ENOMEM));
    for k in [7].into_iter().chain(1001..1064) {
        assert!(ring(&registry, k, make, free).is_ok());
    }
    assert_eq!(ring(&registry, 9999, make, free), Err(-ENOMEM));
    for (_, handle) in &registry {
        let p = handle.load(Relaxed);
        assert!(!p.is_null());
        free(p);
    }
    assert_eq!(made.load(Relaxed), freed.load(Relaxed));
}

#[repr(C)]
pub(super) struct Perf {
    ty: u32,
    pub(super) cpu_count: u32,
    id: i32,
    ring_id: i32,
    slot: u32,
}
pub(super) fn new(slot: u32, id: i32) -> Perf {
    let ring_id = setup(slot, id).unwrap_or(-1);
    Perf {
        ty: u32::MAX,
        cpu_count: sysconf(84) as u32,
        id,
        ring_id,
        slot,
    }
}
const PAYLOAD: i32 = 448;
pub(super) unsafe fn output(p: Ptr, buf: *const u8, size: usize) -> Result<(), i32> {
    return_if!(size > PAYLOAD as usize, Err(-7));
    return_if!(size != 0 && buf.is_null(), Err(-EINVAL));
    unsafe {
        let Perf { id, ring_id, .. } = *p.cast::<Perf>();
        return_if!(ring_id <= 0, Err(-EPERM));
        let make = || {
            let fd = open(ring_id).map_err(|_| -errno().max(EPERM))?;
            let rb = user_ring_buffer__new(fd.as_raw(), null_mut());
            (!rb.is_null()).then_some(rb).ok_or_else(|| match errno() {
                0 => -ENOMEM,
                e => -e,
            })
        };
        let rb = ring(&RINGS, id, make, |p| user_ring_buffer__free(p))?;
        let dst = user_ring_buffer__reserve(rb, (size + 8) as u32);
        return_if!(dst.is_null(), Err(-errno()));
        dst.cast::<u64>().write_unaligned(size as u64);
        if size != 0 {
            dst.add(8).copy_from_nonoverlapping(buf, size);
        }
        user_ring_buffer__submit(rb, dst);
        Ok(())
    }
}
static DAEMONS: [[AtomicI32; 3]; SLOTS] = [const { [const { AtomicI32::new(0) }; 3] }; SLOTS];
pub(super) fn destroy(m: &Perf) {
    let Some([event, prog, owner]) = DAEMONS.get(m.slot as usize) else {
        return;
    };
    let pid = owner.swap(0, AcqRel);
    return_if!(pid == 0);
    unsafe {
        let fd = event.load(Relaxed);
        if pid == getpid() {
            ioctl(fd, 0x2401, 0);
        }
        drop(OwnedFd::from_raw(prog.load(Relaxed)));
        drop(OwnedFd::from_raw(fd));
    }
}
// bpf_prog_load_opts through func_info_rec_size.
#[repr(C)]
#[derive(Default)]
struct LoadOpts {
    sz: usize,
    attempts: i32,
    expected_attach_type: u32,
    prog_btf_fd: u32,
    prog_flags: u32,
    prog_ifindex: u32,
    kern_version: u32,
    attach_btf_id: u32,
    attach_prog_fd: u32,
    attach_btf_obj_fd: u32,
    fd_array: *const i32,
    func_info: *const core::ffi::c_void,
    func_info_cnt: u32,
    func_info_rec_size: u32,
}
fn setup(slot: u32, id: i32) -> Option<i32> {
    let [event, prog, owner] = DAEMONS.get(slot as usize)?;
    let mut name = [0u8; 22];
    name[..11].copy_from_slice(b"ku_perf_id_");
    let mut buf = core::fmt::NumBuffer::new();
    let digits = id.unsigned_abs().format_into(&mut buf).as_bytes();
    name.get_mut(11..11 + digits.len())?.copy_from_slice(digits);
    // PERF_COUNT_SW_CPU_CLOCK, period 10,000, raw samples, CLOEXEC.
    let attr = [1u64 | (64 << 32), 0, 10000, 1 << 10, 0, 0, 0, 0];
    unsafe {
        let fd = bpf_map_create(31, name.as_ptr().cast(), 0, 0, 1 << 20, null_mut());
        let rb = OwnedFd::from_raw(fd)?;
        let ring_id = query(rb.as_raw())?[1] as i32;
        let perf = open(id).ok()?;
        let fd = linux!(298, 241, attr.as_ptr(), 0, -1isize, -1isize, 8, 0);
        let ev = OwnedFd::from_raw(fd as i32)?;
        let btf = OwnedFd::from_raw(bpf_btf_load(&BTF, size_of::<Btf>(), null_mut()))?;
        let info = [[0, 9], [CALLBACK as u32, 7]];
        let fds = [rb.as_raw(), perf.as_raw()];
        let code = program(fds[0], fds[1]);
        let mut opts = LoadOpts {
            sz: size_of::<LoadOpts>(),
            prog_btf_fd: btf.as_raw() as u32,
            fd_array: fds.as_ptr(),
            func_info: info.as_ptr().cast(),
            func_info_cnt: info.len() as u32,
            func_info_rec_size: size_of::<[u32; 2]>() as u32,
            ..Default::default()
        };
        let (name, license) = (c"transporter".as_ptr(), c"GPL".as_ptr());
        let fd = bpf_prog_load(7, name, license, code.as_ptr(), code.len(), &mut opts);
        let program = OwnedFd::from_raw(fd)?;
        let e = ev.as_raw();
        (ioctl(e, 0x40042408, fd) >= 0 && ioctl(e, 0x2400, 0) >= 0).then_some(())?;
        event.store(ev.into_raw(), Relaxed);
        prog.store(program.into_raw(), Relaxed);
        owner.store(getpid(), Release);
        Some(ring_id)
    }
}
// Fixed transporter BTF, one row per type. IDs 7 and 9 are callback and entry.
#[repr(C, packed)]
struct Btf(u16, u8, u8, [u32; 40], [u8; 67]);
#[rustfmt::skip]
static BTF: Btf = Btf(0xeb9f, 1, 0, [
    24, 0, 140, 140, 67,               // header, types and strings
    1, 4 << 24, 0,                     // struct bpf_dynptr
    0, 2 << 24, 1,                     // bpf_dynptr *
    0, 2 << 24, 0,                     // void *
    12, 1 << 24, 8, 0x01000040,        // long
    17, 1 << 24, 4, 0x01000020,        // int
    0, (13 << 24) | 2, 4, 21, 2, 28, 3, // long (dynptr, context)
    36, 12 << 24, 6,                   // transporter_cb
    0, (13 << 24) | 1, 5, 51, 3,       // int (ctx)
    55, (12 << 24) | 1, 8,             // transporter
], *b"\0bpf_dynptr\0long\0int\0dynptr\0context\0transporter_cb\0ctx\0transporter\0");
const BODY: usize = 2 + 1 + PAYLOAD as usize / 8;
const CALLBACK: usize = BODY + 27;
fn program(rb: i32, perf: i32) -> [Insn; CALLBACK + 20] {
    // Clear the length and payload on the BPF stack before draining
    // one record. The second byte encodes source:destination registers.
    let zero = I(0, 0, 0, 0);
    let mut code = [zero; CALLBACK + 20];
    code[0] = I(0xbf, 0x16, 0, 0);
    code[1] = I(0xb7, 1, 0, 0);
    for (i, insn) in code[2..BODY].iter_mut().enumerate() {
        *insn = I(0x7b, 0x1a, -8 * (i as i16 + 1), 0);
    }
    let length = -(PAYLOAD as i16 + 8);
    // Keep LDDW pairs and each helper's argument setup together.
    #[rustfmt::skip]
    let body = [
        I(0xbf,0xa3,0,0), I(0x07,3,0,-PAYLOAD-8), I(0x18,0x11,0,rb), zero,
        I(0x18,0x42,0,22), zero, I(0xb7,4,0,0), I(0x85,0,0,209), // user_ringbuf_drain
        I(0x67,0,0,32), I(0xc7,0,0,32), I(0xb7,1,0,1), I(0x6d,1,13,0),
        I(0xbf,0xa4,0,0), I(0x07,4,0,-PAYLOAD), I(0x79,0xa5,length,0),
        I(0xb7,1,0,PAYLOAD+1), I(0x2d,0x51,2,0), I(0xb7,5,0,PAYLOAD), I(0x7b,0x5a,length,0),
        I(0xbf,0x61,0,0), I(0x18,0x12,0,perf), zero, I(0x18,3,0,-1), zero,
        I(0x85,0,0,25), I(0xb7,0,0,0), I(0x95,0,0,0), // perf_event_output
        // Callback reads the length, checks it, then copies the payload.
        I(0xbf,0x27,0,0), I(0xbf,0x16,0,0), I(0xb7,8,0,0),
        I(0xbf,0x71,0,0), I(0xb7,2,0,8), I(0xbf,0x63,0,0), I(0xb7,4,0,0), I(0xb7,5,0,0),
        I(0x85,0,0,201), I(0x6d,8,8,0), I(0x79,0x72,0,0), I(0x25,2,6,PAYLOAD),
        I(0x07,7,0,8), I(0xbf,0x71,0,0), I(0xbf,0x63,0,0), I(0xb7,4,0,8), I(0xb7,5,0,0),
        I(0x85,0,0,201), I(0xb7,0,0,1), I(0x95,0,0,0),
    ];
    code[BODY..].copy_from_slice(&body);
    code
}
