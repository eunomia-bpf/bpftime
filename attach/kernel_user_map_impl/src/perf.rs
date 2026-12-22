// SPDX-License-Identifier: MIT
use super::*;

extern "C" {
    fn bpf_map_create(
        ty: i32,
        name: *const c_char,
        key: u32,
        value: u32,
        count: u32,
        opts: Ptr,
    ) -> i32;
    fn bpf_prog_load(
        ty: i32,
        name: *const c_char,
        license: *const c_char,
        insns: *const Insn,
        len: usize,
        opts: *mut LoadOpts,
    ) -> i32;
    fn user_ring_buffer__new(fd: i32, opts: Ptr) -> Ptr;
    fn user_ring_buffer__free(rb: Ptr);
    fn user_ring_buffer__reserve(rb: Ptr, size: u32) -> *mut u8;
    fn user_ring_buffer__submit(rb: Ptr, data: *mut u8);
    fn getpid() -> i32;
    fn ioctl(fd: i32, request: usize, ...) -> i32;
    fn syscall(number: i64, ...) -> i64;
}

#[repr(C)]
struct Slot {
    id: AtomicI32,
    handle: AtomicPtr<c_void>,
}
type Registry = [Slot; 64];
static RINGS: Registry = [const {
    Slot {
        id: AtomicI32::new(0),
        handle: AtomicPtr::new(null_mut()),
    }
}; 64];

// Write-once keys. Failed creations can be retried in the same slot.
// Only the winner keeps its handle, even on concurrent cold starts.
fn ring(
    slots: &Registry,
    key: i32,
    make: impl FnOnce() -> Result<Ptr, i32>,
    release: impl FnOnce(Ptr),
) -> Result<Ptr, i32> {
    if key <= 0 {
        return Err(-EPERM);
    }
    for s in slots {
        let mut id = s.id.load(Acquire);
        if id == 0 {
            id =
                s.id.compare_exchange(0, key, AcqRel, Acquire)
                    .err()
                    .unwrap_or(key);
        }
        if id != key {
            continue;
        }
        let rb = s.handle.load(Acquire);
        if !rb.is_null() {
            return Ok(rb);
        }
        let rb = make()?;
        return match s.handle.compare_exchange(null_mut(), rb, AcqRel, Acquire) {
            Ok(_) => Ok(rb),
            Err(winner) => {
                release(rb);
                Ok(winner)
            }
        };
    }
    Err(-ENOMEM)
}

#[test]
fn cold_registry_converges_and_releases_losers() {
    extern crate std;
    use core::sync::atomic::AtomicUsize;
    let made = AtomicUsize::new(0);
    let freed = AtomicUsize::new(0);
    let empty = || {
        [const {
            Slot {
                id: AtomicI32::new(0),
                handle: AtomicPtr::new(null_mut()),
            }
        }; 64]
    };
    let make = || Ok((made.fetch_add(1, Relaxed) + 1) as Ptr);
    let free = |_| {
        freed.fetch_add(1, Relaxed);
    };
    let registry = empty();
    std::thread::scope(|scope| {
        let mut workers = std::vec::Vec::new();
        for _ in 0..16 {
            workers.push(scope.spawn(|| {
                let first = ring(&registry, 42, make, free).unwrap();
                for _ in 0..2000 {
                    assert_eq!(ring(&registry, 42, make, free), Ok(first));
                }
                first as usize
            }));
        }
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
    for s in &registry {
        let p = s.handle.load(Relaxed);
        assert!(!p.is_null());
        free(p);
    }
    assert_eq!(made.load(Relaxed), freed.load(Relaxed));
}

#[repr(C)]
pub(super) struct Perf {
    dummy: u32,
    pub count: u32,
    id: i32,
    ring_id: i32,
    slot: u32,
}
impl Perf {
    pub(super) unsafe fn valid(&self, key: Key) -> bool {
        if key.is_null() {
            return false;
        }
        let k = key.cast::<i32>().read_unaligned();
        k >= 0 && (k as u32) < self.count
    }
    fn open(&self) -> Result<Ptr, i32> {
        if self.ring_id <= 0 {
            return Err(-EPERM);
        }
        ring(
            &RINGS,
            self.id,
            || unsafe {
                let fd = Fd::open(self.ring_id).map_err(|_| -(*__errno_location()).max(EPERM))?;
                let rb = user_ring_buffer__new(fd.0, null_mut());
                if rb.is_null() {
                    let e = *__errno_location();
                    return Err(if e == 0 { -ENOMEM } else { -e });
                }
                Ok(rb)
            },
            |p| unsafe { user_ring_buffer__free(p) },
        )
    }
}

const E2BIG: i64 = 7;
const PAYLOAD: i32 = 448;
pub(super) unsafe fn output(p: Ptr, buf: Key, size: usize) -> i64 {
    if size > PAYLOAD as usize {
        return -E2BIG;
    }
    if size != 0 && buf.is_null() {
        return -i64::from(EINVAL);
    }
    let rb = match (*p.cast::<Perf>()).open() {
        Ok(rb) => rb,
        Err(e) => return e.into(),
    };
    let dst = user_ring_buffer__reserve(rb, (size + 8) as u32);
    if dst.is_null() {
        return -i64::from(*__errno_location());
    }
    dst.cast::<u64>().write_unaligned(size as u64);
    if size != 0 {
        dst.add(8).copy_from_nonoverlapping(buf, size);
    }
    user_ring_buffer__submit(rb, dst);
    0
}

struct Daemon {
    event: AtomicI32,
    prog: AtomicI32,
    owner: AtomicI32,
}
static DAEMONS: [Daemon; SLOTS] = [const {
    Daemon {
        event: AtomicI32::new(0),
        prog: AtomicI32::new(0),
        owner: AtomicI32::new(0),
    }
}; SLOTS];

pub(super) unsafe fn destroy(m: &Perf) {
    if let Some(d) = DAEMONS.get(m.slot as usize) {
        let owner = d.owner.swap(0, AcqRel);
        if owner != 0 {
            let event = Fd(d.event.load(Relaxed));
            if owner == getpid() {
                ioctl(event.0, 0x2401, 0);
            } // PERF_EVENT_IOC_DISABLE
            drop(Fd(d.prog.load(Relaxed)));
        }
    }
}
pub(super) unsafe fn init(slot: u32, id: i32, p: Ptr) {
    let ring_id = setup(slot, id).unwrap_or(-1);
    p.cast::<Perf>().write(Perf {
        dummy: u32::MAX,
        count: sysconf(84) as u32, // _SC_NPROCESSORS_ONLN
        id,
        ring_id,
        slot,
    });
}

unsafe fn setup(slot: u32, id: i32) -> Option<i32> {
    let d = DAEMONS.get(slot as usize)?;
    let mut name = [0u8; 24];
    name[..11].copy_from_slice(b"ku_perf_id_");
    let mut n = id.unsigned_abs();
    let digits = n.checked_ilog10().unwrap_or(0) as usize + 1;
    for c in name.get_mut(11..11 + digits)?.iter_mut().rev() {
        *c = b'0' + (n % 10) as u8;
        n /= 10;
    }
    let rb = Fd::new(bpf_map_create(
        31,
        name.as_ptr().cast(),
        0,
        0,
        1 << 20,
        null_mut(),
    ))
    .ok()?;
    let info = rb.info()?;
    let perf = Fd::open(id).ok()?;
    // perf_event_open: software CPU clock, period 10,000, raw samples,
    // PERF_FLAG_FD_CLOEXEC. Only fields in PERF_ATTR_SIZE_VER0 are used.
    #[cfg(target_arch = "x86_64")]
    const PERF_EVENT_OPEN: i64 = 298;
    #[cfg(not(target_arch = "x86_64"))]
    const PERF_EVENT_OPEN: i64 = 241;
    let attr = [1u64 | (64 << 32), 0, 10000, 1 << 10, 0, 0, 0, 0];
    let event = Fd::new(syscall(PERF_EVENT_OPEN, attr.as_ptr(), 0, -1, -1, 8usize) as i32).ok()?;
    let prog = load(rb.0, perf.0)?;
    // PERF_EVENT_IOC_SET_BPF, PERF_EVENT_IOC_ENABLE
    if ioctl(event.0, 0x40042408, prog.0) < 0 || ioctl(event.0, 0x2400, 0) < 0 {
        return None;
    }
    d.event.store(event.take(), Relaxed);
    d.prog.store(prog.take(), Relaxed);
    d.owner.store(getpid(), Release);
    Some(info.id)
}

// bpf_prog_load_opts through func_info_rec_size. No verifier log buffer.
#[repr(C)]
#[derive(Default)]
struct LoadOpts {
    sz: usize,
    attempts: i32,
    expected_attach_type: u32,
    btf_fd: i32,
    flags: u32,
    ifindex: u32,
    version: u32,
    attach_btf_id: u32,
    attach_prog_fd: u32,
    attach_btf_obj_fd: u32,
    fds: *const i32,
    func_info: *const [u32; 2],
    count: u32,
    record_size: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Insn(u8, u8, i16, i32);

const BODY: usize = 2 + 1 + PAYLOAD as usize / 8;
const CALLBACK: usize = BODY + 27;
fn program(rb: i32, perf: i32) -> [Insn; CALLBACK + 20] {
    use Insn as I;
    // Clear the length and payload on the BPF stack before draining
    // one record. The second byte encodes source:destination registers.
    let mut code = [I(0, 0, 0, 0); CALLBACK + 20];
    code[0] = I(0xbf, 0x16, 0, 0);
    code[1] = I(0xb7, 1, 0, 0);
    for (i, insn) in code[2..BODY].iter_mut().enumerate() {
        *insn = I(0x7b, 0x1a, -8 * (i as i16 + 1), 0);
    }
    code[BODY..CALLBACK].copy_from_slice(&[
        I(0xbf, 0xa3, 0, 0),
        I(0x07, 3, 0, -PAYLOAD - 8),
        I(0x18, 0x11, 0, rb),
        I(0, 0, 0, 0),
        I(0x18, 0x42, 0, 22),
        I(0, 0, 0, 0),
        I(0xb7, 4, 0, 0),
        I(0x85, 0, 0, 209), // user_ringbuf_drain
        I(0x67, 0, 0, 32),
        I(0xc7, 0, 0, 32),
        I(0xb7, 1, 0, 1),
        I(0x6d, 1, 13, 0),
        I(0xbf, 0xa4, 0, 0),
        I(0x07, 4, 0, -PAYLOAD),
        I(0x79, 0xa5, -(PAYLOAD as i16 + 8), 0),
        I(0xb7, 1, 0, PAYLOAD + 1),
        I(0x2d, 0x51, 2, 0),
        I(0xb7, 5, 0, PAYLOAD),
        I(0x7b, 0x5a, -(PAYLOAD as i16 + 8), 0),
        I(0xbf, 0x61, 0, 0),
        I(0x18, 0x12, 0, perf),
        I(0, 0, 0, 0),
        I(0x18, 3, 0, -1),
        I(0, 0, 0, 0),
        I(0x85, 0, 0, 25), // perf_event_output
        I(0xb7, 0, 0, 0),
        I(0x95, 0, 0, 0),
    ]);
    // Callback reads the length, checks it, then copies the payload.
    code[CALLBACK..].copy_from_slice(&[
        I(0xbf, 0x27, 0, 0),
        I(0xbf, 0x16, 0, 0),
        I(0xb7, 8, 0, 0),
        I(0xbf, 0x71, 0, 0),
        I(0xb7, 2, 0, 8),
        I(0xbf, 0x63, 0, 0),
        I(0xb7, 4, 0, 0),
        I(0xb7, 5, 0, 0),
        I(0x85, 0, 0, 201),
        I(0x6d, 8, 8, 0),
        I(0x79, 0x72, 0, 0),
        I(0x25, 2, 6, PAYLOAD),
        I(0x07, 7, 0, 8),
        I(0xbf, 0x71, 0, 0),
        I(0xbf, 0x63, 0, 0),
        I(0xb7, 4, 0, 8),
        I(0xb7, 5, 0, 0),
        I(0x85, 0, 0, 201),
        I(0xb7, 0, 0, 1),
        I(0x95, 0, 0, 0),
    ]);
    code
}
unsafe fn load(rb: i32, perf: i32) -> Option<Fd> {
    let (btf, info) = btf::transport(CALLBACK as u32)?;
    let code = program(rb, perf);
    let fds = [rb, perf];
    let mut opts = LoadOpts {
        sz: size_of::<LoadOpts>(),
        btf_fd: btf.0,
        fds: fds.as_ptr(),
        func_info: info.as_ptr(),
        count: 2,
        record_size: 8,
        ..Default::default()
    };
    Fd::new(bpf_prog_load(
        7,
        c"transporter".as_ptr(),
        c"GPL".as_ptr(),
        code.as_ptr(),
        code.len(),
        &mut opts,
    ))
    .ok()
}
