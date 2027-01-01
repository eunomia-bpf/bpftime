#![allow(unsafe_code)]
//! Integration tests linked to the configured runtime and bundled plugins.
use crate::{ffi, maps, ptx};
use bpftime_runtime::elf::MAGIC;
use bpftime_runtime::{
    bpftime_close, bpftime_destroy_global_shm, bpftime_global_shm_is_initialized,
    bpftime_initialize_global_shm, bpftime_map_storage, bpftime_maps_create, in_shm, map_apply,
    map_lookup, map_value_size, maps_dup, remove_shm, state_mapping, MapAttr,
};
use std::{
    ffi::{CStr, CString},
    ptr::null,
    sync::{
        atomic::{AtomicBool, Ordering::*},
        Mutex,
    },
    time::Duration,
};

#[export_name = "process_attach_callbacks_suppressed"]
static SUPPRESSED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    safe fn cuMemGetInfo_v2(free: &mut usize, total: &mut usize) -> i32;
    fn fork() -> i32;
    fn _exit(code: i32) -> !;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
    fn mmap(
        addr: bpftime_runtime::Addr,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> bpftime_runtime::Addr;
}
pub static SHM: Mutex<()> = Mutex::new(());
struct State {
    name: CString,
    _guard: std::sync::MutexGuard<'static, ()>,
}
impl State {
    fn new() -> Self {
        let guard = SHM
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let name = format!("bpftime_nv_test_{}", std::process::id());
        std::env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
        unsafe { bpftime_initialize_global_shm(0) };
        assert!(bpftime_global_shm_is_initialized());
        Self {
            name: CString::new(name).expect("create SHM name"),
            _guard: guard,
        }
    }
}
impl Drop for State {
    fn drop(&mut self) {
        unsafe {
            bpftime_destroy_global_shm();
            remove_shm(self.name.as_bytes());
            std::env::remove_var("BPFTIME_GLOBAL_SHM_NAME");
        }
    }
}

const SIMPLE: &CStr =
    c".version 7.0\n.target sm_75\n.address_size 64\n.visible .entry probe() { ret; }\n";
#[test]
fn compiler_recovers_from_invalid_input() {
    for src in [SIMPLE, c"invalid", SIMPLE] {
        let elf = ffi::compile_cubin(src.to_bytes(), "sm_75", false);
        if src == SIMPLE {
            let bytes = elf.expect("compile valid PTX");
            assert!(bytes.len() >= MAGIC.len());
            assert_eq!(&bytes[..MAGIC.len()], MAGIC);
        } else {
            assert!(elf.is_none());
        }
    }
}
#[test]
fn compile_map_lookup_program() {
    // Save the input, initialize a 16-byte stack key, call helper 1 and copy the value.
    let words = [
        0x16bf,
        0x6f000001b7,
        0xfff01a63,
        0x1b7,
        0xfffc1a63,
        0xfff81a63,
        0xfff41a63,
        0xa2bf,
        0xfffffff000000207,
        0x1000001b7,
        0x100000085,
        0x161,
        0x1663,
        0xb7,
        0x95,
    ];
    let code = ptx::direct(&words, "sm_75").expect("generate PTX");
    let ptx = std::str::from_utf8(&code).expect("read generated PTX");
    assert!(ptx.contains(".visible .entry bpf_main"));
    assert!(!ptx.contains(".visible .func bpf_main"));
    assert!(ffi::compile_cubin(&code, "sm_75", false).is_some());
}

fn create(fd: i32, attr: MapAttr) -> i32 {
    unsafe { bpftime_maps_create(fd, c"nv_test".as_ptr(), attr) }
}

// Each raw callback runs with exclusive access to this process's test
// segment. The guard outlives all borrowed map and mailbox pointers.
macro_rules! unsafe_shm_test {
    ($name:ident, $state:ident, $body:block) => {
        #[test]
        fn $name() {
            let $state = State::new();
            unsafe { $body }
        }
    };
}
unsafe fn lookup_elem(fd: i32, key: *const u8, sys: bool) -> *const u8 {
    unsafe { map_lookup(fd, key, if sys { -1 } else { i32::MIN }, &mut 0) }
}
unsafe fn update_elem(fd: i32, key: *const u8, val: *const u8, flags: u64, sys: bool) -> i64 {
    unsafe { map_apply(fd, 1, key, val.cast_mut(), flags, sys) }
}
unsafe fn delete_elem(fd: i32, key: *const u8, sys: bool) -> i64 {
    unsafe { map_apply(fd, 2, key, std::ptr::null_mut(), 0, sys) }
}

unsafe_shm_test!(host_array_reopen_and_reuse, state, {
    let key = std::ptr::from_ref(&1u32).cast();
    let lookup = |fd| lookup_elem(fd, key, true).cast::<u32>();
    let update = |value: u32| update_elem(7, key, (&raw const value).cast(), 0, true);
    let prefix = state.name.as_bytes();
    let objects = || {
        std::fs::read_dir("/dev/shm")
            .expect("open SHM directory")
            .flatten()
            .filter(|f| f.file_name().as_encoded_bytes().starts_with(prefix))
            .count()
    };
    let baseline = objects();
    assert!((1..=2).contains(&baseline));
    let mut a = MapAttr {
        ty: 1513,
        key_size: 4,
        value_size: 4,
        max_ents: u32::MAX,
        ..Default::default()
    };
    assert!(create(7, a) < 0);
    assert!(bpftime_map_storage(7).is_null());
    assert_eq!(objects(), baseline);
    a.max_ents = 2;
    for kind in [1513, 1512] {
        a.ty = kind;
        assert_eq!(create(7, a), 7);
        assert_eq!(map_value_size(7), Ok(4));
        assert!(lookup_elem(7, null(), true).is_null());
        assert_eq!(update_elem(7, null(), key, 0, true), -22);
        assert_eq!(delete_elem(7, null(), true), -22);
        assert!(in_shm(bpftime_map_storage(7).cast()));
        let p = lookup(7);
        assert!(!p.is_null() && in_shm(p.cast()));
        assert_eq!(*p, 0);
        assert_eq!(update(42), 0);
        assert_eq!(*p, 42);
        let (base, _) = state_mapping().expect("map SHM state");
        let pid = fork();
        assert!(pid >= 0);
        if pid == 0 {
            bpftime_destroy_global_shm();
            if mmap(base.cast(), 1, 0, 0x22, -1, 0) != base.cast() {
                _exit(1)
            }
            bpftime_initialize_global_shm(1);
            let v = lookup(7);
            if v.is_null() || *v != 42 || state_mapping().expect("remap SHM").0 == base {
                _exit(2)
            }
            _exit(if update(43) == 0 { 0 } else { 3 });
        }
        let mut status = 0;
        assert_eq!(waitpid(pid, &mut status, 0), pid);
        assert_eq!(status, 0);
        assert_eq!(*p, 43);
        assert_eq!(maps_dup(7, 8), 8);
        assert_eq!(bpftime_map_storage(7), bpftime_map_storage(8));
        bpftime_close(7);
        assert_eq!(lookup(8), p);
        bpftime_close(8);
        assert!(bpftime_map_storage(7).is_null());
        assert_eq!(objects(), baseline);
    }
});

fn array() -> MapAttr {
    MapAttr {
        ty: 1503,
        key_size: 4,
        value_size: 8,
        max_ents: 16,
        gpu_thread_count: 1024,
        ..Default::default()
    }
}
unsafe_shm_test!(gpu_ring_polls_the_published_map, _state, {
    let a = MapAttr {
        ty: 1527,
        gpu_thread_count: 1,
        ..array()
    };
    assert_eq!(create(7, a), 7);
    let ring = maps::descriptors()[7].buffer as *mut u64;
    assert!(!ring.is_null());
    // Publish one record after the head, tail and dirty words.
    ring.add(3).write(8);
    ring.add(4).write(42);
    ring.add(1).write(1);
    let mut sum = 0u64;
    let poll = |sum: &mut u64| {
        maps::poll_ringbuf(7, |rec| {
            if let Ok(word) = rec.try_into() {
                *sum += u64::from_ne_bytes(word);
            }
        })
    };
    for _ in 0..2 {
        assert_eq!(poll(&mut sum), 0);
        assert_eq!(sum, 42);
    }
    bpftime_close(7);
    assert_eq!(poll(&mut sum), -9);
});

fn available() -> usize {
    let (mut free, mut total) = (0, 0);
    assert_eq!(cuMemGetInfo_v2(&mut free, &mut total), 0);
    free
}
fn live(addr: u64) -> bool {
    ffi::has_cuda_ctx(addr)
}
unsafe_shm_test!(gpu_watcher_stops_before_unmap, _state, {
    let ctx = crate::mailbox::create().expect("create GPU mailbox");
    let host = ctx.mailbox();
    host.op.store(14, Relaxed);
    host.request.store(1, Release);
    for _ in 0..100 {
        if host.response.load(Acquire) == 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(host.response.load(Acquire), 1);
    bpftime_destroy_global_shm();
    host.response.store(0, Release);
    host.request.store(1, Release);
    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(host.response.load(Acquire), 0);
    drop(ctx);
});
unsafe_shm_test!(gpu_context_and_descriptor_reuse, _state, {
    assert_eq!(ffi::cuInit(0), 0);
    let a = array();
    assert_eq!(create(7, a), 7);
    let key = std::ptr::from_ref(&0u32).cast();
    let value = std::ptr::from_ref(&42u64).cast();
    assert_eq!(update_elem(7, key, value, 0, true), 0);
    assert_eq!(maps_dup(7, 8), 8);
    bpftime_close(7);
    assert_eq!(create(7, a), 7);
    let old = lookup_elem(8, key, true);
    assert!(!old.is_null());
    assert_eq!(*old.cast::<u64>(), 42);
    bpftime_close(7);
    bpftime_close(8);
    assert_eq!(create(7, a), 7);
    let before = available();
    for fd in 8..12 {
        assert_eq!(create(fd, a), fd)
    }
    assert!(before.saturating_sub(available()) < 32 << 20);
    for fd in 7..12 {
        bpftime_close(fd)
    }
});
#[test]
fn gpu_close_releases_device_buffer() {
    let _state = State::new();
    let a = MapAttr {
        value_size: 1 << 20,
        max_ents: 256,
        ..array()
    };
    assert_eq!(create(7, a), 7);
    let before = available();
    bpftime_close(7);
    assert!(available() >= before + (128 << 20));
}
#[test]
fn gpu_import_lives_until_final_close() {
    unsafe {
        let importer = std::env::var_os("BPFTIME_TEST_IMPORT").is_some();
        let _state = if importer {
            bpftime_initialize_global_shm(1);
            assert_eq!(ffi::cuInit(0), 0);
            let primary = ffi::CudaCtx::open(0, true).expect("open CUDA context");
            assert!(ffi::CudaCtx::set(Some(primary)));
            None
        } else {
            let state = State::new();
            assert_eq!(create(7, array()), 7);
            Some(state)
        };
        let p = maps::descriptors()[7].buffer;
        assert!(live(p));
        if importer {
            assert_eq!(maps_dup(7, 8), 8);
            bpftime_close(7);
            assert!(live(p));
            bpftime_close(8);
            assert!(!live(p));
            assert_eq!(ffi::cuDevicePrimaryCtxRelease_v2(0), 0);
            return;
        }
        assert!(std::process::Command::new("/proc/self/exe")
            .args(["--exact", "native::gpu_import_lives_until_final_close"])
            .env("BPFTIME_TEST_IMPORT", "1")
            .status()
            .expect("run importer child")
            .success());
        assert!(live(p));
        bpftime_destroy_global_shm();
        assert!(!live(p));
    }
}
unsafe_shm_test!(gpu_retirement_invalidates_cached_address, _state, {
    assert_eq!(create(7, array()), 7);
    let map = &*bpftime_map_storage(7).cast::<maps::Map>();
    let p = map.view(false, |v| v.base).unwrap_or(0);
    assert!(live(p));
    maps::release(map, true);
    assert_eq!(map.view(false, |v| v.base).unwrap_or(0), 0);
    assert!(!live(p));
    assert_eq!(map.view(false, |v| v.base).unwrap_or(0), 0);
    bpftime_close(7);
});

#[test]
fn bundled_passes_select_and_patch_only_matching_kernels() {
    use ptx::{Probe, Probes};
    let mut probes = Probes::new();
    let select = |ty, name| ptx::select(ty, name).expect("select PTX pass");
    let (entry, ret, capture) = (select(8, "k"), select(9, "k"), select(8, "__memcapture"));
    assert_ne!(entry, capture);
    assert_ne!(entry, ret);
    let ptx =
        ".version 7.0\n.target sm_60\n.address_size 64\n.visible .entry k(.param .u64 k_param_0)\n{
    .reg .b32 %r<2>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [k_param_0];
    ld.global.u32 %r1, [%rd1];
    ret;
}\n";
    let mut run = |pass, kernel: &str, words: Vec<u64>| {
        probes.insert(
            1,
            Probe {
                program: c"probe".to_owned(),
                kernels: vec![kernel.into()],
                words,
                pass,
            },
        );
        ptx::patch(&probes, ptx.into())
    };
    for (pass, function) in [(entry, "__probe_func__k"), (ret, "__retprobe_func__k")] {
        assert!(run(pass, "missing", vec![u64::MAX]).is_none());
        let (text, changed) = run(pass, "k", vec![0xb7, 0x95]).expect("patch probe PTX");
        assert!(changed.contains("k") && text.contains(&format!("call {function}")));
    }
    for (words, reads) in [
        (vec![0xb7, 0x95], false),
        (vec![0x1071, 0x95], true),
        (vec![0x7000001b7, 0x10bf, 0x95], false),
        (vec![0x10215, 0x7000001b7, 0x10bf, 0x95], true),
    ] {
        let (text, _) = run(capture, "k", words).expect("patch capture PTX");
        let body = text.split_once("__memcapture__1").expect("find capture").1;
        assert!(body.contains("call __memcapture__1;"));
        assert_eq!(
            body.lines()
                .any(|line| line.trim_start().starts_with("st.u64")
                    || line.trim_start().starts_with("st.local.u64")),
            reads
        );
    }
}
