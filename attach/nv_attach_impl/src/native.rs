//! Integration tests linked to the configured runtime and bundled plugins.
use crate::{
    device,
    mailbox::*,
    maps::{self, Attr},
    passes::{self, Compiler},
    Addr, Str,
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

extern "C" {
    fn bpftime_initialize_global_shm(mode: i32);
    fn bpftime_destroy_global_shm();
    fn bpftime_rs_shm_remove(name: Str) -> bool;
    fn bpftime_maps_create(id: i32, name: Str, attr: Attr) -> i32;
    fn bpftime_maps_dup(from: i32, to: i32) -> i32;
    fn bpftime_map_value_size_from_syscall(id: i32) -> u32;
    fn bpftime_close(fd: i32);
    fn bpftime_in_shm(p: Addr) -> bool;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
    fn fork() -> i32;
    fn _exit(code: i32) -> !;
    fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
}
pub static SHM: Mutex<()> = Mutex::new(());
struct State {
    name: CString,
    _guard: std::sync::MutexGuard<'static, ()>,
}
impl State {
    unsafe fn new() -> Self {
        let guard = SHM.lock().unwrap_or_else(|e| e.into_inner());
        let name = format!("bpftime_nv_test_{}", std::process::id());
        std::env::set_var("BPFTIME_GLOBAL_SHM_NAME", &name);
        bpftime_initialize_global_shm(0);
        assert!(bpftime_global_shm_is_initialized());
        Self {
            name: CString::new(name).unwrap(),
            _guard: guard,
        }
    }
}
impl Drop for State {
    fn drop(&mut self) {
        unsafe {
            bpftime_destroy_global_shm();
            bpftime_rs_shm_remove(self.name.as_ptr());
            std::env::remove_var("BPFTIME_GLOBAL_SHM_NAME");
        }
    }
}

const SIMPLE: &CStr =
    c".version 7.0\n.target sm_75\n.address_size 64\n.visible .entry probe() { ret; }\n";
#[test]
fn compiler_recovers_from_invalid_input() {
    unsafe {
        let api = Compiler::load().unwrap();
        let h = (api.create)();
        assert_ne!(h, 0);
        for src in [SIMPLE, c"invalid", SIMPLE] {
            let ok = src == SIMPLE;
            let rc = (api.compile)(h, src.as_ptr(), [c"--gpu-name=sm_75".as_ptr()].as_ptr(), 1);
            let (mut p, mut n) = (null(), 0);
            assert_eq!((api.program)(h, &mut p, &mut n), 0);
            assert_eq!(rc == 0, ok);
            assert_eq!(CStr::from_ptr((api.error)(h)).is_empty(), ok);
            if ok {
                assert!(n >= 4);
                assert_eq!(std::slice::from_raw_parts(p, 4), b"\x7fELF")
            } else {
                assert_eq!(n, 0)
            }
        }
        (api.destroy)(h);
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
    unsafe {
        let code = passes::direct(&words, "sm_75").unwrap();
        let ptx = std::str::from_utf8(&code).unwrap();
        assert!(ptx.contains(".visible .entry bpf_main"));
        assert!(!ptx.contains(".visible .func bpf_main"));
        assert!(Compiler::load()
            .unwrap()
            .build(&code, "sm_75", false)
            .is_some());
    }
}

unsafe fn create(fd: i32, attr: Attr) -> i32 {
    bpftime_maps_create(fd, c"nv_test".as_ptr(), attr)
}
unsafe fn update(key: &u32, value: &u64) -> i64 {
    bpftime_map_update_elem_with_origin(
        7,
        (key as *const u32).cast(),
        (value as *const u64).cast(),
        0,
        true,
    )
}
unsafe fn lookup(fd: i32, key: &u32) -> *mut u8 {
    bpftime_map_lookup_elem_with_origin(fd, (key as *const u32).cast(), true)
}
#[test]
fn host_array_reopen_and_reuse() {
    unsafe {
        let state = State::new();
        let objects = || {
            std::fs::read_dir("/dev/shm")
                .unwrap()
                .flatten()
                .filter(|f| {
                    f.file_name()
                        .as_encoded_bytes()
                        .starts_with(state.name.as_bytes())
                })
                .count()
        };
        let baseline = objects();
        assert!((1..=2).contains(&baseline));
        let mut a = Attr::default();
        a.kind = 1513;
        a.key = 4;
        a.size = 4;
        a.count = u32::MAX;
        assert!(create(7, a) < 0);
        assert!(maps::bpftime_map_storage(7).is_null());
        assert_eq!(objects(), baseline);
        a.count = 2;
        for kind in [1513, 1512] {
            a.kind = kind;
            assert_eq!(create(7, a), 7);
            assert_eq!(bpftime_map_value_size_from_syscall(7), 4);
            assert!(bpftime_in_shm(maps::bpftime_map_storage(7).cast()));
            let p = lookup(7, &1).cast::<u32>();
            assert!(!p.is_null() && bpftime_in_shm(p.cast()));
            assert_eq!(*p, 0);
            assert_eq!(update(&1, &42), 0);
            assert_eq!(*p, 42);
            let mut len = 0;
            let base = bpftime_state_mapping(&mut len);
            let pid = fork();
            assert!(pid >= 0);
            if pid == 0 {
                bpftime_destroy_global_shm();
                if crate::kernel::mmap(base.cast(), 1, 0, 0x22, -1, 0) != base.cast() {
                    _exit(1)
                }
                bpftime_initialize_global_shm(1);
                let v = lookup(7, &1).cast::<u32>();
                if v.is_null() || *v != 42 || bpftime_state_mapping(&mut len) == base {
                    _exit(2)
                }
                _exit(if update(&1, &43) == 0 { 0 } else { 3 });
            }
            let mut status = 0;
            assert_eq!(waitpid(pid, &mut status, 0), pid);
            assert_eq!(status, 0);
            assert_eq!(*p, 43);
            assert_eq!(bpftime_maps_dup(7, 8), 8);
            assert_eq!(maps::bpftime_map_storage(7), maps::bpftime_map_storage(8));
            bpftime_close(7);
            assert_eq!(lookup(8, &1), p.cast());
            bpftime_close(8);
            assert!(maps::bpftime_map_storage(7).is_null());
            assert_eq!(objects(), baseline);
        }
    }
}

fn array() -> Attr {
    let mut a = Attr::default();
    a.kind = 1503;
    a.key = 4;
    a.size = 8;
    a.count = 16;
    a.threads = 1024;
    a
}
#[test]
fn gpu_ring_polls_the_published_map() {
    unsafe extern "C" fn emit(data: *const u8, len: u64, ctx: *mut ()) {
        if len == 8 {
            *ctx.cast::<u64>() += data.cast::<u64>().read_unaligned();
        }
    }
    unsafe {
        let _state = State::new();
        let mut a = array();
        a.kind = 1527;
        a.threads = 1;
        assert_eq!(create(7, a), 7);
        let ring = maps::descriptors()[7].buffer as *mut u64;
        assert!(!ring.is_null());
        // Publish one record after the head, tail and dirty words.
        ring.add(3).write(8);
        ring.add(4).write(42);
        ring.add(1).write(1);
        let mut sum = 0u64;
        for _ in 0..2 {
            assert_eq!(
                maps::bpftime_gpu_poll_ringbuf(7, (&raw mut sum).cast(), emit),
                0
            );
            assert_eq!(sum, 42);
        }
        bpftime_close(7);
        assert_eq!(
            maps::bpftime_gpu_poll_ringbuf(7, (&raw mut sum).cast(), emit),
            -9
        );
    }
}

unsafe fn available() -> usize {
    let (mut free, mut total) = (0, 0);
    assert_eq!(cuMemGetInfo_v2(&mut free, &mut total), 0);
    free
}
unsafe fn live(p: u64) -> bool {
    let mut owner = 0usize;
    cuPointerGetAttribute((&raw mut owner).cast(), 1, p) == 0
}
#[test]
fn gpu_watcher_stops_before_unmap() {
    unsafe {
        let _state = State::new();
        let ctx = bpftime_gpu_create_attach_state();
        assert!(!ctx.is_null());
        let host = (*ctx).host;
        bpftime_gpu_start_watcher(&*ctx);
        (*host).op = 14;
        (*host).request.store(1, Release);
        for _ in 0..100 {
            if (*host).response.load(Acquire) == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!((*host).response.load(Acquire), 1);
        bpftime_destroy_global_shm();
        (*host).response.store(0, Release);
        (*host).request.store(1, Release);
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!((*host).response.load(Acquire), 0);
        bpftime_gpu_destroy_attach_state(ctx);
    }
}
#[test]
fn gpu_context_and_descriptor_reuse() {
    unsafe {
        let _state = State::new();
        assert_eq!(device::cuInit(0), 0);
        let a = array();
        assert_eq!(create(7, a), 7);
        assert_eq!(update(&0, &42), 0);
        assert_eq!(bpftime_maps_dup(7, 8), 8);
        bpftime_close(7);
        assert_eq!(create(7, a), 7);
        let old = lookup(8, &0);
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
    }
}
#[test]
fn gpu_close_releases_device_buffer() {
    unsafe {
        let _state = State::new();
        let mut a = array();
        a.size = 1 << 20;
        a.count = 256;
        assert_eq!(create(7, a), 7);
        let before = available();
        bpftime_close(7);
        assert!(available() >= before + (128 << 20));
    }
}
#[test]
fn gpu_import_lives_until_final_close() {
    unsafe {
        let importer = std::env::var_os("BPFTIME_TEST_IMPORT").is_some();
        let mut primary = 0;
        let _state = if importer {
            bpftime_initialize_global_shm(1);
            assert_eq!(device::cuInit(0), 0);
            assert_eq!(device::cuDevicePrimaryCtxRetain(&mut primary, 0), 0);
            assert_eq!(device::cuCtxSetCurrent(primary), 0);
            None
        } else {
            let state = State::new();
            assert_eq!(create(7, array()), 7);
            Some(state)
        };
        let p = maps::descriptors()[7].buffer;
        assert!(live(p));
        if importer {
            assert_eq!(bpftime_maps_dup(7, 8), 8);
            bpftime_close(7);
            assert!(live(p));
            bpftime_close(8);
            assert!(!live(p));
            assert_eq!(device::cuDevicePrimaryCtxRelease_v2(0), 0);
            return;
        }
        assert!(std::process::Command::new("/proc/self/exe")
            .args(["--exact", "native::gpu_import_lives_until_final_close"])
            .env("BPFTIME_TEST_IMPORT", "1")
            .status()
            .unwrap()
            .success());
        assert!(live(p));
        bpftime_gpu_before_shm_unmap();
        assert!(!live(p));
    }
}
#[test]
fn gpu_retirement_invalidates_cached_address() {
    unsafe {
        let _state = State::new();
        assert_eq!(create(7, array()), 7);
        let map = maps::bpftime_map_storage(7);
        let p = maps::address(map, false);
        assert!(live(p));
        maps::release(&*map, true);
        assert_eq!(maps::address(map, false), 0);
        assert!(!live(p));
        assert_eq!(maps::address(map, false), 0);
        bpftime_close(7);
    }
}

#[test]
fn bundled_passes_select_and_patch_only_matching_kernels() {
    use passes::{Pass, Pipeline, Probe};
    let mut pipeline = Pipeline {
        passes: unsafe { Pass::discover() },
        compiler: unsafe { Compiler::load().unwrap() },
        cache: Default::default(),
        probes: Default::default(),
    };
    let select = |ty, name| {
        pipeline
            .passes
            .iter()
            .position(|p| p.matches(ty, name))
            .unwrap()
    };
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
        pipeline.probes.insert(
            1,
            Probe {
                program: c"probe".to_owned(),
                kernels: vec![kernel.into()],
                words,
                pass,
            },
        );
        unsafe { pipeline.patch(ptx.into()) }
    };
    for (pass, function) in [(entry, "__probe_func__k"), (ret, "__retprobe_func__k")] {
        assert!(run(pass, "missing", vec![u64::MAX]).is_none());
        let (text, changed) = run(pass, "k", vec![0xb7, 0x95]).unwrap();
        assert!(changed.contains("k") && text.contains(&format!("call {function}")));
    }
    for (words, reads) in [
        (vec![0xb7, 0x95], false),
        (vec![0x1071, 0x95], true),
        (vec![0x7000001b7, 0x10bf, 0x95], false),
        (vec![0x10215, 0x7000001b7, 0x10bf, 0x95], true),
    ] {
        let (text, _) = run(capture, "k", words).unwrap();
        let body = text.split_once("__memcapture__1").unwrap().1;
        assert!(body.contains("call __memcapture__1;"));
        assert_eq!(
            body.lines()
                .any(|line| line.trim_start().starts_with("st.u64")
                    || line.trim_start().starts_with("st.local.u64")),
            reads
        );
    }
}
