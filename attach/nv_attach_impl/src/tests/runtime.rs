use super::*;
use std::vec::Vec;

#[cfg(all(test, not(native)))]
#[test]
fn second_probe_preserves_driver_modules_and_functions() {
    let mut session = Session::default();
    let mut probes = Probes::new();
    let probe = |kernel: &[u8]| Probe {
        program: CStrBuf::from_bytes(b"probe").expect("program"),
        kernels: Bytes::from_slice(kernel).expect("kernels"),
        words: Buf::new(),
        attach_type: 8,
    };
    session
        .add_probe(&mut probes, 1, probe(b"k"))
        .expect("first probe");
    session.loaded = true;
    let mut mods = Buf::new();
    mods.push(Module(11)).expect("push mod");
    session
        .driver_modules
        .insert(10, mods)
        .expect("driver modules");
    session
        .driver_functions
        .insert(20, (10, Some(21)))
        .expect("driver functions");
    session
        .add_probe(&mut probes, 2, probe(b"other"))
        .expect("second probe");
    assert_eq!(probes.len(), 2);
    assert!(!session.loaded);
    assert_eq!(
        session.driver_modules.get(&10).expect("driver module")[0].0,
        11
    );
    assert_eq!(session.driver_functions.get(&20), Some(&(10, Some(21))));
}

#[test]
fn reports_only_unpatched_probe_kernels() {
    let mut probes = Probes::new();
    probes
        .insert(
            1,
            Probe {
                program: CStrBuf::from_bytes(b"probe").expect("program"),
                kernels: Bytes::from_slice(b"first,late").expect("kernels"),
                words: Buf::new(),
                attach_type: 8,
            },
        )
        .expect("probe insert");
    let mut patched = Table::new();
    patched
        .insert(Bytes::from_slice(b"first").expect("patched"), ())
        .expect("patched insert");
    assert_eq!(
        missing(&probes, &patched).collect::<Vec<_>>(),
        [(c"probe", b"late".as_slice())]
    );
}

#[cfg(all(test, native))]
#[test]
fn backend_can_register_again_after_teardown() {
    struct OtherBackend;
    impl bpftime_runtime::MapBackend for OtherBackend {}
    static OTHER: OtherBackend = OtherBackend;
    let _lock = crate::native::SHM.lock().expect("lock SHM");
    assert!(crate::register());
    assert!(!bpftime_runtime::register_map_backend(true, &OTHER));
    for _ in 0..2 {
        let raw = bpftime_attach_ctx_create();
        assert!(!raw.is_null());
        let ctx = core::mem::DropGuard::new(raw, |raw| _ = close_context(raw));
        assert_eq!(crate::bpftime_cuda_factory(raw), 0);
        assert!(ACTIVE.try_read(Option::is_some) == Some(true));
        drop(ctx);
        assert!(ACTIVE.try_read(Option::is_none) == Some(true));
    }
}
