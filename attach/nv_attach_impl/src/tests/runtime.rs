use super::*;
#[cfg(all(test, not(native)))]
#[test]
fn second_probe_preserves_driver_modules_and_functions() {
    let mut session = Session::default();
    let mut probes = ptx::Probes::new();
    let probe = |kernel: &str| ptx::Probe {
        program: c"probe".to_owned(),
        kernels: vec![kernel.into()],
        words: vec![],
        pass: 0,
    };
    session.add_probe(&mut probes, 1, probe("k"));
    session.loaded = true;
    session.driver_modules.insert(10, vec![Module(11)]);
    session.driver_functions.insert(20, (10, Some(21)));
    session.add_probe(&mut probes, 2, probe("other"));
    assert_eq!(probes.len(), 2);
    assert!(!session.loaded);
    assert_eq!(session.driver_modules[&10][0].0, 11);
    assert_eq!(session.driver_functions[&20], (10, Some(21)));
}

#[test]
fn reports_only_unpatched_probe_kernels() {
    let mut probes = ptx::Probes::new();
    probes.insert(
        1,
        ptx::Probe {
            program: c"probe".to_owned(),
            kernels: vec!["first".into(), "late".into()],
            words: vec![],
            pass: 0,
        },
    );
    let patched = HashSet::from(["first".into()]);
    assert_eq!(
        missing(&probes, &patched).collect::<Vec<_>>(),
        [(c"probe", "late")]
    );
}

#[cfg(all(test, native))]
#[allow(unsafe_code)]
#[test]
fn backend_can_register_again_after_teardown() {
    unsafe {
        let _lock = crate::native::SHM.lock().unwrap();
        static OTHER: crate::DeviceHooks = crate::DeviceHooks { ..crate::HOOKS };
        assert!(crate::register());
        assert!(!bpftime_runtime::install_device_hooks(&OTHER));
        for _ in 0..2 {
            let raw = bpftime_attach_ctx_create();
            assert!(!raw.is_null());
            let ctx = crate::OnDrop(move || {
                close_context(raw);
            });
            assert_eq!(crate::bpftime_cuda_factory(raw), 0);
            assert!(ACTIVE
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|b| b.read().unwrap().is_some()));
            drop(ctx);
            assert!(ACTIVE.lock().unwrap().is_none());
        }
    }
}
