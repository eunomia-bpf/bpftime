use super::*;

#[cfg(not(native))]
static TEST_WEAKS: [Mutex<Option<std::sync::Weak<View>>>; 16] = [const { Mutex::new(None) }; 16];

#[cfg(not(native))]
pub(crate) fn publish_test_view(slot: usize, token: u64, base: u64) {
    let mut view = View::default();
    view.base = base;
    let arc = Arc::new(view);
    HIGH_SLOT.fetch_max(slot + 1, Release);
    *TEST_WEAKS[slot].lock().unwrap() = Some(Arc::downgrade(&arc));
    *VIEWS[slot].lock().unwrap() = SlotState::Device(token, arc);
}

#[cfg(not(native))]
pub(crate) fn view_released(slot: usize) -> bool {
    matches!(*VIEWS[slot].lock().unwrap(), SlotState::Empty)
        && TEST_WEAKS[slot]
            .lock()
            .unwrap()
            .as_ref()
            .is_none_or(|weak| weak.strong_count() == 0)
}

#[test]
fn mapped_external_kernel_lookup_returns_region_pointer() {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open("/tmp/bpftime_kv_test")
        .unwrap();
    file.write_all(&[1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18])
        .unwrap();
    let region = unsafe { MappedRegion::map(0, 4096, 3, 1, file.as_raw_fd()) }.unwrap();
    let base = region.as_ptr() as usize;
    let _ = std::fs::remove_file("/tmp/bpftime_kv_test");
    let view = KernelView {
        fd: file.into(),
        region: Some(region),
        bytes: 4096,
        registered: OnceLock::new(),
    };
    let scratch = [const { AtomicU8::new(0xAA) }; 8];
    let read = |slice: &[AtomicU8]| {
        slice
            .iter()
            .map(|byte| byte.load(Relaxed))
            .collect::<Vec<_>>()
    };
    let entry = view.access(&scratch, 1, MapOp::Lookup).unwrap();
    assert_eq!(entry.as_ptr() as usize, base + 8);
    assert_ne!(entry.as_ptr(), scratch.as_ptr());
    assert_eq!(read(entry), [11, 12, 13, 14, 15, 16, 17, 18]);
    let next = [9u8; 8];
    for (op, want) in [
        (MapOp::Update(Some(&next), 0), next),
        (MapOp::Delete, [0; 8]),
    ] {
        let got = view.access(&scratch, 1, op).unwrap();
        assert_eq!((got.as_ptr(), read(got)), (entry.as_ptr(), want.to_vec()));
    }
    assert_eq!(read(&scratch), [0xAA; 8]);
}
