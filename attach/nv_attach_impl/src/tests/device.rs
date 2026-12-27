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
        registered: AtomicU8::new(0),
    };
    let mut scratch = [0xAAu8; 8];
    let ptr = view.access(&mut scratch, 1, Op::Lookup).unwrap();
    unsafe {
        assert!(
            ptr == (base + 8) as Data
                && ptr != scratch.as_mut_ptr()
                && std::slice::from_raw_parts(ptr, 8) == [11, 12, 13, 14, 15, 16, 17, 18]
        );
        let next = [9u8; 8];
        assert_eq!(
            view.access(&mut scratch, 1, Op::Update(&next, 0)).unwrap(),
            ptr
        );
        assert_eq!(std::slice::from_raw_parts(ptr, 8), next);
        assert_eq!(view.access(&mut scratch, 1, Op::Delete).unwrap(), ptr);
        assert_eq!(std::slice::from_raw_parts(ptr, 8), [0u8; 8]);
    }
    assert_eq!(scratch, [0xAAu8; 8]);
}
