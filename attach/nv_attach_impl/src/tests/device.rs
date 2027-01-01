use super::*;
use std::vec::Vec;

#[cfg(not(native))]
static TEST_VIEWS: [BoundedLock<Option<Shared<View>>>; 16] = [const { BoundedLock::new(None) }; 16];

#[cfg(not(native))]
pub(crate) fn publish_test_view(slot: usize, token: u64, base: u64) {
    let mut view = View::default();
    view.base = base;
    let shared = Shared::try_new(view).expect("shared view");
    HIGH_SLOT.fetch_max(slot + 1, Release);
    TEST_VIEWS[slot]
        .try_lock(|entry| *entry = Some(shared.clone()))
        .expect("lock state");
    VIEWS[slot]
        .try_lock(|entry| *entry = SlotState::Device(token, shared))
        .expect("lock state");
    STATES[slot].store(token, Release);
}

#[cfg(not(native))]
pub(crate) fn view_released(slot: usize) -> bool {
    STATES[slot].load(Acquire) == 0
        && VIEWS[slot].try_read(|entry| matches!(*entry, SlotState::Empty)) == Some(true)
        && TEST_VIEWS[slot]
            .try_read(|held| held.as_ref().is_none_or(|item| item.strong_count() == 1))
            == Some(true)
}

#[test]
fn failed_import_rolls_back_importing_claim() {
    let mut map = Map::default();
    map.slot = 15;
    map.token = 76;
    assert!(with_view(&map, true, |_| ()).is_none());
    assert_eq!(STATES[15].load(Acquire), 0);
}

#[cfg(not(native))]
#[test]
fn reimport_reclaims_stale_generation_and_respects_inflight_claim() {
    publish_test_view(14, 70, 0x1000);
    let mut map = Map::default();
    map.slot = 14;
    map.token = 72;
    assert!(with_view(&map, true, |_| ()).is_none());
    assert_eq!(STATES[14].load(Acquire), 0);
    STATES[14].store(71, Release);
    assert!(with_view(&map, true, |_| ()).is_none());
    assert_eq!(STATES[14].load(Acquire), 71);
    STATES[14].store(0, Release);
    release(14, 70);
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
        .expect("open file");
    file.write_all(&[1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18])
        .expect("write file");
    let (view, base) = KernelMap::from_file_for_test(file, 4096).expect("map file");
    let _ = std::fs::remove_file("/tmp/bpftime_kv_test");
    let scratch = [const { std::sync::atomic::AtomicU8::new(0xAA) }; 8];
    let read = |slice: &[std::sync::atomic::AtomicU8]| {
        slice
            .iter()
            .map(|byte| byte.load(Relaxed))
            .collect::<Vec<_>>()
    };
    let entry = view
        .access(&scratch, 1, bpftime_runtime::MapOp::Lookup)
        .expect("lookup entry");
    assert_eq!(entry.as_ptr() as usize, base + 8);
    assert_ne!(entry.as_ptr(), scratch.as_ptr());
    assert_eq!(read(entry), [11, 12, 13, 14, 15, 16, 17, 18]);
    let next = [9u8; 8];
    for (op, want) in [
        (bpftime_runtime::MapOp::Update(Some(&next), 0), next),
        (bpftime_runtime::MapOp::Delete, [0; 8]),
    ] {
        let got = view.access(&scratch, 1, op).expect("access entry");
        assert_eq!((got.as_ptr(), read(got)), (entry.as_ptr(), want.to_vec()));
    }
    assert_eq!(read(&scratch), [0xAA; 8]);
}
