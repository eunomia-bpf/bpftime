use super::*;
use std::{vec, vec::Vec};
#[repr(C, align(8))]
struct Aligned<const N: usize>([AtomicU8; N]);
#[cfg(test)]
fn drain_values<const N: usize>(ring: &mut [u64], stride: usize, entries: usize) -> Vec<u64> {
    let (bytes, mut values) = (ring_thread_bytes(stride, entries).expect("layout"), vec![]);
    let threads = std::mem::size_of_val(ring) / bytes;
    let map = Map {
        stride,
        entries,
        threads,
        ..Map::default()
    };
    let buf = Aligned([const { AtomicU8::new(0) }; N]);
    for (dst, byte) in buf
        .0
        .iter()
        .zip(ring.iter().flat_map(|word| word.to_ne_bytes()))
    {
        dst.store(byte, Relaxed);
    }
    drain(&map, &buf.0, |rec| {
        assert_eq!(rec.len(), stride - 8);
        values.push(match rec.len() {
            4 => u64::from(u32::from_ne_bytes(rec.try_into().expect("four bytes"))),
            8 => u64::from_ne_bytes(rec.try_into().expect("eight bytes")),
            _ => unreachable!(),
        });
    });
    for (word, chunk) in ring.iter_mut().zip(buf.0.as_chunks::<8>().0) {
        *word = u64::from_ne_bytes(std::array::from_fn(|idx| chunk[idx].load(Relaxed)));
    }
    values
}
#[test]
fn ring_wrap_and_dirty_thread() {
    let mut ring = [2, 3, 0, 8, 42, 8, 0, 0, 1, 1, 8, 27, 8, 0];
    assert_eq!(
        (drain_values::<112>(&mut ring, 16, 2), ring[0], ring[7]),
        (vec![42], 3, 0)
    );
}
#[test]
fn ring_drains_every_thread_with_one_four_byte_value() {
    let mut ring = [[0, 1, 0, 4, 11], [0, 1, 0, 4, 22], [0, 1, 0, 4, 33]];
    assert_eq!(
        (
            drain_values::<120>(ring.as_flattened_mut(), 12, 1),
            ring.map(|t| t[0])
        ),
        (vec![11, 22, 33], [1, 1, 1])
    );
}
#[cfg(not(native))]
#[test]
fn address_during_transfer_and_retirement() {
    let map = Map {
        kind: DEVICE,
        token: 4,
        slot: 7,
        entries: 1,
        threads: 1,
        stride: 8,
        key_size: 4,
        handle: Handle::default(),
        retired: AtomicU8::new(0),
        id: 0,
    };
    device::publish_test_view(map.slot, map.token, 0x1000);
    let address = || map.view(true, |v| v.base).unwrap_or(0);
    let result = map.view(false, |v| {
        std::thread::scope(|s| assert_eq!(s.spawn(address).join().expect("join worker"), 0x1000));
        release(&map, true);
        assert_eq!(address(), 0);
        assert!(!device::view_released(map.slot));
        assert_eq!(v.base, 0x1000);
    });
    assert_eq!(result, None);
    assert!(device::view_released(map.slot));
}
#[test]
fn kernel_map_next_key_and_create_validation() {
    let map = |id, key_size| Map {
        kind: KERNEL,
        entries: 3,
        stride: 8,
        key_size,
        id,
        ..Map::default()
    };
    for id in [0, 42] {
        let (m, mut cur, mut seen) = (map(id, 4), None, Vec::new());
        while let Ok(next) = m.next_idx(cur) {
            seen.push(next);
            cur = Some(next as usize);
        }
        assert_eq!(
            (seen, m.next_idx(Some(2)), m.next_idx(Some(99))),
            (vec![0, 1, 2], Err(-ENOENT), Ok(0))
        );
    }
    assert_eq!(map(0, 2).next_idx(None), Err(-EINVAL));
    let short = MapAttr {
        ty: DEVICE as i32,
        key_size: 2,
        value_size: 8,
        max_ents: 4,
        ..Default::default()
    };
    let overflow = MapAttr {
        ty: KERNEL as i32,
        key_size: 4,
        value_size: u32::MAX,
        max_ents: u32::MAX,
        ..Default::default()
    };
    assert_eq!(
        (
            check_create(1, &short).map(|_| ()),
            check_create(1, &overflow).map(|_| ()),
            check_create(
                1,
                &MapAttr {
                    ty: HASH as i32,
                    ..short
                }
            )
            .map(|_| ()),
            check_create(-1, &short).map(|_| ()),
        ),
        (Err(-EINVAL), Err(E2BIG), Ok(()), Err(EBADF))
    );
}
