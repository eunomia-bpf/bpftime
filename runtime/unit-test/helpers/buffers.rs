// SPDX-License-Identifier: MIT
use super::*;

#[test]
fn xdp_adjustments() {
    unsafe {
        for (head, len, delta, start, payload) in [(64, 128, -16, 48, 64), (8, 96, -32, 0, 0)] {
            let mut buf: [u8; 256] = core::array::from_fn(|i| (i % 251) as u8);
            let original = buf;
            let p = buf.as_mut_ptr() as u64;
            let mut x = [p + head, p + head + len, 0, 0, p, p + head + len + 64];
            assert_eq!(bpftime_xdp_adjust_head(&mut x, delta), 0);
            assert_eq!((x[0], x[1]), (p + start, p + head + len));
            assert_eq!(
                buf[payload..payload + len as usize],
                original[head as usize..(head + len) as usize]
            );
        }
        let mut buf: [u8; 136] = core::array::from_fn(|i| i as u8);
        let mut expected = buf;
        let p = buf.as_mut_ptr() as u64;
        assert_eq!(
            bpftime_xdp_adjust_head(&mut [p + 8, p + 68, 0, 0, p, p + 32], -16),
            -EINVAL
        );
        let mut x = [p + 8, p + 72, 0, 0, p, p + 136];
        for (delta, rc, end) in [(65, -EINVAL, 72), (0, 0, 72), (-8, 0, 64), (16, 0, 80)] {
            assert_eq!(bpftime_xdp_adjust_tail(&mut x, delta), rc);
            assert_eq!(x[1], p + end);
            if delta == 16 {
                expected[64..80].fill(0);
            }
            assert_eq!(buf, expected);
        }
    }
}

unsafe fn map(ty: i32, key_size: u32, value_size: u32, max_ents: u32) -> i32 {
    let attr = MapAttr {
        ty,
        key_size,
        value_size,
        max_ents,
        ..core::mem::zeroed()
    };
    let fd = bpftime_maps_create(-1, c"test".as_ptr(), attr);
    assert!(fd >= 0, "{fd}");
    fd
}

#[cfg(target_os = "linux")]
#[test]
fn ring_tail_wrap() {
    extern "C" fn drain(ctx: Ptr, data: Ptr, len: usize) -> i32 {
        unsafe {
            let next = &mut *ctx.cast::<u64>();
            if len != 48 || data.cast::<u64>().read() != *next {
                return -1;
            }
            *next += 1;
        }
        0
    }
    shared(|| unsafe {
        let fd = map(dispatch::RINGBUF, 0, 0, 4096);
        let rb = fd as u64;
        let query = |flag| bpf_ringbuf_query(rb, flag, 0, 0, 0);
        let mut received = 0u64;
        let ctx = (&raw mut received).cast();
        // 73 * (48 payload + 8 header) leaves just the header at the tail.
        for seq in 0..200 {
            let sample = [seq, 0u64, 0, 0, 0, 0];
            let len = core::mem::size_of_val(&sample) as u64;
            if seq % 2 == 1 {
                assert_eq!(bpf_ringbuf_output(rb, sample.as_ptr() as u64, len, 1, 0), 0);
            } else {
                let p = bpf_ringbuf_reserve(rb, len, 0, 0, 0);
                assert_ne!(p, 0);
                assert!(segment::bounds(p, len));
                assert_eq!(
                    bpftime_probe_write_user(
                        p as usize,
                        sample.as_ptr() as usize,
                        len as isize,
                        0,
                        0
                    ),
                    0
                );
                assert_eq!(bpf_ringbuf_submit(p, 0, 0, 0, 0), 0);
            }
            let prod = query(3);
            assert!(prod >= query(2) + 56);
            assert_eq!(query(0), prod - query(2));
            assert_eq!(bpftime_poll_from_ringbuf(fd, ctx, Some(drain)), 1);
            assert_eq!(received, seq + 1);
            assert_eq!((query(2), query(0)), (prod, 0));
        }
        let p = bpf_ringbuf_reserve(rb, 48, 0, 0, 0);
        assert_ne!(p, 0);
        assert_eq!(bpf_ringbuf_discard(p, 0, 0, 0, 0), 0);
        assert_eq!(bpftime_poll_from_ringbuf(fd, ctx, Some(drain)), 0);
        assert_eq!(bpf_ringbuf_submit(8, 0, 0, 0, 0) as i64, -EINVAL);
        assert_eq!((query(0), query(1), query(99)), (0, 4096, 0));
        assert_eq!(bpf_ringbuf_query(rb + 1, 1, 0, 0, 0), 0);
        bpftime_close(fd);
    })
}

#[test]
fn stack_walk_and_collisions() {
    // The test backend supplies only frames. The runtime owns the walk,
    // byte limits, stack map storage and collision policy.
    unsafe extern "C" fn walk(obj: Ptr, out: *mut u64, cap: usize) -> i32 {
        let frames = &*obj.cast::<std::vec::Vec<u64>>();
        let n = frames.len().min(cap);
        copy_nonoverlapping(frames.as_ptr(), out, n);
        n as i32
    }
    shared(|| unsafe {
        // Install only a stack provider. No program or VM is needed for a walk.
        let mut ctx: Context = core::mem::zeroed();
        let (a, b, c) = (
            0x1111111111111111u64,
            0x2222222222222222u64,
            0x3333333333333333u64,
        );
        let mut frames = std::vec![a, b, c];
        ctx.backends[0].ops.stack = Some(walk);
        ctx.backends[0].object = (&raw mut frames).cast();
        assert_eq!(ctx.registry.publish(&[6], 0), 0);
        GLOBAL.store(&raw mut ctx, Release);
        const USER: u64 = 256;
        assert_eq!(bpftime_get_stack(0, 0, 0, USER | 2048, 0), -ENOTSUP);
        let capture = |size, skip, rc, expected: &[u64]| {
            let mut buf = [u64::MAX; 4];
            assert_eq!(
                bpftime_get_stack(0, buf.as_mut_ptr() as u64, size, USER | skip, 0),
                rc
            );
            assert_eq!(&buf[..expected.len()], expected);
        };
        capture(32, 0, 24, &[a, b, c, 0]);
        capture(16, 0, 16, &[a, b, u64::MAX]);
        capture(24, 1, 16, &[b, c, 0]);
        frames.pop();
        let mut partial = [255u8; 15];
        assert_eq!(
            bpftime_get_stack(0, partial.as_mut_ptr() as u64, 15, USER, 0),
            -EINVAL
        );
        assert_eq!(partial, [0; 15]);
        capture(16, 3, -EFAULT, &[0, 0]);
        frames.clear();
        let mut logs: [LogRecord; 64] = core::mem::zeroed();
        bpftime_shm_log_ring_drain(logs.as_mut_ptr(), 64);
        capture(16, 0, 0, &[0, 0]);
        assert_eq!(bpftime_shm_log_ring_drain(logs.as_mut_ptr(), 64), 0);
        let fd = map(dispatch::STACK_TRACE, 4, 64, 1);
        frames.extend([0xaaaa0001, 0xbbbb0002, 0xcccc0003]);
        capture(32, 1, 16, &frames[1..]);
        let stack_id = |flags| bpftime_get_stackid(0, fd as u64, USER | flags, 0, 0);
        let sid = stack_id(1);
        assert!(sid >= 0);
        let stored = || {
            let key = sid as u32;
            let p = bpftime_map_lookup_elem(fd, (&raw const key).cast());
            assert!(!p.is_null());
            let mut frame = 0u64;
            let len = size_of::<u64>();
            assert!(segment::bounds(p as u64, len as u64));
            assert_eq!(
                bpftime_probe_read((&raw mut frame) as usize, len as isize, p as usize, 0, 0),
                0
            );
            frame
        };
        frames[1] += 1;
        assert_eq!(stack_id(1), -sys::EEXIST);
        assert_eq!(stack_id(512 | 1), sid);
        assert_eq!(stored(), 0xbbbb0002);
        assert_eq!(stack_id(1024 | 1), sid);
        assert_eq!(stored(), frames[1]);
        frames.clear();
        assert!(stack_id(1024) >= 0);
        GLOBAL.store(null_mut(), Release);
        bpftime_close(fd);
    })
}
