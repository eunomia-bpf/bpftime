// SPDX-License-Identifier: MIT
use super::*;
use std::{format, string::String};

unsafe fn drain() -> String {
    let mut records: [LogRecord; 64] = core::mem::zeroed();
    let n = bpftime_shm_log_ring_drain(records.as_mut_ptr(), 64);
    records[..n]
        .iter()
        .filter(|r| r.level < 0)
        .map(|r| core::str::from_utf8(&r.data[..r.len as usize]).unwrap())
        .collect()
}

fn addr(s: &CStr) -> u64 {
    s.as_ptr() as u64
}
fn size(s: &CStr) -> u64 {
    s.to_bytes_with_nul().len() as u64
}

#[test]
fn trace_overflow_reuse_and_registers() {
    shared(|| unsafe {
        drain();
        let fmt = c"record=%d\n";
        for _ in 0..2 {
            for i in 0..1024 {
                bpftime_trace_printk(addr(fmt), size(fmt), i, 0, 0);
            }
            let expected: String = (0..64).map(|i| format!("record={i}\n")).collect();
            assert_eq!(drain(), expected);
            assert!(drain().is_empty());
        }
        // All three registers must survive the fixed Darwin arm64 ABI.
        let fmt = c"p1=%llu p2=%llu p3=%llu\n";
        assert_eq!(
            bpftime_trace_printk(addr(fmt), size(fmt), 1122334455, 2233445566, 3344556677),
            size(c"p1=1122334455 p2=2233445566 p3=3344556677\n") - 1
        );
        assert_eq!(drain(), "p1=1122334455 p2=2233445566 p3=3344556677\n");
        let fmt = c"%.3s:%s!";
        let rc = preserves_errno(1, || {
            bpftime_trace_printk(addr(fmt), size(fmt), addr(c"comm"), 1, 0)
        });
        assert_eq!(rc, 5);
        assert_eq!(drain(), "com:!");
        let print = |f: &CStr| bpftime_trace_printk(addr(f), size(f), 1, 2, 3) as i64;
        assert_eq!(print(c"%n"), -EINVAL);
        let mut long = [b'x'; 1010];
        long[1009] = 0;
        assert_eq!(
            print(CStr::from_bytes_with_nul(&long).unwrap()),
            -sys::ENOSPC
        );
        assert!(drain().is_empty());
        let fmt = c"%+06i %#06x %#.4o %#zX %ld %p %-.3s!";
        let values = [0xffffffff, 0xab, 9, u64::MAX, 1 << 63, 0x42, addr(c"comm")];
        let expected = "-00001 0x00ab 0011 0XFFFFFFFFFFFFFFFF -9223372036854775808 0x42 com!";
        let ret = bpftime_trace_vprintk(addr(fmt), size(fmt), values.as_ptr() as u64, 56);
        assert_eq!(ret, expected.len() as u64);
        assert_eq!(drain(), expected);
    })
}

#[test]
fn argument_arrays_and_truncation() {
    unsafe {
        let fmt = c"%d %s %llx %5u %c";
        let args = [(-7i64) as u64, addr(c"comm"), 0xabc, 42, b'z' as u64];
        let p = args.as_ptr() as u64;
        let mut buf = [0u8; 32];
        let out = buf.as_mut_ptr() as u64;
        let length = size(c"-7 comm abc    42 z");
        assert_eq!(bpftime_snprintf(out, 8, addr(fmt), p, 40), length);
        assert_eq!(&buf[..8], b"-7 comm\0");
        assert_eq!(bpftime_snprintf(0, 0, addr(fmt), p, 40), length);
        let values = [15u64, 42, 1 << 32];
        let text = c"17 0x2a 4294967296";
        assert_eq!(
            bpftime_snprintf(out, 32, addr(c"%o %#x %zu"), values.as_ptr() as u64, 24),
            size(text)
        );
        assert_eq!(CStr::from_bytes_until_nul(&buf).unwrap(), text);
        assert_eq!(bpftime_snprintf(out, 8, addr(c"%% %04llX"), p + 16, 8), 7);
        assert_eq!(&buf[..7], b"% 0ABC\0");

        buf[..6].copy_from_slice(b"x%s%d\0");
        let words = [out + 2, 42];
        assert_eq!(
            bpftime_snprintf(out + 1, 7, out, words.as_ptr() as u64, 16),
            7
        );
        assert_eq!(&buf[1..8], b"xs%d42\0");
        let mut words = [12u64, 34];
        let p2 = words.as_mut_ptr() as u64;
        assert_eq!(bpftime_snprintf(p2 + 7, 4, addr(c"%d%d"), p2, 16), 5);
        assert_eq!((words[1] as u16).to_ne_bytes(), *b"23");
        assert_eq!(bpftime_snprintf(out, 1, addr(c"abc"), 0, 0), 4);
        assert_eq!(buf[0], 0);
        let mut wide = [0xa5; 2100];
        let dst = wide.as_mut_ptr() as u64;
        assert_eq!(bpftime_snprintf(dst, 1026, addr(c"%1026d"), p, 8), 1027);
        assert_eq!(&wide[1024..1027], &[b'-', 0, 0xa5]);
        let mut literal = [b'x'; 1026];
        literal[1025] = 0;
        assert_eq!(
            bpftime_snprintf(dst, 2100, literal.as_ptr() as u64, dst + 8, 0),
            1026
        );
        assert_eq!(&wide[..1026], &literal);
        let many = [0u64; 13];
        for trace in [false, true] {
            let reject = |f: &CStr, data, len| {
                let rc = if trace {
                    bpftime_trace_vprintk(addr(f), size(f), data, len)
                } else {
                    bpftime_snprintf(out, 8, addr(f), data, len)
                };
                assert_eq!(rc as i64, -EINVAL, "{f:?}");
            };
            reject(fmt, p, 12);
            reject(c"%d", many.as_ptr() as u64, 104);
            reject(c"%d", 0, 8);
            reject(fmt, p, 32);
            reject(c"%n", p, 8);
            reject(c"%*d", p, 16);
            reject(c"%ls", p, 8);
            if trace {
                for f in [
                    c"%1$d",
                    c"%.*s",
                    c"%257d",
                    c"%.257s",
                    c"%#u",
                    c"%99999999999999999x",
                ] {
                    reject(f, p, 8);
                }
                assert_eq!(bpftime_trace_vprintk(addr(c"%d"), 2, p, 8) as i64, -EINVAL);
            } else {
                reject(c"%pK", p, 8);
                reject(c"%d", u64::MAX, 8);
            }
        }
    }
}
