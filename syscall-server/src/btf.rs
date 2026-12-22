// SPDX-License-Identifier: MIT
use super::*;

#[forbid(unsafe_code)]
fn word(b: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_ne_bytes(b.get(i..i + 4)?.try_into().ok()?) as usize)
}

#[forbid(unsafe_code)]
fn layout(b: &[u8]) -> Option<u64> {
    if word(b, 0)? & 0xffffff != 0x01eb9f {
        return None;
    }
    let data = b.get(word(b, 4)?..)?;
    let types = data.get(word(b, 8)?..)?.get(..word(b, 12)?)?;
    let strings = data.get(word(b, 16)?..)?.get(..word(b, 20)?)?;
    let name = |r: &[u8]| CStr::from_bytes_until_nul(strings.get(word(r, 0)?..)?).ok();
    // Type IDs start at one. Only descend along the requested member path.
    let member = |id: usize, key: &CStr| {
        let mut rest = types;
        for i in 1.. {
            let info = word(rest, 4)?;
            let n = info & 0xffff;
            let kind = (info >> 24) & 31;
            let len = match kind {
                1 | 14 | 17 => 4,
                3 => 12,
                4 | 5 | 15 | 19 => 12 * n,
                6 | 13 => 8 * n,
                2 | 7..=12 | 16 | 18 => 0,
                _ => return None,
            };
            let payload = rest.get(12..12 + len)?;
            if matches!(kind, 4 | 5)
                && (id == i || id == 0 && n > 0 && name(rest)? == c"task_struct")
            {
                let m = payload
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .find(|m| name(*m) == Some(key))?;
                let bits = word(m, 8)?;
                if bits % 8 != 0 || (info >> 31 != 0 && bits >> 24 != 0) {
                    return None;
                }
                return Some((bits / 8, word(m, 4)?));
            }
            rest = rest.get(12 + len..)?;
        }
        None
    };
    let (thread, ty) = member(0, c"thread")?;
    let tp = if X86 {
        member(ty, c"fsbase")?.0
    } else {
        let (uw, inner) = member(ty, c"uw").unwrap_or((0, ty));
        uw + member(inner, c"tp_value")?.0
    };
    let fields = [
        member(0, c"stack")?.0,
        thread + tp,
        member(0, c"pid")?.0,
        member(0, c"tgid")?.0,
    ];
    fields.into_iter().rev().try_fold(0u64, |v, off| {
        (off <= 65528).then_some((v << 16) | off as u64)
    })
}

pub(super) fn task_offsets() -> Option<u64> {
    let fd = open_cstr(c"/sys/kernel/btf/vmlinux", 0, 0).ok()?;
    let len = Stat::fd(fd.0)?.size();
    unsafe {
        let p = raw(MMAP, 0, len as i64, 3, 0x22, -1, 0);
        if p <= 0 {
            return None;
        }
        let buf = core::slice::from_raw_parts_mut(p as *mut u8, len);
        let result = utils::read_all(&fd, buf)
            .ok()
            .and_then(|n| layout(buf.get(..n)?));
        raw(MUNMAP, p, len as i64, 0, 0, 0, 0);
        result
    }
}

#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn host_task_layout() {
    if open_cstr(c"/sys/kernel/btf/vmlinux", 0, 0).is_ok() {
        let offsets = task_offsets().unwrap();
        assert_ne!(offsets >> 32, 0);
        assert_ne!((offsets >> 16) as u16, 0);
    }
    assert_eq!(layout(&[0x9f, 0xeb, 1, 0]), None);
}
