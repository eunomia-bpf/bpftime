// SPDX-License-Identifier: MIT
//! Borrowed, native-endian kernel BTF. Type IDs start at one.

use core::ffi::CStr;

pub const VMLINUX: &CStr = c"/sys/kernel/btf/vmlinux";

pub fn with_btf<T>(path: &CStr, visit: impl FnOnce(&Btf<'_>) -> T) -> Option<T> {
    super::linux::with_bytes(path, |bytes| Btf::parse(bytes).as_ref().map(visit))
}

fn word(b: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_ne_bytes(b.get(i..i + 4)?.try_into().ok()?) as usize)
}

pub struct Btf<'a> {
    types: &'a [u8],
    strings: &'a [u8],
}

struct Type<'a> {
    record: &'a [u8],
    kind: usize,
    info: usize,
}

const MAX_DEPTH: usize = 16;

impl<'a> Btf<'a> {
    pub fn parse(b: &'a [u8]) -> Option<Self> {
        if word(b, 0)? & 0xffffff != 0x01eb9f || word(b, 4)? < 24 {
            return None;
        }
        let data = b.get(word(b, 4)?..)?;
        Some(Self {
            types: data.get(word(b, 8)?..)?.get(..word(b, 12)?)?,
            strings: data.get(word(b, 16)?..)?.get(..word(b, 20)?)?,
        })
    }

    fn name(&self, record: &[u8]) -> Option<&CStr> {
        CStr::from_bytes_until_nul(self.strings.get(word(record, 0)?..)?).ok()
    }

    fn records(&self) -> impl Iterator<Item = Type<'a>> {
        let mut rest = self.types;
        core::iter::from_fn(move || {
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
            let (record, next) = rest.split_at_checked(12 + len)?;
            rest = next;
            Some(Type { record, kind, info })
        })
    }

    fn find(&self, kind: usize, name: &CStr) -> Option<usize> {
        self.records()
            .position(|t| t.kind == kind && self.name(t.record) == Some(name))
            .map(|i| i + 1)
    }

    pub fn function(&self, name: &CStr) -> Option<usize> {
        self.find(12, name)
    }

    pub fn structure(&self, name: &CStr) -> Option<usize> {
        self.find(4, name)
    }

    fn resolve(&self, mut id: usize) -> Option<Type<'a>> {
        for _ in 0..=MAX_DEPTH {
            let t = self.records().nth(id.checked_sub(1)?)?;
            match t.kind {
                // typedef, volatile, const, restrict, type tag
                8..=11 | 18 => id = word(t.record, 8)?,
                _ => return Some(t),
            }
        }
        None
    }

    pub fn size(&self, mut id: usize) -> Option<usize> {
        let mut count = 1usize;
        for _ in 0..=MAX_DEPTH {
            let t = self.resolve(id)?;
            match t.kind {
                1 | 4..=6 | 16 | 19 => return count.checked_mul(word(t.record, 8)?),
                3 => {
                    count = count.checked_mul(word(t.record, 20)?)?;
                    id = word(t.record, 12)?;
                }
                _ => return None,
            }
        }
        None
    }

    /// Byte offset and type ID. Only anonymous aggregates promote their members.
    pub fn member(&self, id: usize, key: &CStr) -> Option<(usize, usize)> {
        self.lookup(id, key, MAX_DEPTH)
    }

    fn lookup(&self, id: usize, key: &CStr, depth: usize) -> Option<(usize, usize)> {
        let t = self.resolve(id)?;
        if !matches!(t.kind, 4 | 5) {
            return None;
        }
        for m in t.record[12..].as_chunks::<12>().0 {
            let bits = word(m, 8)?;
            if bits % 8 != 0 || (t.info >> 31 != 0 && bits >> 24 != 0) {
                continue;
            }
            let ty = word(m, 4)?;
            let name = self.name(m)?;
            if name == key {
                return Some((bits / 8, ty));
            }
            if name.is_empty() && depth > 0 {
                if let Some((inner, ty)) = self.lookup(ty, key, depth - 1) {
                    return Some(((bits / 8).checked_add(inner)?, ty));
                }
            }
        }
        None
    }
}

#[test]
fn anonymous_members_and_modifiers_are_bounded() {
    #[rustfmt::skip]
    let words = [
        0, 1 << 24, 4, 32,                 // int
        0, 8 << 24, 1,                     // typedef
        0, 10 << 24, 2,                    // const
        0, 3 << 24, 0, 3, 1, 4,            // array
        0, 4 << 24 | 1, 4, 1, 3, 0,        // nested struct
        0, 4 << 24 | 2, 8, 5, 5, 0, 0, 5, 32, // named and anonymous members
        0, 5 << 24 | 1, 4, 0, 7, 0,        // recursive union
    ];
    let types = words.map(u32::to_ne_bytes);
    let b = Btf {
        types: types.as_flattened(),
        strings: b"\0pid\0named\0",
    };
    assert_eq!(b.size(3), Some(4));
    assert_eq!(b.size(4), Some(16));
    assert_eq!(b.member(6, c"pid"), Some((4, 3)));
    assert_eq!(b.member(6, c"named"), Some((0, 5)));
    assert_eq!(b.member(7, c"pid"), None);
}
