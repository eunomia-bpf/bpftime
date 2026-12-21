//! ELF64 relocation bounds and reversible pointer exchanges.
use crate::{Error, Result};

pub fn symbol(base: u64, index: u64, limit: u64) -> Result<u64> {
    if index >= limit {
        return Err(Error::Invalid);
    }
    let offset = index.checked_mul(24).ok_or(Error::Range)?;
    base.checked_add(offset).ok_or(Error::Range)
}

pub fn slot(base: u64, offset: u64) -> Result<u64> {
    let p = base.checked_add(offset).ok_or(Error::Range)?;
    if p & 7 != 0 {
        return Err(Error::Invalid);
    }
    Ok(p)
}

pub fn contains(start: u64, size: u64, ptr: u64) -> bool {
    let Some(end) = start.checked_add(size) else {
        return false;
    };
    let Some(last) = ptr.checked_add(8) else {
        return false;
    };
    start <= ptr && last <= end
}

pub fn exchange(original: usize, stub: usize, restore: bool) -> (usize, usize) {
    if restore {
        (stub, original)
    } else {
        (original, stub)
    }
}

/// Exact, terminated symbol. No prefix match or read past DT_STRSZ.
pub fn matches(strings: &[u8], offset: usize, name: &[u8]) -> Result<bool> {
    let mut end = offset;
    while end < strings.len() {
        if strings[end] == 0 {
            break;
        }
        end += 1;
    }
    if end >= strings.len() {
        return Err(Error::Invalid);
    }
    let bytes = crate::window(strings, offset, end - offset)?;
    Ok(bytes == name)
}
