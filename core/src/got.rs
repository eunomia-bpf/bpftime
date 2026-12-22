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

pub const WALK_LIMIT: usize = 1024;
pub const PHDR_LIMIT: usize = 32;
pub const HEADER_SIZE: usize = 64;
pub const DARWIN_FIND: i32 = -95;

pub fn module_matches(base: usize, name: &[u8], requested: &[u8]) -> bool {
    base != 0 && name == requested
}

pub fn valid_slot(addr: usize) -> bool {
    addr != 0 && addr & 7 == 0
}

pub fn header_address(base: usize, offset: usize, count: u16) -> Option<usize> {
    if count == 0 || count > 32 || offset < HEADER_SIZE || offset & 7 != 0 {
        return None;
    }
    let at = base.checked_add(offset)?;
    at.checked_add(count as usize * 56)?;
    Some(at)
}

/// A restore may be retried after the original pointer was already written.
/// Reapply RELRO even when the failed operation left the page writable.
pub enum SlotAction {
    Reject,
    RestoreOnly,
    Exchange,
}

pub fn slot_action(current: usize, expected: usize, replacement: usize, retry: bool) -> SlotAction {
    if current == expected {
        SlotAction::Exchange
    } else if retry && current == replacement {
        SlotAction::RestoreOnly
    } else {
        SlotAction::Reject
    }
}

pub fn exchange_result(written: bool, protection: i32) -> core::result::Result<i32, i32> {
    if written {
        Ok(protection)
    } else if protection < 0 {
        Err(protection)
    } else {
        Err(-17)
    }
}
