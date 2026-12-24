//! Caller-owned, unreachable five-byte pre-entry padding, followed by one NOP.
use super::{x86, Error, Result};
pub const JUMP: u16 = u16::from_le_bytes([0xeb, 0xf9]);

pub fn validate(before: &[u8], entry: &[u8], pc: u64) -> Result<()> {
    if before.len() != 5
        || !before.iter().all(|v| matches!(v, 0x90 | 0xcc))
        || pc & 1 != 0
        || entry.get(..2) != Some(&[0x66, 0x90])
        || x86::decode(entry)?.len != 2
    {
        return Err(Error::Unsupported);
    }
    Ok(())
}
