#![no_std]
#![forbid(unsafe_code)]
//! Bounded, allocation-free instruction relocation. Unsupported encodings fail closed.
pub mod aarch64;
pub mod return_stack;
pub mod x86;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Error {
    Invalid = -22,
    Unsupported = -95,
    Range = -34,
    Capacity = -28,
    Validation = -74,
}
pub type Result<T> = core::result::Result<T, Error>;
pub fn delta(target: u64, next: u64, bits: u32) -> Result<i64> {
    if bits == 0 || bits > 64 {
        return Err(Error::Invalid);
    }
    let d = target as i128 - next as i128;
    if d < -(1i128 << (bits - 1)) || d >= 1i128 << (bits - 1) {
        Err(Error::Range)
    } else {
        Ok(d as i64)
    }
}

pub mod elf;
pub mod lifecycle;
pub mod validator;
/// Checked byte windows shared by the relocation and parsing boundaries.
pub fn window(b: &[u8], start: usize, len: usize) -> Result<&[u8]> {
    b.get(start..start.checked_add(len).ok_or(Error::Range)?)
        .ok_or(Error::Invalid)
}
pub fn write(b: &mut [u8], start: usize, v: &[u8]) -> Result<()> {
    let end = start.checked_add(v.len()).ok_or(Error::Range)?;
    let dst = b.get_mut(start..end).ok_or(Error::Capacity)?;
    for (d, s) in dst.iter_mut().zip(v) {
        *d = *s;
    }
    Ok(())
}
pub mod hotpatch;
#[cfg(kani)]
mod proofs;
pub mod thunk;
