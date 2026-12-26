#![forbid(unsafe_code)]
//! Bounded, allocation-free instruction relocation. Unsupported encodings fail closed.

pub mod aarch64;
pub mod return_stack;
pub mod stack_args;
pub mod x86;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Error {
    Invalid = (-22i32) as u32,
    Duplicate = (-17i32) as u32,
    Unsupported = (-95i32) as u32,
    Range = (-34i32) as u32,
    Capacity = (-28i32) as u32,
    Validation = (-74i32) as u32,
}

pub type Result<T> = core::result::Result<T, Error>;

/// Compute a signed displacement without wrapping either address.
/// `bits` includes the sign bit of the destination field.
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
    let Some(dst) = b.get_mut(start..end) else {
        return Err(Error::Capacity);
    };
    dst.copy_from_slice(v);
    Ok(())
}

pub mod abi;
pub mod got;
pub mod hotpatch;
pub mod layout;
pub mod maps;
pub mod patch;
pub mod registry;
pub mod thunk;
