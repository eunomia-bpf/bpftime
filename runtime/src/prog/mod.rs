pub(crate) mod audit;
pub(crate) mod helpers;
pub(crate) mod ufunc;

/// Bound the byte span before copying or walking caller-supplied instructions.
#[forbid(unsafe_code)]
pub fn instruction_bytes(src: *const u8, count: usize) -> Option<usize> {
    let bytes = count.checked_mul(size_of::<audit::Insn>())?;
    (src as usize).checked_add(bytes)?;
    (!src.is_null() && bytes <= isize::MAX as usize).then_some(bytes)
}
