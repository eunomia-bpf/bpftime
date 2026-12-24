//! BPF queue and stack operations differ only at the removal end.
use super::Data;
use crate::sys::EINVAL;
pub(crate) fn is_push(op: u32, flags: u64, value: Data) -> Result<bool, i64> {
    let push = matches!(op, 1 | 5);
    return_if!(push && (value.is_null() || flags & !2 != 0), Err(-EINVAL));
    Ok(push)
}
