#![forbid(unsafe_code)]
//! Optional GDRCopy read path. Each device view owns its mapping exclusively,
//! needing no separate slot table, reader lock, or teardown sequence.
use crate::ffi::{with_config, CudaBuf, GdrRegion};
use bpftime_runtime::return_if;

// Lazily caches the BAR mapping attempt (None = unattempted, Some(None) = unavailable).
#[derive(Default)]
pub(crate) struct Mapping(Option<Option<GdrRegion>>);
impl Mapping {
    // Lazily pin and map `buf`, then copy `dst.len()` bytes from `offset` into `dst`.
    pub(crate) fn copy(&mut self, buf: &CudaBuf, offset: usize, dst: &mut [u8]) -> bool {
        let (enabled, limit) =
            with_config(|cfg| (cfg.enable_gpu_gdrcopy, cfg.gpu_gdrcopy_max_per_key_bytes));
        return_if!(!enabled || (limit != 0 && dst.len() as u64 > limit), false);
        let reg = self.0.get_or_insert_with(|| GdrRegion::open(buf));
        reg.as_ref().is_some_and(|region| region.copy(offset, dst))
    }
}
