// SPDX-License-Identifier: MIT
//! Resolve operations before the ABI boundary touches any shared bytes.
pub(crate) mod ring;
pub(crate) mod table;
pub(super) use crate::map as storage;
