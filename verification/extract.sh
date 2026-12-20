#!/bin/sh
set -eu
cd "$(dirname "$0")/../core"
# Keep the proof boundary at the pure slice operations and reservation policy.
# Debug formatting, borrowed loader tables and atomic cells stay outside.
ulimit -v 3900000
cargo hax into --output-dir ../verification lean --aeneas-args="-sequential" --charon-args="\
--exclude 'crate::{impl core::fmt::Debug for _}' \
--exclude 'crate::x86::{impl core::fmt::Debug for _}' \
--exclude 'crate::lifecycle::{impl core::fmt::Debug for _}' \
--exclude crate::return_stack::reserve --exclude crate::return_stack::release \
--exclude crate::elf::loaded"
