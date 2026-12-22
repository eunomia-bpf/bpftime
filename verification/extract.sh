#!/bin/sh
set -eu
cd "$(dirname "$0")/../core"
# Keep the proof boundary at the pure slice operations and reservation steps.
# Only debug formatting stays outside.
ulimit -v 3900000
cargo hax into --output-dir ../verification lean --aeneas-args="-sequential" --charon-args="\
--exclude 'crate::{impl core::fmt::Debug for _}' \
--exclude 'crate::x86::{impl core::fmt::Debug for _}' \
--exclude 'crate::lifecycle::{impl core::fmt::Debug for _}'"
# Normalize line endings from the pretty printer before comparing the snapshot.
sed -i 's/[[:blank:]]*$//' ../verification/InlineHookCore/Extraction/Funs.lean
