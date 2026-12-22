// SPDX-License-Identifier: MIT
#[export_name = "process_attach_callbacks_suppressed"]
static SUPPRESSED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

use crate::bpftime_callback_state as state;
