// SPDX-License-Identifier: MIT
// Unreachable with panic = "abort". A linked standard library takes precedence.
__attribute__((weak)) void rust_eh_personality(void) {}
