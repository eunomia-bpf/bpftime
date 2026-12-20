// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>

namespace bpftime::vm::ubpf {
// Producer offsets are relative to the executed native image. Operations use
// DWARF register numbers and DW_CFA opcodes, independent of instruction bytes.
struct jit_cfi_row {
 uint32_t pc;
 uint8_t operation;
 uint8_t reg;
 uint16_t value;
};
// Publish a new RX image. The caller transfers mapping ownership to uBPF
// only after publication succeeds, preserving the previous executable on error.
// The backing artifact remains readable after VM teardown for trace drain.
int publish_jit_elf(const void *code, size_t size, const jit_cfi_row *rows,
                    size_t row_count, void **published) noexcept;
}
