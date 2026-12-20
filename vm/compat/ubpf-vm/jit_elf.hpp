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
// Replace the existing page-aligned JIT mapping at the same address. uBPF
// retains its ordinary mapping ownership and helper-table update semantics.
// The backing artifact remains readable after VM teardown for trace drain.
int publish_jit_elf(void *code, size_t size, const jit_cfi_row *rows,
                    size_t row_count) noexcept;
}
