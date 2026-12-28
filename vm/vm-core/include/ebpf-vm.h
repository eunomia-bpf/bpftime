/*
 * Copyright 2015 Big Switch Networks, Inc
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef LIBEBPF_H_
#define LIBEBPF_H_

#ifdef __cplusplus
extern "C" {
#endif

#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
/* eBPF definitions */
struct ebpf_inst {
	uint8_t code; /* opcode */
	uint8_t dst_reg : 4; /* dest register */
	uint8_t src_reg : 4; /* source register */
	int16_t off; /* signed offset */
	int32_t imm; /* signed immediate constant */
};

/* Opcodes used by the native examples and ROCm backend. */
#define EBPF_CLS_MASK 0x07
#define EBPF_CLS_LDX 0x01
#define EBPF_CLS_ST 0x02
#define EBPF_CLS_STX 0x03

#define EBPF_OP_LDDW 0x18
#define EBPF_OP_LDXW 0x61
#define EBPF_OP_LDXDW 0x79
#define EBPF_OP_STW 0x62
#define EBPF_OP_STDW 0x7a
#define EBPF_OP_STXDW 0x7b
#define EBPF_ATOMIC_OPCODE_64 0xdb

#define EBPF_OP_ADD64_IMM 0x07
#define EBPF_OP_ADD64_REG 0x0f
#define EBPF_OP_MOV64_IMM 0xb7
#define EBPF_OP_MOV64_REG 0xbf
#define EBPF_OP_JA 0x05
#define EBPF_OP_JEQ_IMM 0x15
#define EBPF_OP_CALL 0x85
#define EBPF_OP_EXIT 0x95

/**
 * @brief Opaque type for the ebpf VM.
 */
struct ebpf_vm;

/**
 * @brief Create a new ebpf VM.
 *
 * @param[in] vm_name The name of the VM. Use "ubpf".
 * @return A pointer to the new VM, or NULL on failure.
 */
struct ebpf_vm *ebpf_create(const char *vm_name);

/** Release a VM returned by ebpf_create after its last use. NULL is allowed. */
void ebpf_destroy(struct ebpf_vm *vm);

/**
 * @brief Enable / disable bounds_check. Bounds check is enabled by default, but
 * it may be too restrictive.
 *
 * @param[in] vm The VM to enable / disable bounds check on.
 * @param[in] enable Enable bounds check if true, disable if false.
 * @retval true Bounds check was previously enabled.
 */
bool ebpf_toggle_bounds_check(struct ebpf_vm *vm, bool enable);

/**
 * @brief Load code into a VM.
 * This must be done before calling ebpf_exec.
 *
 * 'code' should point to eBPF bytecodes and 'code_len' should be the size in
 * bytes of that buffer.
 *
 * @param[in] vm The VM to load the code into.
 * @param[in] code The eBPF bytecodes to load.
 * @param[in] code_len The length of the eBPF bytecodes.
 * @param[out] errmsg The error message, if any. This should be freed by the
 * caller.
 * @retval 0 Success.
 * @retval -1 Failure.
 */
int ebpf_load(struct ebpf_vm *vm, const void *code, uint32_t code_len,
	      char **errmsg);

/**
 * @brief Execute a BPF program in the VM using the interpreter.
 *
 * A program must be loaded into the VM and all external functions must be
 * registered before calling this function.
 *
 * @param[in] vm The VM to execute the program in.
 * @param[in] mem The memory to pass to the program.
 * @param[in] mem_len The length of the memory.
 * @param[in] bpf_return_value The value of the r0 register when the program
 * exits.
 * @retval 0 Success.
 * @retval -1 Failure.
 */
int ebpf_exec(const struct ebpf_vm *vm, void *mem, size_t mem_len,
	      uint64_t *bpf_return_value);

#ifdef __cplusplus
}
#endif

#endif
