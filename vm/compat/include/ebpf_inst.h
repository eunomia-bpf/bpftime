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

#ifndef EBPF_INST_H
#define EBPF_INST_H
#include <stdint.h>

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

#endif
