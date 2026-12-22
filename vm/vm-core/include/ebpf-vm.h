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
#include "ebpf_inst.h"

/**
 * @brief Default maximum number of instructions that a program can contain.
 */
#if !defined(EBPF_MAX_INSTS)
#define EBPF_MAX_INSTS 65536
#endif

/**
 * @brief Default maximum number of helper function that a program can call.
 */
#if !defined(MAX_EXT_FUNCS)
#define MAX_EXT_FUNCS 8192
#endif

/**
 * @brief Default stack size for the VM.
 */
#if !defined(EBPF_STACK_SIZE)
#define EBPF_STACK_SIZE 512
#endif

/**
 * @brief Opaque type for the ebpf VM.
 */
struct ebpf_vm;

/**
 * @brief Opaque type for a ebpf JIT compiled function.
 */
typedef uint64_t (*ebpf_jit_fn)(void *mem, size_t mem_len);

/**
 * @brief Create a new ebpf VM.
 *
 * @param[in] vm_name The name of the VM. use "" for default.
 * @return A pointer to the new VM, or NULL on failure.
 */
struct ebpf_vm *ebpf_create(const char *vm_name);

/**
 * @brief Free a ebpf VM.
 *
 * @param[in] vm The VM to free.
 */
void ebpf_destroy(struct ebpf_vm *vm);

int ebpf_register(struct ebpf_vm *vm, uint32_t id, const char *name, void *func);

ebpf_jit_fn ebpf_load_aot_object(struct ebpf_vm *vm, const uint8_t *buf,
				 size_t len);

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
 * This must be done before calling ebpf_exec or ebpf_compile and after
 * registering all functions.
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

/**
 * @brief Compile a BPF program in the VM to native code, for jit execution.
 *
 * A program must be loaded into the VM and all external functions must be
 * registered before calling this function.
 *
 * @param[in] vm The VM to compile the program in.
 * @param[out] errmsg The error message, if any. This should be freed by the
 * caller.
 * @return ebpf_jit_fn A pointer to the compiled program, or NULL on failure.
 */
ebpf_jit_fn ebpf_compile(struct ebpf_vm *vm, char **errmsg);

#ifdef __cplusplus
}
#endif

#endif
