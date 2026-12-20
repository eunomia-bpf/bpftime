/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef EBPF_RUNTIME_INTERNEL_H_
#define EBPF_RUNTIME_INTERNEL_H_

#include <cstdint>
#include <cstddef>
#include "bpftime.hpp"
#include <bpftime_ufunc.hpp>
namespace bpftime
{

class bpftime_prog;
class bpftime_object;

typedef bpftime_prog *bpftime_prog_ptr;

#ifndef likely
#define likely(x) __builtin_expect(!!(x), 1)
#endif
#ifndef unlikely
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif

// not used directly
#define UFUNC_HELPER_ID_DISPATCHER 1000
#define UFUNC_HELPER_ID_FIND_ID 1001

// The ufunc table lives in the no_std Rust runtime. The two JIT helper entry
// points keep their original noexcept C++ signatures here (the generated C
// header only carries the generic bpftime_runtime_rs_* ABI); the Rust archive
// supplies the definitions under the same symbol names.
extern "C" uint64_t __ebpf_call_ufunc_dispatcher(uint64_t id,
						 uint64_t arg_list) noexcept;
extern "C" int64_t __ebpf_call_find_ufunc_id(const char *func_name) noexcept;

extern "C" uint64_t map_ptr_by_fd(uint32_t fd);

extern "C" uint64_t map_val(uint64_t map_ptr);

} // namespace bpftime

#endif // EBPF_RUNTIME_INTERNEL_H_
