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

#define UFUNC_HELPER_ID_DISPATCHER 1000
#define UFUNC_HELPER_ID_FIND_ID 1001

extern "C" uint64_t map_ptr_by_fd(uint32_t fd);

extern "C" uint64_t map_val(uint64_t map_ptr);

} // namespace bpftime

#endif // EBPF_RUNTIME_INTERNEL_H_
