/* SPDX-License-Identifier: MIT */
#ifndef BPFTIME_STACK_MAP_HPP
#define BPFTIME_STACK_MAP_HPP

#include <bpf_map/userspace/queue.hpp>

namespace bpftime
{
using stack_map_impl = queue_stack_map_impl<true>;
} // namespace bpftime

#endif
