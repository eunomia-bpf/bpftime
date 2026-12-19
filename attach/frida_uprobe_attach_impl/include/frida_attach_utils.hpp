#ifndef _BPFTIME_FRIDA_ATTACH_UTILS_HPP
#define _BPFTIME_FRIDA_ATTACH_UTILS_HPP
// Module and symbol resolution lives in the Frida-free shared header. On
// Darwin the frida backend supplies its own gum-based definitions of the same
// functions from frida_attach_utils.cpp.
#include <uprobe_attach_utils.hpp>
namespace bpftime
{
namespace attach
{
// Helper implementation of bpf_get_func_ret
extern "C" uint64_t bpftime_get_func_ret(uint64_t ctx, uint64_t *value,
					 uint64_t, uint64_t,
					 uint64_t) noexcept;
// Helper implementation of bpf_get_func_arg
extern "C" uint64_t bpftime_get_func_arg(uint64_t ctx, uint32_t n,
					 uint64_t *value, uint64_t,
					 uint64_t) noexcept;
// Helper implementation of bpf_get_retval
extern "C" uint64_t bpftime_get_retval(uint64_t, uint64_t, uint64_t, uint64_t,
				       uint64_t) noexcept;
} // namespace attach
} // namespace bpftime
#endif
