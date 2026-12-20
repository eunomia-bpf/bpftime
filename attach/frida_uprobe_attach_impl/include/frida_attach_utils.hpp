#pragma once
#include <stdint.h>

#ifdef __cplusplus
#include <uprobe_attach_utils.hpp>
namespace bpftime::attach
{
extern "C" {
#define BPFTIME_GUM_NOEXCEPT noexcept
#else
#define BPFTIME_GUM_NOEXCEPT
#endif

uint64_t bpftime_get_func_ret(uint64_t, uint64_t *value, uint64_t, uint64_t,
			      uint64_t) BPFTIME_GUM_NOEXCEPT;
uint64_t bpftime_get_func_arg(uint64_t, uint32_t n, uint64_t *value, uint64_t,
			      uint64_t) BPFTIME_GUM_NOEXCEPT;
uint64_t bpftime_get_retval(uint64_t, uint64_t, uint64_t, uint64_t,
			    uint64_t) BPFTIME_GUM_NOEXCEPT;

#undef BPFTIME_GUM_NOEXCEPT
#ifdef __cplusplus
}
} // namespace bpftime::attach
#endif
