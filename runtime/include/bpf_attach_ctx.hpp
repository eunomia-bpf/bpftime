#ifndef _BPF_ATTACH_CTX
#define _BPF_ATTACH_CTX

#include "base_attach_impl.hpp"
#include "bpftime_attach_ops.h"
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <mutex>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace bpftime
{
using perf_sample_override = PerfSample;

using syscall_hooker_func_t = int64_t (*)(int64_t sys_nr, int64_t arg1,
					  int64_t arg2, int64_t arg3,
					  int64_t arg4, int64_t arg5,
					  int64_t arg6, int64_t user_ip,
					  int64_t user_sp, int64_t user_bp);

// Call-scoped cache of JIT-compiled tail-call targets for BPF_PROG_TEST_RUN.
// Each target is compiled once and discarded on return.
class scoped_test_run_prog_cache {
    public:
	scoped_test_run_prog_cache() = default;
	~scoped_test_run_prog_cache()
	{
		if (state)
			state->cache = prev;
		bpftime_rs_drop_targets(head);
	}
	scoped_test_run_prog_cache(const scoped_test_run_prog_cache &) = delete;
	scoped_test_run_prog_cache &
	operator=(const scoped_test_run_prog_cache &) = delete;

    private:
	const void *head = nullptr;
	HelperTls *state = bpftime_tls_state();
	const void **prev = state ? std::exchange(state->cache, &head) : nullptr;
};

} // namespace bpftime

struct scoped_async_tail_call_depth {
	uint32_t prev;
	explicit scoped_async_tail_call_depth(uint32_t d) noexcept
		: prev(std::exchange(bpftime_tls_state()->depth, d))
	{
	}
	~scoped_async_tail_call_depth()
	{
		bpftime_tls_state()->depth = prev;
	}
};

#endif
