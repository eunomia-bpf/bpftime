// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

namespace bpftime {
// The standalone notifier tests supply their own definition of this symbol.
extern "C" int64_t raw_syscall(int64_t nr, int64_t a0 = 0, int64_t a1 = 0,
		int64_t a2 = 0, int64_t a3 = 0, int64_t a4 = 0,
		int64_t a5 = 0) noexcept
#ifdef __APPLE__
		asm("_bpftime_perf_event_raw");
#else
		asm("bpftime_perf_event_raw");
#endif
}
