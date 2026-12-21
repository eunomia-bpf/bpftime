// SPDX-License-Identifier: MIT
#pragma once
#include "bpf_attach_ctx.hpp"
#include "bpftime_shm.hpp"
#include "platform_utils.hpp"
#include "raw_syscall.hpp"
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include <asm/perf_regs.h>
#include <linux/bpf_perf_event.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#endif

namespace bpftime {
extern "C" {
void *bpftime_perf_event_new();
void bpftime_perf_event_drop(void *);
size_t bpftime_perf_event_poll(void *, bpftime_attach_ctx *, bool);
size_t bpftime_perf_event_count(const void *, bool);
uint64_t bpftime_perf_event_tls(void *, int, int);
bool bpftime_perf_event_ticks(const char *, uint64_t *);
uint32_t bpftime_perf_event_stack();
size_t bpftime_perf_event_pages(uint32_t, size_t);
}

class software_perf_event_sampler {
	std::unique_ptr<bpftime_attach_ctx, decltype(&bpftime_ctx_destroy)> ctx{
		bpftime_attach_ctx_create(), bpftime_ctx_destroy };
    public:
	bpftime_attach_ctx *attach_ctx() noexcept { return ctx.get(); }
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
    private:
	void *state = bpftime_perf_event_new();
    public:
	~software_perf_event_sampler() { bpftime_perf_event_drop(state); }
	void poll() { bpftime_perf_event_poll(state, ctx.get(), false); }
	size_t drain_async_tail_calls() { return bpftime_perf_event_poll(state, ctx.get(), true); }
	size_t attached_count() const noexcept { return bpftime_perf_event_count(state, false); }
	size_t idle_scans_size() const noexcept { return bpftime_perf_event_count(state, true); }
	uint64_t lookup_cached_or_scan_tls(int pid, int tid) { return bpftime_perf_event_tls(state, pid, tid); }
	static bool parse_proc_stat_cpu_ticks(const char *buf, uint64_t &ticks) noexcept
	{ return bpftime_perf_event_ticks(buf, &ticks); }
	static uint32_t configured_stack_sample_bytes() noexcept { return bpftime_perf_event_stack(); }
	static size_t configured_ring_data_pages(uint32_t bytes, size_t page) noexcept
	{ return bpftime_perf_event_pages(bytes, page); }
#else
	void poll() {}
	size_t drain_async_tail_calls() { return 0; }
#endif
};

inline software_perf_event_sampler &get_software_perf_sampler()
{
	static software_perf_event_sampler sampler;
	return sampler;
}
} // namespace bpftime
