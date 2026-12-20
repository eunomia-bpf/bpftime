#ifndef PLATFORM_UTIL_H
#define PLATFORM_UTIL_H
#include <cstdint>
#include <cstdlib>
#include <string_view>
extern "C" {
int32_t bpftime_possible_cpus() noexcept;
int32_t bpftime_get_current_cpu() noexcept;
int32_t my_sched_getcpu() noexcept;
int32_t bpftime_get_perf_output_cpu() noexcept;
int32_t bpftime_vcpu_slot_count() noexcept;
int32_t bpftime_claim_or_get_async_slot() noexcept;
void *bpftime_rs_async_tail_call_hit_slot(uint32_t rule_idx) noexcept;
bool bpftime_enter_bpf_exec(bool prefer_async_slot = false) noexcept;
void bpftime_leave_bpf_exec() noexcept;
void bpftime_vcpu_override_enter(int32_t vcpu, int32_t *prev_cpu, bool *prev_leased) noexcept;
void bpftime_vcpu_override_leave(int32_t prev_cpu, bool prev_leased) noexcept;
}
#if __linux__
#include <sched.h>
#elif __APPLE__
#include <pthread.h>
typedef int cpu_set_t;
inline void CPU_ZERO(cpu_set_t *s) { *s = 0; }
inline void CPU_SET(int c, cpu_set_t *s) { *s |= (1 << c); }
inline int CPU_ISSET(int c, const cpu_set_t *s) { return (*s & (1 << c)) != 0; }
// XNU has no affinity: report the current CPU, accept pinning as a no-op.
inline int sched_getaffinity(pid_t, size_t, cpu_set_t *m)
{
	CPU_ZERO(m);
	const int c = bpftime_get_current_cpu();
	if (c >= 0) CPU_SET(c, m); // never feed a failed query (-1) to CPU_SET
	return 0;
}
inline int sched_setaffinity(pid_t, size_t, const cpu_set_t *) { return 0; }
#else
#error "Unsupported platform"
#endif
// The BPF-visible CPU id is the leased vCPU slot; the Rust runtime owns it.
inline uint8_t &bpftime_async_tail_call_hit_slot(uint32_t r) noexcept { return *static_cast<uint8_t *>(bpftime_rs_async_tail_call_hit_slot(r)); }
// Save/restore the leased BPF CPU around an async tail-call continuation.
struct scoped_async_vcpu_override {
	int32_t prev_cpu = 0;
	bool prev_leased = false;
	explicit scoped_async_vcpu_override(int v) noexcept { bpftime_vcpu_override_enter(v, &prev_cpu, &prev_leased); }
	~scoped_async_vcpu_override() noexcept { bpftime_vcpu_override_leave(prev_cpu, prev_leased); }
	scoped_async_vcpu_override(const scoped_async_vcpu_override &) = delete; scoped_async_vcpu_override &operator=(const scoped_async_vcpu_override &) = delete;
};
struct scoped_async_tail_call_depth { // ctor/dtor in bpf_helper.cpp
	uint32_t prev_depth;
	explicit scoped_async_tail_call_depth(uint32_t d) noexcept;
	~scoped_async_tail_call_depth() noexcept;
	scoped_async_tail_call_depth(const scoped_async_tail_call_depth &) = delete; scoped_async_tail_call_depth &operator=(const scoped_async_tail_call_depth &) = delete;
};
namespace bpftime::rootless {
// Stable synthetic tracepoint id; both tracefs mount aliases hash identically.
inline int32_t synthetic_tracepoint_id(std::string_view p) noexcept
{
	constexpr std::string_view dbg = "/sys/kernel/debug/tracing/events/";
	constexpr std::string_view trf = "/sys/kernel/tracing/events/";
	uint32_t h = 2166136261U; const auto feed = [&](std::string_view s) { for (unsigned char c : s) { h ^= c; h *= 16777619U; } };
	if (p.starts_with(dbg)) { feed(trf); p.remove_prefix(dbg.size()); } feed(p);
	return static_cast<int32_t>(1024U + h % 100000000U);
}
} // namespace bpftime::rootless
#endif
