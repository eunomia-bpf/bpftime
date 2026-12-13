#include "platform_utils.hpp"
#include "bpftime_shm_internal.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <unistd.h>

namespace
{
constexpr int BPF_CPU_LEASE_EXHAUSTED = -3;
constexpr int BPF_CPU_OUTSIDE_EXEC = -2;
constexpr int BPF_CPU_LAZY_UNSET = -1;
constinit thread_local int current_bpf_cpu = BPF_CPU_OUTSIDE_EXEC;
constinit thread_local int current_real_cpu = BPF_CPU_LAZY_UNSET;
constinit thread_local bool current_bpf_vcpu_leased = false;
constinit thread_local bool current_bpf_prefer_async = false;
constinit thread_local bool current_bpf_async_excluded = false;
constinit thread_local int current_async_slot = -1;
constinit thread_local uint32_t current_async_hint = 0;
constinit thread_local uint8_t current_async_tc_hits[16] = {};
constinit thread_local bool current_async_tc_dirty = false;

#if __linux__
int query_native_cpu()
{
	return ::sched_getcpu();
}
#elif __APPLE__
int query_native_cpu()
{
	size_t cpu = 0;
	// XNU has no sysctlbyname("hw.cpulocation"); pthread_cpu_number_np is
	// the SDK-supported way to query the logical CPU of the calling thread.
	if (pthread_cpu_number_np(&cpu) != 0) {
		SPDLOG_ERROR("Couldn't get cpu number for the current thread");
		return -1;
	}
	return static_cast<int>(cpu);
}
#endif
} // namespace

int my_sched_getcpu()
{
	if (current_bpf_cpu >= 0)
		return current_bpf_cpu;
	if (current_bpf_cpu == BPF_CPU_LEASE_EXHAUSTED)
		return -1;
	int cpu = bpftime_get_current_cpu();
	if (current_bpf_cpu != BPF_CPU_LAZY_UNSET)
		return cpu;
	auto &shm = bpftime::shm_holder.global_shared_memory;
	// No vCPU slots (no global shm, or one from an older version): per-CPU
	// maps have one column per real CPU.
	if (!shm.has_vcpu_locks()) {
		if (cpu >= 0)
			current_bpf_cpu = cpu;
		return cpu;
	}
	// A nested exec on this thread (a signal) sees no slot until the lease
	// is stored, so it never takes a second one.
	current_bpf_cpu = BPF_CPU_LEASE_EXHAUSTED;
	std::atomic_signal_fence(std::memory_order_seq_cst);
	if (current_bpf_prefer_async) {
		if (auto *ring = shm.get_async_tail_call_ring()) {
			const int slot =
				ring->try_claim_slot(current_async_hint);
			if (slot >= 0) {
				current_async_slot = slot;
				current_bpf_cpu =
					static_cast<int>(ring->real_ncpu) +
					slot;
				return current_bpf_cpu;
			}
		}
	}
	int vcpu = shm.try_lease_vcpu(cpu);
	if (vcpu < 0)
		return -1;
	current_bpf_vcpu_leased = true;
	current_bpf_cpu = vcpu;
	return vcpu;
}

int bpftime_get_current_cpu()
{
	if (current_real_cpu >= 0)
		return current_real_cpu;
	int cpu = query_native_cpu();
	if (current_bpf_cpu != BPF_CPU_OUTSIDE_EXEC && cpu >= 0)
		current_real_cpu = cpu;
	return cpu;
}

int bpftime_get_perf_output_cpu()
{
	const int real_ncpu = bpftime_possible_cpus();
	if (current_bpf_cpu >= 0 && current_bpf_cpu < real_ncpu)
		return current_bpf_cpu;
	int cpu = bpftime_get_current_cpu();
	if (cpu >= 0 && cpu < real_ncpu)
		return cpu;
	return current_bpf_cpu >= 0 ? (current_bpf_cpu % real_ncpu) : 0;
}

int bpftime_possible_cpus()
{
	static std::atomic<int> cached{ 0 };
	int n = cached.load(std::memory_order_relaxed);
	if (__builtin_expect(n > 0, 1))
		return n;
	n = (int)std::clamp(sysconf(_SC_NPROCESSORS_CONF), 1L,
			    (long)bpftime::BPFTIME_MAX_CPU_COUNT);
	cached.store(n, std::memory_order_relaxed);
	return n;
}

int bpftime_vcpu_slot_count()
{
	if (!bpftime_global_shm_is_initialized())
		return bpftime_possible_cpus();
	auto &shm = bpftime::shm_holder.global_shared_memory;
	const int slots = shm.vcpu_slot_count();
	return slots > 0 ? slots : bpftime_possible_cpus();
}

int bpftime_claim_or_get_async_slot() noexcept
{
	if (current_async_slot >= 0)
		return current_async_slot;
	// If Stage 0 already touched a PERCPU_* map on a real vCPU (or hit
	// lease exhaustion), do not offload: its per-CPU state is not in an
	// async scratchpad slot.
	if (current_bpf_cpu != BPF_CPU_LAZY_UNSET)
		return -1;
	auto *ring =
		bpftime::shm_holder.global_shared_memory.get_async_tail_call_ring();
	if (!ring)
		return -1;
	current_bpf_cpu = BPF_CPU_LEASE_EXHAUSTED;
	std::atomic_signal_fence(std::memory_order_seq_cst);
	const int slot = ring->try_claim_slot(current_async_hint);
	if (slot < 0) {
		current_bpf_cpu = BPF_CPU_LAZY_UNSET;
		return -1;
	}
	current_async_slot = slot;
	current_bpf_cpu = static_cast<int>(ring->real_ncpu) + slot;
	return slot;
}

uint8_t &bpftime_async_tail_call_hit_slot(uint32_t rule_idx) noexcept
{
	current_async_tc_dirty = true;
	return current_async_tc_hits[rule_idx & 15u];
}

bool bpftime_is_async_exec_excluded() noexcept
{
	return current_bpf_async_excluded;
}

bool bpftime_enter_bpf_exec(bool prefer_async_slot,
			    bool async_excluded) noexcept
{
	if (current_bpf_cpu != BPF_CPU_OUTSIDE_EXEC)
		return false;
	current_bpf_cpu = BPF_CPU_LAZY_UNSET;
	current_bpf_prefer_async = prefer_async_slot;
	current_bpf_async_excluded = async_excluded;
	current_async_slot = -1;
	if (current_async_tc_dirty) {
		__builtin_memset(current_async_tc_hits, 0,
				 sizeof(current_async_tc_hits));
		current_async_tc_dirty = false;
	}
	return true;
}

void bpftime_leave_bpf_exec() noexcept
{
	if (current_async_slot >= 0) {
		if (auto *ring = bpftime::shm_holder.global_shared_memory
					 .get_async_tail_call_ring())
			ring->unlock_slot(current_async_slot);
		current_async_slot = -1;
	}
	if (current_bpf_vcpu_leased) {
		bpftime::shm_holder.global_shared_memory.release_vcpu(
			current_bpf_cpu);
		current_bpf_vcpu_leased = false;
	}
	current_bpf_prefer_async = false;
	current_bpf_async_excluded = false;
	current_real_cpu = BPF_CPU_LAZY_UNSET;
	current_bpf_cpu = BPF_CPU_OUTSIDE_EXEC;
}

scoped_async_vcpu_override::scoped_async_vcpu_override(int vcpu) noexcept
	: prev_cpu(current_bpf_cpu), prev_leased(current_bpf_vcpu_leased)
{
	if (vcpu >= 0) {
		current_bpf_cpu = vcpu;
		current_bpf_vcpu_leased = false;
	}
}

scoped_async_vcpu_override::~scoped_async_vcpu_override() noexcept
{
	current_bpf_cpu = prev_cpu;
	current_bpf_vcpu_leased = prev_leased;
}

#if __APPLE__
int sched_getaffinity([[maybe_unused]] pid_t pid,
		      [[maybe_unused]] size_t cpusetsize, cpu_set_t *mask)
{
	CPU_ZERO(mask);
	int cpu = bpftime_get_current_cpu();
	// A failed CPU query returns -1; never feed it to CPU_SET.
	if (cpu >= 0)
		CPU_SET(cpu, mask);
	return 0;
}

int sched_setaffinity([[maybe_unused]] pid_t pid,
		      [[maybe_unused]] size_t cpusetsize,
		      [[maybe_unused]] const cpu_set_t *mask)
{
	return 0;
}
#endif
