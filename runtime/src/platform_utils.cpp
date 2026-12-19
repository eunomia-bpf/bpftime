#include "platform_utils.hpp"
#include "bpftime_shm_internal.hpp"
#include "bpftime_thread_ctx.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <unistd.h>

namespace
{
// Uniform +/-1 transform: an all-zero slot reads as outside-exec with no
// presence bit (outside -1->0, lazy -2->-1, exhausted -3->-2, c->c+1).
constexpr int BPF_CPU_OUTSIDE_EXEC = -1;
constexpr int BPF_CPU_LAZY_UNSET = -2;
constexpr int BPF_CPU_LEASE_EXHAUSTED = -3;

constexpr int32_t slot_encode(int logical) noexcept
{
	return logical + 1;
}
constexpr int slot_decode(int32_t stored) noexcept
{
	return stored - 1;
}

using bpftime::bpftime_thread_ctx::FLAG_ASYNC_TC_DIRTY;
using bpftime::bpftime_thread_ctx::FLAG_PREFER_ASYNC;
using bpftime::bpftime_thread_ctx::FLAG_VCPU_LEASED;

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
	auto *ctx = bpftime::current_thread_ctx_if_present();
	if (ctx == nullptr)
		return bpftime_get_current_cpu(); // pool exhausted: real CPU
	int current_bpf_cpu = slot_decode(ctx->bpf_cpu);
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
			ctx->bpf_cpu = slot_encode(cpu);
		return cpu;
	}
	// A nested exec on this thread (a signal) sees no slot until the lease
	// is stored, so it never takes a second one.
	ctx->bpf_cpu = slot_encode(BPF_CPU_LEASE_EXHAUSTED);
	std::atomic_signal_fence(std::memory_order_seq_cst);
	if (ctx->flags & FLAG_PREFER_ASYNC) {
		if (auto *ring = shm.get_async_tail_call_ring()) {
			const int slot = ring->try_claim_slot(ctx->async_hint);
			if (slot >= 0) {
				const int leased =
					static_cast<int>(ring->real_ncpu) +
					slot;
				ctx->async_slot = slot_encode(slot);
				ctx->bpf_cpu = slot_encode(leased);
				return leased;
			}
		}
	}
	int vcpu = shm.try_lease_vcpu(cpu);
	if (vcpu < 0)
		return -1;
	ctx->flags |= FLAG_VCPU_LEASED;
	ctx->bpf_cpu = slot_encode(vcpu);
	return vcpu;
}

int bpftime_get_current_cpu()
{
	auto *ctx = bpftime::current_thread_ctx_if_present();
	if (ctx != nullptr) {
		// A bound, cached thread pays no sched_getcpu call.
		const int cached = slot_decode(ctx->real_cpu);
		if (cached >= 0)
			return cached;
	}
	int cpu = query_native_cpu();
	if (ctx != nullptr && cpu >= 0 &&
	    slot_decode(ctx->bpf_cpu) != BPF_CPU_OUTSIDE_EXEC)
		ctx->real_cpu = slot_encode(cpu);
	return cpu;
}

int bpftime_get_perf_output_cpu()
{
	const int real_ncpu = bpftime_possible_cpus();
	auto *ctx = bpftime::current_thread_ctx_if_present();
	const int bpf_cpu =
		ctx ? slot_decode(ctx->bpf_cpu) : BPF_CPU_OUTSIDE_EXEC;
	if (bpf_cpu >= 0 && bpf_cpu < real_ncpu)
		return bpf_cpu;
	int cpu = bpftime_get_current_cpu();
	if (cpu >= 0 && cpu < real_ncpu)
		return cpu;
	return bpf_cpu >= 0 ? (bpf_cpu % real_ncpu) : 0;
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
	auto *ctx = bpftime::current_thread_ctx_if_present();
	if (ctx == nullptr)
		return -1;
	const int current_async_slot = slot_decode(ctx->async_slot);
	if (current_async_slot >= 0)
		return current_async_slot;
	// If Stage 0 already touched a PERCPU_* map on a real vCPU (or hit
	// lease exhaustion), do not offload: its per-CPU state is not in an
	// async scratchpad slot.
	if (slot_decode(ctx->bpf_cpu) != BPF_CPU_LAZY_UNSET)
		return -1;
	auto *ring = bpftime::shm_holder.global_shared_memory
			     .get_async_tail_call_ring();
	if (!ring)
		return -1;
	ctx->bpf_cpu = slot_encode(BPF_CPU_LEASE_EXHAUSTED);
	std::atomic_signal_fence(std::memory_order_seq_cst);
	const int slot = ring->try_claim_slot(ctx->async_hint);
	if (slot < 0) {
		ctx->bpf_cpu = slot_encode(BPF_CPU_LAZY_UNSET);
		return -1;
	}
	ctx->async_slot = slot_encode(slot);
	ctx->bpf_cpu = slot_encode(static_cast<int>(ring->real_ncpu) + slot);
	return slot;
}

uint8_t *bpftime_async_tail_call_hit_slot(uint32_t rule_idx) noexcept
{
	// No bound slot: the exec ran unpinned, so count no hit.
	auto *ctx = bpftime::current_thread_ctx_if_present();
	if (ctx == nullptr)
		return nullptr;
	ctx->flags |= FLAG_ASYNC_TC_DIRTY;
	return &ctx->async_tc_hits[rule_idx & 15u];
}

bool bpftime_enter_bpf_exec(bool prefer_async_slot) noexcept
{
	auto *ctx = bpftime::get_thread_ctx(); // one-time cold bind per thread
	if (ctx == nullptr)
		return false; // fixed pool exhausted: fail open, no vCPU pin
	if (slot_decode(ctx->bpf_cpu) != BPF_CPU_OUTSIDE_EXEC)
		return false;
	ctx->bpf_cpu = slot_encode(BPF_CPU_LAZY_UNSET);
	if (prefer_async_slot)
		ctx->flags |= FLAG_PREFER_ASYNC;
	else
		ctx->flags &= ~FLAG_PREFER_ASYNC;
	ctx->async_slot = 0;
	if (ctx->flags & FLAG_ASYNC_TC_DIRTY) {
		__builtin_memset(ctx->async_tc_hits, 0,
				 sizeof(ctx->async_tc_hits));
		ctx->flags &= ~FLAG_ASYNC_TC_DIRTY;
	}
	return true;
}

void bpftime_leave_bpf_exec() noexcept
{
	auto *ctx = bpftime::current_thread_ctx_if_present();
	if (ctx == nullptr)
		return;
	const int current_async_slot = slot_decode(ctx->async_slot);
	if (current_async_slot >= 0) {
		if (auto *ring = bpftime::shm_holder.global_shared_memory
					 .get_async_tail_call_ring())
			ring->unlock_slot(current_async_slot);
		ctx->async_slot = 0;
	}
	if (ctx->flags & FLAG_VCPU_LEASED) {
		bpftime::shm_holder.global_shared_memory.release_vcpu(
			slot_decode(ctx->bpf_cpu));
		ctx->flags &= ~FLAG_VCPU_LEASED;
	}
	ctx->flags &= ~FLAG_PREFER_ASYNC;
	ctx->real_cpu = 0;
	ctx->bpf_cpu = 0;
}

scoped_async_vcpu_override::scoped_async_vcpu_override(int vcpu) noexcept
{
	// Reached before the exec bracket; pin unconditionally, fail open.
	auto *ctx = bpftime::get_thread_ctx();
	if (ctx == nullptr) {
		prev_cpu = BPF_CPU_OUTSIDE_EXEC;
		prev_leased = false;
		return;
	}
	prev_cpu = slot_decode(ctx->bpf_cpu);
	prev_leased = (ctx->flags & FLAG_VCPU_LEASED) != 0;
	if (vcpu >= 0) {
		ctx->bpf_cpu = slot_encode(vcpu);
		ctx->flags &= ~FLAG_VCPU_LEASED;
	}
}

scoped_async_vcpu_override::~scoped_async_vcpu_override() noexcept
{
	auto *ctx = bpftime::current_thread_ctx_if_present();
	if (ctx == nullptr)
		return;
	ctx->bpf_cpu = slot_encode(prev_cpu);
	if (prev_leased)
		ctx->flags |= FLAG_VCPU_LEASED;
	else
		ctx->flags &= ~FLAG_VCPU_LEASED;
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
