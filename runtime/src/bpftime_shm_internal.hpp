/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_SHM_INTERNAL
#define _BPFTIME_SHM_INTERNAL
#include "bpf_map/userspace/array_map.hpp"
#include "bpf_map/userspace/ringbuf_map.hpp"
#include "bpf_map/userspace/stack_trace_map.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/offset_ptr.hpp>
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#if defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#endif
#if defined(__linux__)
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif
#include "bpftime_shm.hpp"
#include <handler/handler_manager.hpp>
#include <optional>
#include <cstdint>

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
namespace bpftime
{
namespace cuda
{
struct CommSharedMem;
}
} // namespace bpftime
#endif

namespace bpftime
{

class shm_lifecycle_lock {
    public:
	explicit shm_lifecycle_lock(const char *shm_name,
				    bool shared_non_blocking = false) noexcept;
	~shm_lifecycle_lock();
	bool owns_lock() const noexcept { return lock_fd >= 0; }

	shm_lifecycle_lock(const shm_lifecycle_lock &) = delete;
	shm_lifecycle_lock &operator=(const shm_lifecycle_lock &) = delete;

    private:
	int lock_fd = -1;
};

static constexpr std::uint64_t BPFTIME_EPOCH_SEQ_UNSTABLE = UINT64_MAX;
static constexpr std::uint64_t BPFTIME_EPOCH_SEQ_MISSING = UINT64_MAX - 1;

// Shared-memory global tracing session version.
// Use epoch_seq as a simple seqlock:
// - odd  : server is updating/resetting handlers
// - even : stable; session_id = epoch_seq / 2
struct bpftime_global_epoch_state {
	std::uint64_t epoch_seq = 0;
};

static constexpr int BPFTIME_MAX_CPU_COUNT = 1024;

struct bpftime_vcpu_locks {
	// One slot per possible CPU.
	uint32_t ncpu = bpftime_possible_cpus();
	robust_shm_recovering_mutex locks[BPFTIME_MAX_CPU_COUNT];
};

// Fixed-capacity, lock-free PID table stored directly in shared memory.
// Slot value 0 means empty. Every operation is atomic: no heap/SHM
// allocation and no interprocess lock, so a process killed mid-operation
// can never block the other processes attached to the same segment.
template <std::size_t Capacity> struct atomic_pid_set {
	static_assert(std::atomic<std::int32_t>::is_always_lock_free,
		      "PID slots need lock-free atomics in shared memory");
	std::atomic<std::int32_t> slots[Capacity]{};

	// Idempotent: returns true when pid is present after the call.
	// A concurrent insert racing a remove of the same pid can occupy two
	// slots transiently; remove() reclaims all matching slots, and the
	// bookkeeping callers treat repeated iteration of one pid as harmless.
	bool insert(int pid) noexcept
	{
		if (pid <= 0)
			return false;
		const auto value = static_cast<std::int32_t>(pid);
		for (;;) {
			std::size_t empty = Capacity;
			for (std::size_t i = 0; i < Capacity; ++i) {
				auto current = slots[i].load(
					std::memory_order_acquire);
				if (current == value)
					return true;
				if (empty == Capacity && current == 0)
					empty = i;
			}
			if (empty == Capacity && !reclaim_dead_slots())
				return false;
			if (empty == Capacity)
				continue; // rescan for a reclaimed slot
			auto expected = std::int32_t(0);
			if (slots[empty].compare_exchange_strong(
				    expected, value, std::memory_order_acq_rel,
				    std::memory_order_acquire))
				return true;
			// Lost the race for this slot; rescan for the
			// duplicate and another empty slot.
		}
	}

	// Runs only when no empty slot remains. Clears slots whose processes
	// have exited, so admission cannot fail on stale entries left by
	// processes that never ran their deregistration (e.g. SIGKILL).
	// Mirrors the runtime pid_is_alive() convention: kill(pid, 0)
	// succeeds or fails EPERM for live processes, ESRCH means gone.
	// Zombies stay visible until reaped, as their parent can still
	// observe them.
	bool reclaim_dead_slots() noexcept
	{
		bool reclaimed = false;
		for (auto &slot : slots) {
			auto current = slot.load(std::memory_order_acquire);
			if (current == 0)
				continue;
#if defined(__unix__) || defined(__APPLE__)
			if (::kill(current, 0) == 0 || errno == EPERM)
				continue;
			if (slot.compare_exchange_strong(
				    current, 0, std::memory_order_acq_rel,
				    std::memory_order_acquire))
				reclaimed = true;
#endif
		}
		return reclaimed;
	}

	// Clears every slot holding pid; returns true if one was cleared.
	bool remove(int pid) noexcept
	{
		if (pid <= 0)
			return false;
		const auto value = static_cast<std::int32_t>(pid);
		bool removed = false;
		for (auto &slot : slots) {
			auto current = slot.load(std::memory_order_acquire);
			while (current == value) {
				if (slot.compare_exchange_weak(
					    current, 0,
					    std::memory_order_acq_rel,
					    std::memory_order_acquire)) {
					removed = true;
					break;
				}
			}
		}
		return removed;
	}

	template <typename Callback> void iterate(Callback &&callback) const
	{
		for (auto &slot : slots) {
			auto pid = slot.load(std::memory_order_acquire);
			if (pid != 0)
				callback(static_cast<int>(pid));
		}
	}
};

using alive_agent_pids = atomic_pid_set<4096>;
using alive_syscall_server_pid_set = atomic_pid_set<64>;

// Lock-free PID-sharded bounded MPSC rings for out-of-process uprobes,
// allocated only when the collector sets BPFTIME_UPROBE_OUT_OF_PROCESS=1.
// Producers never wait: a full shard drops the hit and bumps dropped_.
// Capacity, stack snapshot cap, worker count and adaptive slim-copy are
// configured by the collector via BPFTIME_UPROBE_OOP_* environment variables.
struct uprobe_oop_ring {
	static constexpr std::size_t DEFAULT_CAPACITY = 1024;
	static constexpr std::size_t MIN_CAPACITY = 16;
	static constexpr std::size_t MAX_CAPACITY = 16384;
	static constexpr std::size_t MAX_SHARDS = 4;
	static constexpr std::size_t DEFAULT_WORKERS = 4;
	static constexpr std::uint64_t DEFAULT_SPIN_US = 200;
	static constexpr std::uint64_t MAX_SPIN_US = 10000;
	static constexpr std::size_t MAX_REGS_BYTES = 288;
	static constexpr std::size_t DEFAULT_STACK_BYTES = 8192;
	static constexpr std::size_t MIN_STACK_BYTES = 1024;
	static constexpr std::size_t MAX_STACK_BYTES = 65536;
	static constexpr std::size_t SITE_HINTS = 64;
	static constexpr std::size_t CHAIN_HINTS = 512;
	static constexpr std::size_t MAX_CHAIN_DEPTH = 4;

	struct slot {
		std::atomic<std::uint64_t> seq{ 0 };
		std::atomic<std::int32_t> pid{ 0 }; // also used to reclaim
		std::int32_t prog_id = -1, tid = 0;
		std::uint32_t regs_len = 0, stack_len = 0;
		std::uint32_t extra_len = 0;
		std::uint8_t chain_len = 0;
		std::uint8_t pad0_[3]{};
		std::uint64_t cookie = 0, fsbase = 0, user_sp = 0;
		std::uint64_t extra_addr = 0, extra_anchor = 0;
		std::uint64_t chain_addr[MAX_CHAIN_DEPTH]{};
		std::uint64_t chain_val[MAX_CHAIN_DEPTH]{};
		std::uint8_t regs[MAX_REGS_BYTES]{};
	};

	// Explicit 64-byte spacing without over-alignment (Boost.Interprocess
	// named allocations are only 8-byte aligned, so alignas(64) risks movaps
	// faults under optimizing compilers).
	struct shard_state {
		std::atomic<std::uint64_t> head{ 0 };
		std::uint8_t pad_head[56]{};
		std::atomic<std::uint64_t> tail{ 0 };
		std::atomic<std::uint64_t> drained{ 0 };
		std::atomic<std::uint64_t> zero_stack{ 0 };
		std::atomic<std::uint64_t> stack_bytes{ 0 };
		std::atomic<std::uint64_t> extra_bytes{ 0 };
		std::uint8_t pad_tail[24]{};
	};

	struct site_hint {
		std::atomic<std::uint64_t> key{ 0 };
		std::atomic<std::uint32_t> stack_bytes{ 0 };
		std::atomic<std::uint32_t> samples{ 0 };
	};

	struct extra_chain_hint_data {
		std::uint8_t depth = 0;
		std::int32_t off[MAX_CHAIN_DEPTH]{};
		std::uint32_t back_bytes = 0;
		std::uint32_t fwd_bytes = 0;
	};

	struct extra_chain_hint {
		std::atomic<std::uint64_t> key{ 0 };
		std::atomic<std::uint32_t> ready{ 0 };
		std::int32_t pid = 0;
		std::int32_t prog_id = -1;
		std::uint8_t depth = 0;
		std::uint8_t pad_[3]{};
		std::int32_t off[MAX_CHAIN_DEPTH]{};
		std::atomic<std::uint32_t> back_bytes{ 0 };
		std::atomic<std::uint32_t> fwd_bytes{ 0 };
	};

	shard_state shards_[MAX_SHARDS];
	std::atomic<std::uint64_t> dropped_{ 0 };
	std::uint8_t pad_dropped_[56]{};
	std::uint32_t capacity_ = 0;
	std::uint32_t shard_capacity_ = 0;
	std::uint32_t active_shards_ = 1;
	std::uint32_t configured_workers_ = 0;
	std::uint32_t stack_bytes_ = 0;
	std::uint32_t adaptive_stack_ = 1;
	std::uint32_t extra_chain_enabled_ = 0;
	boost::interprocess::offset_ptr<slot> slots_{ nullptr };
	boost::interprocess::offset_ptr<std::uint8_t> stacks_{ nullptr };
	site_hint hints_[SITE_HINTS];
	extra_chain_hint chain_hints_[CHAIN_HINTS];

	static bool parse_env_u64(const char *name, std::uint64_t &out) noexcept
	{
		const char *raw = std::getenv(name);
		if (!raw || raw[0] < '0' || raw[0] > '9')
			return false;
		char *end = nullptr;
		errno = 0;
		unsigned long long val = std::strtoull(raw, &end, 10);
		if (errno != 0 || end == raw || *end != '\0')
			return false;
		out = static_cast<std::uint64_t>(val);
		return true;
	}

	static std::size_t normalize_capacity(std::size_t v) noexcept
	{
		const std::size_t clamped =
			std::clamp(v, MIN_CAPACITY, MAX_CAPACITY);
		std::size_t pow2 = MIN_CAPACITY;
		while (pow2 < clamped && pow2 < MAX_CAPACITY)
			pow2 <<= 1;
		return std::min(pow2, MAX_CAPACITY);
	}

	static std::size_t normalize_stack_bytes(std::size_t v) noexcept
	{
		if (v == 0)
			return 0;
		const std::size_t clamped =
			std::clamp(v, MIN_STACK_BYTES, MAX_STACK_BYTES);
		return clamped & ~std::size_t{ 7 };
	}

	static std::uint32_t normalize_workers(std::uint64_t v) noexcept
	{
		if (v == 0)
			return 0;
		if (v == 1)
			return 1;
		if (v < MAX_SHARDS)
			return 2;
		return static_cast<std::uint32_t>(MAX_SHARDS);
	}

	static std::size_t configured_capacity() noexcept
	{
		std::uint64_t v = 0;
		if (!parse_env_u64("BPFTIME_UPROBE_OOP_RING_CAPACITY", v) ||
		    v == 0)
			return DEFAULT_CAPACITY;
		return normalize_capacity(static_cast<std::size_t>(
			std::min<std::uint64_t>(v, MAX_CAPACITY)));
	}

	static std::size_t configured_stack_bytes() noexcept
	{
		std::uint64_t v = 0;
		if (!parse_env_u64("BPFTIME_UPROBE_OOP_STACK_BYTES", v))
			return DEFAULT_STACK_BYTES;
		return normalize_stack_bytes(static_cast<std::size_t>(
			std::min<std::uint64_t>(v, MAX_STACK_BYTES)));
	}

	static std::uint32_t configured_workers() noexcept
	{
		std::uint64_t v = 0;
		if (!parse_env_u64("BPFTIME_UPROBE_OOP_WORKERS", v))
			return static_cast<std::uint32_t>(DEFAULT_WORKERS);
		return normalize_workers(v);
	}

	static std::uint64_t configured_spin_us() noexcept
	{
		std::uint64_t v = 0;
		if (!parse_env_u64("BPFTIME_UPROBE_OOP_SPIN_US", v))
			return DEFAULT_SPIN_US;
		return std::min<std::uint64_t>(v, MAX_SPIN_US);
	}

	static bool configured_adaptive_stack() noexcept
	{
		const char *raw = std::getenv("BPFTIME_UPROBE_OOP_ADAPTIVE_STACK");
		if (!raw)
			return true;
		return std::strcmp(raw, "0") != 0;
	}

	static bool configured_extra_chain() noexcept
	{
		const char *raw = std::getenv("BPFTIME_UPROBE_OOP_EXTRA_CHAIN");
		return raw != nullptr && std::strcmp(raw, "1") == 0;
	}

	static std::size_t required_bytes(std::size_t cap,
					  std::size_t stack_bytes) noexcept
	{
		return sizeof(uprobe_oop_ring) +
		       cap * (sizeof(slot) + stack_bytes);
	}

	// Segment size in MiB with room for the ring. Grows the configured
	// size up to 10240 MiB, and never shrinks a larger configured size.
	static std::size_t shm_size_mb(std::size_t configured_mb,
				       std::size_t cap,
				       std::size_t stack_bytes) noexcept
	{
		const std::size_t ring_mb =
			(required_bytes(cap, stack_bytes) + (2ULL << 20) - 1) >>
			20;
		return std::max(configured_mb,
				std::min<std::size_t>(configured_mb + ring_mb,
						      10240));
	}

	static constexpr std::uint64_t site_key(std::int32_t prog_id,
						std::uint64_t cookie) noexcept
	{
		const std::uint64_t k =
			(static_cast<std::uint64_t>(
				 static_cast<std::uint32_t>(prog_id))
			 << 32) ^
			(cookie * 0x9e3779b97f4a7c15ULL);
		return k ? k : 1ULL;
	}

	static constexpr std::uint64_t chain_key(std::int32_t prog_id,
						 std::int32_t pid) noexcept
	{
		std::uint64_t k =
			(static_cast<std::uint64_t>(
				 static_cast<std::uint32_t>(prog_id))
			 << 32) ^
			(static_cast<std::uint64_t>(
				 static_cast<std::uint32_t>(pid)) *
			 0xbf58476d1ce4e5b9ULL);
		k ^= k >> 30;
		k *= 0x94d049bb133111ebULL;
		k ^= k >> 31;
		return k ? k : 1ULL;
	}

	uprobe_oop_ring(const shm_init_ctx &ctx,
			std::size_t cap = DEFAULT_CAPACITY,
			std::size_t stack_bytes = DEFAULT_STACK_BYTES,
			std::uint32_t workers = DEFAULT_WORKERS,
			bool adaptive_stack = true,
			bool extra_chain = false)
	{
		cap = normalize_capacity(cap);
		stack_bytes = normalize_stack_bytes(stack_bytes);
		workers = normalize_workers(workers);
		const std::uint32_t shards = workers == 0 ? 1u : workers;
		auto slot_alloc = ctx.allocator<slot>();
		auto byte_alloc = ctx.allocator<std::uint8_t>();
		auto raw_slots = slot_alloc.allocate(cap);
		for (std::size_t i = 0; i < cap; ++i)
			new (raw_slots.get() + i) slot();
		slots_ = raw_slots;
		if (stack_bytes > 0) {
			try {
				auto raw_stacks =
					byte_alloc.allocate(cap * stack_bytes);
				std::memset(raw_stacks.get(), 0,
					    cap * stack_bytes);
				stacks_ = raw_stacks;
			} catch (...) {
				slots_ = nullptr;
				slot_alloc.deallocate(raw_slots, cap);
				throw;
			}
		}
		capacity_ = static_cast<std::uint32_t>(cap);
		active_shards_ = shards;
		configured_workers_ = workers;
		shard_capacity_ = static_cast<std::uint32_t>(cap / shards);
		stack_bytes_ = static_cast<std::uint32_t>(stack_bytes);
		adaptive_stack_ = adaptive_stack ? 1u : 0u;
		extra_chain_enabled_ = extra_chain ? 1u : 0u;
		for (std::uint32_t sh = 0; sh < shards; ++sh) {
			const std::size_t base =
				static_cast<std::size_t>(sh) * shard_capacity_;
			for (std::size_t i = 0; i < shard_capacity_; ++i)
				raw_slots[base + i].seq.store(
					i, std::memory_order_relaxed);
		}
	}

	std::size_t capacity() const noexcept { return capacity_; }
	std::size_t shard_capacity() const noexcept { return shard_capacity_; }
	std::uint32_t active_shards() const noexcept { return active_shards_; }
	std::uint32_t worker_count() const noexcept
	{
		return configured_workers_;
	}
	std::size_t max_stack_bytes() const noexcept { return stack_bytes_; }
	bool adaptive_stack() const noexcept { return adaptive_stack_ != 0; }
	bool extra_chain_enabled() const noexcept
	{
		return extra_chain_enabled_ != 0;
	}

	std::size_t shard_for_pid(std::int32_t pid) const noexcept
	{
		return active_shards_ > 1 ?
			       (static_cast<std::uint32_t>(pid) &
				(active_shards_ - 1u)) :
			       0u;
	}

	std::atomic<std::uint64_t> &shard_head(std::size_t shard) noexcept
	{
		return shards_[shard].head;
	}

	std::atomic<std::uint64_t> &shard_tail(std::size_t shard) noexcept
	{
		return shards_[shard].tail;
	}

	slot &slot_at(std::size_t shard, std::uint64_t pos) noexcept
	{
		const std::size_t base = shard * shard_capacity_;
		return slots_.get()[base +
				    (static_cast<std::size_t>(pos) &
				     (static_cast<std::size_t>(shard_capacity_) -
				      1))];
	}

	slot &slot_at(std::uint64_t pos) noexcept { return slot_at(0, pos); }

	std::uint8_t *slot_stack(std::size_t shard, std::uint64_t pos) noexcept
	{
		if (!stacks_ || stack_bytes_ == 0)
			return nullptr;
		const std::size_t idx =
			shard * shard_capacity_ +
			(static_cast<std::size_t>(pos) &
			 (static_cast<std::size_t>(shard_capacity_) - 1));
		return stacks_.get() +
		       idx * static_cast<std::size_t>(stack_bytes_);
	}

	std::uint8_t *slot_stack(std::uint64_t pos) noexcept
	{
		return slot_stack(0, pos);
	}

	// Producer-side O(1) lock-free lookup of adaptive C-stack copy limit.
	std::size_t hint_stack_limit(std::int32_t prog_id,
				     std::uint64_t cookie) const noexcept
	{
		const std::size_t cap = stack_bytes_;
		if (cap == 0 || !adaptive_stack())
			return cap;
		const std::uint64_t key = site_key(prog_id, cookie);
		const std::size_t start = key & (SITE_HINTS - 1);
		for (std::size_t probe = 0; probe < 8; ++probe) {
			const auto &h =
				hints_[(start + probe) & (SITE_HINTS - 1)];
			const std::uint64_t hk =
				h.key.load(std::memory_order_acquire);
			if (hk == 0)
				return cap;
			if (hk == key) {
				if (h.samples.load(std::memory_order_acquire) <
				    4)
					return cap;
				return std::min<std::size_t>(
					h.stack_bytes.load(
						std::memory_order_relaxed),
					cap);
			}
		}
		return cap;
	}

	// Collector-side lock-free update of adaptive C-stack copy limit.
	void record_site_stack_usage(std::int32_t prog_id, std::uint64_t cookie,
				     std::size_t max_off,
				     bool overflowed) noexcept
	{
		if (!adaptive_stack() || stack_bytes_ == 0)
			return;
		const std::uint32_t cap = stack_bytes_;
		const std::uint64_t key = site_key(prog_id, cookie);
		const std::size_t start = key & (SITE_HINTS - 1);
		site_hint *slot_h = nullptr;
		for (std::size_t probe = 0; probe < 8; ++probe) {
			auto &h = hints_[(start + probe) & (SITE_HINTS - 1)];
			const std::uint64_t hk =
				h.key.load(std::memory_order_acquire);
			if (hk == key) {
				slot_h = &h;
				break;
			}
			if (hk == 0) {
				std::uint64_t expected = 0;
				if (h.key.compare_exchange_strong(
					    expected, key,
					    std::memory_order_acq_rel)) {
					slot_h = &h;
					break;
				}
				if (expected == key) {
					slot_h = &h;
					break;
				}
			}
		}
		if (!slot_h)
			return;
		std::uint32_t needed = 0;
		if (overflowed) {
			needed = cap;
		} else if (max_off > 0) {
			const std::size_t padded =
				(max_off + 1024u + 1023u) & ~std::size_t{ 1023 };
			needed = static_cast<std::uint32_t>(
				std::min<std::size_t>(padded, cap));
		}
		std::uint32_t cur =
			slot_h->stack_bytes.load(std::memory_order_relaxed);
		while (needed > cur &&
		       !slot_h->stack_bytes.compare_exchange_weak(
			       cur, needed, std::memory_order_relaxed)) {
		}
		const std::uint32_t seen =
			slot_h->samples.load(std::memory_order_relaxed);
		if (seen < 8)
			slot_h->samples.fetch_add(1, std::memory_order_release);
	}

	bool get_extra_chain_hint(std::int32_t prog_id, std::int32_t pid,
				  extra_chain_hint_data &out) const noexcept
	{
		if (!extra_chain_enabled() || stack_bytes_ == 0 || pid <= 0)
			return false;
		const std::uint64_t key = chain_key(prog_id, pid);
		const std::size_t start = key & (CHAIN_HINTS - 1);
		for (std::size_t probe = 0; probe < 16; ++probe) {
			const auto &h = chain_hints_[(start + probe) &
						     (CHAIN_HINTS - 1)];
			const std::uint64_t hk =
				h.key.load(std::memory_order_acquire);
			if (hk == 0)
				return false;
			if (hk == key) {
				if (h.ready.load(std::memory_order_acquire) != 1)
					return false;
				const std::int32_t hpid = h.pid;
				const std::int32_t hprog = h.prog_id;
				const std::uint8_t hdepth = h.depth;
				if (hpid != pid || hprog != prog_id ||
				    hdepth == 0 || hdepth > MAX_CHAIN_DEPTH)
					return false;
				extra_chain_hint_data tmp{};
				tmp.depth = hdepth;
				for (std::uint8_t i = 0; i < hdepth; ++i)
					tmp.off[i] = h.off[i];
				tmp.back_bytes = h.back_bytes.load(
					std::memory_order_relaxed);
				tmp.fwd_bytes = h.fwd_bytes.load(
					std::memory_order_relaxed);
				// Re-validate in case a dead-PID slot was reclaimed.
				// The fence keeps the plain depth/off[] loads above
				// from being reordered after the re-check.
				std::atomic_thread_fence(std::memory_order_acquire);
				if (h.key.load(std::memory_order_acquire) !=
					    key ||
				    h.ready.load(std::memory_order_acquire) != 1)
					return false;
				out = tmp;
				return true;
			}
		}
		return false;
	}

	bool has_extra_chain_hint(std::int32_t prog_id,
				  std::int32_t pid) const noexcept
	{
		extra_chain_hint_data dummy{};
		return get_extra_chain_hint(prog_id, pid, dummy);
	}

	bool record_extra_chain_hint(std::int32_t prog_id, std::int32_t pid,
				     std::uint8_t depth,
				     const std::int32_t *off,
				     std::uint32_t back_bytes,
				     std::uint32_t fwd_bytes) noexcept
	{
		if (!extra_chain_enabled() || stack_bytes_ == 0 || pid <= 0 ||
		    depth == 0 || depth > MAX_CHAIN_DEPTH || !off)
			return false;
		const std::uint64_t key = chain_key(prog_id, pid);
		const std::size_t start = key & (CHAIN_HINTS - 1);
		for (std::size_t probe = 0; probe < 16; ++probe) {
			auto &h = chain_hints_[(start + probe) &
					       (CHAIN_HINTS - 1)];
			const std::uint64_t hk =
				h.key.load(std::memory_order_acquire);
			if (hk == key)
				return false;
			if (hk == 0) {
				std::uint64_t expected = 0;
				if (h.key.compare_exchange_strong(
					    expected, key,
					    std::memory_order_acq_rel)) {
					h.pid = pid;
					h.prog_id = prog_id;
					h.depth = depth;
					for (std::uint8_t i = 0; i < depth; ++i)
						h.off[i] = off[i];
					h.back_bytes.store(
						back_bytes,
						std::memory_order_relaxed);
					h.fwd_bytes.store(
						fwd_bytes,
						std::memory_order_relaxed);
					h.ready.store(
						1, std::memory_order_release);
					return true;
				}
				if (expected == key)
					return false;
			}
		}
#if defined(__unix__) || defined(__APPLE__)
		// Probe window full: reclaim a slot owned by an exited PID.
		for (std::size_t probe = 0; probe < 16; ++probe) {
			auto &h = chain_hints_[(start + probe) &
					       (CHAIN_HINTS - 1)];
			if (h.ready.load(std::memory_order_acquire) != 1)
				continue;
			const std::int32_t old_pid = h.pid;
			if (old_pid <= 0 ||
			    !(::kill(old_pid, 0) != 0 && errno == ESRCH))
				continue;
			std::uint32_t exp_ready = 1;
			if (!h.ready.compare_exchange_strong(
				    exp_ready, 2, std::memory_order_acq_rel))
				continue;
			h.pid = pid;
			h.prog_id = prog_id;
			h.depth = depth;
			for (std::uint8_t i = 0; i < depth; ++i)
				h.off[i] = off[i];
			h.back_bytes.store(back_bytes,
					   std::memory_order_relaxed);
			h.fwd_bytes.store(fwd_bytes, std::memory_order_relaxed);
			h.key.store(key, std::memory_order_release);
			h.ready.store(1, std::memory_order_release);
			return true;
		}
#endif
		return false;
	}

	void update_extra_chain_bounds(std::int32_t prog_id, std::int32_t pid,
				       std::size_t max_back,
				       std::size_t max_fwd,
				       bool overflowed) noexcept
	{
		if (!extra_chain_enabled() || stack_bytes_ == 0 || pid <= 0)
			return;
		if (!overflowed && max_back == 0 && max_fwd == 0)
			return;
		const std::uint64_t key = chain_key(prog_id, pid);
		const std::size_t start = key & (CHAIN_HINTS - 1);
		for (std::size_t probe = 0; probe < 16; ++probe) {
			auto &h = chain_hints_[(start + probe) &
					       (CHAIN_HINTS - 1)];
			const std::uint64_t hk =
				h.key.load(std::memory_order_acquire);
			if (hk == 0)
				return;
			if (hk == key) {
				if (h.ready.load(std::memory_order_acquire) != 1)
					return;
				const std::size_t max_extra =
					std::min<std::size_t>(stack_bytes_ / 2,
							      8192u);
				const std::uint32_t want_back =
					static_cast<std::uint32_t>(
						std::min<std::size_t>(
							overflowed ?
								max_extra :
								((max_back +
								  1024u + 511u) &
								 ~std::size_t{ 511 }),
							max_extra));
				const std::uint32_t want_fwd =
					static_cast<std::uint32_t>(
						std::min<std::size_t>(
							(max_fwd + 256u +
							 255u) &
								~std::size_t{ 255 },
							std::min<std::size_t>(
								max_extra / 2,
								2048u)));
				std::uint32_t cur_b = h.back_bytes.load(
					std::memory_order_relaxed);
				while (want_back > cur_b &&
				       !h.back_bytes.compare_exchange_weak(
					       cur_b, want_back,
					       std::memory_order_relaxed)) {
				}
				std::uint32_t cur_f = h.fwd_bytes.load(
					std::memory_order_relaxed);
				while (want_fwd > cur_f &&
				       !h.fwd_bytes.compare_exchange_weak(
					       cur_f, want_fwd,
					       std::memory_order_relaxed)) {
				}
				return;
			}
		}
	}

#if defined(__linux__)
	static ssize_t safe_copy_from_self(int pid, std::uintptr_t remote_addr,
					   void *local_dst,
					   std::size_t len) noexcept
	{
		if (!local_dst || len == 0 || remote_addr < 0x10000ULL ||
		    remote_addr > UINTPTR_MAX - len)
			return -1;
		struct iovec liov {
			local_dst, len
		};
		struct iovec riov {
			reinterpret_cast<void *>(remote_addr), len
		};
		return static_cast<ssize_t>(::syscall(SYS_process_vm_readv, pid,
						      &liov, 1UL, &riov, 1UL,
						      0UL));
	}
#endif

	bool try_push(int32_t prog_id, int32_t pid, int32_t tid,
		      uint64_t cookie, uint64_t fsbase, uint64_t user_sp,
		      const void *regs, std::size_t regs_len,
		      const void *stack, std::size_t stack_len,
		      std::uint64_t extra_addr = 0,
		      std::uint64_t extra_anchor = 0,
		      const void *extra = nullptr, std::size_t extra_len = 0,
		      std::uint8_t chain_len = 0,
		      const std::uint64_t *chain_addr = nullptr,
		      const std::uint64_t *chain_val = nullptr,
		      bool safe_extra_copy = false,
		      bool *pvmr_denied = nullptr) noexcept
	{
		if (!slots_ || capacity_ == 0 || shard_capacity_ == 0 ||
		    (stack_bytes_ > 0 && !stacks_))
			return false;
		const std::size_t shard = shard_for_pid(pid);
		const std::size_t cap = shard_capacity_;
		const std::size_t mask = cap - 1;
		const std::size_t base = shard * cap;
		auto &st = shards_[shard];
		uint64_t pos = st.head.load(std::memory_order_relaxed);
		for (;;) {
			const auto diff =
				(int64_t)(slots_[base + (pos & mask)].seq.load(
						  std::memory_order_acquire) -
					  pos);
			if (diff < 0) {
				dropped_.fetch_add(1,
						   std::memory_order_relaxed);
				return false;
			}
			if (diff == 0 && st.head.compare_exchange_weak(
						 pos, pos + 1,
						 std::memory_order_relaxed))
				break;
			if (diff > 0)
				pos = st.head.load(std::memory_order_relaxed);
		}
		auto &s = slots_[base + (pos & mask)];
		s.pid.store(pid, std::memory_order_release);
		s.prog_id = prog_id, s.tid = tid;
		s.regs_len = std::min(regs_len, MAX_REGS_BYTES);
		s.stack_len =
			(stack && stacks_ && stack_bytes_ > 0) ?
				static_cast<std::uint32_t>(
					std::min<std::size_t>(stack_len,
							      stack_bytes_)) :
				0;
		s.extra_len = 0;
		s.extra_addr = 0;
		s.extra_anchor = 0;
		s.chain_len = (chain_addr && chain_val) ?
				      std::min<std::uint8_t>(chain_len,
							     MAX_CHAIN_DEPTH) :
				      0;
		for (std::uint8_t i = 0; i < s.chain_len; ++i) {
			s.chain_addr[i] = chain_addr[i];
			s.chain_val[i] = chain_val[i];
		}
		s.cookie = cookie, s.fsbase = fsbase, s.user_sp = user_sp;
		if (regs && s.regs_len)
			std::memcpy(s.regs, regs, s.regs_len);
		if (std::uint8_t *slab = slot_stack(shard, pos); slab) {
			if (stack && s.stack_len)
				std::memcpy(slab, stack, s.stack_len);
			const std::size_t extra_room =
				stack_bytes_ > s.stack_len ?
					(stack_bytes_ - s.stack_len) :
					0;
			const std::size_t req_extra =
				(extra_len > 0 && extra_room > 0) ?
					std::min<std::size_t>(extra_len,
							      extra_room) :
					0;
			if (req_extra > 0) {
#if defined(__linux__)
				if (safe_extra_copy) {
					const bool denied =
						pvmr_denied && *pvmr_denied;
					if (!denied && extra_addr != 0 &&
					    extra_anchor >= extra_addr) {
						std::uint8_t *dst =
							slab + s.stack_len;
						errno = 0;
						const ssize_t n =
							safe_copy_from_self(
								pid, extra_addr,
								dst, req_extra);
						if (n > 0 &&
						    extra_addr +
								    static_cast<std::uint64_t>(
									    n) >
							    extra_anchor) {
							s.extra_addr =
								extra_addr;
							s.extra_anchor =
								extra_anchor;
							s.extra_len =
								static_cast<std::uint32_t>(
									n);
						} else if (n < 0 &&
							   (errno == EPERM ||
							    errno == ENOSYS)) {
							if (pvmr_denied)
								*pvmr_denied =
									true;
						} else {
							const std::uintptr_t cur_page =
								static_cast<std::uintptr_t>(
									extra_anchor) &
								~std::uintptr_t{
									4095
								};
							const std::uintptr_t want_hi =
								static_cast<std::uintptr_t>(
									extra_addr) +
								req_extra;
							std::uintptr_t tries[2]{};
							std::size_t ntries = 0;
							if (cur_page >= 4096 &&
							    extra_addr <
								    cur_page -
									    4096)
								tries[ntries++] =
									cur_page -
									4096;
							if (cur_page >
							    extra_addr)
								tries[ntries++] =
									cur_page;
							for (std::size_t ti = 0;
							     ti < ntries;
							     ++ti) {
								const std::uintptr_t lo =
									tries[ti];
								if (want_hi <= lo)
									continue;
								const std::size_t flen =
									std::min<std::size_t>(
										want_hi -
											lo,
										extra_room);
								const ssize_t n2 =
									safe_copy_from_self(
										pid,
										lo,
										dst,
										flen);
								if (n2 > 0 &&
								    lo + static_cast<std::size_t>(
										 n2) >
									    extra_anchor) {
									s.extra_addr =
										lo;
									s.extra_anchor =
										extra_anchor;
									s.extra_len =
										static_cast<std::uint32_t>(
											n2);
									break;
								}
							}
						}
					}
				} else
#endif
				if (extra) {
					std::memcpy(slab + s.stack_len, extra,
						    req_extra);
					s.extra_addr = extra_addr;
					s.extra_anchor = extra_anchor;
					s.extra_len = static_cast<std::uint32_t>(
						req_extra);
				}
			}
		}
		s.seq.store(pos + 1, std::memory_order_release);
		return true;
	}

	// Returns the next ready slot for a shard, or reclaims one whose
	// producer was SIGKILLed between claiming and publishing it.
	slot *peek_ready_shard(std::size_t shard, uint64_t &pos) noexcept
	{
		if (!slots_ || capacity_ == 0 || shard >= active_shards_)
			return nullptr;
		auto &st = shards_[shard];
		pos = st.tail.load(std::memory_order_relaxed);
		auto &s = slot_at(shard, pos);
		const uint64_t seq = s.seq.load(std::memory_order_acquire);
		if (seq == pos + 1)
			return &s;
#if defined(__unix__) || defined(__APPLE__)
		const int32_t wpid = s.pid.load(std::memory_order_acquire);
		if (seq == pos &&
		    pos < st.head.load(std::memory_order_acquire) && wpid > 0 &&
		    ::kill(wpid, 0) != 0 && errno == ESRCH) {
			// Producer may have published right before exiting.
			if (s.seq.load(std::memory_order_acquire) == pos + 1)
				return &s;
			finish_pop_shard(shard, pos, false);
		}
#endif
		return nullptr;
	}

	slot *peek_ready(uint64_t &pos) noexcept
	{
		return peek_ready_shard(0, pos);
	}

	void finish_pop_shard(std::size_t shard, uint64_t pos,
			      bool count_stats = true) noexcept
	{
		auto &s = slot_at(shard, pos);
		auto &st = shards_[shard];
		if (count_stats) {
			// Single-consumer per shard: plain load+add+store
			// avoids locked RMW instructions on both producer and
			// consumer hot paths.
			const std::uint32_t slen = s.stack_len;
			st.drained.store(
				st.drained.load(std::memory_order_relaxed) + 1,
				std::memory_order_relaxed);
			if (slen == 0) {
				st.zero_stack.store(
					st.zero_stack.load(
						std::memory_order_relaxed) +
						1,
					std::memory_order_relaxed);
			} else {
				st.stack_bytes.store(
					st.stack_bytes.load(
						std::memory_order_relaxed) +
						slen,
					std::memory_order_relaxed);
			}
			if (const std::uint32_t elen = s.extra_len; elen > 0) {
				st.extra_bytes.store(
					st.extra_bytes.load(
						std::memory_order_relaxed) +
						elen,
					std::memory_order_relaxed);
			}
		}
		// Clear pid before releasing seq so a reused slot never sees a
		// stale dead pid from a prior wrap before the new writer runs.
		s.pid.store(0, std::memory_order_relaxed);
		s.seq.store(pos + shard_capacity_, std::memory_order_release);
		st.tail.store(pos + 1, std::memory_order_relaxed);
	}

	void finish_pop(uint64_t pos) noexcept { finish_pop_shard(0, pos); }

	uint64_t dropped() const noexcept
	{
		return dropped_.load(std::memory_order_relaxed);
	}

	uint64_t pushed() const noexcept
	{
		uint64_t total = 0;
		for (std::uint32_t sh = 0; sh < active_shards_; ++sh)
			total += shards_[sh].drained.load(
				std::memory_order_relaxed);
		return total;
	}

	uint64_t zero_stack_pushed() const noexcept
	{
		uint64_t total = 0;
		for (std::uint32_t sh = 0; sh < active_shards_; ++sh)
			total += shards_[sh].zero_stack.load(
				std::memory_order_relaxed);
		return total;
	}

	uint64_t stack_bytes_copied() const noexcept
	{
		uint64_t total = 0;
		for (std::uint32_t sh = 0; sh < active_shards_; ++sh)
			total += shards_[sh].stack_bytes.load(
				std::memory_order_relaxed);
		return total;
	}

	uint64_t extra_bytes_copied() const noexcept
	{
		uint64_t total = 0;
		for (std::uint32_t sh = 0; sh < active_shards_; ++sh)
			total += shards_[sh].extra_bytes.load(
				std::memory_order_relaxed);
		return total;
	}
};

// global bpftime share memory
class bpftime_shm {
	std::optional<std::function<void(bool)>> mock_setter;

	bpftime::shm_open_type open_type;
	// shared memory segment
	boost::interprocess::managed_shared_memory segment;

	// manage the bpf fds in the shared memory
	bpftime::handler_manager *manager = nullptr;

	// Configuration for the agent. e.g, which helpers are enabled
	struct bpftime::runtime_config *runtime_config = nullptr;

	// Record which pids are injected by agent
	alive_agent_pids *injected_pids = nullptr;

	// Record which pids own or use the syscall-server side of this shm.
	alive_syscall_server_pid_set *alive_syscall_server_pids = nullptr;

	bpftime_global_epoch_state *epoch_state = nullptr;
	bpftime_vcpu_locks *vcpu_locks = nullptr;
	uprobe_oop_ring *uprobe_oop = nullptr;

	// local agent config can be used for test or local process
	std::optional<struct runtime_config> local_runtime_config;
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	cuda::CommSharedMem *cuda_comm_shared_mem = nullptr;
	bool cuda_host_memory_registered = false;
#endif


#if BPFTIME_ENABLE_MPK
	// mpk key for protect shm
	bool is_mpk_init = false;
	int pkey = 0;
#endif

    public:
	std::pair<void *, size_t> mapped_region() const
	{
		return { segment.get_address(), segment.get_size() };
	}
	std::shared_ptr<array_map_impl> retain_array_map(int fd)
	{
		auto *map = try_get_map_handler(fd);
		return map ? map->retain_array_map(segment) : nullptr;
	}
	std::shared_ptr<fix_size_hash_map_impl> retain_hash_map(int fd)
	{
		auto *map = try_get_map_handler(fd);
		return map ? map->retain_hash_map(segment) : nullptr;
	}
	// True when the fully-contained [addr, addr+size) range lies inside the
	// mapped SHM segment. Backends with runtime memory safety checks
	// (uBPF) use this to admit BPF map/context accesses that the kernel
	// verifier would normally allow. Includes an overflow guard.
	bool is_within_shm_segment(uint64_t addr, uint64_t size) const
	{
		if (size == 0) {
			return true;
		}
		const auto base = reinterpret_cast<uint64_t>(
			segment.get_address());
		const uint64_t seg_size = segment.get_size();
		if (addr < base || size > seg_size) {
			return false;
		}
		const uint64_t offset = addr - base;
		return offset <= seg_size - size;
	}
	void set_enable_mock(bool flag)
	{
		if (mock_setter.has_value())
			(*mock_setter)(flag);
	}
	// Set a callback to configure whether syscall server should enable mock
	void set_mock_setter(std::function<void(bool)> &&fn)
	{
		mock_setter = fn;
	}
	// Get the configuration object
	const struct runtime_config &get_runtime_config();
	// Set the configuration object
	void set_runtime_config(struct runtime_config &&config);

		// Add a pid into alive agent set
		bool add_pid_into_alive_agent_set(int pid);
		// Remove a pid from alive agent set
		bool remove_pid_from_alive_agent_set(int pid);
		// Iterate over all pids from the alive agent set. Returns false when
		// the snapshot could not be read safely.
		bool iterate_all_pids_in_alive_agent_set(
			std::function<void(int)> &&cb);
		// Add a pid into alive syscall-server set
		bool add_pid_into_alive_syscall_server_set(int pid);
		// Remove a pid from alive syscall-server set
		bool remove_pid_from_alive_syscall_server_set(int pid);
		// Iterate over all pids from the alive syscall-server set. Returns
		// false when the snapshot could not be read safely.
		bool iterate_all_pids_in_alive_syscall_server_set(
			std::function<void(int)> &&cb);

	// Server-side: clear all existing handlers (maps/progs/links/events) and
	// reset per-session bookkeeping stored in shm. This is used to allow
	// repeated "bpftime trace" sessions without recreating the shm object, so
	// already-injected agents keep the same mapping.
	void reset_server_state();
	// Server-side: start a new session (epoch++) and clear handlers. Returns
	// the new stable epoch_seq (even).
	std::uint64_t begin_new_session();
	// Agent/observer: best-effort read a stable epoch_seq (even).
	// Returns 0 if the epoch object isn't available.
	// Returns UINT64_MAX if the epoch couldn't be stabilized within max_tries.
	std::uint64_t read_stable_epoch_seq(int max_tries = 200) const;
	bool has_vcpu_locks() const noexcept { return vcpu_locks != nullptr; }
	// The CPU's own slot first; if a preempted holder still has it, the
	// next free slot after it, which belongs to another CPU.
	int try_lease_vcpu(int cpu) noexcept
	{
		return vcpu_locks ? try_lease_shm_slot(vcpu_locks->locks,
						      (int)vcpu_locks->ncpu, cpu) :
				    -1;
	}
	void release_vcpu(int vcpu) noexcept
	{
		if (vcpu_locks)
			release_shm_slot(vcpu_locks->locks,
					 static_cast<int>(vcpu_locks->ncpu),
					 vcpu);
	}

	const handler_variant &get_handler(int fd) const;
	bool is_epoll_fd(int fd) const;

	bool is_map_fd(int fd) const;

private:
	// Returns the map handler for `fd`, or nullptr (with errno=ENOENT) if
	// `fd` is not a map fd. Shared by the bpf_map_* accessors below.
	const bpf_map_handler *try_get_map_handler(int fd) const;

public:
	bool is_ringbuf_map_fd(int fd) const;
	bool is_array_map_fd(int fd) const;

	bool is_shared_perf_event_array_map_fd(int fd) const;
	bool is_perf_event_handler_fd(int fd) const;
	bool is_software_perf_event_handler_fd(int fd) const;

	bool is_stack_trace_map_fd(int fd) const;
	std::optional<stack_trace_map_impl *>
	try_get_stack_trace_impl(int fd) const;

	int find_minimal_unused_fd() const
	{
		if (!manager) {
			return -1;
		}
		return manager->find_minimal_unused_idx();
	}

	std::optional<ringbuf_map_impl *>
	try_get_ringbuf_map_impl(int fd) const;

	std::optional<array_map_impl *> try_get_array_map_impl(int fd) const;
	bool is_prog_fd(int fd) const;
	// Whether a loaded program references map `fd` through an LDDW map
	// pseudo instruction (BPF_PSEUDO_MAP_FD or BPF_PSEUDO_MAP_VALUE).
	bool is_map_referenced_by_prog(int fd) const;
	bool is_perf_fd(int fd) const;

	bool is_prog_array_map_fd(int fd) const;

	int open_fake_fd();

	// handle bpf commands to load a bpf program
	int add_bpf_prog(int fd, const ebpf_inst *insn, size_t insn_cnt,
			 const char *prog_name, int prog_type);

	// add a bpf link fd
	int add_bpf_link(int fd, struct bpf_link_create_args *args);

	// create a bpf map fd
	int add_bpf_map(int fd, const char *name, bpftime::bpf_map_attr attr);
	int dup_bpf_map(int oldfd, int newfd);
	uint32_t bpf_map_value_size(int fd) const;

	const void *bpf_map_lookup_elem(int fd, const void *key,
					bool from_syscall) const;

	long bpf_map_update_elem(int fd, const void *key, const void *value,
				 uint64_t flags, bool from_syscall) const;

	long bpf_delete_elem(int fd, const void *key, bool from_syscall) const;

	// Queue/stack map operations for push/pop/peek helper functions
	long bpf_map_push_elem(int fd, const void *value, uint64_t flags,
			       bool from_syscall) const;

	long bpf_map_pop_elem(int fd, void *value, bool from_syscall) const;

	long bpf_map_lookup_and_delete_elem(int fd, const void *key, void *value,
					    bool from_syscall) const;

	long bpf_map_peek_elem(int fd, void *value, bool from_syscall) const;

	int bpf_map_get_next_key(int fd, const void *key, void *next_key,
				 bool from_syscall) const;

	// create an uprobe fd
	int add_uprobe(int fd, int pid, const char *name, uint64_t offset,
		       bool retprobe, size_t ref_ctr_off);
	// Create an kprobe
	int add_kprobe(std::optional<int> fd, const char *func_name,
		       uint64_t addr, bool retprobe, size_t ref_ctr_off);
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
	int add_rocm_attach(std::optional<int> fd, const char *func_name,
			    bool retprobe);
#endif
	// create a tracepoint fd
	int add_tracepoint(int fd, int pid, int32_t tracepoint_id);
	// create a software perf event fd, typically for a perf event
	int add_software_perf_event(int cpu, int32_t sample_type,
				    int64_t config);
	// Create a software perf event instance, with the specified fd
	int add_software_perf_event(int fd, int cpu, int32_t sample_type,
				    int64_t config);
	int configure_software_perf_event(int fd,
					  uint64_t sample_period_or_freq,
					  bool is_freq, int target_pid,
					  bool initially_enabled);

	// add replace function fd
	int add_uprobe_override(int fd, int pid, const char *name,
				uint64_t offset, bool is_replace);

	// check and attach a perf event to a bpf program
	int attach_perf_to_bpf(int perf_fd, int bpf_fd,
			       std::optional<uint64_t> cookie);

	// add a attach target to a bpf program without checking the perf event
	int add_bpf_prog_attach_target(int perf_fd, int bpf_fd,
				       std::optional<uint64_t> cookie);

	// enable a perf event
	int perf_event_enable(int fd) const;

	// disable a perf event
	int perf_event_disable(int fd) const;
	int add_ringbuf_to_epoll(int ringbuf_fd, int epoll_fd,
				 epoll_data_t extra_data);
	int add_software_perf_event_to_epoll(int swpe_fd, int epoll_fd,
					     epoll_data_t extra_data);

	int epoll_create();
	int epoll_create_at(int fd);
	// remove a fake fd from the manager.
	// The fake fd should be closed by the caller.
	void close_fd(int fd);
	bool is_exist_fake_fd(int fd) const;

	int add_memfd_handler(const char *name, int flags);
	int add_memfd_handler_at_fd(int fd, const char *name, int flags);

	int translate_shared_map_type_to_kernel_map_type(int type);

#if BPFTIME_ENABLE_MPK
	int open_mpk_write_window() const;
	void restore_mpk_rights(int saved) const;
#endif

	// initialize the shared memory globally
	bpftime_shm(bpftime::shm_open_type type);
	// initialize the shared memory with a given name
	bpftime_shm(const char *shm_name, shm_open_type type);

	const handler_manager *get_manager() const;

	std::optional<void *>
	get_software_perf_event_raw_buffer(int fd, size_t buffer_sz) const;

	int add_custom_perf_event(int type, const char *attach_argument);
	bpftime::shm_open_type get_open_type() const
	{
		return open_type;
	}
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	bool register_cuda_host_memory();
	cuda::CommSharedMem *get_cuda_comm_shared_mem() const
	{
		return cuda_comm_shared_mem;
	}
	int poll_gpu_ringbuf_map(
		int mapfd, const std::function<void(const void *, uint64_t)> &);
#endif
	uprobe_oop_ring *get_uprobe_oop_ring() const noexcept
	{
		return uprobe_oop;
	}
	~bpftime_shm();
};

// memory region for maps and prog info
// Use union so that the destructor of bpftime_shm won't be called automatically
union bpftime_shm_holder {
	bpftime_shm global_shared_memory;
	bpftime_shm_holder()
	{
	}
	~bpftime_shm_holder()
	{
	}
};

extern bpftime_shm_holder shm_holder;

void register_pre_shm_destroy_hook(void *owner, void (*fn)(void *)) noexcept;
void unregister_pre_shm_destroy_hook(void *owner) noexcept;

} // namespace bpftime

#endif
