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
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <functional>
#if defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#endif
#if defined(__linux__)
#include <sys/syscall.h>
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
	uint32_t ncpu = bpftime_possible_cpus();
	robust_shm_recovering_mutex locks[BPFTIME_MAX_CPU_COUNT];
};

// Bounded lock-free MPSC queue for out-of-process async bpf_tail_call offload.
// Constructed in SHM only when BPFTIME_ASYNC_TAIL_CALL is configured, leaving
// bpftime_vcpu_locks unchanged in size and layout when disabled.
struct bpftime_async_tail_call_ring {
	static constexpr uint32_t MAX_RULES = 16;
	static constexpr uint32_t MAX_CAPACITY = 512;
	static constexpr uint32_t MAX_CTX_BYTES = 320;
	static constexpr uint64_t INVALID_POS = UINT64_MAX;

	struct rule {
		bool is_index = false;
		int32_t prog_index = -1;
		uint8_t nth = 1;
		char pattern[32]{};
	};

	// Per-vCPU in-flight tag (padded to 64B to avoid cross-thread cacheline
	// bouncing): stores (pos + 1) while handed off to the collector, 0 when
	// free. Using the monotonic slot sequence as the tag ensures crash
	// recovery CAS can never clear a newer producer's lease on the same slot.
	struct padded_tag {
		std::atomic<uint64_t> tag{ 0 };
		uint64_t pad[7]{};
	};

	struct slot_t {
		std::atomic<uint64_t> seq{ 0 };
		std::atomic<int32_t> writer_pid{ 0 };
		std::atomic<int32_t> writer_tid{ 0 };
		std::atomic<int32_t> vcpu{ -1 };
		int32_t target_prog_fd = -1;
		int32_t pid = 0;
		int32_t tid = 0;
		uint32_t ctx_len = 0;
		uint32_t stack_len = 0;
		uint8_t tail_call_depth = 0;
		uint8_t has_cookie = 0;
		char comm[16]{};
		uint64_t fsbase = 0;
		uint64_t stack_rsp = 0;
		uint64_t ktime_ns = 0;
		uint64_t attach_cookie = 0;
		uint64_t func_ip = 0;
		uint8_t ctx_buf[MAX_CTX_BYTES]{};
	};

	uint32_t capacity = 0;
	uint32_t mask = 0;
	uint32_t max_stack_bytes = 0;
	uint32_t rule_count = 0;
	rule rules[MAX_RULES]{};
	// L1 collector exclusion lock: serializes multiple syscall-servers on
	// cons_pos and recovers on EOWNERDEAD when a collector dies mid-drain.
	robust_shm_recovering_mutex consumer_lock;
	std::atomic<uint64_t> active_pos{ INVALID_POS };
	std::atomic<int32_t> active_vcpu{ -1 };
	std::atomic<uint64_t> prog_array_gen{ 1 };
	// Explicit padding separates cachelines without alignas(64) because
	// Boost managed_shared_memory aligns objects to alignof(max_align_t).
	uint64_t prod_pad_[7]{};
	std::atomic<uint64_t> prod_pos{ 0 };
	uint64_t cons_pad_[7]{};
	std::atomic<uint64_t> cons_pos{ 0 };
	uint64_t tail_pad_[7]{};
	std::atomic<uint64_t> enqueued{ 0 };
	std::atomic<uint64_t> consumed{ 0 };
	std::atomic<uint64_t> sync_fallbacks{ 0 };
	std::atomic<uint64_t> dead_skipped{ 0 };
	padded_tag async_in_flight[BPFTIME_MAX_CPU_COUNT]{};
	slot_t slots[MAX_CAPACITY];
	bytes_vec stack_storage;

	static bool glob_match(const char *pat, const char *str) noexcept
	{
		const char *star = nullptr;
		const char *ss = str;
		while (*str) {
			if (*pat == '*') {
				star = pat++;
				ss = str;
			} else if (*pat == *str) {
				++pat;
				++str;
			} else if (star) {
				pat = star + 1;
				str = ++ss;
			} else {
				return false;
			}
		}
		while (*pat == '*')
			++pat;
		return *pat == '\0';
	}

	static uint32_t parse_rules(const char *spec, rule *out,
				    uint32_t max_rules) noexcept
	{
		if (!spec || !*spec)
			return 0;
		uint32_t count = 0;
		const char *p = spec;
		while (*p && count < max_rules) {
			while (*p == ',' || *p == ' ' || *p == '\t')
				++p;
			if (!*p)
				break;
			const char *end = p;
			while (*end && *end != ',')
				++end;
			const char *colon = nullptr;
			for (const char *q = p; q < end; ++q) {
				if (*q == ':')
					colon = q;
			}
			const char *pat_end = colon ? colon : end;
			while (pat_end > p && (pat_end[-1] == ' ' || pat_end[-1] == '\t'))
				--pat_end;
			uint8_t nth = 1;
			if (colon && colon + 1 < end) {
				unsigned long v = 0;
				bool ok = false;
				for (const char *q = colon + 1; q < end; ++q) {
					if (*q >= '0' && *q <= '9') {
						v = v * 10 + (unsigned)(*q - '0');
						ok = true;
					}
				}
				if (ok)
					nth = static_cast<uint8_t>(
						v < 1 ? 1 : (v > 32 ? 32 : v));
			}
			const size_t plen = static_cast<size_t>(pat_end - p);
			if (plen > 0) {
				rule &r = out[count];
				r = {};
				r.nth = nth;
				if (*p == '#' && plen > 1) {
					int32_t idx = 0;
					bool valid = true;
					for (size_t i = 1; i < plen; ++i) {
						if (p[i] < '0' || p[i] > '9') {
							valid = false;
							break;
						}
						idx = idx * 10 + (p[i] - '0');
					}
					if (valid) {
						r.is_index = true;
						r.prog_index = idx;
						++count;
					}
				} else {
					const size_t n = plen < sizeof(r.pattern) - 1 ?
								 plen :
								 sizeof(r.pattern) - 1;
					std::memcpy(r.pattern, p, n);
					r.pattern[n] = '\0';
					++count;
				}
			}
			p = end;
		}
		return count;
	}

	bpftime_async_tail_call_ring(
		boost::interprocess::managed_shared_memory &mem,
		uint32_t cap, uint32_t stack_bytes, const char *spec)
		: capacity(cap), mask(cap - 1), max_stack_bytes(stack_bytes),
		  stack_storage(mem.get_segment_manager())
	{
		rule_count = parse_rules(spec, rules, MAX_RULES);
		for (uint32_t i = 0; i < capacity; ++i)
			slots[i].seq.store(i, std::memory_order_relaxed);
		if (max_stack_bytes > 0)
			stack_storage.resize(size_t(capacity) * max_stack_bytes);
	}

	uint16_t name_rule_mask(const char *prog_name) const noexcept
	{
		if (!prog_name)
			return 0;
		uint16_t m = 0;
		for (uint32_t i = 0; i < rule_count; ++i) {
			if (!rules[i].is_index &&
			    glob_match(rules[i].pattern, prog_name))
				m |= static_cast<uint16_t>(1u << i);
		}
		return m;
	}

	uint16_t index_rule_mask(int32_t idx) const noexcept
	{
		uint16_t m = 0;
		for (uint32_t i = 0; i < rule_count; ++i) {
			if (rules[i].is_index && rules[i].prog_index == idx)
				m |= static_cast<uint16_t>(1u << i);
		}
		return m;
	}

	uint8_t *stack_buf(uint32_t idx) noexcept
	{
		return max_stack_bytes ?
			       stack_storage.data() +
				       size_t(idx) * max_stack_bytes :
			       nullptr;
	}

	void mark_vcpu_in_flight(int vcpu, uint64_t pos) noexcept
	{
		if (vcpu >= 0 && vcpu < BPFTIME_MAX_CPU_COUNT)
			async_in_flight[vcpu].tag.store(
				pos + 1, std::memory_order_release);
	}

	void clear_vcpu_in_flight(int vcpu, uint64_t pos) noexcept
	{
		if (vcpu < 0 || vcpu >= BPFTIME_MAX_CPU_COUNT)
			return;
		uint64_t expected = pos + 1;
		(void)async_in_flight[vcpu].tag.compare_exchange_strong(
			expected, 0, std::memory_order_acq_rel,
			std::memory_order_relaxed);
	}

	uint64_t try_reserve(int32_t pid, int32_t tid) noexcept
	{
		uint64_t pos = prod_pos.load(std::memory_order_relaxed);
		for (;;) {
			slot_t &s = slots[pos & mask];
			const uint64_t seq = s.seq.load(std::memory_order_acquire);
			const intptr_t diff =
				static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);
			if (diff == 0) {
				if (prod_pos.compare_exchange_weak(
					    pos, pos + 1, std::memory_order_relaxed)) {
					s.vcpu.store(-1, std::memory_order_relaxed);
					s.writer_tid.store(tid, std::memory_order_relaxed);
					s.writer_pid.store(pid, std::memory_order_release);
					return pos;
				}
			} else if (diff < 0) {
				return INVALID_POS;
			} else {
				pos = prod_pos.load(std::memory_order_relaxed);
			}
		}
	}

	bool commit(uint64_t pos) noexcept
	{
		slot_t &s = slots[pos & mask];
		uint64_t expected = pos;
		if (!s.seq.compare_exchange_strong(expected, pos + 1,
						   std::memory_order_release,
						   std::memory_order_relaxed))
			return false;
		s.writer_pid.store(0, std::memory_order_relaxed);
		s.writer_tid.store(0, std::memory_order_relaxed);
		enqueued.fetch_add(1, std::memory_order_relaxed);
		return true;
	}

	// Must be called while holding consumer_lock. If a previous collector
	// died mid-continuation, unpin its tagged vCPU slot and advance past the
	// half-executed entry so it is never re-run.
	bool recover_crashed_consumer() noexcept
	{
		const uint64_t apos = active_pos.load(std::memory_order_acquire);
		if (apos == INVALID_POS)
			return false;
		const int32_t av = active_vcpu.load(std::memory_order_acquire);
		clear_vcpu_in_flight(av, apos);
		slot_t &s = slots[apos & mask];
		uint64_t expected = apos + 1;
		(void)s.seq.compare_exchange_strong(expected, apos + capacity,
						    std::memory_order_acq_rel,
						    std::memory_order_relaxed);
		const uint64_t cpos = cons_pos.load(std::memory_order_acquire);
		if (cpos <= apos)
			cons_pos.store(apos + 1, std::memory_order_release);
		active_vcpu.store(-1, std::memory_order_relaxed);
		active_pos.store(INVALID_POS, std::memory_order_release);
		dead_skipped.fetch_add(1, std::memory_order_relaxed);
		return true;
	}

	static bool producer_thread_dead(int32_t pid, int32_t tid) noexcept
	{
#if defined(__linux__) && defined(SYS_tgkill)
		if (pid > 0 && tid > 0)
			return ::syscall(SYS_tgkill, pid, tid, 0) == -1 &&
			       errno == ESRCH;
#endif
		if (pid > 0)
			return ::kill(pid, 0) == -1 && errno == ESRCH;
		return false;
	}

	// Must be called while holding consumer_lock.
	bool peek_ready(uint64_t &pos_out, uint64_t &stalled_pos,
			std::chrono::steady_clock::time_point &stalled_since) noexcept
	{
		for (;;) {
			const uint64_t pos = cons_pos.load(std::memory_order_acquire);
			slot_t &s = slots[pos & mask];
			const uint64_t seq = s.seq.load(std::memory_order_acquire);
			const intptr_t diff =
				static_cast<intptr_t>(seq) -
				static_cast<intptr_t>(pos + 1);
			if (diff == 0) {
				stalled_pos = INVALID_POS;
				pos_out = pos;
				return true;
			}
			// Reclaim a reserved slot abandoned by a killed producer
			// thread (including single-thread death in a live process
			// or death right after prod_pos reservation).
			const uint64_t ppos = prod_pos.load(std::memory_order_acquire);
			if (ppos > pos && diff == -1) {
				const int32_t wpid =
					s.writer_pid.load(std::memory_order_acquire);
				const int32_t wtid =
					s.writer_tid.load(std::memory_order_relaxed);
				bool dead = false;
				if (wpid > 0) {
					dead = producer_thread_dead(wpid, wtid);
				} else {
					const auto now =
						std::chrono::steady_clock::now();
					if (stalled_pos != pos) {
						stalled_pos = pos;
						stalled_since = now;
					} else if (now - stalled_since >=
						   std::chrono::milliseconds(200)) {
						dead = true;
					}
				}
				if (dead) {
					uint64_t expected = pos;
					if (s.seq.compare_exchange_strong(
						    expected, pos + capacity,
						    std::memory_order_acq_rel,
						    std::memory_order_acquire)) {
						const int32_t svcpu = s.vcpu.load(
							std::memory_order_acquire);
						clear_vcpu_in_flight(svcpu, pos);
						s.writer_pid.store(
							0, std::memory_order_relaxed);
						s.writer_tid.store(
							0, std::memory_order_relaxed);
						cons_pos.store(
							pos + 1,
							std::memory_order_release);
						dead_skipped.fetch_add(
							1, std::memory_order_relaxed);
						stalled_pos = INVALID_POS;
						continue;
					}
				}
			}
			return false;
		}
	}

	void release_consumed(uint64_t pos) noexcept
	{
		slots[pos & mask].seq.store(pos + capacity,
					    std::memory_order_release);
		cons_pos.store(pos + 1, std::memory_order_release);
		consumed.fetch_add(1, std::memory_order_relaxed);
	}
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
	bpftime_async_tail_call_ring *async_tail_call_ring = nullptr;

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
	int vcpu_slot_count() const noexcept
	{
		return vcpu_locks ? static_cast<int>(vcpu_locks->ncpu) : 0;
	}
	bool has_async_tail_call_ring() const noexcept
	{
		return async_tail_call_ring != nullptr;
	}
	bpftime_async_tail_call_ring *get_async_tail_call_ring() noexcept
	{
		if (__builtin_expect(async_tail_call_ring != nullptr, 0))
			return async_tail_call_ring;
		if (vcpu_locks &&
		    static_cast<int>(vcpu_locks->ncpu) > bpftime_possible_cpus()) {
			async_tail_call_ring =
				segment.get_segment_manager()
					->find_no_lock<
						bpftime_async_tail_call_ring>(
						"bpftime_async_tail_call_ring")
					.first;
		}
		return async_tail_call_ring;
	}
	bpftime_vcpu_locks *get_vcpu_locks() const noexcept
	{
		return vcpu_locks;
	}
	void bump_async_prog_array_gen() noexcept
	{
		if (async_tail_call_ring)
			async_tail_call_ring->prog_array_gen.fetch_add(
				1, std::memory_order_release);
	}
	bool all_prog_arrays_async_eligible() const noexcept;
	int try_lease_vcpu(int cpu) noexcept
	{
		if (!vcpu_locks || vcpu_locks->ncpu == 0)
			return -1;
		const int count = static_cast<int>(vcpu_locks->ncpu);
		auto *ring = async_tail_call_ring;
		if (__builtin_expect(ring == nullptr, 1)) {
			const int real_ncpu = bpftime_possible_cpus();
			if (__builtin_expect(count <= real_ncpu, 1))
				return try_lease_shm_slot(vcpu_locks->locks,
							  count, cpu);
			// Late ring creation fallback: attach once lock-free.
			ring = segment.get_segment_manager()
				       ->find_no_lock<
					       bpftime_async_tail_call_ring>(
					       "bpftime_async_tail_call_ring")
				       .first;
			async_tail_call_ring = ring;
			if (ring == nullptr)
				return try_lease_shm_slot(vcpu_locks->locks,
							  real_ncpu, cpu);
		}
		auto try_slot = [&](int idx) noexcept -> bool {
			if (ring->async_in_flight[idx].tag.load(
				    std::memory_order_acquire) != 0)
				return false;
			if (!vcpu_locks->locks[idx].try_lock())
				return false;
			if (ring->async_in_flight[idx].tag.load(
				    std::memory_order_acquire) != 0) {
				vcpu_locks->locks[idx].unlock();
				return false;
			}
			return true;
		};
		const int real_ncpu = std::min(bpftime_possible_cpus(), count);
		const int home = cpu >= 0 ? (cpu % real_ncpu) : 0;
		// 1) Scan all real CPU slots [0, real_ncpu) first so ordinary
		// sync programs keep per-CPU map updates in real columns while
		// any real slot is free.
		for (int i = 0; i < real_ncpu; ++i) {
			const int idx = (home + i) % real_ncpu;
			if (try_slot(idx))
				return idx;
		}
		// 2) Only spill to the overflow pool [real_ncpu, count) when
		// every real CPU slot is occupied or pinned in-flight.
		const int extra = count - real_ncpu;
		if (extra > 0) {
			const int ostart = (home * 7) % extra;
			for (int i = 0; i < extra; ++i) {
				const int idx = real_ncpu + ((ostart + i) % extra);
				if (try_slot(idx))
					return idx;
			}
		}
		shm_trylock_skips.fetch_add(1, std::memory_order_relaxed);
		return -1;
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
	void init_async_tail_call(bool find_or_create);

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

} // namespace bpftime

#endif
