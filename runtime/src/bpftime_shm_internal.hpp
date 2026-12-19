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
#include <cstddef>
#include <functional>
#include <cstring>
#include <type_traits>
#if defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#endif
#include "bpftime_shm.hpp"
#include <handler/handler_manager.hpp>
#include <optional>
#include <cstdint>

namespace bpftime
{
template <bool Lru> class basic_hash_map_impl;
using hash_map_impl = basic_hash_map_impl<false>;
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

static constexpr std::uint64_t BPFTIME_EPOCH_SEQ_MISSING = UINT64_MAX - 1;

// Shared-memory global tracing session counter.
// Monotonically incremented by begin_new_session() under shm_lifecycle_lock.
struct bpftime_global_epoch_state {
	std::uint64_t epoch_seq = 0;
};

// Lock-free trace pipe. Every BPF print helper (bpf_trace_printk,
// bpf_trace_vprintk and the GPU helper puts forwarding path) publishes
// formatted messages here instead of touching the host process stdio; a
// separate `bpftime trace` reader process consumes them from the same
// segment. Flat fixed layout, no pointers, no locks, no heap allocation.
//
// Publishers reserve a monotonic ticket and claim the matching slot with a
// compare-and-swap: a high "busy" bit marks an in-flight write, so a
// publisher one ring turn late loses the claim, counts a drop, and never
// overwrites a newer generation. The payload is made of lock-free atomics and
// the publish sequence is a seqlock, so readers either take a complete
// snapshot or retry the same slot. A read cursor only moves forward: a slow
// reader is fast-forwarded to the newest TRACE_PIPE_SLOTS messages and never
// blocks writers.
struct bpftime_trace_pipe {
	static constexpr uint32_t TRACE_PIPE_SLOTS = 64;
	static constexpr uint32_t TRACE_PIPE_MSG_MAX = 512;
	static constexpr uint32_t TRACE_PIPE_WORDS =
		TRACE_PIPE_MSG_MAX / sizeof(uint64_t);
	// High bit of a slot's sequence value: a publisher currently owns the
	// slot. Published tickets start at 1 and never reach this bit.
	static constexpr uint64_t SEQ_BUSY = 1ULL << 63;

	struct slot {
		std::atomic<uint64_t> seq{ 0 };
		std::atomic<uint32_t> len{ 0 };
		std::atomic<uint64_t> words[TRACE_PIPE_WORDS]{};
	};
	static_assert(std::atomic<uint64_t>::is_always_lock_free);
	static_assert(std::atomic<uint32_t>::is_always_lock_free);

	std::atomic<uint64_t> write_seq{ 0 };
	std::atomic<uint64_t> dropped{ 0 };
	slot slots[TRACE_PIPE_SLOTS];

	static uint64_t load_word(const char *p) noexcept
	{
		uint64_t w = 0;
		memcpy(&w, p, sizeof(w));
		return w;
	}

	// Stores at most TRACE_PIPE_MSG_MAX bytes and returns the number of
	// bytes stored. Returns 0 for an empty message or when the slot is
	// already held by an in-flight publisher from a newer generation; each
	// lost message increments dropped. Safe from any mapped process.
	uint64_t write(const char *msg, size_t len) noexcept
	{
		if (msg == nullptr || len == 0)
			return 0;
		const uint64_t ticket =
			write_seq.fetch_add(1, std::memory_order_relaxed) + 1;
		slot &s = slots[ticket & (TRACE_PIPE_SLOTS - 1)];
		uint64_t claimed = s.seq.load(std::memory_order_relaxed);
		if ((claimed & SEQ_BUSY) != 0 ||
		    !s.seq.compare_exchange_strong(
			    claimed, claimed | SEQ_BUSY,
			    std::memory_order_acquire,
			    std::memory_order_relaxed)) {
			dropped.fetch_add(1, std::memory_order_relaxed);
			return 0;
		}
		const size_t n = len > TRACE_PIPE_MSG_MAX ?
					 TRACE_PIPE_MSG_MAX :
					 len;
		s.len.store(static_cast<uint32_t>(n),
			    std::memory_order_relaxed);
		size_t off = 0;
		for (; off + sizeof(uint64_t) <= n;
		     off += sizeof(uint64_t))
			s.words[off / sizeof(uint64_t)].store(
				load_word(msg + off),
				std::memory_order_relaxed);
		if (off < n) {
			uint64_t tail = 0;
			memcpy(&tail, msg + off, n - off);
			s.words[off / sizeof(uint64_t)].store(
				tail, std::memory_order_relaxed);
		}
		std::atomic_thread_fence(std::memory_order_release);
		s.seq.store(ticket, std::memory_order_release);
		return static_cast<uint64_t>(n);
	}

	// Copies the next message at or after *next_seq into out, a caller
	// buffer of at least TRACE_PIPE_MSG_MAX bytes, advances *next_seq past
	// it, and returns the message length. Returns 0 when no published
	// message is available. The cursor only moves forward: a slot left
	// busy by a dead publisher or holding a newer generation is skipped or
	// jumped to, never replayed.
	size_t read(uint64_t &next_seq, char *out) const noexcept
	{
		const uint64_t head =
			write_seq.load(std::memory_order_acquire);
		if (next_seq == 0)
			next_seq = 1;
		if (head < next_seq)
			return 0;
		if (head - next_seq >= TRACE_PIPE_SLOTS)
			next_seq = head - TRACE_PIPE_SLOTS + 1;
		while (next_seq <= head) {
			const slot &s =
				slots[next_seq & (TRACE_PIPE_SLOTS - 1)];
			const uint64_t seq1 =
				s.seq.load(std::memory_order_acquire);
			if (seq1 == 0 || (seq1 & SEQ_BUSY) != 0 ||
			    seq1 != next_seq) {
				uint64_t cur = seq1;
				for (int spin = 0; spin < 64; ++spin) {
					cur = s.seq.load(
						std::memory_order_acquire);
					if (cur != 0 && (cur & SEQ_BUSY) == 0)
						break;
				}
				if (cur == next_seq)
					continue;
				if ((cur & SEQ_BUSY) == 0 && cur > next_seq)
					next_seq = cur;
				else
					++next_seq;
				continue;
			}
			const size_t n = static_cast<size_t>(
				s.len.load(std::memory_order_relaxed));
			size_t off = 0;
			for (; off + sizeof(uint64_t) <= n;
			     off += sizeof(uint64_t)) {
				const uint64_t w =
					s.words[off / sizeof(uint64_t)].load(
						std::memory_order_relaxed);
				memcpy(out + off, &w, sizeof(w));
			}
			if (off < n) {
				const uint64_t w =
					s.words[off / sizeof(uint64_t)].load(
						std::memory_order_relaxed);
				memcpy(out + off, &w, n - off);
			}
			std::atomic_thread_fence(std::memory_order_acquire);
			const uint64_t seq2 =
				s.seq.load(std::memory_order_relaxed);
			if (seq2 != seq1 || (seq2 & SEQ_BUSY) != 0)
				continue;
			++next_seq;
			return n;
		}
		return 0;
	}

	uint64_t dropped_count() const noexcept
	{
		return dropped.load(std::memory_order_acquire);
	}
};
static_assert(std::is_trivially_destructible_v<bpftime_trace_pipe>);

static constexpr int BPFTIME_MAX_CPU_COUNT = 1024;

struct bpftime_vcpu_locks {
	// One slot per possible CPU.
	uint32_t ncpu = bpftime_possible_cpus();
	robust_shm_recovering_mutex locks[BPFTIME_MAX_CPU_COUNT];
};

// Bounded per-slot robust-mutex ring for opt-in out-of-process async BPF
// execution (BPFTIME_ASYNC_EXEC). Constructed in SHM only when configured,
// leaving bpftime_vcpu_locks and the default-OFF path untouched. Slot i is
// paired 1:1 with overflow per-CPU column (real_ncpu + i).
class bpftime_prog;

struct bpftime_async_tail_call_ring {
	static constexpr uint32_t MAX_RULES = 16;
	static constexpr uint32_t MAX_CAPACITY = 512;
	static constexpr uint32_t MAX_CTX_BYTES = 320;

	struct rule {
		bool is_index = false;
		int32_t prog_index = -1;
		uint8_t nth = 0; // 0 = entry offload; 1..32 = N-th tail_call
		char pattern[32]{};
	};

	struct slot_t {
		robust_shm_recovering_mutex lock;
		std::atomic<uint8_t> ready{ 0 };
		std::atomic<uint8_t> executing{ 0 };
		uint8_t tail_call_depth = 0;
		uint8_t has_cookie = 0;
		int32_t target_prog_fd = -1;
		int32_t pid = 0;
		int32_t tid = 0;
		uint32_t ctx_len = 0;
		uint32_t stack_len = 0;
		char comm[16]{};
		uint64_t fsbase = 0;
		uint64_t stack_rsp = 0;
		uint64_t ktime_ns = 0;
		uint64_t attach_cookie = 0;
		uint64_t func_ip = 0;
		uint8_t ctx_buf[MAX_CTX_BYTES]{};
	};

	uint32_t real_ncpu = 0, capacity = 0, mask = 0, max_stack_bytes = 0,
		 rule_count = 0;
	rule rules[MAX_RULES]{};
	std::atomic<uint64_t> prog_array_gen{ 1 };
	std::atomic<uint32_t> prod_seed{ 0 };
	std::atomic<uint64_t> enqueued{ 0 }, consumed{ 0 }, sync_fallbacks{ 0 },
		dead_skipped{ 0 };
	slot_t slots[MAX_CAPACITY];
	bytes_vec stack_storage;

	static bool glob_match(const char *p, const char *s) noexcept
	{
		const char *star = nullptr, *ss = s;
		while (*s) {
			if (*p == '*') { star = p++; ss = s; }
			else if (*p == *s) { ++p; ++s; }
			else if (star) { p = star + 1; s = ++ss; }
			else return false;
		}
		while (*p == '*') ++p;
		return *p == '\0';
	}

	static uint32_t parse_rules(const char *spec, rule *out,
				    uint32_t max_rules) noexcept
	{
		if (!spec || !*spec)
			return 0;
		uint32_t count = 0;
		for (const char *p = spec; *p && count < max_rules;) {
			while (*p == ',' || *p == ' ' || *p == '\t')
				++p;
			if (!*p)
				break;
			const char *end = p, *colon = nullptr;
			for (; *end && *end != ','; ++end)
				if (*end == ':')
					colon = end;
			const char *pe = colon ? colon : end;
			while (pe > p && (pe[-1] == ' ' || pe[-1] == '\t'))
				--pe;
			bool has_nth = false;
			unsigned long nth_val = 0;
			if (colon && colon + 1 < end) {
				for (const char *q = colon + 1; q < end; ++q)
					if (*q >= '0' && *q <= '9') {
						nth_val = nth_val * 10 + (unsigned)(*q - '0');
						has_nth = true;
					}
			}
			const size_t plen = static_cast<size_t>(pe - p);
			if (plen > 0) {
				rule &r = out[count] = {};
				if (*p == '#' && plen > 1) {
					int32_t idx = 0;
					bool ok = true;
					for (size_t i = 1; i < plen && ok; ++i)
						ok = (p[i] >= '0' && p[i] <= '9') &&
						     ((idx = idx * 10 + (p[i] - '0')), true);
					if (ok) {
						r.is_index = true;
						r.prog_index = idx;
						r.nth = has_nth ?
							static_cast<uint8_t>(std::clamp(nth_val, 1UL, 32UL)) : 1;
						++count;
					}
				} else {
					const size_t n = std::min(plen, sizeof(r.pattern) - 1);
					std::memcpy(r.pattern, p, n);
					r.pattern[n] = '\0';
					r.nth = has_nth ?
						static_cast<uint8_t>(std::clamp(nth_val, 0UL, 32UL)) : 0;
					++count;
				}
			}
			p = end;
		}
		return count;
	}

	bpftime_async_tail_call_ring(
		boost::interprocess::managed_shared_memory &mem,
		uint32_t rncpu, uint32_t cap, uint32_t stack_bytes,
		const char *spec)
		: real_ncpu(rncpu), capacity(cap), mask(cap - 1),
		  max_stack_bytes(stack_bytes),
		  stack_storage(mem.get_segment_manager())
	{
		rule_count = parse_rules(spec, rules, MAX_RULES);
		if (max_stack_bytes > 0)
			stack_storage.resize(size_t(capacity) * max_stack_bytes);
	}

	bool matches_entry(const char *prog_name) const noexcept
	{
		if (!prog_name)
			return false;
		for (uint32_t i = 0; i < rule_count; ++i)
			if (!rules[i].is_index && rules[i].nth == 0 &&
			    glob_match(rules[i].pattern, prog_name))
				return true;
		return false;
	}

	uint16_t match_rule_mask(const char *prog_name,
				 int32_t idx) const noexcept
	{
		uint16_t m = 0;
		for (uint32_t i = 0; i < rule_count; ++i) {
			if (rules[i].nth == 0)
				continue;
			if (rules[i].is_index ? (rules[i].prog_index == idx) :
			    (prog_name && glob_match(rules[i].pattern, prog_name)))
				m |= static_cast<uint16_t>(1u << i);
		}
		return m;
	}

	uint8_t *stack_buf(uint32_t idx) noexcept
	{
		return max_stack_bytes ?
			       stack_storage.data() + size_t(idx) * max_stack_bytes :
			       nullptr;
	}

	// Claims an empty slot (pass 0) or reclaims a slot left behind by a
	// collector that died mid-continuation (executing != 0, pass 1). Live
	// queued slots are never dropped; full ring returns -1 for sync fallback.
	int try_claim_slot(uint32_t &tls_hint) noexcept
	{
		if (tls_hint == 0)
			tls_hint = prod_seed.fetch_add(1, std::memory_order_relaxed) + 1;
		const uint32_t start = (tls_hint++) & mask;
		for (int pass = 0; pass < 2; ++pass) {
			for (uint32_t i = 0; i < capacity; ++i) {
				const uint32_t idx = (start + i) & mask;
				slot_t &s = slots[idx];
				const uint8_t rdy = s.ready.load(std::memory_order_acquire);
				if (rdy != 0 &&
				    (pass == 0 ||
				     s.executing.load(std::memory_order_relaxed) == 0))
					continue;
				if (!s.lock.try_lock())
					continue;
				if (s.ready.load(std::memory_order_acquire) == 0)
					return static_cast<int>(idx);
				if (pass == 1 &&
				    s.executing.load(std::memory_order_relaxed) != 0) {
					s.executing.store(0, std::memory_order_relaxed);
					s.ready.store(0, std::memory_order_release);
					dead_skipped.fetch_add(1, std::memory_order_relaxed);
					return static_cast<int>(idx);
				}
				s.lock.unlock();
			}
		}
		return -1;
	}

	void unlock_slot(int idx) noexcept
	{
		if (idx >= 0 && static_cast<uint32_t>(idx) < capacity)
			slots[idx].lock.unlock();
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
	friend class shm_json_import;
	std::atomic<bool> *mock_flag = nullptr;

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
	bpftime_trace_pipe *trace_pipe = nullptr;

	// local agent config can be used for test or local process
	std::optional<struct runtime_config> local_runtime_config;
	uint64_t shm_generation = 0;
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	bool cuda_host_memory_registered = false;
	// Cached device-visible base address of the shm segment in this process.
	std::optional<uintptr_t> cuda_segment_device_base;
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
	std::shared_ptr<hash_map_impl> retain_hash_map(int fd)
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
		if (mock_flag)
			mock_flag->store(flag, std::memory_order_relaxed);
	}
	// Register the atomic flag toggled by set_enable_mock().
	void set_mock_flag(std::atomic<bool> *flag)
	{
		mock_flag = flag;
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
	// the new monotonic epoch_seq.
	std::uint64_t begin_new_session();
	// Agent/observer: read the current session epoch_seq without sleeping.
	// Returns BPFTIME_EPOCH_SEQ_MISSING if the epoch object isn't available.
	std::uint64_t read_epoch_seq() const noexcept;
	bool has_vcpu_locks() const noexcept { return vcpu_locks != nullptr; }
	int vcpu_slot_count() const noexcept
	{
		if (!vcpu_locks || vcpu_locks->ncpu == 0)
			return 0;
		return static_cast<int>(vcpu_locks->ncpu) +
		       (async_tail_call_ring ?
				static_cast<int>(async_tail_call_ring->capacity) : 0);
	}
	bool has_async_tail_call_ring() const noexcept { return async_tail_call_ring != nullptr; }
	bpftime_async_tail_call_ring *get_async_tail_call_ring() noexcept { return async_tail_call_ring; }
	void bump_async_prog_array_gen() noexcept
	{
		if (async_tail_call_ring)
			async_tail_call_ring->prog_array_gen.fetch_add(1, std::memory_order_release);
	}
	uint8_t compute_prog_async_flags(const bpftime_prog &prog) const noexcept;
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
	uint64_t local_generation() const noexcept
	{
		return shm_generation;
	}

	bool is_map_fd(int fd) const;

private:
	// Returns the map handler for `fd`, or nullptr (with errno=ENOENT) if
	// `fd` is not a map fd. Shared by the bpf_map_* accessors below.
	const bpf_map_handler *try_get_map_handler(int fd) const;

	// Returns the map handler when `fd` holds a map of `type`, otherwise
	// nullptr. Backs the typed is_*_map_fd and try_get_*_impl accessors.
	const bpf_map_handler *find_map_handler(int fd,
						 bpf_map_type type) const;
	void init_async_tail_call(bool find_or_create);

	// Roll back a partially installed handler slot after a Boost
	// bad_alloc, log that the segment is exhausted, and return -ENOMEM.
	// The segment is never grown while mapped: other processes keep the
	// old mapping, so growing it here would strand them on a smaller
	// mapping (and a remap would orphan their raw pointers into it).
	// Size the segment up front with BPFTIME_SHM_MEMORY_MB instead.
	int report_shm_exhaustion(int fd);

	// Calls f() to set a handler. Handler construction and map_init()
	// allocate in the segment, so exhaustion surfaces here as
	// boost::interprocess::bad_alloc; translate it to -ENOMEM instead
	// of letting it escape to callers,
	// including across the syscall-server / agent boundary.
	template <typename F> int set_handler_or_enomem(int fd, F &&f)
	{
		try {
			return f();
		} catch (const boost::interprocess::bad_alloc &) {
			return report_shm_exhaustion(fd);
		}
	}

public:
	bool is_ringbuf_map_fd(int fd) const;
	bool is_array_map_fd(int fd) const;

	bool is_shared_perf_event_array_map_fd(int fd) const;
	bool is_perf_event_handler_fd(int fd) const;
	bool is_software_perf_event_handler_fd(int fd) const;

	bool is_stack_trace_map_fd(int fd) const;
	std::optional<stack_trace_map_impl *>
	try_get_stack_trace_impl(int fd) const;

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
	const void *bpf_map_lookup_percpu_elem(int fd, const void *key,
					       uint32_t cpu) const;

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
	software_perf_event_data *try_get_software_perf_data(int fd) const;
	// remove a fake fd from the manager.
	// The fake fd should be closed by the caller.
	void close_fd(int fd);
	bool is_exist_fake_fd(int fd) const;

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
	get_software_perf_event_raw_buffer(int fd, size_t buffer_sz,
					   int *err_out = nullptr) const;

	int add_custom_perf_event(int type, const char *attach_argument);
	bpftime::shm_open_type get_open_type() const
	{
		return open_type;
	}

	// Lock-free ring backing bpf_trace_printk / bpf_puts output. Null in
	// segments opened from an incompatible older layout; print helpers
	// then drop messages instead of writing to the host stdio.
	bpftime_trace_pipe *get_trace_pipe() noexcept
	{
		return trace_pipe;
	}
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	bool register_cuda_host_memory();
	// Host base address and size of the shm segment. Map values returned by
	// host-side lookups live inside this segment, so device-visible pointers
	// must be derived from the segment base, not from a mailbox object.
	uintptr_t get_segment_base() const
	{
		return reinterpret_cast<uintptr_t>(segment.get_address());
	}
	std::size_t get_segment_size() const
	{
		return segment.get_size();
	}
	// Device-visible base address of the registered shm segment in this
	// process. Returns 0 when the segment was not registered for the device.
	uintptr_t get_cuda_segment_device_base();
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
