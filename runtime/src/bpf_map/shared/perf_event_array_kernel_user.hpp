/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_PERF_EVENT_ARRAY_KERNEL_USER
#define _BPFTIME_PERF_EVENT_ARRAY_KERNEL_USER
#include <boost/interprocess/managed_shared_memory.hpp>
#if __linux__
#include <linux/perf_event.h>
#endif
#include <array>
#include <atomic>
#include <cstddef>
#include <pthread.h>
#include <vector>

namespace bpftime
{

// Process-local lock-free .bss table of per-map user ring buffer handles.
// Slots are write-once (id: 0 -> key > 0) and scanned linearly, so concurrent
// callers converge on one slot without locks, open-addressed hashing,
// exceptions, or __cxa_atexit destructors.
template <typename Wrapper> class perf_user_ringbuf_registry {
	struct slot {
		std::atomic<int> id{ 0 };
		std::atomic<Wrapper *> rb{ nullptr };
	};
	static_assert(std::atomic<int>::is_always_lock_free &&
		      std::atomic<Wrapper *>::is_always_lock_free);
	std::array<slot, 64> slots{};

    public:
	static constexpr std::size_t capacity = 64;

	template <typename Factory>
	Wrapper *get_or_create(int key, Factory &&factory) noexcept
	{
		if (key <= 0)
			return nullptr;
		for (slot &s : slots) {
			int k = s.id.load(std::memory_order_acquire);
			if (k == 0)
				s.id.compare_exchange_strong(
					k, key, std::memory_order_acq_rel,
					std::memory_order_acquire);
			if (k != 0 && k != key)
				continue;
			if (Wrapper *w = s.rb.load(std::memory_order_acquire))
				return w;
			Wrapper *cand = factory();
			if (!cand)
				return nullptr;
			Wrapper *exp = nullptr;
			if (s.rb.compare_exchange_strong(
				    exp, cand, std::memory_order_acq_rel,
				    std::memory_order_acquire))
				return cand;
			delete cand;
			return exp;
		}
		return nullptr;
	}

	void clear() noexcept
	{
		for (slot &s : slots) {
			delete s.rb.exchange(nullptr,
					     std::memory_order_acq_rel);
			s.id.store(0, std::memory_order_release);
		}
	}
};

// Here is an implementation of a perf event array that can output data from
// both userspace and kernel space It's corresponded with a normal perf event
// array in kernel, and it will be used by kernel ebpf programs But from the
// userspace, it will hold a user ringbuf (provided by libbpf). Once data was
// written, it will commit the data to the ringbuf. A kernel program will be
// attached to an intervally triggered event (e.g a timer perf event). This
// program will examine if data was available in the user ringbuf, and writes
// the data into the corresponding kernel perf event array.

// Data definition of things from userspace to kernel through user rb
// [8 bytes of data length][data]
class perf_event_array_kernel_user_impl {
	uint32_t dummy = 0xffffffff;
	uint32_t max_ent;
	int kernel_perf_id;
	int user_rb_id = -1;
	int pfd = -1;
	int transporter_prog_fd = -1;
    public:
	const static bool should_lock = false;
	perf_event_array_kernel_user_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t key_size, uint32_t value_size, uint32_t max_entries,
		int kernel_perf_id);
	~perf_event_array_kernel_user_impl();

	void *elem_lookup(const void *key, int *err_out = nullptr);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	struct user_ringbuffer_wrapper *
	ensure_current_map_user_ringbuf(int *err_out = nullptr);
	// Returns 0, or a negative errno.
	int output_data_into_kernel(const void *buf, size_t size);
	int get_user_ringbuf_fd();
};

// Create a bpf program that will check if the user_ringbuf has data and copy
// the data into the perf event
std::vector<uint64_t>
create_transporting_kernel_ebpf_program(int user_ringbuf_fd,
					int perf_event_array_fd);
// Create an intervally triggered perf event
int create_intervally_triggered_perf_event(int duration_ms);

} // namespace bpftime
#endif
