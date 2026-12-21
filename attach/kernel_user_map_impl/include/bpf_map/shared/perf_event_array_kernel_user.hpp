/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_PERF_EVENT_ARRAY_KERNEL_USER
#define _BPFTIME_PERF_EVENT_ARRAY_KERNEL_USER
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#if __linux__
#include <linux/perf_event.h>
#endif
#include <atomic>
#include <cstddef>
#include <pthread.h>
#include <vector>

// Opaque libbpf handle, fully defined by <bpf/libbpf.h> in the .cpp.
struct user_ring_buffer;

namespace bpftime
{

// Process-local lock-free .bss table of ring buffer handles. Slots are
// write-once (id: 0 -> key > 0) and scanned linearly, so concurrent callers
// converge on one slot with a plain fixed C array: no heap, no std
// containers, no locks, no exceptions, and no __cxa_atexit destructors.
// A handle that loses the publish race is handed back to the caller's
// release function instead of being deleted. Error codes are written to
// err_out; host errno is neither read nor mutated here.
template <typename Handle> class perf_user_ringbuf_registry {
	struct slot {
		std::atomic<int> id{ 0 };
		std::atomic<Handle *> rb{ nullptr };
	};
	static_assert(std::atomic<int>::is_always_lock_free &&
		      std::atomic<Handle *>::is_always_lock_free);
	slot slots[64]{};

    public:
	static constexpr int capacity = 64;

	template <typename Factory>
	Handle *get_or_create(int key, Factory &&factory,
			      void (*release)(Handle *),
			      int *err_out = nullptr) noexcept
	{
		if (key <= 0) {
			if (err_out)
				*err_out = -EPERM;
			return nullptr;
		}
		for (slot &s : slots) {
			int k = s.id.load(std::memory_order_acquire);
			if (k == 0)
				s.id.compare_exchange_strong(
					k, key, std::memory_order_acq_rel,
					std::memory_order_acquire);
			if (k != 0 && k != key)
				continue;
			if (Handle *w = s.rb.load(std::memory_order_acquire))
				return w;
			Handle *cand = factory(err_out);
			if (!cand)
				return nullptr;
			Handle *exp = nullptr;
			if (s.rb.compare_exchange_strong(
				    exp, cand, std::memory_order_acq_rel,
				    std::memory_order_acquire))
				return cand;
			release(cand);
			return exp;
		}
		if (err_out)
			*err_out = -ENOMEM;
		return nullptr;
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
	uint32_t local_slot_;

    public:
	const static bool should_lock = false;
	perf_event_array_kernel_user_impl(uint32_t local_slot,
					  uint32_t key_size,
					  uint32_t value_size,
					  uint32_t max_entries,
					  int kernel_perf_id);
	~perf_event_array_kernel_user_impl();

	void *elem_lookup(const void *key, int *err_out = nullptr);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	::user_ring_buffer *
	ensure_current_map_user_ringbuf(int *err_out = nullptr) noexcept;
	// Returns 0, or a negative errno.
	int output_data_into_kernel(const void *buf, size_t size);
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
