/* SPDX-License-Identifier: MIT */
#ifndef BPFTIME_QUEUE_MAP_HPP
#define BPFTIME_QUEUE_MAP_HPP

#include <bpf_map/map_common_def.hpp>
#include <bpftime_runtime_rs.h>
#include <robust_shm_mutex.hpp>
#include <cerrno>
#include <cstdint>
#include <cstring>

namespace bpftime
{

// Preallocated crash-safe circular buffer backing BPF_MAP_TYPE_QUEUE
// (IsStack=false, FIFO) and BPF_MAP_TYPE_STACK (IsStack=true, LIFO). All ring
// arithmetic lives in the no_std Rust core; this adapter owns only the flat
// SHM allocation, the self-healing robust mutex (dup()ed descriptors share
// one lock and SIGKILL never poisons the map) and the per-call descriptor
// that resolves process-local pointers into the shared segment.
template <bool IsStack> class queue_stack_map_impl {
	unsigned int _value_size;
	unsigned int _max_entries;
	bytes_vec data;
	uint64_t state = 0; // head in the low 32 bits, count in the high 32
	mutable robust_shm_recovering_mutex lock;

	bpftime_rs_queue_stack_map descriptor() const noexcept
	{
		return bpftime_rs_queue_stack_map{
			static_cast<uint8_t>(IsStack), _value_size, _max_entries,
			const_cast<uint8_t *>(data.data()),
			const_cast<uint64_t *>(&state)
		};
	}

	long read_elem(void *value, bool pop, bool blocking)
	{
		return with_robust_shm_lock(
			true, blocking, lock, [&]() -> long {
				auto h = descriptor();
				return long(bpftime_rs_queue_stack_read(
					&h, static_cast<uint8_t *>(value),
					static_cast<uint8_t>(pop)));
			},
			"queue_stack_map");
	}

    public:
	static constexpr bool should_lock = false;

	queue_stack_map_impl(boost::interprocess::managed_shared_memory &memory,
			     unsigned int value_size, unsigned int max_entries)
		: _value_size(value_size), _max_entries(max_entries),
		  data(size_t(value_size) * max_entries, 0,
		       memory.get_segment_manager())
	{
		auto h = descriptor();
		bpftime_rs_queue_stack_init(&h, static_cast<uint8_t>(IsStack),
					    value_size,
					    max_entries, data.data(), &state);
	}
	~queue_stack_map_impl() = default;
	queue_stack_map_impl(const queue_stack_map_impl &) = delete;
	queue_stack_map_impl &operator=(const queue_stack_map_impl &) = delete;

	void *elem_lookup(const void *, bool blocking = true)
	{
		return with_robust_shm_lock(
			true, blocking, lock, [&]() -> void * {
				auto h = descriptor();
				return bpftime_rs_queue_stack_lookup(&h);
			},
			"queue_stack_map");
	}

	long elem_update(const void *, const void *value, uint64_t flags,
			 bool blocking = true)
	{
		return map_push_elem(value, flags, blocking);
	}

	long elem_delete(const void *, bool blocking = true)
	{
		return read_elem(nullptr, true, blocking);
	}

	int map_get_next_key(const void *, void *) const noexcept
	{
		return -EINVAL;
	}

	long map_push_elem(const void *value, uint64_t flags,
			   bool blocking = true)
	{
		if (value == nullptr || _value_size == 0 || _max_entries == 0 ||
		    (flags != bpf_map_flags::BPF_ANY && flags != bpf_map_flags::BPF_EXIST))
			return -EINVAL;
		return with_robust_shm_lock(
			true, blocking, lock, [&]() -> long {
				auto h = descriptor();
				return long(bpftime_rs_queue_stack_push(
					&h, static_cast<const uint8_t *>(value),
					flags));
			},
			"queue_stack_map");
	}

	long map_pop_elem(void *value, bool blocking = true)
	{
		if (value == nullptr)
			return -EINVAL;
		return read_elem(value, true, blocking);
	}

	long map_peek_elem(void *value, bool blocking = true)
	{
		if (value == nullptr)
			return -EINVAL;
		return read_elem(value, false, blocking);
	}

	unsigned int get_value_size() const noexcept { return _value_size; }
	unsigned int get_max_entries() const noexcept { return _max_entries; }
	size_t get_current_size() const noexcept
	{
		auto h = descriptor();
		return size_t(bpftime_rs_queue_stack_current_size(&h));
	}
};

using queue_map_impl = queue_stack_map_impl<false>;

} // namespace bpftime

#endif
