/* SPDX-License-Identifier: MIT */
#ifndef BPFTIME_QUEUE_MAP_HPP
#define BPFTIME_QUEUE_MAP_HPP

#include <bpf_map/map_common_def.hpp>
#include <robust_shm_mutex.hpp>
#include "linux/bpf.h"
#include <cerrno>
#include <cstdint>
#include <cstring>

namespace bpftime
{

// Preallocated crash-safe circular buffer backing BPF_MAP_TYPE_QUEUE
// (IsStack=false, FIFO) and BPF_MAP_TYPE_STACK (IsStack=true, LIFO).
// Guarded internally by a self-healing robust_shm_recovering_mutex so dup()ed
// descriptors share one lock and SIGKILL never poisons the map. head and count
// share one word, so every push, pop and overwrite publishes with a single
// store and a writer killed mid-operation leaves the old or the new ring.
template <bool IsStack> class queue_stack_map_impl {
	unsigned int _value_size;
	unsigned int _max_entries;
	bytes_vec data;
	uint64_t state = 0; // head in the low 32 bits, count in the high 32
	mutable robust_shm_recovering_mutex lock;

	uint8_t *slot_ptr(unsigned int idx) noexcept
	{
		return data.data() + size_t(idx) * _value_size;
	}
	unsigned int next_index(unsigned int idx) const noexcept
	{
		return (idx + 1 == _max_entries) ? 0 : idx + 1;
	}
	static unsigned int head_of(uint64_t s) noexcept
	{
		return (unsigned int)s;
	}
	static unsigned int count_of(uint64_t s) noexcept
	{
		return (unsigned int)(s >> 32);
	}
	uint64_t load_state() const noexcept
	{
		return __atomic_load_n(&state, __ATOMIC_ACQUIRE);
	}
	void publish(unsigned int head, unsigned int count) noexcept
	{
		__atomic_store_n(&state, (uint64_t(count) << 32) | head,
				 __ATOMIC_RELEASE);
	}
	unsigned int read_index(unsigned int head,
				unsigned int count) const noexcept
	{
		if constexpr (!IsStack)
			return head;
		const unsigned int off = count - 1;
		const unsigned int rem = _max_entries - head;
		return off < rem ? head + off : off - rem;
	}
	unsigned int tail_index(unsigned int head,
				unsigned int count) const noexcept
	{
		const unsigned int rem = _max_entries - head;
		return count < rem ? head + count : count - rem;
	}

	long read_elem(void *value, bool pop, bool blocking)
	{
		return with_robust_shm_lock(
			true, blocking, lock, [&]() -> long {
				const uint64_t s = load_state();
				const unsigned int head = head_of(s),
						   count = count_of(s);
				if (_value_size == 0 || _max_entries == 0 ||
				    count == 0) {
					errno = ENOENT;
					return -1;
				}
				if (value != nullptr)
					std::memcpy(value,
						    slot_ptr(read_index(head,
									count)),
						    _value_size);
				if (pop)
					publish(IsStack ? head :
							  next_index(head),
						count - 1);
				return 0;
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
	}
	~queue_stack_map_impl() = default;
	queue_stack_map_impl(const queue_stack_map_impl &) = delete;
	queue_stack_map_impl &operator=(const queue_stack_map_impl &) = delete;

	void *elem_lookup(const void *, bool blocking = true)
	{
		return with_robust_shm_lock(
			true, blocking, lock, [&]() -> void * {
				const uint64_t s = load_state();
				if (_value_size == 0 || _max_entries == 0 ||
				    count_of(s) == 0) {
					errno = ENOENT;
					return nullptr;
				}
				return slot_ptr(
					read_index(head_of(s), count_of(s)));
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
		errno = EINVAL;
		return -1;
	}

	long map_push_elem(const void *value, uint64_t flags,
			   bool blocking = true)
	{
		if (value == nullptr || _value_size == 0 || _max_entries == 0 ||
		    (flags != BPF_ANY && flags != BPF_EXIST)) {
			errno = EINVAL;
			return -1;
		}
		return with_robust_shm_lock(
			true, blocking, lock, [&]() -> long {
				const uint64_t s = load_state();
				const unsigned int head = head_of(s),
						   count = count_of(s);
				if (count >= _max_entries) {
					if (flags != BPF_EXIST) {
						errno = E2BIG;
						return -1;
					}
					std::memcpy(slot_ptr(head), value,
						    _value_size);
					publish(next_index(head), count);
					return 0;
				}
				std::memcpy(slot_ptr(tail_index(head, count)),
					    value, _value_size);
				publish(head, count + 1);
				return 0;
			},
			"queue_stack_map");
	}

	long map_pop_elem(void *value, bool blocking = true)
	{
		if (value == nullptr) {
			errno = EINVAL;
			return -1;
		}
		return read_elem(value, true, blocking);
	}

	long map_peek_elem(void *value, bool blocking = true)
	{
		if (value == nullptr) {
			errno = EINVAL;
			return -1;
		}
		return read_elem(value, false, blocking);
	}

	unsigned int get_value_size() const noexcept { return _value_size; }
	unsigned int get_max_entries() const noexcept { return _max_entries; }
	size_t get_current_size() const noexcept
	{
		return count_of(load_state());
	}
};

using queue_map_impl = queue_stack_map_impl<false>;

} // namespace bpftime

#endif
