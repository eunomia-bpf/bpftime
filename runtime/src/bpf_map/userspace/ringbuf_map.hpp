/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _RINGBUF_MAP_HPP
#define _RINGBUF_MAP_HPP
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cstddef>
#include <cstdint>
#include <unistd.h>
#include "bpftime_flat_shm.hpp"
#include "robust_shm_mutex.hpp"

namespace bpftime
{
class ringbuf {
	uint32_t max_ent;
	// Page-aligned range inside the single flat session data segment.
	// The layout is [consumer page][producer page][2 * max_ent mirror].
	// A zero offset means cold allocation failed; every operation then
	// fails closed instead of dereferencing an unmapped address.
	uint64_t ring_offset = 0;
	uint64_t ring_size = 0;
	uint32_t page_size = 0;
	// Self-healing robust mutex: a producer killed mid-reserve recovers via
	// EOWNERDEAD without poisoning the ring.
	mutable robust_shm_recovering_mutex reserve_lock;

	uint8_t *ring_base() const noexcept
	{
		auto *base = static_cast<uint8_t *>(flat_shm_base());
		return base != nullptr ? base + ring_offset : nullptr;
	}
	unsigned long *consumer_pos() const noexcept
	{
		return reinterpret_cast<unsigned long *>(ring_base());
	}
	unsigned long *producer_pos() const noexcept
	{
		auto *base = ring_base();
		return base != nullptr ?
			       reinterpret_cast<unsigned long *>(
				       base + static_cast<size_t>(page_size)) :
			       nullptr;
	}
	uint8_t *data() const noexcept
	{
		auto *base = ring_base();
		return base != nullptr ?
			       base + static_cast<size_t>(page_size) * 2 :
			       nullptr;
	}
	// Resolve every ring pointer from one process-local base load, so a
	// hot-path operation pays the global-mapping lookup exactly once.
	struct ring_layout {
		unsigned long *consumer;
		unsigned long *producer;
		uint8_t *data;
	};
	ring_layout layout() const noexcept
	{
		auto *base = static_cast<uint8_t *>(flat_shm_base());
		if (base == nullptr)
			return { nullptr, nullptr, nullptr };
		auto *ring = base + ring_offset;
		const size_t page = static_cast<size_t>(page_size);
		return { reinterpret_cast<unsigned long *>(ring),
			 reinterpret_cast<unsigned long *>(ring + page),
			 ring + page * 2 };
	}
	uint32_t mask() const noexcept { return max_ent - 1; }

    public:
	ringbuf(uint32_t max_ent,
		boost::interprocess::managed_shared_memory &memory,
		const char *shm_name);
	~ringbuf();
	bool has_data() const;
	void *reserve(size_t size, int self_fd);
	void submit(const void *sample, bool discard);
	uint64_t query(uint64_t flags) const;
	int fetch_data(int (*)(void *ctx, void *data, size_t len), void *ctx);
	friend class ringbuf_map_impl;

	void lock_for_testing() const { (void)reserve_lock.lock(); }
	void unlock_for_testing() const { reserve_lock.unlock(); }
};

class ringbuf_map_impl {
	ringbuf ringbuf_impl;

    public:
	static constexpr bool should_lock = false;

	ringbuf_map_impl(uint32_t max_ent,
			 boost::interprocess::managed_shared_memory &memory,
			 const char *shm_name)
		: ringbuf_impl(max_ent, memory, shm_name)
	{
	}

	void *elem_lookup(const void *key);
	long elem_update(const void *key, const void *value, uint64_t flags);
	long elem_delete(const void *key);
	int map_get_next_key(const void *key, void *next_key);

	ringbuf *get_ringbuf() noexcept { return &ringbuf_impl; }
	bool has_data() const { return ringbuf_impl.has_data(); }
	int fetch_data(int (*cb)(void *ctx, void *data, size_t len), void *ctx)
	{
		return ringbuf_impl.fetch_data(cb, ctx);
	}
	void *get_consumer_page() const noexcept
	{
		return ringbuf_impl.consumer_pos();
	}
	void *get_producer_page() const noexcept
	{
		return ringbuf_impl.producer_pos();
	}
	void *reserve(size_t size, int self_fd)
	{
		return ringbuf_impl.reserve(size, self_fd);
	}
	void submit(const void *sample, bool discard)
	{
		ringbuf_impl.submit(sample, discard);
	}
	uint64_t query(uint64_t flags) const
	{
		return ringbuf_impl.query(flags);
	}
};

} // namespace bpftime
#endif
