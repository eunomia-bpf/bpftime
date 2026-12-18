/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _RINGBUF_MAP_HPP
#define _RINGBUF_MAP_HPP
#include "bpftime_flat_shm.hpp"
#include <cstddef>
#include <cstdint>
#include "robust_shm_mutex.hpp"

namespace bpftime
{
class ringbuf {
	using buf_vec = shm_vector<char, true>;
	uint32_t max_ent;
	uint32_t mask() const noexcept { return max_ent - 1; }
	shm_offset_ptr<unsigned long> consumer_pos;
	shm_offset_ptr<unsigned long> producer_pos;
	shm_offset_ptr<uint8_t> data;
	// Self-healing robust mutex: a producer killed mid-reserve recovers via
	// EOWNERDEAD without poisoning the ring.
	mutable robust_shm_recovering_mutex reserve_lock;
	// page-aligned raw buffer
	buf_vec raw_buffer;

    public:
	bool has_data() const;
	void *reserve(size_t size, int self_fd);
	void submit(const void *sample, bool discard);
	uint64_t query(uint64_t flags) const;
	int fetch_data(int (*)(void *ctx, void *data, size_t len), void *ctx);
	ringbuf(uint32_t max_ent, managed_shared_memory &memory);
	~ringbuf() = default;
	friend class ringbuf_map_impl;

	void lock_for_testing() const { (void)reserve_lock.lock(); }
	void unlock_for_testing() const { reserve_lock.unlock(); }
};

class ringbuf_map_impl {
	ringbuf ringbuf_impl;

    public:
	static constexpr bool should_lock = false;

	ringbuf_map_impl(uint32_t max_ent, managed_shared_memory &memory)
		: ringbuf_impl(max_ent, memory)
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
		return ringbuf_impl.consumer_pos.get();
	}
	void *get_producer_page() const noexcept
	{
		return ringbuf_impl.producer_pos.get();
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
