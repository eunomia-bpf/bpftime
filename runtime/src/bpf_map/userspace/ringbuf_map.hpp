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
#include <functional>
#include <optional>
#include "robust_shm_mutex.hpp"

namespace bpftime
{
class ringbuf {
	using buf_vec = shm_vector<char, true>;
	uint32_t max_ent;
	uint32_t mask() const
	{
		return max_ent - 1;
	}
	shm_offset_ptr<unsigned long> consumer_pos;
	shm_offset_ptr<unsigned long> producer_pos;
	shm_offset_ptr<uint8_t> data;
	// Process-shared robust mutex: a producer killed while holding it is
	// recovered through EOWNERDEAD in lock_and_recover().
	mutable robust_shm_mutex reserve_lock;
	// page-aligned raw buffer
	buf_vec raw_buffer;

    public:
	bool has_data() const;
	void *reserve(size_t size, int self_fd);
	void submit(const void *sample, bool discard);
	uint64_t query(uint64_t flags) const;
	int fetch_data(int (*)(void *ctx, void *data, size_t len), void *ctx);
	ringbuf(uint32_t max_ent, managed_shared_memory &memory);
	friend class ringbuf_map_impl;
	~ringbuf();

	void lock_for_testing() const { (void)reserve_lock.lock_and_recover(); }
	void unlock_for_testing() const { reserve_lock.unlock(); }
};

// implementation of ringbuf map
class ringbuf_map_impl {
	ringbuf ringbuf_impl;

    public:
	const static bool should_lock = false;
	ringbuf_map_impl(uint32_t max_ent, managed_shared_memory &memory);

	void *elem_lookup(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);
	ringbuf *get_ringbuf() { return &ringbuf_impl; }
	bool has_data() const { return ringbuf_impl.has_data(); }
	int fetch_data(int (*cb)(void *ctx, void *data, size_t len), void *ctx)
	{
		return ringbuf_impl.fetch_data(cb, ctx);
	}

	void *get_consumer_page() const;
	void *get_producer_page() const;
	void *reserve(size_t size, int self_fd);
	void submit(const void *sample, bool discard);
	uint64_t query(uint64_t flags) const;
};

} // namespace bpftime
#endif
