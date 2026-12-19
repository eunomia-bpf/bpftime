/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _RINGBUF_MAP_HPP
#define _RINGBUF_MAP_HPP
#include <bpftime_shm_region.hpp>
#include <cstddef>
#include <cstdint>
#include "robust_shm_mutex.hpp"

namespace bpftime
{
// Userspace BPF ring buffer backed by one per-object flat POSIX segment:
// [consumer page][producer page][2 * max_entries data mirror]. The object
// stores POD metadata only; the segment is mapped on the cold setup path and
// event callbacks resolve it through shm_region_lookup() with no syscall.
class ringbuf_map_impl
{
	uint32_t max_ent = 0;
	char region_name[SHM_REGION_NAME_CAP] = {};
	// Inode of the segment attach_region() created; a process-local
	// mapping is reused only for this exact creation.
	uint64_t region_stamp = 0;
	// Self-healing robust mutex: a producer killed mid-reserve recovers via
	// EOWNERDEAD without poisoning the ring.
	mutable robust_shm_recovering_mutex reserve_lock;

	struct ring_view {
		unsigned long *consumer_pos;
		unsigned long *producer_pos;
		uint8_t *data;
	};
	ring_view ring_layout() const noexcept;

    public:
	static constexpr bool should_lock = false;

	// Records the deterministic segment name; the flat segment is created
	// explicitly via attach_region() once the handler slot is committed.
	ringbuf_map_impl(uint32_t max_ent, const char *base_name, uint32_t id);
	~ringbuf_map_impl();

	static size_t required_bytes(uint32_t max_ent) noexcept
	{
		return static_cast<size_t>(getpagesize()) * 2 +
		       static_cast<size_t>(max_ent) * 2;
	}
	// Cold setup path: create (server) or open (agent scan) the segment.
	int attach_region() noexcept;

	bool has_data() const;
	void *reserve(size_t size, int self_fd);
	void submit(const void *sample, bool discard);
	uint64_t query(uint64_t flags) const;
	int fetch_data(int (*)(void *ctx, void *data, size_t len), void *ctx);

	void *elem_lookup(const void *key);
	long elem_update(const void *key, const void *value, uint64_t flags);
	long elem_delete(const void *key);
	int map_get_next_key(const void *key, void *next_key);

	ringbuf_map_impl *get_ringbuf() noexcept { return this; }
	void *get_consumer_page() const noexcept
	{
		return ring_layout().consumer_pos;
	}
	void *get_producer_page() const noexcept
	{
		return ring_layout().producer_pos;
	}

	void lock_for_testing() const { (void)reserve_lock.lock(); }
	void unlock_for_testing() const { reserve_lock.unlock(); }
};

} // namespace bpftime
#endif
