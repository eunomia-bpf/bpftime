/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <bpf_map/userspace/ringbuf_map.hpp>
#include <bpftime_runtime_rs.h>
#include <cerrno>
#include <cstdint>
#include <spdlog/spdlog.h>
#include <unistd.h>

namespace bpftime
{

void *ringbuf_map_impl::elem_lookup(const void *key)
{
	SPDLOG_ERROR(
		"Trying to perform lookup on a ringbuf map, which is not supported");
	errno = ENOTSUP;
	return nullptr;
}

long ringbuf_map_impl::elem_update(const void *key, const void *value,
				   uint64_t flags)
{
	SPDLOG_ERROR(
		"Trying to perform update on a ringbuf map, which is not supported");
	errno = ENOTSUP;
	return -1;
}

long ringbuf_map_impl::elem_delete(const void *key)
{
	SPDLOG_ERROR(
		"Trying to perform delete on a ringbuf map, which is not supported");
	errno = ENOTSUP;
	return -1;
}

int ringbuf_map_impl::map_get_next_key(const void *key, void *next_key)
{
	SPDLOG_ERROR(
		"Trying to perform map_get_next_key on a ringbuf map, which is not supported");
	errno = ENOTSUP;
	return -1;
}

ringbuf::ringbuf(uint32_t max_ent,
		 boost::interprocess::managed_shared_memory &memory)
	: max_ent(max_ent),
	  raw_buffer(static_cast<size_t>(getpagesize()) * 2 +
			     static_cast<size_t>(max_ent) * 2,
		     vec_allocator(memory.get_segment_manager()))
{
	const auto page_size = static_cast<size_t>(getpagesize());
	consumer_pos = reinterpret_cast<unsigned long *>(&raw_buffer[0]);
	producer_pos =
		reinterpret_cast<unsigned long *>(&raw_buffer[page_size]);
	data = reinterpret_cast<uint8_t *>(&raw_buffer[page_size * 2]);
}

int ringbuf::fetch_data(int (*cb)(void *ctx, void *data, size_t len), void *ctx)
{
	// Darwin's uint64_t is "unsigned long long", distinct from the
	// offset_ptr element type "unsigned long"; both are 64-bit, so an
	// explicit cast keeps the C ABI call portable across ABIs.
	return bpftime_rs_ringbuf_fetch(
		data.get(), reinterpret_cast<const uint64_t *>(producer_pos.get()),
		reinterpret_cast<uint64_t *>(consumer_pos.get()), max_ent, cb,
		ctx);
}

bool ringbuf::has_data() const
{
	return bpftime_rs_ringbuf_has_data(
		data.get(), reinterpret_cast<const uint64_t *>(consumer_pos.get()),
		reinterpret_cast<const uint64_t *>(producer_pos.get()), max_ent);
}

void *ringbuf::reserve(size_t size, int self_fd)
{
	robust_shm_lock_guard guard(reserve_lock, "ringbuf reserve");
	if (!guard.owns_lock()) {
		errno = EBUSY;
		return nullptr;
	}
	int rs_err = 0;
	void *sample = bpftime_rs_ringbuf_reserve(
		data.get(), reinterpret_cast<const uint64_t *>(consumer_pos.get()),
		reinterpret_cast<uint64_t *>(producer_pos.get()), max_ent, size,
		self_fd, &rs_err);
	if (sample == nullptr && rs_err != 0)
		errno = -rs_err;
	return sample;
}

void ringbuf::submit(const void *sample, bool discard)
{
	(void)bpftime_rs_ringbuf_submit(data.get(), max_ent, sample,
					discard ? 1 : 0);
}

uint64_t ringbuf::query(uint64_t flags) const
{
	return bpftime_rs_ringbuf_query(
		reinterpret_cast<const uint64_t *>(consumer_pos.get()),
		reinterpret_cast<const uint64_t *>(producer_pos.get()), max_ent,
		flags);
}

} // namespace bpftime
