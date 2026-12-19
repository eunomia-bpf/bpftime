/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <bpf_map/userspace/ringbuf_map.hpp>
#include <cerrno>
#include <cstdint>
#include <spdlog/spdlog.h>
#include <unistd.h>
#if __APPLE__
#include "bpftime_epoll.h"
#endif

enum : uint32_t {
	BPF_RINGBUF_BUSY_BIT = 1U << 31,
	BPF_RINGBUF_DISCARD_BIT = 1U << 30,
	BPF_RINGBUF_HDR_SZ = 8,
};

static inline uint32_t roundup_len(uint32_t len) noexcept
{
	len <<= 2;
	len >>= 2;
	len += BPF_RINGBUF_HDR_SZ;
	return (len + 7) & ~7U;
}

template <typename T> static inline T smp_load_acquire(const T *p) noexcept
{
	return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

template <typename T> static inline void smp_store_release(T *p, T v) noexcept
{
	__atomic_store_n(p, v, __ATOMIC_RELEASE);
}

namespace bpftime
{

ringbuf_map_impl::ringbuf_map_impl(uint32_t max_ent_, const char *base_name,
				   uint32_t id)
	: max_ent(max_ent_)
{
	(void)shm_region_build_name(region_name, sizeof(region_name), base_name,
				    "rb", id);
}

ringbuf_map_impl::~ringbuf_map_impl()
{
	shm_region_close(this, region_name);
}

int ringbuf_map_impl::attach_region() noexcept
{
	// stamp == 0: server creates; an agent scan opens the recorded creation.
	int err = 0;
	(void)shm_region_attach(this, region_name, required_bytes(max_ent),
				region_stamp == 0, &region_stamp, &err);
	return err;
}

ringbuf_map_impl::ring_view ringbuf_map_impl::ring_layout() const noexcept
{
	auto *base = static_cast<uint8_t *>(
		shm_region_lookup(this, region_stamp));
	if (base == nullptr)
		return { nullptr, nullptr, nullptr };
	const size_t page = static_cast<size_t>(getpagesize());
	return { reinterpret_cast<unsigned long *>(base),
		 reinterpret_cast<unsigned long *>(base + page),
		 base + page * 2 };
}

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

int ringbuf_map_impl::fetch_data(int (*cb)(void *ctx, void *data, size_t len),
				 void *ctx)
{
	const auto layout = ring_layout();
	if (layout.consumer_pos == nullptr)
		return 0;
	int64_t cnt = 0;
	unsigned long cons_pos = smp_load_acquire(layout.consumer_pos);
	bool got_new_data;
	do {
		got_new_data = false;
		const unsigned long prod_pos =
			smp_load_acquire(layout.producer_pos);
		while (cons_pos < prod_pos) {
			auto *len_ptr = reinterpret_cast<uint32_t *>(
				layout.data + (cons_pos & (max_ent - 1)));
			const uint32_t len = smp_load_acquire(len_ptr);
			if (len & BPF_RINGBUF_BUSY_BIT)
				return static_cast<int>(cnt);
			got_new_data = true;
			cons_pos += roundup_len(len);
			if ((len & BPF_RINGBUF_DISCARD_BIT) == 0) {
				void *sample = reinterpret_cast<uint8_t *>(
						       len_ptr) +
					       BPF_RINGBUF_HDR_SZ;
				int err = cb(ctx, sample, len);
				if (err < 0) {
					smp_store_release(layout.consumer_pos,
							  cons_pos);
					return err;
				}
				++cnt;
			}
			smp_store_release(layout.consumer_pos, cons_pos);
		}
	} while (got_new_data);
	return static_cast<int>(cnt);
}

bool ringbuf_map_impl::has_data() const
{
	const auto layout = ring_layout();
	if (layout.consumer_pos == nullptr)
		return false;
	const auto cons_pos = smp_load_acquire(layout.consumer_pos);
	const auto prod_pos = smp_load_acquire(layout.producer_pos);
	if (cons_pos < prod_pos) {
		auto *len_ptr = reinterpret_cast<const uint32_t *>(
			layout.data + (cons_pos & (max_ent - 1)));
		return (smp_load_acquire(len_ptr) & BPF_RINGBUF_BUSY_BIT) == 0;
	}
	return false;
}

struct ringbuf_hdr {
	uint32_t len;
	int32_t fd;
};

void *ringbuf_map_impl::reserve(size_t size, int self_fd)
{
	if (size & (BPF_RINGBUF_BUSY_BIT | BPF_RINGBUF_DISCARD_BIT)) {
		errno = E2BIG;
		SPDLOG_ERROR(
			"Try to reserve an area of {} bytes, which is too big for ringbuf map {}",
			size, self_fd);
		return nullptr;
	}
	const unsigned long total_size =
		(size + BPF_RINGBUF_HDR_SZ + 7) / 8 * 8;
	if (total_size > max_ent) {
		errno = E2BIG;
		return nullptr;
	}

	// Publish BUSY_BIT headers first so a killed holder leaves a valid ring.
	robust_shm_lock_guard guard(reserve_lock, "ringbuf reserve");
	if (!guard.owns_lock()) {
		errno = EBUSY;
		return nullptr;
	}

	const auto layout = ring_layout();
	if (layout.consumer_pos == nullptr)
		return nullptr;
	const unsigned long cons_pos =
		smp_load_acquire(layout.consumer_pos);
	const unsigned long prod_pos = smp_load_acquire(layout.producer_pos);
	const unsigned long off = prod_pos & (max_ent - 1);
	const bool need_padding = off + total_size > max_ent;
	const unsigned long record_pos =
		need_padding ? (prod_pos - off + max_ent) : prod_pos;
	if ((record_pos - cons_pos) + total_size > max_ent) {
		errno = ENOSPC;
		return nullptr;
	}

	uint32_t header_off = (uint32_t)off;
	if (need_padding) {
		auto pad = (ringbuf_hdr *)(uintptr_t)(layout.data + off);
		const uint32_t pad_len =
			(uint32_t)(max_ent - off - BPF_RINGBUF_HDR_SZ);
		pad->fd = self_fd;
		__atomic_store_n(&pad->len,
				 pad_len | BPF_RINGBUF_DISCARD_BIT,
				 __ATOMIC_RELEASE);
		header_off = 0;
	}
	auto header =
		(ringbuf_hdr *)(uintptr_t)(layout.data + header_off);
	header->fd = self_fd;
	__atomic_store_n(&header->len, (uint32_t)size | BPF_RINGBUF_BUSY_BIT,
			 __ATOMIC_RELEASE);
	smp_store_release(layout.producer_pos, record_pos + total_size);

	auto ptr = layout.data + header_off + BPF_RINGBUF_HDR_SZ;
	SPDLOG_TRACE("ringbuf: reserved {} bytes at {}, fd {}", size,
		     (void *)ptr, self_fd);
	return ptr;
}

void ringbuf_map_impl::submit(const void *sample, bool discard)
{
	const auto layout = ring_layout();
	if (layout.data == nullptr)
		return;
	uintptr_t hdr_offset = max_ent + ((uint8_t *)sample - layout.data) -
			       BPF_RINGBUF_HDR_SZ;
	auto hdr = (ringbuf_hdr *)((uintptr_t)layout.data +
				   (hdr_offset & (max_ent - 1)));

	auto new_len = hdr->len & ~BPF_RINGBUF_BUSY_BIT;
	if (discard)
		new_len |= BPF_RINGBUF_DISCARD_BIT;
	__atomic_exchange_n(&hdr->len, new_len, __ATOMIC_ACQ_REL);
}

// bpf_ringbuf_query(): lock-free position reads; unknown flags return 0.
uint64_t ringbuf_map_impl::query(uint64_t flags) const
{
	const auto layout = ring_layout();
	if (layout.consumer_pos == nullptr)
		return 0;
	switch (flags) {
	case 0: /* BPF_RB_AVAIL_DATA */ {
		unsigned long cons = smp_load_acquire(layout.consumer_pos);
		unsigned long prod = smp_load_acquire(layout.producer_pos);
		return prod - cons;
	}
	case 1: /* BPF_RB_RING_SIZE */
		return (uint64_t)max_ent;
	case 2: /* BPF_RB_CONS_POS */
		return smp_load_acquire(layout.consumer_pos);
	case 3: /* BPF_RB_PROD_POS */
		return smp_load_acquire(layout.producer_pos);
	default:
		return 0;
	}
}
} // namespace bpftime
