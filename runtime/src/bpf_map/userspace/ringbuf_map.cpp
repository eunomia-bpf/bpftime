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
		 boost::interprocess::managed_shared_memory &memory,
		 const char *shm_name)
	: max_ent(max_ent)
{
	page_size = static_cast<uint32_t>(getpagesize());
	const size_t page_size_bytes = static_cast<size_t>(page_size);
	const size_t total_size =
		page_size_bytes * 2 + static_cast<size_t>(max_ent) * 2;
	int err = 0;
	void *raw = flat_shm_alloc(shm_name, memory.get_size(), total_size,
				   &err);
	if (raw == nullptr) {
		SPDLOG_ERROR(
			"ringbuf: failed to allocate {} bytes in the flat shm data segment: {}",
			total_size, err);
		return;
	}
	ring_offset = static_cast<uint8_t *>(raw) -
		      static_cast<uint8_t *>(flat_shm_base());
	ring_size = total_size;
	// The flat segment is zero-filled on both bump allocation and recycle,
	// so the consumer and producer positions already start at zero.
}

ringbuf::~ringbuf()
{
	flat_shm_free_attached(ring_offset, static_cast<size_t>(ring_size));
}

int ringbuf::fetch_data(int (*cb)(void *ctx, void *data, size_t len), void *ctx)
{
	const ring_layout pointers = layout();
	uint8_t *data_base = pointers.data;
	unsigned long *consumer = pointers.consumer;
	unsigned long *producer = pointers.producer;
	if (data_base == nullptr)
		return 0;
	int64_t cnt = 0;
	unsigned long cons_pos = smp_load_acquire(consumer);
	bool got_new_data;
	do {
		got_new_data = false;
		const unsigned long prod_pos = smp_load_acquire(producer);
		while (cons_pos < prod_pos) {
			auto *len_ptr = reinterpret_cast<uint32_t *>(
				data_base + (cons_pos & mask()));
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
					smp_store_release(consumer, cons_pos);
					return err;
				}
				++cnt;
			}
			smp_store_release(consumer, cons_pos);
		}
	} while (got_new_data);
	return static_cast<int>(cnt);
}

bool ringbuf::has_data() const
{
	const ring_layout pointers = layout();
	uint8_t *data_base = pointers.data;
	const unsigned long *consumer = pointers.consumer;
	const unsigned long *producer = pointers.producer;
	if (data_base == nullptr)
		return false;
	const auto cons_pos = smp_load_acquire(consumer);
	const auto prod_pos = smp_load_acquire(producer);
	if (cons_pos < prod_pos) {
		auto *len_ptr = reinterpret_cast<const uint32_t *>(
			data_base + (cons_pos & mask()));
		return (smp_load_acquire(len_ptr) & BPF_RINGBUF_BUSY_BIT) == 0;
	}
	return false;
}

struct ringbuf_hdr {
	uint32_t len;
	int32_t fd;
};

void *ringbuf::reserve(size_t size, int self_fd)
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
	const ring_layout pointers = layout();
	uint8_t *data_base = pointers.data;
	unsigned long *consumer = pointers.consumer;
	unsigned long *producer = pointers.producer;
	if (data_base == nullptr) {
		SPDLOG_ERROR(
			"ringbuf map {} is not mapped in this process; cold attach has not run",
			self_fd);
		return nullptr;
	}

	// Publish BUSY_BIT headers before advancing producer_pos so a holder
	// killed mid-reserve leaves a valid ring for the next recovered owner.
	robust_shm_lock_guard guard(reserve_lock, "ringbuf reserve");
	if (!guard.owns_lock()) {
		errno = EBUSY;
		return nullptr;
	}

	const unsigned long cons_pos = smp_load_acquire(consumer);
	const unsigned long prod_pos = smp_load_acquire(producer);
	const unsigned long off = prod_pos & mask();
	const bool need_padding = off + total_size > max_ent;
	const unsigned long record_pos =
		need_padding ? (prod_pos - off + max_ent) : prod_pos;
	if ((record_pos - cons_pos) + total_size > max_ent) {
		errno = ENOSPC;
		return nullptr;
	}

	uint32_t header_off = (uint32_t)off;
	if (need_padding) {
		auto pad = (ringbuf_hdr *)(uintptr_t)(data_base + off);
		const uint32_t pad_len =
			(uint32_t)(max_ent - off - BPF_RINGBUF_HDR_SZ);
		pad->fd = self_fd;
		__atomic_store_n(&pad->len,
				 pad_len | BPF_RINGBUF_DISCARD_BIT,
				 __ATOMIC_RELEASE);
		header_off = 0;
	}
	auto header =
		(ringbuf_hdr *)(uintptr_t)(data_base + header_off);
	header->fd = self_fd;
	__atomic_store_n(&header->len, (uint32_t)size | BPF_RINGBUF_BUSY_BIT,
			 __ATOMIC_RELEASE);
	smp_store_release(producer, record_pos + total_size);

	auto ptr = data_base + header_off + BPF_RINGBUF_HDR_SZ;
	SPDLOG_TRACE("ringbuf: reserved {} bytes at {}, fd {}", size,
		     (void *)ptr, self_fd);
	return ptr;
}

void ringbuf::submit(const void *sample, bool discard)
{
	uint8_t *data_base = data();
	if (data_base == nullptr)
		return;
	uintptr_t hdr_offset = mask() + 1 +
			       ((uint8_t *)sample - data_base) -
			       BPF_RINGBUF_HDR_SZ;
	auto hdr =
		(ringbuf_hdr *)((uintptr_t)data_base + (hdr_offset & mask()));

	auto new_len = hdr->len & ~BPF_RINGBUF_BUSY_BIT;
	if (discard)
		new_len |= BPF_RINGBUF_DISCARD_BIT;
	__atomic_exchange_n(&hdr->len, new_len, __ATOMIC_ACQ_REL);
}

// bpf_ringbuf_query(): lock-free reads of the positions, in the kernel's
// order; unknown flags return 0 as in the kernel. The flag values are
// uapi linux/bpf.h's, which this file cannot include: it redefines the
// BPF_RINGBUF_* header bits above.
uint64_t ringbuf::query(uint64_t flags) const
{
	const ring_layout pointers = layout();
	const unsigned long *consumer = pointers.consumer;
	const unsigned long *producer = pointers.producer;
	if (consumer == nullptr)
		return 0;
	switch (flags) {
	case 0: /* BPF_RB_AVAIL_DATA */ {
		unsigned long cons = smp_load_acquire(consumer);
		unsigned long prod = smp_load_acquire(producer);
		return prod - cons;
	}
	case 1: /* BPF_RB_RING_SIZE */
		return (uint64_t)mask() + 1;
	case 2: /* BPF_RB_CONS_POS */
		return smp_load_acquire(consumer);
	case 3: /* BPF_RB_PROD_POS */
		return smp_load_acquire(producer);
	default:
		return 0;
	}
}
} // namespace bpftime
