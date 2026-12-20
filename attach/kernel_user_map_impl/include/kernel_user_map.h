// SPDX-License-Identifier: MIT
#pragma once
#include <errno.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <unistd.h>

// The value bytes immediately follow this header in the shared segment.
// No addresses or process-local handles survive a remap.
struct kernel_user_map {
	uint32_t slot, value_size, max_entries;
	int kernel_id, ring_id;
	uint32_t dummy;
};

// Only one thread initializes a local slot. A fork during initialization
// observes BUSY and fails open. Recycled slots must match the kernel id.
struct kernel_map_slot {
	unsigned state;
	int id, fd;
};

enum { SLOT_EMPTY, SLOT_BUSY, SLOT_READY };

static inline int claim_slot(struct kernel_map_slot *slot, int id)
{
	unsigned state = __atomic_load_n(&slot->state, __ATOMIC_ACQUIRE);
	if (state == SLOT_EMPTY &&
	    __atomic_compare_exchange_n(&slot->state, &state, SLOT_BUSY, false,
					__ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
		slot->id = id;
		return 1;
	}
	if (state != SLOT_READY)
		return -EBUSY;
	return slot->id == id ? 0 : -ESTALE;
}

static inline int publish_slot(struct kernel_map_slot *slot, int fd)
{
	slot->fd = fd;
	__atomic_store_n(&slot->state, fd < 0 ? SLOT_EMPTY : SLOT_READY,
			 __ATOMIC_RELEASE);
	return fd;
}

static inline bool take_slot(struct kernel_map_slot *slot)
{
	unsigned state = SLOT_READY;
	return __atomic_compare_exchange_n(&slot->state, &state, SLOT_BUSY,
					   false, __ATOMIC_ACQ_REL,
					   __ATOMIC_ACQUIRE);
}

static inline void close_slot(struct kernel_map_slot *slot)
{
	close(slot->fd);
	publish_slot(slot, -1);
}

void bpftime_init_perf_array(struct kernel_user_map *map);
void bpftime_free_perf_array(struct kernel_user_map *map);
