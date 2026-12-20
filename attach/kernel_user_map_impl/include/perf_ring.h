// SPDX-License-Identifier: MIT
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <errno.h>

// Write-once process-local slots. Concurrent creators converge on one
// handle and release every candidate that lost publication.
struct perf_ring_slot {
	int id;
	void *ring;
};
enum { PERF_RING_CAPACITY = 64 };

static inline int find_ring_slot(struct perf_ring_slot *slots, int key,
				 struct perf_ring_slot **out)
{
	if (key <= 0)
		return -EPERM;
	for (int i = 0; i < PERF_RING_CAPACITY; i++) {
		struct perf_ring_slot *s = &slots[i];
		int id = __atomic_load_n(&s->id, __ATOMIC_ACQUIRE);
		if (!id)
			__atomic_compare_exchange_n(&s->id, &id, key, false,
						    __ATOMIC_ACQ_REL,
						    __ATOMIC_ACQUIRE);
		if (!id || id == key) {
			*out = s;
			return 0;
		}
	}
	return -ENOMEM;
}

static inline void *get_ring(struct perf_ring_slot *slot)
{
	return __atomic_load_n(&slot->ring, __ATOMIC_ACQUIRE);
}

static inline void *publish_ring(struct perf_ring_slot *slot, void *candidate,
				 void (*release)(void *))
{
	void *winner = NULL;
	if (__atomic_compare_exchange_n(&slot->ring, &winner, candidate, false,
					__ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
		return candidate;
	release(candidate);
	return winner;
}
