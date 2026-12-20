/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _RINGBUF_MAP_HPP
#define _RINGBUF_MAP_HPP
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/containers/vector.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/offset_ptr.hpp>
#include <cstdint>
#include <unistd.h>
#include "robust_shm_mutex.hpp"
// Plain shared-memory data holder for BPF_MAP_TYPE_RINGBUF: preallocated bytes
// (a page each for the producer/consumer positions, then the power-of-two data
// area), the geometry and the self-healing reserve lock. The whole
// reserve/submit/fetch/query protocol lives in the no_std Rust core behind the
// generated C ABI header, so this type has no ring logic or vtable.
namespace bpftime
{
class ringbuf_map_impl {
    public:
	using vec_allocator = boost::interprocess::allocator<
		uint8_t,
		boost::interprocess::managed_shared_memory::segment_manager>;
	using buf_vec = boost::interprocess::vector<uint8_t, vec_allocator>;

	uint32_t max_ent = 0;
	// Positions are uint64_t on every ABI (never unsigned long): the Rust
	// core reads them as atomic u64 and the C side passes uint64_t pointers,
	// keeping the ABI identical on Linux and Darwin.
	boost::interprocess::offset_ptr<uint64_t> consumer_pos;
	boost::interprocess::offset_ptr<uint64_t> producer_pos;
	boost::interprocess::offset_ptr<uint8_t> data;
	// Self-healing robust mutex: a producer killed mid-reserve recovers via
	// EOWNERDEAD without poisoning the ring; taken at the reserve call site
	// before entering the lock-free Rust protocol.
	mutable robust_shm_recovering_mutex reserve_lock;
	buf_vec raw_buffer;

	ringbuf_map_impl(uint32_t max_entries,
			 boost::interprocess::managed_shared_memory &memory)
		: max_ent(max_entries),
		  raw_buffer(static_cast<size_t>(getpagesize()) * 2 +
				     static_cast<size_t>(max_entries) * 2,
			     vec_allocator(memory.get_segment_manager()))
	{
		const size_t page_size = static_cast<size_t>(getpagesize());
		consumer_pos = reinterpret_cast<uint64_t *>(&raw_buffer[0]);
		producer_pos =
			reinterpret_cast<uint64_t *>(&raw_buffer[page_size]);
		this->data =
			reinterpret_cast<uint8_t *>(&raw_buffer[page_size * 2]);
	}
};

} // namespace bpftime
#endif
