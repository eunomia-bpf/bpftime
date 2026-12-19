/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2024, bpftime contributors
 * All rights reserved.
 */
#ifndef BPFTIME_BLOOM_FILTER_MAP_HPP
#define BPFTIME_BLOOM_FILTER_MAP_HPP

#include <bpf_map/map_common_def.hpp>
#include <bpftime_runtime_rs.h>
#include <cerrno>
#include <cstdint>
#include <ctime>
#if defined(__linux__)
#include <sys/random.h>
#elif defined(__APPLE__)
#include <cstdlib>
#endif

namespace bpftime
{

enum class BloomHashAlgorithm {
	DJB2,
	JHASH,
};

// Lock-free BPF_MAP_TYPE_BLOOM_FILTER over a preallocated power-of-two bit
// array. Hashing and the atomic bit operations live in the no_std Rust core;
// this adapter keeps only the flat SHM allocation, the per-instance random
// seed and the per-call descriptor.
class bloom_filter_map_impl {
	using byte_allocator = boost::interprocess::allocator<
		uint8_t,
		boost::interprocess::managed_shared_memory::segment_manager>;
	using byte_vector = boost::interprocess::vector<uint8_t, byte_allocator>;

	unsigned int _value_size;
	unsigned int _max_entries;
	unsigned int _nr_hashes;
	BloomHashAlgorithm _hash_algorithm;
	uint32_t _hash_seed;
	uint32_t _bit_array_mask;
	byte_vector bit_array;

	static uint32_t generate_random_seed() noexcept
	{
		uint32_t seed = 0;
#if defined(__linux__)
		if (getrandom(&seed, sizeof(seed), GRND_NONBLOCK) ==
		    static_cast<ssize_t>(sizeof(seed)))
			return seed;
#elif defined(__APPLE__)
		return arc4random();
#endif
		struct timespec ts {};
		if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
			uint64_t ns = static_cast<uint64_t>(ts.tv_sec) *
					      1000000000ULL +
				      static_cast<uint64_t>(ts.tv_nsec);
			return static_cast<uint32_t>(ns) ^
			       static_cast<uint32_t>(ns >> 32) ^ 0x9e3779b9u;
		}
		return 0x9e3779b9u;
	}

	bpftime_rs_bloom_filter descriptor() const noexcept
	{
		return bpftime_rs_bloom_filter{
			_value_size, _nr_hashes, _hash_seed, _bit_array_mask,
			static_cast<uint8_t>(_hash_algorithm ==
					    BloomHashAlgorithm::JHASH),
			const_cast<uint8_t *>(bit_array.data())
		};
	}

    public:
	static constexpr bool should_lock = false;

	bloom_filter_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		unsigned int value_size, unsigned int max_entries,
		unsigned int nr_hashes,
		BloomHashAlgorithm hash_algorithm = BloomHashAlgorithm::DJB2)
		: _value_size(value_size), _max_entries(max_entries),
		  _nr_hashes(nr_hashes), _hash_algorithm(hash_algorithm),
		  _hash_seed(generate_random_seed()),
		  bit_array(byte_allocator(memory.get_segment_manager()))
	{
		uint64_t bits =
			bpftime_rs_bloom_bits_needed(max_entries, nr_hashes);
		_bit_array_mask = static_cast<uint32_t>(bits - 1);
		bit_array.resize(static_cast<size_t>((bits + 7) / 8), 0);
		auto h = descriptor();
		bpftime_rs_bloom_init(
			&h, value_size, nr_hashes, _hash_seed,
			_bit_array_mask,
			static_cast<uint8_t>(
				hash_algorithm == BloomHashAlgorithm::JHASH),
			bit_array.data());
	}

	~bloom_filter_map_impl() = default;
	bloom_filter_map_impl(const bloom_filter_map_impl &) = delete;
	bloom_filter_map_impl &operator=(const bloom_filter_map_impl &) = delete;

	void *elem_lookup(const void *, int *err_out = nullptr)
	{
		if (err_out)
			*err_out = -EOPNOTSUPP;
		return nullptr;
	}
	long elem_delete(const void *) { return -EOPNOTSUPP; }
	int map_get_next_key(const void *, void *) { return -EOPNOTSUPP; }
	long map_pop_elem(void *) { return -EOPNOTSUPP; }

	long elem_update(const void *, const void *value, uint64_t flags)
	{
		return map_push_elem(value, flags);
	}

	long map_push_elem(const void *value, uint64_t flags)
	{
		if (value == nullptr || flags != 0 /* BPF_ANY */)
			return -EINVAL;
		auto h = descriptor();
		return long(bpftime_rs_bloom_push(
			&h, static_cast<const uint8_t *>(value), flags));
	}

	long map_peek_elem(void *value) const
	{
		if (value == nullptr)
			return -EINVAL;
		auto h = descriptor();
		return long(bpftime_rs_bloom_peek(
			&h, static_cast<const uint8_t *>(value)));
	}

	unsigned int get_value_size() const noexcept { return _value_size; }
	unsigned int get_max_entries() const noexcept { return _max_entries; }
	unsigned int get_nr_hashes() const noexcept { return _nr_hashes; }
};

} // namespace bpftime

#endif // BPFTIME_BLOOM_FILTER_MAP_HPP
