/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2024, bpftime contributors
 * All rights reserved.
 */
#ifndef BPFTIME_BLOOM_FILTER_MAP_HPP
#define BPFTIME_BLOOM_FILTER_MAP_HPP

#include <algorithm>
#include <bit>
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/containers/vector.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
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

// Lock-free BPF_MAP_TYPE_BLOOM_FILTER using preallocated power-of-two bitset
// and atomic release/acquire bit ops (matches kernel bloom_filter.c).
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

	static uint32_t jhash(const void *key, uint32_t len,
			      uint32_t initval) noexcept
	{
		const auto *k = static_cast<const uint8_t *>(key);
		uint32_t a = 0xdeadbeefu + len + initval;
		uint32_t b = a;
		uint32_t c = a;
		auto rot = [](uint32_t x, unsigned r) noexcept {
			return (x << r) | (x >> (32 - r));
		};
		auto u32 = [](const uint8_t *p) noexcept -> uint32_t {
			return static_cast<uint32_t>(p[0]) |
			       (static_cast<uint32_t>(p[1]) << 8) |
			       (static_cast<uint32_t>(p[2]) << 16) |
			       (static_cast<uint32_t>(p[3]) << 24);
		};
		while (len > 12) {
			a += u32(k);
			b += u32(k + 4);
			c += u32(k + 8);
			a -= c; a ^= rot(c, 4);  c += b;
			b -= a; b ^= rot(a, 6);  a += c;
			c -= b; c ^= rot(b, 8);  b += a;
			a -= c; a ^= rot(c, 16); c += b;
			b -= a; b ^= rot(a, 19); a += c;
			c -= b; c ^= rot(b, 4);  b += a;
			len -= 12;
			k += 12;
		}
		switch (len) {
		case 12: c += static_cast<uint32_t>(k[11]) << 24; [[fallthrough]];
		case 11: c += static_cast<uint32_t>(k[10]) << 16; [[fallthrough]];
		case 10: c += static_cast<uint32_t>(k[9]) << 8;   [[fallthrough]];
		case 9:  c += k[8];                               [[fallthrough]];
		case 8:  b += static_cast<uint32_t>(k[7]) << 24;  [[fallthrough]];
		case 7:  b += static_cast<uint32_t>(k[6]) << 16;  [[fallthrough]];
		case 6:  b += static_cast<uint32_t>(k[5]) << 8;   [[fallthrough]];
		case 5:  b += k[4];                               [[fallthrough]];
		case 4:  a += static_cast<uint32_t>(k[3]) << 24;  [[fallthrough]];
		case 3:  a += static_cast<uint32_t>(k[2]) << 16;  [[fallthrough]];
		case 2:  a += static_cast<uint32_t>(k[1]) << 8;   [[fallthrough]];
		case 1:  a += k[0]; break;
		case 0:  return c;
		}
		c ^= b; c -= rot(b, 14);
		a ^= c; a -= rot(c, 11);
		b ^= a; b -= rot(a, 25);
		c ^= b; c -= rot(b, 16);
		a ^= c; a -= rot(c, 4);
		b ^= a; b -= rot(a, 14);
		c ^= b; c -= rot(b, 24);
		return c;
	}

	uint32_t hash_value(const void *value, uint32_t hash_index) const noexcept
	{
		uint32_t hash;
		if (_hash_algorithm == BloomHashAlgorithm::JHASH) {
			hash = jhash(value, _value_size,
				     _hash_seed + hash_index);
		} else {
			hash = _hash_seed + hash_index * 0x9e3779b9u;
			const auto *data = static_cast<const uint8_t *>(value);
			for (unsigned int i = 0; i < _value_size; ++i)
				hash = ((hash << 5) + hash) + data[i];
			hash ^= hash >> 16;
			hash *= 0x85ebca6bu;
			hash ^= hash >> 13;
			hash *= 0xc2b2ae35u;
			hash ^= hash >> 16;
		}
		return hash & _bit_array_mask;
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
		size_t bits = std::clamp<size_t>(
			(static_cast<size_t>(max_entries) * _nr_hashes * 7) / 5,
			64, size_t{ 1 } << 31);
		bits = std::bit_ceil(bits);
		_bit_array_mask = static_cast<uint32_t>(bits - 1);
		bit_array.resize((bits + 7) / 8, 0);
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
		for (unsigned int i = 0; i < _nr_hashes; ++i) {
			const uint32_t idx = hash_value(value, i);
			__atomic_fetch_or(
				&bit_array[idx >> 3],
				static_cast<uint8_t>(1U << (idx & 7)),
				__ATOMIC_RELEASE);
		}
		return 0;
	}

	long map_peek_elem(void *value) const
	{
		if (value == nullptr)
			return -EINVAL;
		for (unsigned int i = 0; i < _nr_hashes; ++i) {
			const uint32_t idx = hash_value(value, i);
			const uint8_t byte = __atomic_load_n(
				&bit_array[idx >> 3], __ATOMIC_ACQUIRE);
			if ((byte & static_cast<uint8_t>(1U << (idx & 7))) == 0)
				return -ENOENT;
		}
		return 0;
	}

	unsigned int get_value_size() const noexcept { return _value_size; }
	unsigned int get_max_entries() const noexcept { return _max_entries; }
	unsigned int get_nr_hashes() const noexcept { return _nr_hashes; }
};

} // namespace bpftime

#endif // BPFTIME_BLOOM_FILTER_MAP_HPP
