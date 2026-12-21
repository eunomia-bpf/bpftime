#include "catch2/catch_test_macros.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "../common_def.hpp"
#include <linux/bpf.h>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <unistd.h>

using namespace bpftime;

namespace {

// (1 - e^(-k*n/m))^k for the filter's power-of-two bit array of
// max_entries * nr_hashes * 7 / 5 bits.
double theoretical_false_positive_rate(uint32_t max_entries,
				       unsigned int nr_hashes, int n_add)
{
	size_t bits = 1;
	while (bits < static_cast<size_t>(max_entries) * nr_hashes * 7 / 5)
		bits <<= 1;
	double k = nr_hashes;
	return std::pow(1.0 - std::exp(-k * n_add / static_cast<double>(bits)),
			k);
}

double measure_false_positive_rate(bool algo,
				   uint32_t max_entries, unsigned int nr_hashes, int n_add,
				   int n_probe, uint32_t seed)
{
	uint32_t seed_value,mask;
    auto n=bpftime_rs_bloom_init(max_entries,nr_hashes,&seed_value,&mask);
    std::vector<uint8_t> bits(n);
    BloomFilter h{8,nr_hashes,seed_value,mask,algo,bits.data()};
    std::mt19937_64 gen(seed);
	std::uniform_int_distribution<uint64_t> dist(1, UINT64_MAX);
	std::set<uint64_t> added;
	while (static_cast<int>(added.size()) < n_add) {
		uint64_t v = dist(gen);
		if (added.insert(v).second)
		REQUIRE(bpftime_rs_bloom_push(&h, reinterpret_cast<const uint8_t *>(&v), BPF_ANY) == 0);
	}
	for (uint64_t v : added)
		REQUIRE(bpftime_rs_bloom_peek(&h, reinterpret_cast<const uint8_t *>(&v)) == 0);

	int false_positives = 0;
	for (int i = 0; i < n_probe; ++i) {
		uint64_t v;
		do {
			v = dist(gen);
		} while (added.count(v) > 0);
		int rc = bpftime_rs_bloom_peek(&h, reinterpret_cast<const uint8_t *>(&v));
		if (rc == 0)
			++false_positives;
		else
			REQUIRE(rc == -ENOENT);
	}
	return static_cast<double>(false_positives) / n_probe;
}
} // namespace

TEST_CASE("Bloom Filter Constructor Validation", "[bloom_filter][constructor]")
{
	test_global_shm env("BloomFilter_ctor");
	// map_init rejects invalid attributes with -EINVAL.
	auto try_init = [&](uint32_t value_size, uint32_t max_entries,
			    uint64_t map_extra) {
		bpf_map_attr attr{};
		attr.type = (int)bpftime::bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER;
		attr.value_size = value_size;
		attr.max_ents = max_entries;
		attr.map_extra = map_extra;
		int rc=bpftime_maps_create(7,"bloom_ctor",attr);
        if(rc==7){bpftime_close(rc);return 0;}
        if(rc==-1)return -errno;
        return rc;
	};
	REQUIRE(try_init(0, 10, 5) == -EINVAL);
	REQUIRE(try_init(4, 0, 5) == -EINVAL);
	REQUIRE(try_init(4, 10, 0) == 0);
	// High map_extra bits are invalid; nr_hashes is the low nibble.
	REQUIRE(try_init(4, 10, 16) == -EINVAL);
	REQUIRE(try_init(4, 10, 5) == 0);
}

TEST_CASE("Bloom filter push and peek preserve the map contract", "[bloom_filter]")
{
	test_global_shm env("BloomFilter_basic");
	uint32_t seed_value,mask;
    std::vector<uint8_t> bits(bpftime_rs_bloom_init(100,5,&seed_value,&mask));
    BloomFilter h{4,5,seed_value,mask,0,bits.data()};
    int first = 42, second = 123;
	auto *first_bytes = reinterpret_cast<const uint8_t *>(&first);
	auto *second_bytes = reinterpret_cast<const uint8_t *>(&second);
	REQUIRE(bpftime_rs_bloom_peek(&h, first_bytes) == -ENOENT);
	REQUIRE(bpftime_rs_bloom_push(&h, first_bytes, BPF_ANY) == 0);
	REQUIRE(bpftime_rs_bloom_push(&h, second_bytes, BPF_ANY) == 0);
	REQUIRE(bpftime_rs_bloom_peek(&h, first_bytes) == 0);
	REQUIRE(bpftime_rs_bloom_peek(&h, second_bytes) == 0);

	errno = EDOM;
	REQUIRE(bpftime_rs_bloom_push(&h, first_bytes, BPF_EXIST) == -EINVAL);
	REQUIRE(bpftime_rs_bloom_peek(&h, nullptr) == -EINVAL);
	bpf_map_attr attr{};
	attr.type = (int)bpftime::bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER;
	attr.value_size = sizeof(int);
	attr.max_ents = 100;
	attr.map_extra = 5;
	int map=bpftime_maps_create(7,"bloom_ops",attr);
    REQUIRE(map==7);
    REQUIRE(bpftime_map_apply(map,7,nullptr,&first,0,false) == -ENOTSUP);
	REQUIRE(bpftime_map_delete_elem_with_origin(map, nullptr, false) == -EOPNOTSUPP);
	bpftime_close(map);
	REQUIRE(errno == EDOM);
}

TEST_CASE("Bloom filter spreads values across both hash algorithms",
	  "[bloom_filter][false_positive]")
{
	test_global_shm env("BloomFilter_distribution");
	for (auto algo : { false,true }) {
		const double measured = measure_false_positive_rate(
			algo, 5000, 5, 4000, 20000, 12345);
		REQUIRE(measured <=
			5.0 * theoretical_false_positive_rate(5000, 5, 4000));
	}
}
