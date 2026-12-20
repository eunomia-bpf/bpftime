#include "catch2/catch_test_macros.hpp"
#include "bpf_map/userspace/bloom_filter.hpp"
#include "bpftime_shm.hpp"
#include <handler/map_handler.hpp>
#include "../common_def.hpp"
#include <linux/bpf.h>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <unistd.h>

using namespace bpftime;
using namespace boost::interprocess;

namespace {
struct bloom_test_shm {
	std::string name;
	shm_remove remover;
	managed_shared_memory shm;

	bloom_test_shm(const char *tag, size_t bytes = 1024 * 1024)
		: name(std::string("BloomFilter_") + tag + "_" +
		       std::to_string(getpid())),
		  remover(std::string(name)),
		  shm(create_only, name.c_str(), bytes)
	{
	}
};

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

double measure_false_positive_rate(managed_shared_memory &shm,
				   BloomHashAlgorithm algo, uint32_t max_entries,
				   unsigned int nr_hashes, int n_add,
				   int n_probe, uint32_t seed)
{
	bloom_filter_map_impl bf(shm, sizeof(uint64_t), max_entries, nr_hashes,
				 algo);
	std::mt19937_64 gen(seed);
	std::uniform_int_distribution<uint64_t> dist(1, UINT64_MAX);
	std::set<uint64_t> added;
	while (static_cast<int>(added.size()) < n_add) {
		uint64_t v = dist(gen);
		if (added.insert(v).second)
			REQUIRE(bf.map_push_elem(&v, BPF_ANY) == 0);
	}
	for (uint64_t v : added)
		REQUIRE(bf.map_peek_elem(&v) == 0);

	int false_positives = 0;
	for (int i = 0; i < n_probe; ++i) {
		uint64_t v;
		do {
			v = dist(gen);
		} while (added.count(v) > 0);
		int rc = bf.map_peek_elem(&v);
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
	bloom_test_shm env("ctor");
	// map_init rejects invalid attributes with -EINVAL.
	auto try_init = [&](uint32_t value_size, uint32_t max_entries,
			    uint64_t map_extra) {
		bpf_map_attr attr{};
		attr.type = (int)bpftime::bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER;
		attr.value_size = value_size;
		attr.max_ents = max_entries;
		attr.map_extra = map_extra;
		bpf_map_handler map(0, "bloom_ctor", env.shm, attr);
		int rc = map.map_init(env.shm);
		if (rc == 0)
			map.map_free(env.shm);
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
	bloom_test_shm env("basic");
	bloom_filter_map_impl bf(env.shm, sizeof(int), 100, 5);
	int first = 42, second = 123;
	REQUIRE(bf.map_peek_elem(&first) == -ENOENT);
	REQUIRE(bf.map_push_elem(&first, BPF_ANY) == 0);
	REQUIRE(bf.elem_update(nullptr, &second, BPF_ANY) == 0);
	REQUIRE(bf.map_peek_elem(&first) == 0);
	REQUIRE(bf.map_peek_elem(&second) == 0);

	errno = EDOM;
	REQUIRE(bf.map_push_elem(&first, BPF_EXIST) == -EINVAL);
	REQUIRE(bf.map_peek_elem(nullptr) == -EINVAL);
	REQUIRE(bf.map_pop_elem(&first) == -EOPNOTSUPP);
	REQUIRE(bf.elem_delete(nullptr) == -EOPNOTSUPP);
	REQUIRE(errno == EDOM);
}

TEST_CASE("Bloom filter spreads values across both hash algorithms",
	  "[bloom_filter][false_positive]")
{
	bloom_test_shm env("distribution");
	for (auto algo : { BloomHashAlgorithm::DJB2, BloomHashAlgorithm::JHASH }) {
		const double measured = measure_false_positive_rate(
			env.shm, algo, 5000, 5, 4000, 20000, 12345);
		REQUIRE(measured <=
			5.0 * theoretical_false_positive_rate(5000, 5, 4000));
	}
}
