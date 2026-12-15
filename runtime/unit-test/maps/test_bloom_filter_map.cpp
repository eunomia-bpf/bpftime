#include "catch2/catch_test_macros.hpp"
#include "bpf_map/userspace/bloom_filter.hpp"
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
#include <vector>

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

double measure_false_positive_rate(managed_shared_memory &shm,
				   BloomHashAlgorithm algo, uint32_t max_entries,
				   unsigned int nr_hashes, int n_add,
				   int n_probe, uint32_t seed)
{
	bloom_filter_map_impl bf(shm, sizeof(int), max_entries, nr_hashes, algo);
	std::mt19937 gen(seed);
	std::uniform_int_distribution<int> dist(1, 100000000);
	std::set<int> added;
	while (static_cast<int>(added.size()) < n_add) {
		int v = dist(gen);
		if (added.insert(v).second)
			REQUIRE(bf.map_push_elem(&v, BPF_ANY) == 0);
	}
	for (int v : added)
		REQUIRE(bf.map_peek_elem(&v) == 0);

	int false_positives = 0;
	for (int i = 0; i < n_probe; ++i) {
		int v;
		do {
			v = dist(gen);
		} while (added.count(v) > 0);
		int rc = bf.map_peek_elem(&v);
		if (rc == 0)
			++false_positives;
		else
			REQUIRE(rc == -1);
	}
	return static_cast<double>(false_positives) / n_probe;
}
} // namespace

TEST_CASE("Bloom Filter Constructor Validation", "[bloom_filter][constructor]")
{
	bloom_test_shm env("ctor");
	REQUIRE_THROWS_AS(bloom_filter_map_impl(env.shm, 0, 10, 5),
			  std::invalid_argument);
	REQUIRE_THROWS_AS(bloom_filter_map_impl(env.shm, 4, 0, 5),
			  std::invalid_argument);
	REQUIRE_THROWS_AS(bloom_filter_map_impl(env.shm, 4, 10, 0),
			  std::invalid_argument);
	REQUIRE_THROWS_AS(bloom_filter_map_impl(env.shm, 4, 10, 16),
			  std::invalid_argument);
	REQUIRE_NOTHROW(bloom_filter_map_impl(env.shm, 4, 10, 5));
}

TEST_CASE("Bloom Filter Basic Operations", "[bloom_filter][basic]")
{
	bloom_test_shm env("basic");
	bloom_filter_map_impl bf(env.shm, sizeof(int), 100, 5);

	SECTION("Basic Properties")
	{
		REQUIRE(bf.get_value_size() == sizeof(int));
		REQUIRE(bf.get_max_entries() == 100);
		REQUIRE(bf.get_nr_hashes() == 5);
	}

	SECTION("Push and Peek Operations")
	{
		int v1 = 42, v2 = 123, v3 = 999;
		REQUIRE(bf.map_push_elem(&v1, BPF_ANY) == 0);
		REQUIRE(bf.map_push_elem(&v2, BPF_ANY) == 0);
		REQUIRE(bf.map_peek_elem(&v1) == 0);
		REQUIRE(bf.map_peek_elem(&v2) == 0);
		int rc = bf.map_peek_elem(&v3);
		REQUIRE((rc == 0 || rc == -1));
	}

	SECTION("elem_update Interface")
	{
		int v1 = 456, dummy_key = 1, v2 = 789;
		REQUIRE(bf.elem_update(nullptr, &v1, BPF_ANY) == 0);
		REQUIRE(bf.map_peek_elem(&v1) == 0);
		REQUIRE(bf.elem_update(&dummy_key, &v2, BPF_ANY) == 0);
		REQUIRE(bf.map_peek_elem(&v2) == 0);
	}

	SECTION("Invalid Operations")
	{
		int v = 123;
		errno = 0;
		REQUIRE(bf.map_push_elem(nullptr, BPF_ANY) == -1);
		REQUIRE(errno == EINVAL);
		errno = 0;
		REQUIRE(bf.map_peek_elem(nullptr) == -1);
		REQUIRE(errno == EINVAL);
		errno = 0;
		REQUIRE(bf.elem_update(nullptr, nullptr, BPF_ANY) == -1);
		REQUIRE(errno == EINVAL);
		errno = 0;
		REQUIRE(bf.map_push_elem(&v, BPF_EXIST) == -1);
		REQUIRE(errno == EINVAL);
		errno = 0;
		REQUIRE(bf.elem_update(nullptr, &v, BPF_EXIST) == -1);
		REQUIRE(errno == EINVAL);
	}

	SECTION("Unsupported Operations")
	{
		int v = 123, next_key = 0;
		errno = 0;
		REQUIRE(bf.elem_delete(nullptr) == -1);
		REQUIRE(errno == EOPNOTSUPP);
		errno = 0;
		REQUIRE(bf.map_pop_elem(&v) == -1);
		REQUIRE(errno == EOPNOTSUPP);
		errno = 0;
		REQUIRE(bf.map_get_next_key(nullptr, &next_key) == -1);
		REQUIRE(errno == EOPNOTSUPP);
		errno = 0;
		REQUIRE(bf.elem_lookup(nullptr) == nullptr);
		REQUIRE(errno == EOPNOTSUPP);
		errno = 0;
		REQUIRE(bf.elem_lookup(&v) == nullptr);
		REQUIRE(errno == EOPNOTSUPP);
	}
}

TEST_CASE("Bloom Filter Different Hash Counts", "[bloom_filter][hash_count]")
{
	bloom_test_shm env("hash_counts");
	for (unsigned int nr_hashes = 1; nr_hashes <= 10; ++nr_hashes) {
		bloom_filter_map_impl bf(env.shm, sizeof(int), 50, nr_hashes);
		REQUIRE(bf.get_nr_hashes() == nr_hashes);
		int v = 42;
		REQUIRE(bf.map_push_elem(&v, BPF_ANY) == 0);
		REQUIRE(bf.map_peek_elem(&v) == 0);
	}
}

TEST_CASE("Bloom Filter False Positive Bounds Across Algorithms and Loads",
	  "[bloom_filter][false_positive][distribution]")
{
	bloom_test_shm env("fp_loads", 4 * 1024 * 1024);

	for (auto algo :
	     { BloomHashAlgorithm::DJB2, BloomHashAlgorithm::JHASH }) {
		// Low load: ~10% of max_entries -> very low false-positive rate
		double low_fp = measure_false_positive_rate(
			env.shm, algo, 1000, 5, 100, 500, 42);
		REQUIRE(low_fp < 0.1);

		// Medium load: 30% of max_entries -> bounded false-positive rate
		double med_fp = measure_false_positive_rate(
			env.shm, algo, 10000, 5, 3000, 2000, 12345);
		REQUIRE(med_fp >= 0.0);
		REQUIRE(med_fp < 0.5);

		// Overloaded: 2x max_entries -> observable but not saturated (100%)
		double high_fp = measure_false_positive_rate(
			env.shm, algo, 1000, 5, 2000, 1000, 54321);
		REQUIRE(high_fp > 0.01);
		REQUIRE(high_fp < 1.0);
	}
}
