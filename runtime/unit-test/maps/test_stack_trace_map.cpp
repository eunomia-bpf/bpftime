#include "bpf_map/userspace/stack_trace_map.hpp"
#include "catch2/catch_test_macros.hpp"
#include "spdlog/cfg/env.h"
#include "spdlog/spdlog.h"
#include "unit-test/common_def.hpp"
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <vector>
#include <thread>
static const test_shm_name SHM_NAME("BPFTIME_TEST_STACK_TRACE_MAP");
using namespace bpftime;
using namespace boost::interprocess;

TEST_CASE("Test stack trace map 1")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);

	stack_trace_map_impl impl(mem, 4, 255 * 8, 10000);
	std::vector<uint64_t> test_stack{ 1, 2, 3, 4, 5 };

	int id1 = impl.fill_stack_trace(test_stack.data(), test_stack.size(), false, false);
	REQUIRE(id1 >= 0);
	{
		uint64_t *query_result = (uint64_t *)impl.elem_lookup(&id1);
		REQUIRE(query_result != nullptr);
		for (size_t i = 0; i < test_stack.size(); i++)
			REQUIRE(query_result[i] == test_stack[i]);
	}
	REQUIRE(impl.elem_delete(&id1) == 0);
	errno = EAGAIN;
	REQUIRE(impl.elem_lookup(&id1) == nullptr);
	REQUIRE(errno == EAGAIN);
	REQUIRE(impl.elem_delete(&id1) == -ENOENT);
	REQUIRE(errno == EAGAIN);
}
static std::map<int, std::vector<std::vector<uint64_t> > >
make_collision(int max_entries, int total_count, int vector_size)
{
	std::mt19937 gen(12345);
	std::uniform_int_distribution<uint32_t> rand(1, 1000);
	std::map<int, std::vector<std::vector<uint64_t> > > result;
	for (int i = 0; i < total_count; i++) {
		while (true) {
			std::vector<uint64_t> curr;
			for (int j = 0; j < vector_size; j++) {
				curr.push_back(rand(gen));
			}
			int hash = stack_trace_map::hash_stack_frames(curr.data(), curr.size()) %
				   max_entries;
			result[hash].push_back(curr);
			if (result[hash].size() >= 5)
				break;
		}
	}
	return result;
}
TEST_CASE("Test stack trace map 2")
{
	spdlog::cfg::load_env_levels();

	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);

	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	auto generated = make_collision(1000, 10000, 3);
	{
		bool has_collision = false;
		for (const auto &item : generated)
			if (item.second.size() > 1)
				has_collision = true;
		REQUIRE(has_collision);
	}
	auto stk1 = generated[100].at(0);
	int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
	REQUIRE(id1 >= 0);
	// Make some collision
	auto stk2 = generated[100].at(1);

	int id2 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, true);
	REQUIRE(id1 == id2);
	// The query result should be the same as id1
	{
		auto result = (uint64_t *)impl.elem_lookup(&id2);
		REQUIRE(std::equal(stk1.begin(), stk1.end(), result));
	}
	SPDLOG_INFO("Checking insertion for two same stack trace..");
	// Put two same entries into the map
	auto stk3 = generated[233].at(2);
	int id3 = impl.fill_stack_trace(stk3.data(), stk3.size(), true, false);

	auto stk4 = generated[233].at(2);
	int id4 = impl.fill_stack_trace(stk4.data(), stk4.size(), true, false);

	// The query result should be the same as id4
	{
		REQUIRE(id3 == id4);
		auto result = (uint64_t *)impl.elem_lookup(&id3);
		REQUIRE(std::equal(stk4.begin(), stk4.end(), result));
	}
}

// Search for two distinct stacks (with the given sizes) that hash into the
// same bucket. The search is deterministic through a fixed seed.
static bool
find_colliding_stacks(uint32_t max_entries, size_t size_a, size_t size_b,
		      std::vector<uint64_t> &stk_a,
		      std::vector<uint64_t> &stk_b, uint32_t seed)
{
	std::mt19937 gen(seed);
	std::uniform_int_distribution<uint64_t> rand(1, 1000);
	auto make_stack = [&](size_t n) {
		std::vector<uint64_t> v(n);
		for (auto &x : v)
			x = rand(gen);
		return v;
	};
	std::map<uint32_t, std::vector<uint64_t>> occupied;
	for (int i = 0; i < 20000; i++) {
		auto v = make_stack(size_a);
		occupied.emplace(
			stack_trace_map::hash_stack_frames(v.data(), v.size()) % max_entries, v);
	}
	for (int i = 0; i < 20000; i++) {
		auto v = make_stack(size_b);
		uint32_t bucket =
			stack_trace_map::hash_stack_frames(v.data(), v.size()) % max_entries;
		auto it = occupied.find(bucket);
		if (it != occupied.end() && it->second != v) {
			stk_a = it->second;
			stk_b = v;
			return true;
		}
	}
	return false;
}

TEST_CASE("Test stack trace map 3: equal-size different-content collision")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	std::vector<uint64_t> stk1, stk2;
	REQUIRE(find_colliding_stacks(1000, 3, 3, stk1, stk2, 0x1234));
	REQUIRE(stk1.size() == stk2.size());
	REQUIRE(stk1 != stk2);
	REQUIRE(stack_trace_map::hash_stack_frames(stk1.data(), stk1.size()) % 1000 ==
		stack_trace_map::hash_stack_frames(stk2.data(), stk2.size()) % 1000);

	int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
	REQUIRE(id1 >= 0);

	// Kernel semantics: without BPF_F_REUSE_STACKID, a collision with a
	// different stack returns -EEXIST and the original stack is kept.
	int id2 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, false);
	REQUIRE(id2 == -EEXIST);
	{
		auto result = (uint64_t *)impl.elem_lookup(&id1);
		REQUIRE(result != nullptr);
		REQUIRE(std::equal(stk1.begin(), stk1.end(), result));
	}

	// With BPF_F_REUSE_STACKID the id is reused and the stack replaced.
	int id3 = impl.fill_stack_trace(stk2.data(), stk2.size(), true, false);
	REQUIRE(id3 == id1);
	{
		auto result = (uint64_t *)impl.elem_lookup(&id3);
		REQUIRE(result != nullptr);
		REQUIRE(std::equal(stk2.begin(), stk2.end(), result));
	}

	// Inserting the very same stack again deduplicates to the same id
	// instead of reporting a collision.
	int id4 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, false);
	REQUIRE(id4 == id3);
}

TEST_CASE("Test stack trace map 4: different-size collision")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	std::vector<uint64_t> stk1, stk2;
	REQUIRE(find_colliding_stacks(1000, 3, 5, stk1, stk2, 0x5678));
	REQUIRE(stk1.size() != stk2.size());
	REQUIRE(stack_trace_map::hash_stack_frames(stk1.data(), stk1.size()) % 1000 ==
		stack_trace_map::hash_stack_frames(stk2.data(), stk2.size()) % 1000);

	int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
	REQUIRE(id1 >= 0);

	int id2 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, false);
	REQUIRE(id2 == -EEXIST);
	{
		auto result = (uint64_t *)impl.elem_lookup(&id1);
		REQUIRE(result != nullptr);
		REQUIRE(std::equal(stk1.begin(), stk1.end(), result));
	}

	int id3 = impl.fill_stack_trace(stk2.data(), stk2.size(), true, false);
	REQUIRE(id3 == id1);
	{
		auto result = (uint64_t *)impl.elem_lookup(&id3);
		REQUIRE(result != nullptr);
		REQUIRE(std::equal(stk2.begin(), stk2.end(), result));
	}
}

TEST_CASE("Test stack trace map 5: fast hash comparison keeps legacy id reuse")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	std::vector<uint64_t> stk1, stk2;
	REQUIRE(find_colliding_stacks(1000, 3, 3, stk1, stk2, 0x9abc));
	REQUIRE(stk1 != stk2);

	int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
	REQUIRE(id1 >= 0);

	// BPF_F_FAST_STACK_CMP compares by hash/bucket only: distinct stacks
	// still share the id and never trigger -EEXIST.
	int id2 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, true);
	REQUIRE(id2 == id1);
	int id3 = impl.fill_stack_trace(stk2.data(), stk2.size(), true, true);
	REQUIRE(id3 == id1);
}

TEST_CASE("Test stack trace map 6: concurrent fill, lookup and delete")
{
	constexpr uint32_t N = 128, T = 8;
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, 64, N);
	uint64_t stacks[T][3], seed = 1;
	uint32_t ids[T]{};
	for (uint32_t t = 0; t < T; ++t) {
		do {
			stacks[t][0] = seed++;
			stacks[t][1] = 0x1000 + t;
			stacks[t][2] = 0x2000 + t;
			ids[t] = stack_trace_map::hash_stack_frames(stacks[t], 3) % N;
		} while (std::find(ids, ids + t, ids[t]) != ids + t);
	}
	std::thread ths[T];
	for (uint32_t t = 0; t < T; ++t) {
		ths[t] = std::thread([&, t] {
			uint64_t out[8];
			for (int i = 0; i < 64; ++i) {
				int r;
				while ((r = impl.fill_stack_trace(stacks[t], 3, true, false)) == -EBUSY) {}
				REQUIRE(r == (int)ids[t]);
				auto *p = (uint64_t *)impl.elem_lookup(&ids[t]);
				REQUIRE((p && std::equal(stacks[t], stacks[t] + 3, p)));
				while (impl.lookup_and_delete(&ids[t], out, false) == -EBUSY) {}
				REQUIRE((std::equal(stacks[t], stacks[t] + 3, out) && out[3] == 0));
			}
		});
	}
	for (auto &th : ths)
		th.join();
}
