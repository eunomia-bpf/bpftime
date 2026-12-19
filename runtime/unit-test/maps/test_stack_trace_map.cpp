#include "bpf_map/userspace/stack_trace_map.hpp"
#include "catch2/catch_test_macros.hpp"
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

namespace
{
bool find_colliding_stacks(uint32_t max_entries, size_t size_a, size_t size_b,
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
			stack_trace_map::hash_stack_frames(v.data(), v.size()) %
				max_entries,
			v);
	}
	for (int i = 0; i < 20000; i++) {
		auto v = make_stack(size_b);
		uint32_t bucket =
			stack_trace_map::hash_stack_frames(v.data(), v.size()) %
			max_entries;
		auto it = occupied.find(bucket);
		if (it != occupied.end() && it->second != v) {
			stk_a = it->second;
			stk_b = v;
			return true;
		}
	}
	return false;
}
} // namespace

TEST_CASE("Stack trace map handles CRUD, collisions, reuse, and fast cmp",
	  "[maps][stack_trace]")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	// Basic insert, lookup, delete.
	std::vector<uint64_t> basic{ 1, 2, 3, 4, 5 };
	int id = impl.fill_stack_trace(basic.data(), basic.size(), false, false);
	REQUIRE(id >= 0);
	auto *got = static_cast<uint64_t *>(impl.elem_lookup(&id));
	REQUIRE(got != nullptr);
	REQUIRE(std::equal(basic.begin(), basic.end(), got));
	REQUIRE(impl.elem_delete(&id) == 0);
	// A missing id reports through the return value and leaves errno alone.
	errno = EAGAIN;
	REQUIRE(impl.elem_lookup(&id) == nullptr);
	REQUIRE(impl.elem_delete(&id) == -ENOENT);
	REQUIRE(errno == EAGAIN);

	// Equal-size and different-size hash collisions: -EEXIST without reuse,
	// replacement with BPF_F_REUSE_STACKID, dedup on identical stack, and
	// bucket-only reuse with BPF_F_FAST_STACK_CMP.
	for (auto [sz_a, sz_b, seed] : { std::tuple{ 3UL, 3UL, 0x1234U },
					 std::tuple{ 3UL, 5UL, 0x5678U } }) {
		std::vector<uint64_t> stk1, stk2;
		REQUIRE(find_colliding_stacks(1000, sz_a, sz_b, stk1, stk2, seed));
		int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
		REQUIRE(id1 >= 0);
		REQUIRE(impl.fill_stack_trace(stk2.data(), stk2.size(), false, false) ==
			-EEXIST);
		REQUIRE(std::equal(stk1.begin(), stk1.end(),
				   static_cast<uint64_t *>(impl.elem_lookup(&id1))));
		// BPF_F_FAST_STACK_CMP reuses id without overwriting.
		REQUIRE(impl.fill_stack_trace(stk2.data(), stk2.size(), false, true) ==
			id1);
		// BPF_F_REUSE_STACKID replaces the slot with stk2.
		REQUIRE(impl.fill_stack_trace(stk2.data(), stk2.size(), true, false) ==
			id1);
		REQUIRE(std::equal(stk2.begin(), stk2.end(),
				   static_cast<uint64_t *>(impl.elem_lookup(&id1))));
		// Identical stack deduplicates to the same id.
		REQUIRE(impl.fill_stack_trace(stk2.data(), stk2.size(), false, false) ==
			id1);
		REQUIRE(impl.elem_delete(&id1) == 0);
	}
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
