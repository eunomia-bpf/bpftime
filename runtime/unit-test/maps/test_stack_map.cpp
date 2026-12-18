#include "catch2/catch_test_macros.hpp"
#include "bpf_map/userspace/stack.hpp"
#include "../common_def.hpp"
#include <linux/bpf.h>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cerrno>
#include <string>
#include <thread>
#include <vector>

using namespace bpftime;
using namespace boost::interprocess;

namespace {
struct stack_test_shm {
	std::string name;
	shm_remove remover;
	managed_shared_memory shm;

	explicit stack_test_shm(const char *tag, size_t bytes = 65536)
		: name(test_shm_name((std::string("StackMap_") + tag).c_str())),
		  remover(name),
		  shm(create_only, name.c_str(), bytes)
	{
	}
};
} // namespace

TEST_CASE("Stack Map Constructor Validation", "[stack_map][constructor]")
{
	stack_test_shm env("ctor", 4096);
	int v = 1;
	stack_map_impl z0(env.shm, 0, 0), z1(env.shm, 0, 5);
	errno = EDOM;
	REQUIRE(z0.map_push_elem(&v, BPF_ANY) == -EINVAL);
	REQUIRE(z1.map_push_elem(&v, BPF_ANY) == -EINVAL);
	REQUIRE(errno == EDOM);
}

TEST_CASE("Stack Map Core Operations", "[stack_map][core]")
{
	stack_test_shm env("core");

	SECTION("Empty Peek and Push-After-Pop Reuse")
	{
		stack_map_impl s(env.shm, sizeof(int), 3);
		int v1 = 10, v2 = 20, v3 = 30, v4 = 40, out = 0;

		errno = EDOM;
		REQUIRE(s.map_peek_elem(&out) == -ENOENT);
		REQUIRE(errno == EDOM);

		REQUIRE(s.map_push_elem(&v1, BPF_ANY) == 0);
		REQUIRE(s.map_push_elem(&v2, BPF_ANY) == 0);
		REQUIRE(s.map_push_elem(&v3, BPF_ANY) == 0);
		REQUIRE(s.map_pop_elem(&out) == 0);
		REQUIRE(out == v3);
		REQUIRE(s.map_push_elem(&v4, BPF_ANY) == 0);
		for (int expected : { v4, v2, v1 }) {
			REQUIRE(s.map_pop_elem(&out) == 0);
			REQUIRE(out == expected);
		}
	}

	SECTION("Invalid Flags, Null Pointers, and Standard Map Interface")
	{
		stack_map_impl s(env.shm, sizeof(int), 3);
		int key = 0, val = 100;

		errno = EDOM;
		for (uint64_t bad : { uint64_t{ BPF_NOEXIST }, uint64_t{ 4 } })
			REQUIRE(s.map_push_elem(&val, bad) == -EINVAL);
		REQUIRE(s.map_push_elem(nullptr, BPF_ANY) == -EINVAL);
		REQUIRE(s.map_pop_elem(nullptr) == -EINVAL);
		REQUIRE(s.map_peek_elem(nullptr) == -EINVAL);

		REQUIRE(s.elem_lookup(&key) == nullptr);
		REQUIRE(s.elem_update(&key, &val, BPF_ANY) == 0);
		auto *p = static_cast<int *>(s.elem_lookup(&key));
		REQUIRE(p != nullptr);
		REQUIRE(*p == val);
		REQUIRE(s.elem_delete(&key) == 0);
		REQUIRE(s.elem_delete(&key) == -ENOENT);
		REQUIRE(errno == EDOM);
	}
}

TEST_CASE("Stack Map Concurrency Test", "[stack_map][concurrency]")
{
	stack_test_shm env("conc");
	stack_map_impl s(env.shm, sizeof(int), 10);
	std::vector<std::thread> threads;

	for (int tid = 0; tid < 5; ++tid) {
		threads.emplace_back([&, tid] {
			for (int i = 0; i < 200; ++i) {
				int v = tid * 1000 + i, out = 0;
				s.map_push_elem(&v, BPF_EXIST);
				std::this_thread::yield();
				s.map_pop_elem(&out);
			}
		});
	}
	for (auto &t : threads)
		t.join();

	int out = 0;
	while (s.map_pop_elem(&out) == 0) {
	}
	REQUIRE(s.map_pop_elem(&out) == -ENOENT);
}

