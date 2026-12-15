#include "catch2/catch_test_macros.hpp"
#include "bpf_map/userspace/stack.hpp"
#include "../common_def.hpp"
#include <linux/bpf.h>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cerrno>
#include <cstring>
#include <mutex>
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

struct StackTestValue {
	int id;
	char data[20];
	bool operator==(const StackTestValue &o) const
	{
		return id == o.id && std::strcmp(data, o.data) == 0;
	}
};
} // namespace

TEST_CASE("Stack Map Constructor Validation", "[stack_map][constructor]")
{
	stack_test_shm env("ctor", 4096);
	REQUIRE_THROWS_AS(stack_map_impl(env.shm, 0, 0), std::invalid_argument);
	REQUIRE_THROWS_AS(stack_map_impl(env.shm, 0, 5), std::invalid_argument);
}

TEST_CASE("Stack Map Core Operations", "[stack_map][core]")
{
	stack_test_shm env("core");

	SECTION("Basic Int LIFO Behavior")
	{
		stack_map_impl s(env.shm, sizeof(int), 3);
		int v1 = 10, v2 = 20, v3 = 30, v4 = 40, out = 0;

		errno = 0;
		REQUIRE(s.map_peek_elem(&out) == -1);
		REQUIRE(errno == ENOENT);
		errno = 0;
		REQUIRE(s.map_pop_elem(&out) == -1);
		REQUIRE(errno == ENOENT);

		REQUIRE(s.map_push_elem(&v1, BPF_ANY) == 0);
		REQUIRE(s.map_push_elem(&v2, BPF_ANY) == 0);
		REQUIRE(s.map_push_elem(&v3, BPF_ANY) == 0);
		errno = 0;
		REQUIRE(s.map_push_elem(&v4, BPF_ANY) == -1);
		REQUIRE(errno == E2BIG);

		REQUIRE(s.map_peek_elem(&out) == 0);
		REQUIRE(out == v3);
		REQUIRE(s.map_pop_elem(&out) == 0);
		REQUIRE(out == v3);
		REQUIRE(s.map_peek_elem(&out) == 0);
		REQUIRE(out == v2);

		REQUIRE(s.map_push_elem(&v4, BPF_ANY) == 0);
		for (int expected : { v4, v2, v1 }) {
			REQUIRE(s.map_pop_elem(&out) == 0);
			REQUIRE(out == expected);
		}
		errno = 0;
		REQUIRE(s.map_pop_elem(&out) == -1);
		REQUIRE(errno == ENOENT);
	}

	SECTION("Push With BPF_EXIST Overwrite (Struct Operations)")
	{
		stack_map_impl s(env.shm, sizeof(StackTestValue), 2);
		StackTestValue t1{ 1, "First" }, t2{ 2, "Second" },
			t3{ 3, "Third" }, out{};

		REQUIRE(s.map_push_elem(&t1, BPF_ANY) == 0);
		REQUIRE(s.map_push_elem(&t2, BPF_ANY) == 0);
		errno = 0;
		REQUIRE(s.map_push_elem(&t3, BPF_ANY) == -1);
		REQUIRE(errno == E2BIG);

		REQUIRE(s.map_push_elem(&t3, BPF_EXIST) == 0);
		REQUIRE(s.map_peek_elem(&out) == 0);
		REQUIRE(out == t3);
		REQUIRE(s.map_pop_elem(&out) == 0);
		REQUIRE(out == t3);
		REQUIRE(s.map_pop_elem(&out) == 0);
		REQUIRE(out == t2);
		errno = 0;
		REQUIRE(s.map_pop_elem(&out) == -1);
		REQUIRE(errno == ENOENT);
	}

	SECTION("Invalid Flags, Null Pointers, and Standard Map Interface")
	{
		stack_map_impl s(env.shm, sizeof(int), 3);
		int key = 0, val = 100, next_key = 0;

		for (uint64_t bad : { uint64_t{ BPF_NOEXIST }, uint64_t{ 4 } }) {
			errno = 0;
			REQUIRE(s.map_push_elem(&val, bad) == -1);
			REQUIRE(errno == EINVAL);
		}
		errno = 0;
		REQUIRE(s.map_push_elem(nullptr, BPF_ANY) == -1);
		REQUIRE(errno == EINVAL);
		errno = 0;
		REQUIRE(s.map_pop_elem(nullptr) == -1);
		REQUIRE(errno == EINVAL);
		errno = 0;
		REQUIRE(s.map_peek_elem(nullptr) == -1);
		REQUIRE(errno == EINVAL);

		errno = 0;
		REQUIRE(s.elem_lookup(&key) == nullptr);
		REQUIRE(errno == ENOENT);
		REQUIRE(s.elem_update(&key, &val, BPF_ANY) == 0);
		auto *p = static_cast<int *>(s.elem_lookup(&key));
		REQUIRE(p != nullptr);
		REQUIRE(*p == val);
		REQUIRE(s.elem_delete(&key) == 0);
		errno = 0;
		REQUIRE(s.elem_delete(&key) == -1);
		REQUIRE(errno == ENOENT);
		errno = 0;
		REQUIRE(s.map_get_next_key(&key, &next_key) == -1);
		REQUIRE(errno == EINVAL);
	}
}

TEST_CASE("Stack Map Concurrency Test", "[stack_map][concurrency]")
{
	stack_test_shm env("conc");
	stack_map_impl s(env.shm, sizeof(int), 10);
	std::mutex mu;
	std::vector<std::thread> threads;

	for (int tid = 0; tid < 5; ++tid) {
		threads.emplace_back([&, tid] {
			for (int i = 0; i < 20; ++i) {
				int v = tid * 1000 + i, out = 0;
				{
					std::lock_guard<std::mutex> g(mu);
					s.map_push_elem(&v, BPF_EXIST);
				}
				std::this_thread::yield();
				{
					std::lock_guard<std::mutex> g(mu);
					s.map_pop_elem(&out);
				}
			}
		});
	}
	for (auto &t : threads)
		t.join();

	int out = 0;
	while (s.map_pop_elem(&out) == 0) {
	}
	errno = 0;
	REQUIRE(s.map_pop_elem(&out) == -1);
	REQUIRE(errno == ENOENT);
}

TEST_CASE("Stack Map Kernel Style Direct and Standard Interface",
	  "[stack_map][kernel_style][std_interface]")
{
	stack_test_shm env("kernel");
	constexpr int N = 32;
	std::vector<uint32_t> vals(N + N / 2);
	for (size_t i = 0; i < vals.size(); ++i)
		vals[i] = static_cast<uint32_t>(i * 2654435761U + 17U);

	for (bool use_std : { false, true }) {
		stack_map_impl s(env.shm, sizeof(uint32_t), N);
		uint32_t val = 0, dummy_key = 0;

		for (int i = 0; i < N; ++i) {
			REQUIRE((use_std ? s.elem_update(&dummy_key, &vals[i], BPF_ANY) :
					   s.map_push_elem(&vals[i], BPF_ANY)) == 0);
		}
		errno = 0;
		REQUIRE((use_std ? s.elem_update(&dummy_key, &val, BPF_ANY) :
				   s.map_push_elem(&val, BPF_ANY)) == -1);
		REQUIRE(errno == E2BIG);

		if (use_std) {
			auto *p = static_cast<uint32_t *>(s.elem_lookup(&dummy_key));
			REQUIRE(p != nullptr);
			REQUIRE(*p == vals[N - 1]);
		} else {
			REQUIRE(s.map_peek_elem(&val) == 0);
			REQUIRE(val == vals[N - 1]);
		}

		for (int i = N; i < N + N / 2; ++i) {
			REQUIRE((use_std ? s.elem_update(&dummy_key, &vals[i], BPF_EXIST) :
					   s.map_push_elem(&vals[i], BPF_EXIST)) == 0);
		}
		for (int i = N + N / 2 - 1; i >= N / 2; --i) {
			if (use_std) {
				auto *p = static_cast<uint32_t *>(s.elem_lookup(&dummy_key));
				REQUIRE(p != nullptr);
				REQUIRE(*p == vals[i]);
				REQUIRE(s.elem_delete(&dummy_key) == 0);
			} else {
				REQUIRE(s.map_pop_elem(&val) == 0);
				REQUIRE(val == vals[i]);
			}
		}
		errno = 0;
		REQUIRE((use_std ? s.elem_delete(&dummy_key) : s.map_pop_elem(&val)) == -1);
		REQUIRE(errno == ENOENT);
	}
}
