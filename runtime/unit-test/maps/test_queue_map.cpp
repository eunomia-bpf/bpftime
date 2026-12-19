#include "catch2/catch_test_macros.hpp"
#include "bpf_map/userspace/queue.hpp"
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
struct queue_test_shm {
	std::string name;
	shm_remove remover;
	managed_shared_memory shm;

	explicit queue_test_shm(const char *tag, size_t bytes = 65536)
		: name(test_shm_name((std::string("QueueMap_") + tag).c_str())),
		  remover(name),
		  shm(create_only, name.c_str(), bytes)
	{
	}
};
} // namespace

TEST_CASE("Queue Map Constructor Validation", "[queue_map][constructor]")
{
	queue_test_shm env("ctor", 4096);
	int v = 1;
	queue_map_impl z0(env.shm, 0, 0), z1(env.shm, 0, 5);
	errno = EDOM;
	REQUIRE(z0.map_push_elem(&v, BPF_ANY) == -EINVAL);
	REQUIRE(z1.map_push_elem(&v, BPF_ANY) == -EINVAL);
	REQUIRE(errno == EDOM);
}

TEST_CASE("Queue Map Core Operations", "[queue_map][core]")
{
	queue_test_shm env("core");

	SECTION("Empty Peek and Non-Full Ring Wraparound")
	{
		queue_map_impl q(env.shm, sizeof(int), 3);
		int v1 = 10, v2 = 20, v3 = 30, v4 = 40, out = 0;

		errno = EDOM;
		REQUIRE(q.map_peek_elem(&out) == -ENOENT);
		REQUIRE(errno == EDOM);

		REQUIRE(q.map_push_elem(&v1, BPF_ANY) == 0);
		REQUIRE(q.map_push_elem(&v2, BPF_ANY) == 0);
		REQUIRE(q.map_push_elem(&v3, BPF_ANY) == 0);
		REQUIRE(q.map_pop_elem(&out) == 0);
		REQUIRE(out == v1);
		// Non-full push with head > 0 wraps tail_index past capacity.
		REQUIRE(q.map_push_elem(&v4, BPF_ANY) == 0);
		for (int expected : { v2, v3, v4 }) {
			REQUIRE(q.map_pop_elem(&out) == 0);
			REQUIRE(out == expected);
		}
	}

	SECTION("Invalid Flags and Standard Map Interface")
	{
		queue_map_impl q(env.shm, sizeof(int), 3);
		int key = 0, val = 100;

		errno = EDOM;
		for (uint64_t bad : { uint64_t{ BPF_NOEXIST }, uint64_t{ 4 } })
			REQUIRE(q.map_push_elem(&val, bad) == -EINVAL);

		REQUIRE(q.elem_lookup(&key) == nullptr);
		REQUIRE(q.elem_update(&key, &val, BPF_ANY) == 0);
		auto *p = static_cast<int *>(q.elem_lookup(&key));
		REQUIRE(p != nullptr);
		REQUIRE(*p == val);
		REQUIRE(q.elem_delete(&key) == 0);
		REQUIRE(q.elem_delete(&key) == -ENOENT);
		REQUIRE(errno == EDOM);
	}
}

TEST_CASE("Queue Map Concurrency Test", "[queue_map][concurrency]")
{
	queue_test_shm env("conc");
	queue_map_impl q(env.shm, sizeof(int), 10);
	std::vector<std::thread> threads;

	for (int tid = 0; tid < 5; ++tid) {
		threads.emplace_back([&, tid] {
			for (int i = 0; i < 200; ++i) {
				int v = tid * 1000 + i, out = 0;
				q.map_push_elem(&v, BPF_EXIST);
				std::this_thread::yield();
				q.map_pop_elem(&out);
			}
		});
	}
	for (auto &t : threads)
		t.join();

	int out = 0;
	while (q.map_pop_elem(&out) == 0) {
	}
	REQUIRE(q.map_pop_elem(&out) == -ENOENT);
}

