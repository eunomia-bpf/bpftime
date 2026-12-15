#include "catch2/catch_test_macros.hpp"
#include "bpf_map/userspace/queue.hpp"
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

struct QueueTestValue {
	int id;
	char data[20];
	bool operator==(const QueueTestValue &o) const
	{
		return id == o.id && std::strcmp(data, o.data) == 0;
	}
};
} // namespace

TEST_CASE("Queue Map Constructor Validation", "[queue_map][constructor]")
{
	queue_test_shm env("ctor", 4096);
	REQUIRE_THROWS_AS(queue_map_impl(env.shm, 0, 0), std::invalid_argument);
	REQUIRE_THROWS_AS(queue_map_impl(env.shm, 0, 5), std::invalid_argument);
}

TEST_CASE("Queue Map Core Operations", "[queue_map][core]")
{
	queue_test_shm env("core");

	SECTION("Basic Int FIFO Behavior")
	{
		queue_map_impl q(env.shm, sizeof(int), 3);
		int v1 = 10, v2 = 20, v3 = 30, v4 = 40, out = 0;

		errno = 0;
		REQUIRE(q.map_peek_elem(&out) == -1);
		REQUIRE(errno == ENOENT);
		errno = 0;
		REQUIRE(q.map_pop_elem(&out) == -1);
		REQUIRE(errno == ENOENT);

		REQUIRE(q.map_push_elem(&v1, BPF_ANY) == 0);
		REQUIRE(q.map_push_elem(&v2, BPF_ANY) == 0);
		REQUIRE(q.map_push_elem(&v3, BPF_ANY) == 0);
		errno = 0;
		REQUIRE(q.map_push_elem(&v4, BPF_ANY) == -1);
		REQUIRE(errno == E2BIG);

		REQUIRE(q.map_peek_elem(&out) == 0);
		REQUIRE(out == v1);
		REQUIRE(q.map_pop_elem(&out) == 0);
		REQUIRE(out == v1);
		REQUIRE(q.map_peek_elem(&out) == 0);
		REQUIRE(out == v2);

		REQUIRE(q.map_push_elem(&v4, BPF_ANY) == 0);
		for (int expected : { v2, v3, v4 }) {
			REQUIRE(q.map_pop_elem(&out) == 0);
			REQUIRE(out == expected);
		}
		errno = 0;
		REQUIRE(q.map_pop_elem(&out) == -1);
		REQUIRE(errno == ENOENT);
	}

	SECTION("Push With BPF_EXIST Overwrite (Struct Operations)")
	{
		queue_map_impl q(env.shm, sizeof(QueueTestValue), 2);
		QueueTestValue t1{ 1, "First" }, t2{ 2, "Second" },
			t3{ 3, "Third" }, out{};

		REQUIRE(q.map_push_elem(&t1, BPF_ANY) == 0);
		REQUIRE(q.map_push_elem(&t2, BPF_ANY) == 0);
		errno = 0;
		REQUIRE(q.map_push_elem(&t3, BPF_ANY) == -1);
		REQUIRE(errno == E2BIG);

		REQUIRE(q.map_push_elem(&t3, BPF_EXIST) == 0);
		REQUIRE(q.map_peek_elem(&out) == 0);
		REQUIRE(out == t2);
		REQUIRE(q.map_pop_elem(&out) == 0);
		REQUIRE(out == t2);
		REQUIRE(q.map_pop_elem(&out) == 0);
		REQUIRE(out == t3);
		errno = 0;
		REQUIRE(q.map_pop_elem(&out) == -1);
		REQUIRE(errno == ENOENT);
	}

	SECTION("Invalid Flags and Standard Map Interface")
	{
		queue_map_impl q(env.shm, sizeof(int), 3);
		int key = 0, val = 100, next_key = 0;

		for (uint64_t bad : { uint64_t{ BPF_NOEXIST }, uint64_t{ 4 } }) {
			errno = 0;
			REQUIRE(q.map_push_elem(&val, bad) == -1);
			REQUIRE(errno == EINVAL);
		}

		errno = 0;
		REQUIRE(q.elem_lookup(&key) == nullptr);
		REQUIRE(errno == ENOENT);
		REQUIRE(q.elem_update(&key, &val, BPF_ANY) == 0);
		auto *p = static_cast<int *>(q.elem_lookup(&key));
		REQUIRE(p != nullptr);
		REQUIRE(*p == val);
		REQUIRE(q.elem_delete(&key) == 0);
		errno = 0;
		REQUIRE(q.elem_delete(&key) == -1);
		REQUIRE(errno == ENOENT);
		errno = 0;
		REQUIRE(q.map_get_next_key(&key, &next_key) == -1);
		REQUIRE(errno == EINVAL);
	}
}

TEST_CASE("Queue Map Concurrency Test", "[queue_map][concurrency]")
{
	queue_test_shm env("conc");
	queue_map_impl q(env.shm, sizeof(int), 10);
	std::mutex mu;
	std::vector<std::thread> threads;

	for (int tid = 0; tid < 5; ++tid) {
		threads.emplace_back([&, tid] {
			for (int i = 0; i < 20; ++i) {
				int v = tid * 1000 + i, out = 0;
				{
					std::lock_guard<std::mutex> g(mu);
					q.map_push_elem(&v, BPF_EXIST);
				}
				std::this_thread::yield();
				{
					std::lock_guard<std::mutex> g(mu);
					q.map_pop_elem(&out);
				}
			}
		});
	}
	for (auto &t : threads)
		t.join();

	int out = 0;
	while (q.map_pop_elem(&out) == 0) {
	}
	errno = 0;
	REQUIRE(q.map_pop_elem(&out) == -1);
	REQUIRE(errno == ENOENT);
}

TEST_CASE("Queue Map Kernel Style Direct and Standard Interface",
	  "[queue_map][kernel_style][std_interface]")
{
	queue_test_shm env("kernel");
	constexpr int N = 32;
	std::vector<uint32_t> vals(N + N / 2);
	for (size_t i = 0; i < vals.size(); ++i)
		vals[i] = static_cast<uint32_t>(i * 2654435761U + 17U);

	for (bool use_std : { false, true }) {
		queue_map_impl q(env.shm, sizeof(uint32_t), N);
		uint32_t val = 0, dummy_key = 0;

		for (int i = 0; i < N; ++i) {
			REQUIRE((use_std ? q.elem_update(&dummy_key, &vals[i], BPF_ANY) :
					   q.map_push_elem(&vals[i], BPF_ANY)) == 0);
		}
		errno = 0;
		REQUIRE((use_std ? q.elem_update(&dummy_key, &val, BPF_ANY) :
				   q.map_push_elem(&val, BPF_ANY)) == -1);
		REQUIRE(errno == E2BIG);

		if (use_std) {
			auto *p = static_cast<uint32_t *>(q.elem_lookup(&dummy_key));
			REQUIRE(p != nullptr);
			REQUIRE(*p == vals[0]);
		} else {
			REQUIRE(q.map_peek_elem(&val) == 0);
			REQUIRE(val == vals[0]);
		}

		for (int i = N; i < N + N / 2; ++i) {
			REQUIRE((use_std ? q.elem_update(&dummy_key, &vals[i], BPF_EXIST) :
					   q.map_push_elem(&vals[i], BPF_EXIST)) == 0);
		}
		for (int i = N / 2; i < N + N / 2; ++i) {
			if (use_std) {
				auto *p = static_cast<uint32_t *>(q.elem_lookup(&dummy_key));
				REQUIRE(p != nullptr);
				REQUIRE(*p == vals[i]);
				REQUIRE(q.elem_delete(&dummy_key) == 0);
			} else {
				REQUIRE(q.map_pop_elem(&val) == 0);
				REQUIRE(val == vals[i]);
			}
		}
		errno = 0;
		REQUIRE((use_std ? q.elem_delete(&dummy_key) : q.map_pop_elem(&val)) == -1);
		REQUIRE(errno == ENOENT);
	}
}
