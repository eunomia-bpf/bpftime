/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <bpf_map/shared/perf_event_array_kernel_user.hpp>
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <cstdint>
#include <latch>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{
struct tracked_handle {
	int key;
	std::atomic<uint64_t> *destroyed_counter;
	std::atomic<bool> alive{ true };

	tracked_handle(int k, std::atomic<uint64_t> *d)
		: key(k), destroyed_counter(d)
	{
	}
	~tracked_handle()
	{
		alive.store(false, std::memory_order_release);
		destroyed_counter->fetch_add(1, std::memory_order_relaxed);
	}
};
} // namespace

TEST_CASE("perf user ringbuf registry serializes concurrent cold creation without UAF")
{
	bpftime::perf_user_ringbuf_registry<tracked_handle> registry;
	std::atomic<uint64_t> constructed{ 0 };
	std::atomic<uint64_t> destroyed{ 0 };
	std::atomic<uint64_t> dead_observations{ 0 };

	constexpr std::size_t num_threads = 16;
	std::latch start_gate(num_threads);
	std::vector<tracked_handle *> results(num_threads, nullptr);
	std::vector<std::thread> threads;

	for (std::size_t i = 0; i < num_threads; ++i) {
		threads.emplace_back([&, i] {
			start_gate.arrive_and_wait();
			for (int iter = 0; iter < 1000; ++iter) {
				auto *h = registry.get_or_create(42, [&] {
					constructed.fetch_add(
						1, std::memory_order_relaxed);
					return std::make_unique<tracked_handle>(
						42, &destroyed);
				});
				if (iter == 0)
					results[i] = h;
				if (h == nullptr ||
				    !h->alive.load(std::memory_order_acquire) ||
				    h->key != 42) {
					dead_observations.fetch_add(
						1, std::memory_order_relaxed);
				}
			}
		});
	}
	for (auto &t : threads)
		t.join();

	REQUIRE(constructed.load() == 1);
	REQUIRE(destroyed.load() == 0);
	REQUIRE(dead_observations.load() == 0);
	for (std::size_t i = 1; i < num_threads; ++i)
		REQUIRE(results[i] == results[0]);
}

TEST_CASE("perf user ringbuf registry leaves no broken entry when cold factory throws")
{
	bpftime::perf_user_ringbuf_registry<tracked_handle> registry;
	std::atomic<uint64_t> destroyed{ 0 };

	REQUIRE_THROWS_AS(
		registry.get_or_create(
			7,
			[&]() -> std::unique_ptr<tracked_handle> {
				throw std::runtime_error("simulated open error");
			}),
		std::runtime_error);

	auto *ok = registry.get_or_create(7, [&] {
		return std::make_unique<tracked_handle>(7, &destroyed);
	});
	REQUIRE(ok != nullptr);
	REQUIRE(ok->alive.load());
	REQUIRE(ok->key == 7);
	REQUIRE(destroyed.load() == 0);
}
