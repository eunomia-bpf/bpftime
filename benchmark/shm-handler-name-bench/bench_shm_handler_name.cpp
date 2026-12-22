// SPDX-License-Identifier: MIT
#include "bpftime_shm.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
constexpr int kHandlers = 4000, kRounds = 9, kIters = 20000, kNameLen = 200;
using ns = std::chrono::duration<double, std::nano>;

template <class Make>
bool ctor_dtor(const char *label, Make make)
{
	double ctor[kRounds], dtor[kRounds];
	for (int r = 0; r < kRounds; ++r) {
		std::vector<int> hs;
		hs.reserve(kHandlers);
		auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < kHandlers; ++i)
			hs.emplace_back(make(i));
		auto t1 = std::chrono::steady_clock::now();
		for (int fd : hs) {
			if (fd < 0)
				return false;
			bpftime_close(fd);
		}
		auto t2 = std::chrono::steady_clock::now();
		ctor[r] = ns(t1 - t0).count();
		dtor[r] = ns(t2 - t1).count();
	}
	std::sort(ctor, ctor + kRounds);
	std::sort(dtor, dtor + kRounds);
	std::printf("RESULT %-7s construct=%8.2f ns/op  destruct=%8.2f ns/op\n",
		    label, ctor[kRounds / 2] / kHandlers,
		    dtor[kRounds / 2] / kHandlers);
	return true;
}

bool spill_stress(const char *label, int writers, int readers)
{
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> mismatch{ 0 }, reads{ 0 }, stored{ 0 };
	auto writer = [&](int tid) {
		char name[kNameLen];
		std::fill(name, name + kNameLen - 1, char('a' + tid));
		name[kNameLen - 1] = '\0';
		for (int i = 0; i < kIters; ++i) {
			int idx = bpftime_uprobe_create(tid, getpid(), name,
						       0, false, 0);
			if (idx < 0) {
				++mismatch;
				break;
			}
			const char *got = bpftime_handler_name(idx);
			if (!got || std::string_view(got) !=
					   std::string_view(name, kNameLen - 1))
				++mismatch;
			bpftime_close(idx);
			++stored;
		}
	};
	auto reader = [&]() {
		while (!stop.load(std::memory_order_acquire))
			for (int i = 0; i < writers; ++i)
				if (bpftime_handler_name(i))
					++reads;
	};
	std::vector<std::thread> ts;
	auto t0 = std::chrono::steady_clock::now();
	for (int t = 0; t < readers; ++t)
		ts.emplace_back(reader);
	for (int t = 0; t < writers; ++t)
		ts.emplace_back(writer, t);
	for (size_t t = readers; t < ts.size(); ++t)
		ts[t].join();
	stop.store(true, std::memory_order_release);
	for (auto &t : ts)
		if (t.joinable())
			t.join();
	if (!stored)
		return false;
	std::printf("RESULT %-7s spill store/release=%8.2f ns/op  stores=%llu"
		    "  reads=%llu  mismatches=%llu\n",
		    label,
		    ns(std::chrono::steady_clock::now() - t0).count() /
			    stored.load(),
		    (unsigned long long)stored.load(),
		    (unsigned long long)reads.load(),
		    (unsigned long long)mismatch.load());
	return mismatch == 0;
}
} // namespace

int main()
{
	char name[64];
	std::snprintf(name, sizeof(name), "bpftime-name-%d", getpid());
	if (setenv("BPFTIME_GLOBAL_SHM_NAME", name, 1))
		return 1;
	bpftime_initialize_global_shm(SHM_CREATE_ONLY);
	if (!bpftime_global_shm_is_initialized())
		return 1;
	bool ok = ctor_dtor("map", [](int i) {
		return bpftime_maps_create(i, "benchmark-map-handler-name",
			{ .type = 2, .key_size = 4, .value_size = 4, .max_ents = 1 });
	}) && ctor_dtor("uprobe", [](int i) {
		return bpftime_uprobe_create(i, getpid(),
			"/opt/training/site-packages/native/libtarget.so", 0, false, 0);
	}) && spill_stress("1thr", 1, 1) && spill_stress("4thr", 4, 4);
	bpftime_destroy_global_shm();
	bpftime_remove_global_shm();
	return ok ? 0 : 1;
}
