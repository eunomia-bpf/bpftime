/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "unit-test/common_def.hpp"
#include "catch2/catch_test_macros.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <set>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace
{
std::set<int> snapshot(const int (&pids)[1024])
{
	std::set<int> out;
	for(int pid:pids)if(pid>0)out.insert(pid);
	return out;
}
} // namespace

TEST_CASE("atomic_pid_set keeps idempotent inserts and removals consistent")
{
	int pids[1024]{};
	REQUIRE(bpftime_rs_pid_update(pids,std::size(pids),11,true));
	REQUIRE(bpftime_rs_pid_update(pids,std::size(pids),11,true)); // duplicate insert is a no-op
	REQUIRE(bpftime_rs_pid_update(pids,std::size(pids),22,true));
	REQUIRE(snapshot(pids) == std::set<int>{ 11, 22 });
	REQUIRE_FALSE(bpftime_rs_pid_update(pids,std::size(pids),0,true));
	REQUIRE_FALSE(bpftime_rs_pid_update(pids,std::size(pids),-1,true));
	REQUIRE(bpftime_rs_pid_update(pids,std::size(pids),11,false));
	REQUIRE_FALSE(bpftime_rs_pid_update(pids,std::size(pids),11,false)); // removing twice is a no-op
	REQUIRE(snapshot(pids) == std::set<int>{ 22 });
}

TEST_CASE("atomic_pid_set survives concurrent insert and remove")
{
	int pids[1024]{};
	constexpr int kThreads = 8, kPerThread = 16;
	std::vector<std::thread> threads;
	for (int t = 0; t < kThreads; ++t) {
		threads.emplace_back([&, t] {
			int base = t * kPerThread + 1;
			for (int round = 0; round < 200; ++round)
				for (int i = 0; i < kPerThread; ++i) {
					bpftime_rs_pid_update(pids,std::size(pids),base + i,true);
					bpftime_rs_pid_update(pids,std::size(pids),base + i,false);
				}
		});
	}
	for (auto &th : threads)
		th.join();
	REQUIRE(snapshot(pids).empty());
	for (int t = 0; t < kThreads; ++t)
		for (int i = 0; i < kPerThread; ++i)
			REQUIRE(bpftime_rs_pid_update(pids,std::size(pids),t * kPerThread + 1 + i,true));
	REQUIRE(snapshot(pids).size() ==
		static_cast<size_t>(kThreads * kPerThread));
}

#if defined(__linux__)
TEST_CASE("atomic_pid_set reclaims dead slots before reporting exhaustion")
{
	int pids[4]{};
	REQUIRE(bpftime_rs_pid_update(pids,std::size(pids),getpid(),true));
	for (int i = 0; i < 3; ++i) {
		pid_t child = fork();
		REQUIRE(child >= 0);
		if (child == 0)
			_exit(0);
		int status;
		REQUIRE(waitpid(child, &status, 0) == child);
		REQUIRE(bpftime_rs_pid_update(pids,std::size(pids),child,true)); // stale slot from a dead peer
	}
	// Table is full with three dead PIDs; the live parent PID must be
	// admitted after the dead slots are reclaimed.
	REQUIRE(bpftime_rs_pid_update(pids,std::size(pids),getppid(),true));
	std::set<int> left;
	for(int pid:pids)if(pid>0)left.insert(pid);
	REQUIRE(left == std::set<int>{ getpid(), getppid() });
}
#endif
#if defined(__linux__)
TEST_CASE("atomic_pid_set stays usable after a peer process is SIGKILLed")
{
	test_global_shm fixture("bpftime-pid-set-kill-test");
	{
		pid_t child = fork();
		REQUIRE(child >= 0);
		if (child == 0) {
			// Mutate until killed; a lock-free table has no lock
			// state the kill can leak to other processes.
			for (;;) {
				bpftime_agent_pid(getpid(),true);
				bpftime_agent_pid(getpid(),false);
			}
			_exit(0);
		}
		usleep(50000);
		REQUIRE(kill(child, SIGKILL) == 0);
		int status;
		REQUIRE(waitpid(child, &status, 0) == child);
		REQUIRE(bpftime_agent_pid(getpid(),true));
		REQUIRE(bpftime_agent_pid(getpid(),true));
		bool seen = false;
		for(int i=0;i<1024;i++)seen|=bpftime_pid_slots(false)[i]==getpid();
		REQUIRE(seen);
		REQUIRE(bpftime_agent_pid(getpid(),false));
	}
}
#endif
