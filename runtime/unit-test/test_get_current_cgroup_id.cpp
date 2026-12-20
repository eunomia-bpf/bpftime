/* SPDX-License-Identifier: MIT */
#if __linux__
#include "bpftime_helper_group.hpp"
#include "seccomp_bpf_compat.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <barrier>
#include <cerrno>
#include <cstddef>
#include <fstream>
#include <string>
#include <thread>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
static ebpf_inst cgroup_insns[] = { { .code = 0x85, .imm = 80 },
				    { .code = 0x95 } };
static ino_t cgroup_v2_inode()
{
	std::ifstream cg("/proc/self/cgroup");
	std::string line, path;
	while (std::getline(cg, line))
		if (line.starts_with("0::/"))
			path = "/sys/fs/cgroup" + line.substr(3);
	struct stat st;
	return !path.empty() && stat(path.c_str(), &st) == 0 ? st.st_ino : 0;
}
// Denies the syscalls behind cgroup path resolution, so a warm cache that never
// touches the filesystem is distinguishable from a cold lookup.
static bool deny_cgroup_lookup()
{
	sock_filter filter[] = {
		BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
		BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_openat, 0, 1),
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EACCES),
		BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_read, 0, 1),
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EACCES),
#ifdef SYS_newfstatat
		BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_newfstatat, 0, 1),
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EACCES),
#endif
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)
	};
	sock_fprog program{ static_cast<unsigned short>(sizeof(filter) /
							sizeof(filter[0])),
			    filter };
	return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
	       prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) == 0;
}
TEST_CASE("Concurrent cold cgroup lookups publish the native ID",
	  "[cgroup][cgroup-cold]")
{
	const ino_t inode = cgroup_v2_inode();
	if (inode == 0)
		SKIP("Concurrent positive-ID proof requires cgroup v2");
	bpftime::bpftime_prog prog(cgroup_insns, 2, "cold_cgroup", {});
	REQUIRE(bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
			.add_helper_group_to_prog(&prog) == 0);
	REQUIRE(prog.bpftime_prog_load(true) == 0);
	std::thread threads[16];
	bool results[16]{};
	std::barrier start(16);
	for (size_t i = 0; i < 16; ++i)
		threads[i] = std::thread([&, i] {
			start.arrive_and_wait();
			uint64_t id = 0;
			results[i] =
				prog.bpftime_prog_exec(nullptr, 0, &id) == 0 &&
				id == inode;
		});
	for (auto &t : threads) {
		t.join();
		CHECK(results[&t - threads]);
	}
}
TEST_CASE("Cgroup helper caches the process ID and resets after fork",
	  "[cgroup]")
{
	const bool worker = GENERATE(false, true);
	bpftime::bpftime_prog prog(cgroup_insns, 2, "current_cgroup", {});
	REQUIRE(bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
			.add_helper_group_to_prog(&prog) == 0);
	REQUIRE(prog.bpftime_prog_load(true) == 0);
	const ino_t inode = cgroup_v2_inode();
	uint64_t id = 0;
	REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &id) == 0);
	if (inode) {
		CHECK(id == inode);
		CHECK(id != 0);
	} else
		CHECK(id == 0);
	uint64_t warm = 0;
	REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &warm) == 0);
	REQUIRE(warm == id);
	if (!inode)
		SKIP("Zero fallback checked; positive cgroup-v2 cache/fork proof is unavailable on this host");
	if (worker) {
		bool ok = false;
		std::thread([&] {
			ok = deny_cgroup_lookup();
			for (int i = 0; ok && i < 100; ++i) {
				uint64_t v = 0;
				ok = prog.bpftime_prog_exec(nullptr, 0, &v) ==
					     0 &&
				     v == id;
			}
		}).join();
		CHECK(ok); // Another thread must use the process-wide cache.
	} else {
		pid_t child = fork();
		REQUIRE(child >= 0);
		if (child == 0) {
			if (!deny_cgroup_lookup())
				_exit(2);
			uint64_t value = UINT64_MAX;
			_exit(prog.bpftime_prog_exec(nullptr, 0, &value) == 0 &&
					      value == 0 ?
				      0 :
				      1);
		}
		int status;
		REQUIRE(waitpid(child, &status, 0) == child);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
		uint64_t parent;
		REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &parent) == 0);
		REQUIRE(parent == id);
	}
}
#endif
