/* SPDX-License-Identifier: MIT */
#if __linux__
#include "bpftime_helper_group.hpp"
#include "seccomp_bpf_compat.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <array>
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
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
	};
	sock_fprog program{ static_cast<unsigned short>(sizeof(filter) / sizeof(filter[0])), filter };
	return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
	       prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) == 0;
}

// Run [cgroup-cold] alone in a fresh process to exercise first publication.
TEST_CASE("Concurrent cold cgroup lookups publish the native ID", "[cgroup][cgroup-cold]")
{
	std::ifstream cgroups("/proc/self/cgroup");
	std::string line, path;
	while (std::getline(cgroups, line))
		if (line.starts_with("0::/"))
			path = "/sys/fs/cgroup" + line.substr(3);
	if (path.empty())
		SKIP("Concurrent positive-ID proof requires cgroup v2");
	struct stat st {};
	REQUIRE(stat(path.c_str(), &st) == 0);
	REQUIRE(st.st_ino != 0);
	ebpf_inst insns[] = { { .code = 0x85, .imm = 80 }, { .code = 0x95 } };
	bpftime::runtime_config config;
	bpftime::bpftime_prog prog(insns, 2, "cold_cgroup", config);
	REQUIRE(bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
		.add_helper_group_to_prog(&prog) == 0);
	REQUIRE(prog.bpftime_prog_load(true) == 0);
	std::array<std::thread, 16> threads;
	std::array<bool, 16> results {};
	std::barrier start(static_cast<ptrdiff_t>(threads.size()));
	for (size_t i = 0; i < threads.size(); ++i) {
		threads[i] = std::thread([&, i] {
			start.arrive_and_wait();
			errno = E2BIG;
			uint64_t id = 0;
			results[i] = prog.bpftime_prog_exec(nullptr, 0, &id) == 0 &&
				     id == st.st_ino && errno == E2BIG;
		});
	}
	for (auto &thread : threads)
		thread.join();
	for (bool ok : results)
		CHECK(ok);
}

TEST_CASE("Cgroup helper caches the process ID and resets after fork", "[cgroup]")
{
	const bool worker = GENERATE(false, true);
	ebpf_inst insns[] = { { .code = 0x85, .imm = 80 }, { .code = 0x95 } };
	bpftime::runtime_config config;
	bpftime::bpftime_prog prog(insns, 2, "current_cgroup", config);
	REQUIRE(bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
		.add_helper_group_to_prog(&prog) == 0);
	REQUIRE(prog.bpftime_prog_load(true) == 0);

	std::ifstream cgroups("/proc/self/cgroup");
	std::string line, path;
	while (std::getline(cgroups, line))
		if (line.starts_with("0::/"))
			path = "/sys/fs/cgroup" + line.substr(3);
	struct stat st {};
	// No cgroup-v2 unified line (a v1 or hybrid host, as the arm64 runner
	// is) has no v2 id to report: the helper fails open with a cached 0,
	// so the test asserts that contract instead of comparing inodes.
	const bool v2 = !path.empty();
	if (v2)
		REQUIRE(stat(path.c_str(), &st) == 0);
	INFO("cgroup v2: " << (v2 ? path : std::string("unavailable")));
	uint64_t id = 0;
	errno = E2BIG;
	REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &id) == 0);
	if (v2) {
		CHECK(id == st.st_ino);
		CHECK(id != 0);
	} else {
		CHECK(id == 0);
	}
	CHECK(errno == E2BIG);
	// Warm call: the README promises errno survives a cached hit too.
	errno = ENOTEMPTY;
	uint64_t warm = 0;
	REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &warm) == 0);
	CHECK(warm == id);
	CHECK(errno == ENOTEMPTY);
	if (!v2) {
		SKIP("Zero/errno fallback checked; positive cgroup-v2 cache/fork proof is unavailable on this host");
	}

	if (worker) {
		// The cache was published by the main thread's cold call above,
		// so this thread's denied openat/read/stat proves the warm path
		// never touches the filesystem.
		bool ok = false;
		std::thread thread([&] {
			ok = deny_cgroup_lookup();
			errno = ENOTEMPTY;
			for (int i = 0; ok && i < 100; ++i) {
				uint64_t value = 0;
				ok = prog.bpftime_prog_exec(nullptr, 0, &value) == 0 &&
				     value == id;
			}
			ok = ok && errno == ENOTEMPTY;
		});
		thread.join();
		CHECK(ok); // Another thread must use the process-wide cache.
	} else {
		pid_t child = fork();
		REQUIRE(child >= 0);
		if (child == 0) {
			if (!deny_cgroup_lookup())
				_exit(2);
			uint64_t value = UINT64_MAX;
			const bool ok = prog.bpftime_prog_exec(nullptr, 0, &value) == 0 &&
					value == 0; // Child must not retain parent's ID.
			_exit(ok ? 0 : 1);
		}
		int status = 0;
		REQUIRE(waitpid(child, &status, 0) == child);
		REQUIRE(WIFEXITED(status));
		CHECK(WEXITSTATUS(status) == 0);
		uint64_t parent = 0;
		REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &parent) == 0);
		CHECK(parent == id);
	}
}
#endif
