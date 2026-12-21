/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 *
 * Map semantics observed from a real caller of the intercepted bpf()
 * syscall, which the in-process tests cannot cover: the shm-level wrappers
 * take a different path from the helper entry points, and the errno the
 * syscall layer reports is what libbpf-based tools see.
 */
#include "catch2/catch_test_macros.hpp"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#if __linux__
#include "shm_allocation_test_paths.hpp"

namespace
{
struct child_result {
	int status = -1;
	std::map<std::string, std::string> fields;
};

// Parse `key=value` lines from the helper's stdout into a field map, so a
// failure names the observed value rather than only the exit status.
std::map<std::string, std::string> parse_fields(const std::string &output)
{
	std::map<std::string, std::string> fields;
	size_t start = 0;
	while (start < output.size()) {
		size_t end = output.find('\n', start);
		if (end == std::string::npos)
			end = output.size();
		const std::string line = output.substr(start, end - start);
		const size_t equals = line.find('=');
		if (equals != std::string::npos)
			fields[line.substr(0, equals)] = line.substr(equals + 1);
		start = end + 1;
	}
	return fields;
}

child_result run_map_helper(const char *mode, const char *shm_name,
			    const char *log_output = "/dev/null",
			    bool seccomp = false)
{
	int output_pipe[2];
	REQUIRE(pipe(output_pipe) == 0);
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		close(output_pipe[0]);
		if (dup2(output_pipe[1], STDOUT_FILENO) == -1 ||
		    dup2(output_pipe[1], STDERR_FILENO) == -1)
			_exit(125);
		close(output_pipe[1]);
		if (setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name, 1) != 0 ||
		    setenv("BPFTIME_SHM_MEMORY_MB", "16", 1) != 0 ||
		    setenv("BPFTIME_LOG_OUTPUT", log_output, 1) != 0 ||
		    unsetenv("SPDLOG_LEVEL") != 0 ||
		    setenv("LD_PRELOAD", BPFTIME_SYSCALL_SERVER_LIBRARY, 1) !=
			    0)
			_exit(126);
		if ((seccomp ? setenv("BPFTIME_GO_SECCOMP", "1", 1) :
			       unsetenv("BPFTIME_GO_SECCOMP")) != 0)
			_exit(126);
		execl(BPFTIME_MAP_SYSCALL_TEST_HELPER,
		      BPFTIME_MAP_SYSCALL_TEST_HELPER, mode, nullptr);
		_exit(127);
	}
	close(output_pipe[1]);
	std::string output;
	char buffer[4096];
	for (;;) {
		ssize_t count = read(output_pipe[0], buffer, sizeof(buffer));
		if (count > 0) {
			output.append(buffer, static_cast<size_t>(count));
			continue;
		}
		if (count == -1 && errno == EINTR)
			continue;
		REQUIRE(count == 0);
		break;
	}
	close(output_pipe[0]);
	int status = 0;
	while (waitpid(pid, &status, 0) == -1)
		REQUIRE(errno == EINTR);

	child_result result;
	result.status = status;
	result.fields = parse_fields(output);
	return result;
}

std::string shm_name_for(const char *suffix)
{
	return std::string("bpftime-map-syscall-test-") + suffix + "-" +
	       std::to_string(getpid());
}

// Read a field as an integer, defaulting to a sentinel so a missing line
// fails the assertion instead of comparing garbage.
long field(const std::map<std::string, std::string> &fields, const char *name)
{
	auto itr = fields.find(name);
	if (itr == fields.end())
		return -1;
	return strtol(itr->second.c_str(), nullptr, 0);
}

unsigned long long ufield(const std::map<std::string, std::string> &fields,
			  const char *name)
{
	auto itr = fields.find(name);
	if (itr == fields.end())
		return ~0ULL;
	return strtoull(itr->second.c_str(), nullptr, 0);
}

child_result run_preload_case(const char *mode)
{
	const auto name = shm_name_for(mode);
	auto result = run_map_helper(mode, name.c_str());
	remove(("/dev/shm/" + name).c_str());
	return result;
}
} // namespace

TEST_CASE("only plain arrays expose array storage to mmap", "[map_syscall]")
{
	REQUIRE(run_preload_case("array-mmap").status == 0);
}

TEST_CASE("concurrent first updates release every owned inner fd", "[map_syscall]")
{
	auto result = run_preload_case("first-updates");
	REQUIRE(field(result.fields, "busy") == 0);
	REQUIRE(result.status == 0);
}

TEST_CASE("fcntl and fcntl64 preserve negative socket owners", "[map_syscall]")
{
	REQUIRE(run_preload_case("socket-owner").status == 0);
}

TEST_CASE("intercepted PERF_EVENT_IOC_SET_BPF returns zero on success",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("perf-set-bpf");
	auto result = run_map_helper("perf-set-bpf", shm_name.c_str(), "console");
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	REQUIRE(field(result.fields, "set_bpf_ret") == 0);
}

TEST_CASE("Rootless file logger closes after shared memory teardown",
	  "[map_syscall][logging]")
{
	const std::string shm_name = shm_name_for("logger-teardown");
	for (bool seccomp : { false, true }) {
		auto result = run_map_helper("null-attr", shm_name.c_str(),
					     "/dev/null", seccomp);
		remove(("/dev/shm/" + shm_name).c_str());

		REQUIRE(result.status == 0);
		REQUIRE(field(result.fields, "sized_ret") == -1);
		REQUIRE(field(result.fields, "sized_errno") == EFAULT);
	}
}

TEST_CASE("intercepted lookup preserves the backend errno", "[map_syscall]")
{
	const std::string shm_name = shm_name_for("lookup-errno");
	remove(("/dev/shm/" + shm_name).c_str());
	auto result = run_map_helper("lookup-errno", shm_name.c_str());
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	// A write-only map rejects an fd-based read with EPERM; the syscall
	// layer must not replace that with ENOENT.
	REQUIRE(field(result.fields, "lookup_ret") == -1);
	REQUIRE(field(result.fields, "lookup_errno") == EPERM);
	// An absent key is still ENOENT.
	REQUIRE(field(result.fields, "missing_ret") == -1);
	REQUIRE(field(result.fields, "missing_errno") == ENOENT);
}

TEST_CASE("intercepted bpf() with a NULL attr fails like the kernel",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("null-attr");
	remove(("/dev/shm/" + shm_name).c_str());
	auto result = run_map_helper("null-attr", shm_name.c_str(), "console");
	remove(("/dev/shm/" + shm_name).c_str());

	// The caller survives both calls.
	REQUIRE(result.status == 0);
	// size 0 is the all-zero request: an unspecified map type is rejected.
	REQUIRE(field(result.fields, "zero_size_ret") == -1);
	REQUIRE(field(result.fields, "zero_size_errno") == EINVAL);
	// A non-zero size reads through the NULL pointer: EFAULT.
	REQUIRE(field(result.fields, "sized_ret") == -1);
	REQUIRE(field(result.fields, "sized_errno") == EFAULT);
}

TEST_CASE("intercepted lookup-and-delete is keyed for hash maps",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("lookup-and-delete");
	remove(("/dev/shm/" + shm_name).c_str());
	auto result = run_map_helper("lookup-and-delete", shm_name.c_str());
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	// The value comes back and the entry is removed.
	REQUIRE(field(result.fields, "hash_ret") == 0);
	REQUIRE(ufield(result.fields, "hash_value") ==
		0xaabbccddeeff0011ULL);
	REQUIRE(field(result.fields, "after_ret") == -1);
	REQUIRE(field(result.fields, "after_errno") == ENOENT);
	REQUIRE(field(result.fields, "again_ret") == -1);
	REQUIRE(field(result.fields, "again_errno") == ENOENT);
}

TEST_CASE("intercepted lookup-and-delete keeps the queue pop path",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("queue-pop");
	remove(("/dev/shm/" + shm_name).c_str());
	auto result = run_map_helper("queue-pop", shm_name.c_str());
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	REQUIRE(field(result.fields, "queue_ret") == 0);
	REQUIRE(ufield(result.fields, "queue_value") ==
		0x0123456789abcdefULL);
	REQUIRE(field(result.fields, "queue_empty_ret") == -1);
	REQUIRE(field(result.fields, "queue_empty_errno") == ENOENT);
}

TEST_CASE("a map stays reserved while a loaded program references it",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("map-held-by-prog");
	remove(("/dev/shm/" + shm_name).c_str());
	auto result = run_map_helper("map-held-by-prog", shm_name.c_str());
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	REQUIRE(field(result.fields, "close_map_ret") == 0);
	// The caller's fd is gone, so closing it twice reports EBADF.
	REQUIRE(field(result.fields, "close_again_ret") == -1);
	REQUIRE(field(result.fields, "close_again_errno") == EBADF);
	// The program still holds the map: its slot is not given to a new map.
	REQUIRE(field(result.fields, "reused_while_held") == 0);
	REQUIRE(field(result.fields, "close_prog_ret") == 0);
	// Closing the last referencing program releases the map.
	REQUIRE(field(result.fields, "reused_after_prog_close") == 1);
}
#ifdef ENABLE_EBPF_VERIFIER
TEST_CASE("BPF_PROG_TYPE_KPROBE programs go through the userspace verifier",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("kprobe-verifier");
	remove(("/dev/shm/" + shm_name).c_str());
	REQUIRE(setenv("BPFTIME_VERIFIER_LEVEL", "STRICT", 1) == 0);
	auto result = run_map_helper("kprobe-verifier", shm_name.c_str());
	unsetenv("BPFTIME_VERIFIER_LEVEL");
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	REQUIRE(field(result.fields, "kprobe_good_ok") == 1);
	REQUIRE(field(result.fields, "kprobe_bad_ret") == -1);
	REQUIRE(field(result.fields, "kprobe_bad_errno") == EINVAL);
	// A program may refer to a map through the fd libbpf dup3()ed it onto.
	REQUIRE(field(result.fields, "kprobe_dup_map_ok") == 1);
}
#endif

TEST_CASE("a program reaches an inner map after the loader closes every fd",
	  "[map_syscall][map_in_map]")
{
	const std::string shm_name = shm_name_for("inner-map-held-by-prog");
	remove(("/dev/shm/" + shm_name).c_str());
	auto result =
		run_map_helper("inner-map-held-by-prog", shm_name.c_str());
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	REQUIRE(field(result.fields, "inner_update_ret") == 0);
	REQUIRE(field(result.fields, "outer_update_ret") == 0);
	REQUIRE(field(result.fields, "close_inner_ret") == 0);
	REQUIRE(field(result.fields, "close_outer_ret") == 0);
	// The program holds the outer map, so its slot is not reused.
	REQUIRE(field(result.fields, "reused_outer") == 0);
	REQUIRE(field(result.fields, "other_update_ret") == 0);
	// The program still finds the value through outer[0] -> inner[0].
	REQUIRE(field(result.fields, "run_ret") == 0);
	REQUIRE(field(result.fields, "run_retval") == 42);
}

TEST_CASE("map-in-map entries survive closing the original outer fd",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("map-in-map-dup-close");
	for (bool seccomp : { false, true }) {
		remove(("/dev/shm/" + shm_name).c_str());
		auto result = run_map_helper("map-in-map-dup-close",
					     shm_name.c_str(), "/dev/null",
					     seccomp);
		remove(("/dev/shm/" + shm_name).c_str());

		REQUIRE(result.status == 0);
		REQUIRE(field(result.fields, "alias_lookup_ret") == 0);
		// The dup()ed outer fd still holds the inner map inserted
		// through the closed original fd.
		REQUIRE(field(result.fields, "inner_lookup_ret") == 0);
		REQUIRE(ufield(result.fields, "inner_value") == 42);
		// Closing the last outer fd releases the inner map without
		// deadlocking under seccomp.
		REQUIRE(field(result.fields, "last_close_ret") == 0);
		REQUIRE(field(result.fields, "after_last_close_ret") == -1);
	}
}
TEST_CASE("intercepted map batch update and lookup-and-delete",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("batch");
	remove(("/dev/shm/" + shm_name).c_str());
	auto result = run_map_helper("batch", shm_name.c_str());
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	REQUIRE(field(result.fields, "update_ret") == 0);
	REQUIRE(field(result.fields, "update_count") == 4);
	// The first round fills its count of 3.
	REQUIRE(field(result.fields, "drain0_ret") == 0);
	REQUIRE(field(result.fields, "drain0_count") == 3);
	// The second round runs out after the last element: ENOENT, count 1.
	REQUIRE(field(result.fields, "drain1_ret") == -1);
	REQUIRE(field(result.fields, "drain1_errno") == ENOENT);
	REQUIRE(field(result.fields, "drain1_count") == 1);
	REQUIRE(field(result.fields, "pairs_ok") == 1);
	REQUIRE(field(result.fields, "after_ret") == -1);
	REQUIRE(field(result.fields, "after_errno") == ENOENT);
	// Null buffers with a non-zero count fail with EFAULT.
	REQUIRE(field(result.fields, "null_ret") == -1);
	REQUIRE(field(result.fields, "null_errno") == EFAULT);
	// A map type that cannot drain reports its error, with count 0.
	REQUIRE(field(result.fields, "array_ret") == -1);
	REQUIRE(field(result.fields, "array_errno") == ENOTSUP);
	REQUIRE(field(result.fields, "array_count") == 0);
	// BPF_MAP_DELETE_BATCH deletes with values=NULL, ignores batch.flags
	// like the kernel, stops at first error, and works on LPM_TRIE maps as
	// well as HASH maps.
	REQUIRE(field(result.fields, "del_ret") == 0);
	REQUIRE(field(result.fields, "del_count") == 2);
	REQUIRE(field(result.fields, "del_part_ret") == -1);
	REQUIRE(field(result.fields, "del_part_errno") == ENOENT);
	REQUIRE(field(result.fields, "del_part_count") == 1);
	REQUIRE(field(result.fields, "lpm_del_ret") == 0);
	REQUIRE(field(result.fields, "lpm_del_count") == 2);
	// BPF_MAP_LOOKUP_BATCH walks the map without mutating it: the first
	// page fills its count, then resuming via out_batch returns the last
	// element in count with ENOENT, and every key/value pair stays intact.
	REQUIRE(field(result.fields, "lookup0_ret") == 0);
	REQUIRE(field(result.fields, "lookup0_count") == 2);
	REQUIRE(field(result.fields, "lookup1_ret") == -1);
	REQUIRE(field(result.fields, "lookup1_errno") == ENOENT);
	REQUIRE(field(result.fields, "lookup1_count") == 1);
	REQUIRE(field(result.fields, "lookup_pairs") == 3);
	REQUIRE(field(result.fields, "lookup_nullout_ret") == -1);
	REQUIRE(field(result.fields, "lookup_nullout_errno") == EFAULT);
}

TEST_CASE("intercepted bpf() enforces BPF_F_RDONLY/WRONLY across map types",
	  "[map_syscall]")
{
	const std::string shm_name = shm_name_for("map-flags-all");
	remove(("/dev/shm/" + shm_name).c_str());
	auto result = run_map_helper("map-flags-all", shm_name.c_str());
	remove(("/dev/shm/" + shm_name).c_str());

	REQUIRE(result.status == 0);
	REQUIRE(field(result.fields, "hash_ro_update_ret") == -1);
	REQUIRE(field(result.fields, "hash_ro_update_errno") == EPERM);
	REQUIRE(field(result.fields, "hash_ro_delete_ret") == -1);
	REQUIRE(field(result.fields, "hash_ro_delete_errno") == EPERM);
	REQUIRE(field(result.fields, "hash_ro_lad_ret") == -1);
	REQUIRE(field(result.fields, "hash_ro_lad_errno") == EPERM);
	REQUIRE(field(result.fields, "hash_ro_lookup_ret") == -1);
	REQUIRE(field(result.fields, "hash_ro_lookup_errno") == ENOENT);

	REQUIRE(field(result.fields, "hash_wo_update_ret") == 0);
	REQUIRE(field(result.fields, "hash_wo_lookup_ret") == -1);
	REQUIRE(field(result.fields, "hash_wo_lookup_errno") == EPERM);
	REQUIRE(field(result.fields, "hash_wo_next_ret") == -1);
	REQUIRE(field(result.fields, "hash_wo_next_errno") == EPERM);
	REQUIRE(field(result.fields, "hash_wo_lad_ret") == -1);
	REQUIRE(field(result.fields, "hash_wo_lad_errno") == EPERM);
	REQUIRE(field(result.fields, "hash_wo_exist_ret") == 0);

	REQUIRE(field(result.fields, "arr_ro_update_ret") == -1);
	REQUIRE(field(result.fields, "arr_ro_update_errno") == EPERM);
	REQUIRE(field(result.fields, "arr_ro_lookup_ret") == 0);
	REQUIRE(field(result.fields, "arr_wo_update_ret") == 0);
	REQUIRE(field(result.fields, "arr_wo_lookup_ret") == -1);
	REQUIRE(field(result.fields, "arr_wo_lookup_errno") == EPERM);

	REQUIRE(field(result.fields, "q_ro_update_ret") == -1);
	REQUIRE(field(result.fields, "q_ro_update_errno") == EPERM);
	REQUIRE(field(result.fields, "q_ro_lad_ret") == -1);
	REQUIRE(field(result.fields, "q_ro_lad_errno") == EPERM);
	REQUIRE(field(result.fields, "q_wo_update_ret") == 0);
	REQUIRE(field(result.fields, "q_wo_lookup_ret") == -1);
	REQUIRE(field(result.fields, "q_wo_lookup_errno") == EPERM);
	REQUIRE(field(result.fields, "q_wo_lad_ret") == -1);
	REQUIRE(field(result.fields, "q_wo_lad_errno") == EPERM);

	REQUIRE(field(result.fields, "mim_ro_update_ret") == -1);
	REQUIRE(field(result.fields, "mim_ro_update_errno") == EPERM);
}
#endif