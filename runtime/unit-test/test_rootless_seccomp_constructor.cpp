/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 *
 * End-to-end coverage for the rootless seccomp constructor. A custom-_start
 * helper proves the dynamic-loader constructor arms the USER_NOTIF filter
 * without glibc __libc_start_main; an ordinary glibc helper proves the
 * constructor/interposer atomic guard arms once; without BPFTIME_GO_SECCOMP
 * the preload stays side-effect free. Helpers run under a real LD_PRELOAD.
 */
#include "catch2/catch_test_macros.hpp"
#if defined(__linux__) && defined(__x86_64__)
#include "shm_allocation_test_paths.hpp"
#include <cerrno>
#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
struct helper_run {
	int status = -1;
	int term_signal = 0;
	std::string output;
};
static int count_occurrences(const std::string &haystack,
			     const std::string &needle)
{
	int count = 0;
	for (size_t pos = 0;
	     (pos = haystack.find(needle, pos)) != std::string::npos;
	     pos += needle.size())
		++count;
	return count;
}
// Returns the value of the Seccomp: field reported by the helper, or -1.
static int parse_seccomp_mode(const std::string &output)
{
	size_t pos = output.find("Seccomp:");
	if (pos == std::string::npos)
		return -1;
	pos += 8;
	while (pos < output.size() &&
	       (output[pos] == ' ' || output[pos] == '\t'))
		++pos;
	if (pos >= output.size() || output[pos] < '0' || output[pos] > '9')
		return -1;
	return std::atoi(output.c_str() + pos);
}
static helper_run run_start_helper(const char *helper_path, bool preload,
				   bool enable_go_seccomp, bool inject = false)
{
	const std::string shm_name =
		"bpftime-rootless-constructor-test-" + std::to_string(getpid());
	::unlink(("/dev/shm/" + shm_name).c_str());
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
		unsetenv("BPFTIME_LOG_OUTPUT");
		unsetenv("SPDLOG_LEVEL");
		if (setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) != 0)
			_exit(126);
		if (preload) {
			if (setenv("LD_PRELOAD", BPFTIME_SYSCALL_SERVER_LIBRARY,
				   1) != 0)
				_exit(126);
		} else
			unsetenv("LD_PRELOAD");
		if (enable_go_seccomp) {
			if (setenv("BPFTIME_GO_SECCOMP", "1", 1) != 0)
				_exit(126);
		} else
			unsetenv("BPFTIME_GO_SECCOMP");
		if (inject)
			execl(helper_path, helper_path, "inject",
			      BPFTIME_SYSCALL_SERVER_LIBRARY, nullptr);
		execl(helper_path, helper_path, nullptr);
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
	::unlink(("/dev/shm/" + shm_name).c_str());
	return { status, WIFSIGNALED(status) ? WTERMSIG(status) : 0,
		 std::move(output) };
}
TEST_CASE("Custom _start helper runs without glibc __libc_start_main",
	  "[rootless][seccomp][constructor]")
{
	auto result = run_start_helper(BPFTIME_ROOTLESS_CUSTOM_START_HELPER,
				       false, false);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(parse_seccomp_mode(result.output) >= 0);
}
TEST_CASE(
	"Loader constructor arms seccomp in a process bypassing __libc_start_main",
	"[rootless][seccomp][constructor]")
{
	auto baseline = run_start_helper(BPFTIME_ROOTLESS_CUSTOM_START_HELPER,
					 false, false);
	REQUIRE(WIFEXITED(baseline.status));
	const int baseline_mode = parse_seccomp_mode(baseline.output);
	REQUIRE(baseline_mode >= 0);
	auto armed = run_start_helper(BPFTIME_ROOTLESS_CUSTOM_START_HELPER,
				      true, true);
	REQUIRE(WIFEXITED(armed.status));
	REQUIRE(WEXITSTATUS(armed.status) == 0);
	REQUIRE(parse_seccomp_mode(armed.output) == 2);
	REQUIRE(armed.output.find("Using rootless seccomp notification") !=
		std::string::npos);
	// On an already-confined host the baseline mode may already be 2; CI
	// runs unconfined.
	if (baseline_mode == 2)
		WARN("outer seccomp filter already present; baseline delta not asserted");
	else
		REQUIRE(baseline_mode != 2);
}
TEST_CASE("Preload without BPFTIME_GO_SECCOMP stays side-effect free",
	  "[rootless][seccomp][constructor]")
{
	auto baseline = run_start_helper(BPFTIME_ROOTLESS_CUSTOM_START_HELPER,
					 false, false);
	auto quiet = run_start_helper(BPFTIME_ROOTLESS_CUSTOM_START_HELPER,
				      true, false);
	REQUIRE(WIFEXITED(quiet.status));
	REQUIRE(WEXITSTATUS(quiet.status) == 0);
	REQUIRE(parse_seccomp_mode(quiet.output) ==
		parse_seccomp_mode(baseline.output));
	REQUIRE(quiet.output.find("bpftime") == std::string::npos);
	REQUIRE(quiet.output.find("seccomp notification") == std::string::npos);
}
TEST_CASE("Constructor and __libc_start_main arm the filter exactly once",
	  "[rootless][seccomp][constructor]")
{
	auto armed = run_start_helper(BPFTIME_ROOTLESS_NORMAL_START_HELPER,
				      true, true);
	INFO("helper killed by signal " << armed.term_signal
					<< ", output: " << armed.output);
	REQUIRE(WIFEXITED(armed.status));
	REQUIRE(WEXITSTATUS(armed.status) == 0);
	REQUIRE(parse_seccomp_mode(armed.output) == 2);
	REQUIRE(count_occurrences(armed.output,
				  "Using rootless seccomp notification") == 1);
}
TEST_CASE("Injector entry keeps the syscall server resident",
	  "[rootless][seccomp][constructor]")
{
	auto result = run_start_helper(BPFTIME_ROOTLESS_NORMAL_START_HELPER,
				       false, true, true);
	INFO(result.output);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(parse_seccomp_mode(result.output) == 2);
	REQUIRE(count_occurrences(result.output,
				  "Using rootless seccomp notification") == 1);
}
#endif
