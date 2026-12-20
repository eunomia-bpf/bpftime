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
#include "test_fixtures.hpp"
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
static int status_value(const std::string &output, const std::string &field)
{
	const auto pos = output.find(field);
	return pos == std::string::npos ? -1 :
		std::atoi(output.c_str() + pos + field.size());
}

// Both helpers exit without atexit. Check the kernel's filter count
// directly, since asynchronous diagnostics may still be queued at exit.
static void require_one_filter(const helper_run &baseline, const helper_run &armed)
{
	REQUIRE(baseline.status == 0);
	REQUIRE(status_value(armed.output, "Seccomp:") == 2);
	const int before = status_value(baseline.output, "Seccomp_filters:");
	if (before >= 0)
		REQUIRE(status_value(armed.output, "Seccomp_filters:") == before + 1);
	else
		REQUIRE(status_value(baseline.output, "Seccomp:") == 0);
}

static helper_run run_start_helper(const char *helper_path, bool preload,
				   bool enable_go_seccomp, bool inject = false)
{
	const std::string shm_name =
		"bpftime-rootless-constructor-test-" + std::to_string(getpid());
	::unlink(("/dev/shm/" + shm_name).c_str());
	const captured_child child = fork_with_captured_output();
	const pid_t pid = child.pid;
	if (pid == 0) {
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
	std::string output = read_pipe_until_eof(child.read_end);
	close(child.read_end);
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
	REQUIRE(status_value(result.output, "Seccomp:") >= 0);
}
TEST_CASE(
	"Loader constructor arms seccomp in a process bypassing __libc_start_main",
	"[rootless][seccomp][constructor]")
{
	auto baseline = run_start_helper(BPFTIME_ROOTLESS_CUSTOM_START_HELPER,
					 false, false);
	auto armed = run_start_helper(BPFTIME_ROOTLESS_CUSTOM_START_HELPER,
				      true, true);
	REQUIRE(WIFEXITED(armed.status));
	REQUIRE(WEXITSTATUS(armed.status) == 0);
	require_one_filter(baseline, armed);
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
	REQUIRE(status_value(quiet.output, "Seccomp:") ==
		status_value(baseline.output, "Seccomp:"));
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
	require_one_filter(run_start_helper(BPFTIME_ROOTLESS_NORMAL_START_HELPER,
					    false, false), armed);
}
TEST_CASE("Injector entry keeps the syscall server resident",
	  "[rootless][seccomp][constructor]")
{
	auto result = run_start_helper(BPFTIME_ROOTLESS_NORMAL_START_HELPER,
				       false, true, true);
	INFO(result.output);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	require_one_filter(run_start_helper(BPFTIME_ROOTLESS_NORMAL_START_HELPER,
					    false, false), result);
}
#endif
