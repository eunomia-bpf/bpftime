/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"

#if defined(__linux__)
#include "shm_allocation_test_paths.hpp"

#include "bpftime_shm_internal.hpp"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <chrono>
#include <fcntl.h>
#include <sys/file.h>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <linux/bpf.h>
#include <filesystem>
#include <set>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

namespace
{
struct helper_result {
	int status;
	std::string output;
};

struct env_var_guard {
	const char *name;
	std::string old_value;
	bool had_value;

	explicit env_var_guard(const char *env_name)
		: name(env_name), old_value(), had_value(getenv(env_name) != nullptr)
	{
		if (had_value) {
			old_value = getenv(env_name);
		}
	}

	~env_var_guard()
	{
		if (had_value) {
			setenv(name, old_value.c_str(), 1);
		} else {
			unsetenv(name);
		}
	}
};

struct parent_shm_guard {
	bool initialized = false;
	bool pid_added = false;
	bool added_as_syscall_server = false;

	void cleanup()
	{
		if (!initialized) {
			return;
		}
		if (pid_added) {
			if (added_as_syscall_server) {
				bpftime::shm_holder.global_shared_memory
					.remove_pid_from_alive_syscall_server_set(
						getpid());
			} else {
				bpftime::shm_holder.global_shared_memory
					.remove_pid_from_alive_agent_set(
						getpid());
			}
			pid_added = false;
		}
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		initialized = false;
	}

	~parent_shm_guard()
	{
		if (initialized) {
			cleanup();
			bpftime_remove_global_shm();
		}
	}
};

enum class live_pid_set { alive_agent, syscall_server };

helper_result run_allocation_helper(const char *mode, const char *memory_mb,
				    const char *max_fd_count,
				    const char *log_output,
				    const char *log_level = nullptr,
				    bool cleanup_shm = true,
				    std::string *shm_name_out = nullptr,
				    bool remove_before_start = true)
{
	const std::string shm_name = "bpftime-shm-allocation-test-" +
				     std::string(mode) + "-" +
				     std::to_string(getpid());
	if (shm_name_out != nullptr) {
		*shm_name_out = shm_name;
	}
	if (remove_before_start) {
		boost::interprocess::shared_memory_object::remove(
			shm_name.c_str());
	}
	int output_pipe[2];
	REQUIRE(pipe(output_pipe) == 0);

	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		close(output_pipe[0]);
		if (dup2(output_pipe[1], STDOUT_FILENO) == -1 ||
		    dup2(output_pipe[1], STDERR_FILENO) == -1) {
			_exit(125);
		}
		close(output_pipe[1]);
		if (unsetenv("BPFTIME_LOG_OUTPUT") != 0 ||
		    unsetenv("SPDLOG_LEVEL") != 0 ||
		    unsetenv("BPFTIME_SHM_MEMORY_MB") != 0 ||
		    unsetenv("BPFTIME_MAX_FD_COUNT") != 0 ||
		    setenv("HOME", "/proc/bpftime-unwritable-home", 1) != 0 ||
		    setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) !=
			    0 ||
		    setenv("LD_PRELOAD", BPFTIME_SYSCALL_SERVER_LIBRARY, 1) !=
			    0) {
			_exit(126);
		}
		if (memory_mb != nullptr &&
		    setenv("BPFTIME_SHM_MEMORY_MB", memory_mb, 1) != 0)
			_exit(126);
		if (max_fd_count != nullptr &&
		    setenv("BPFTIME_MAX_FD_COUNT", max_fd_count, 1) != 0)
			_exit(126);
		if (log_output != nullptr &&
		    setenv("BPFTIME_LOG_OUTPUT", log_output, 1) != 0)
			_exit(126);
		if (log_level != nullptr &&
		    setenv("SPDLOG_LEVEL", log_level, 1) != 0)
			_exit(126);
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER, mode, nullptr);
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
	while (waitpid(pid, &status, 0) == -1) {
		REQUIRE(errno == EINTR);
	}
	if (cleanup_shm) {
		boost::interprocess::shared_memory_object::remove(
			shm_name.c_str());
	}
	return { status, std::move(output) };
}

bool wait_for_file(const std::string &path)
{
	for (int i = 0; i < 3000; i++) {
		if (access(path.c_str(), F_OK) == 0) {
			return true;
		}
		usleep(10000);
	}
	return false;
}

helper_result run_waiting_helper_with_live_pid(const std::string &shm_name,
					       live_pid_set set_name,
					       bool cleanup_last = false,
					       bool remove_before_start = true,
					       std::uint64_t *generation = nullptr)
{
	const std::string ready_file =
		"/tmp/bpftime-shm-allocation-ready-" + std::to_string(getpid());
	const std::string release_file =
		"/tmp/bpftime-shm-allocation-release-" +
		std::to_string(getpid());
	unlink(ready_file.c_str());
	unlink(release_file.c_str());
	if (remove_before_start)
		boost::interprocess::shared_memory_object::remove(shm_name.c_str());

	int output_pipe[2];
	REQUIRE(pipe(output_pipe) == 0);
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		close(output_pipe[0]);
		if (dup2(output_pipe[1], STDOUT_FILENO) == -1 ||
		    dup2(output_pipe[1], STDERR_FILENO) == -1) {
			_exit(125);
		}
		close(output_pipe[1]);
		if (unsetenv("BPFTIME_LOG_OUTPUT") != 0 ||
		    unsetenv("SPDLOG_LEVEL") != 0 ||
		    setenv("HOME", "/proc/bpftime-unwritable-home", 1) != 0 ||
		    setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) !=
			    0 ||
		    setenv("BPFTIME_SHM_MEMORY_MB", "4", 1) != 0 ||
		    setenv("BPFTIME_MAX_FD_COUNT", "128", 1) != 0 ||
		    setenv("BPFTIME_HELPER_READY_FILE", ready_file.c_str(),
			   1) != 0 ||
		    setenv("BPFTIME_HELPER_RELEASE_FILE", release_file.c_str(),
			   1) != 0 ||
		    setenv("LD_PRELOAD", BPFTIME_SYSCALL_SERVER_LIBRARY, 1) !=
			    0) {
			_exit(126);
		}
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER, "startup-wait",
		      nullptr);
		_exit(127);
	}

	close(output_pipe[1]);
	REQUIRE(wait_for_file(ready_file));
	if (generation) {
		boost::interprocess::managed_shared_memory segment(
			boost::interprocess::open_only, shm_name.c_str());
		auto *state = segment.find<bpftime::shm_cleanup_state>(
			"bpftime_shm_cleanup_state_v1").first;
		REQUIRE(state != nullptr);
		*generation = state->generation;
	}

	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	parent_shm_guard parent_shm;
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_OPEN_ONLY);
	parent_shm.initialized = true;
	if (set_name == live_pid_set::syscall_server) {
		bpftime::shm_holder.global_shared_memory
			.add_pid_into_alive_syscall_server_set(getpid());
		parent_shm.added_as_syscall_server = true;
	} else {
		bpftime::shm_holder.global_shared_memory
			.add_pid_into_alive_agent_set(getpid());
	}
	parent_shm.pid_added = true;

	{
		std::ofstream release(release_file);
		REQUIRE(release.good());
	}

	std::string output;
	char buf[256];
	for (;;) {
		ssize_t bytes_read = read(output_pipe[0], buf, sizeof(buf));
		if (bytes_read < 0) {
			REQUIRE(errno == EINTR);
			continue;
		}
		if (bytes_read == 0) {
			break;
		}
		output.append(buf, buf + bytes_read);
	}
	close(output_pipe[0]);

	int status = 0;
	while (waitpid(pid, &status, 0) == -1) {
		REQUIRE(errno == EINTR);
	}
	if (cleanup_last)
		bpftime::shm_holder.global_shared_memory.leave_and_try_cleanup(
			set_name == live_pid_set::syscall_server);
	parent_shm.cleanup();
	unlink(ready_file.c_str());
	unlink(release_file.c_str());
	return { status, std::move(output) };
}

helper_result run_agent_without_shm(bool load_with_dlopen = false)
{
	const std::string shm_name = "bpftime-agent-missing-shm-test-" +
				     std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	int output_pipe[2];
	REQUIRE(pipe(output_pipe) == 0);

	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		close(output_pipe[0]);
		if (dup2(output_pipe[1], STDOUT_FILENO) == -1 ||
		    dup2(output_pipe[1], STDERR_FILENO) == -1) {
			_exit(125);
		}
		close(output_pipe[1]);
		if (unsetenv("BPFTIME_LOG_OUTPUT") != 0 ||
		    unsetenv("SPDLOG_LEVEL") != 0 ||
		    setenv("HOME", "/proc/bpftime-unwritable-home", 1) != 0 ||
		    setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) !=
			    0 ||
		    setenv("BPFTIME_TEST_AGENT_LIBRARY", BPFTIME_AGENT_LIBRARY,
			   1) != 0 ||
		    (load_with_dlopen ? unsetenv("LD_PRELOAD") :
			setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1)) != 0) {
			_exit(126);
		}
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      load_with_dlopen ? "agent-dlopen" : "check-sigusr1",
		      nullptr);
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
	while (waitpid(pid, &status, 0) == -1) {
		REQUIRE(errno == EINTR);
	}
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	return { status, std::move(output) };
}

size_t count_occurrences(const std::string &text, const std::string &needle)
{
	size_t count = 0;
	size_t pos = 0;
	while ((pos = text.find(needle, pos)) != std::string::npos) {
		count++;
		pos += needle.size();
	}
	return count;
}
} // namespace

TEST_CASE("Syscall server falls back when startup shared memory is too small",
	  "[allocation][syscall_server]")
{
	auto result =
		run_allocation_helper("startup", "64", "1048576", "console");
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 100);
	REQUIRE_FALSE(result.output.empty());
	REQUIRE(count_occurrences(result.output, "Starting syscall server") == 1);
}

TEST_CASE("Syscall server perf mmap reports shared memory exhaustion",
	  "[allocation][syscall_server]")
{
	auto result = run_allocation_helper("perf-mmap", "4", "128", "console");
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
}

TEST_CASE("Syscall server keeps logger sink failures off host stdio",
	  "[allocation][syscall_server][logging]")
{
	auto result =
		run_allocation_helper("startup", "64", "1048576", "/dev/full");
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 100);
	REQUIRE(result.output.empty());
}

TEST_CASE("Syscall server keeps default logging off host stdio",
	  "[allocation][syscall_server][logging]")
{
	auto result =
		run_allocation_helper("startup", "64", "1048576", nullptr);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 100);
	REQUIRE(result.output.empty());
}

TEST_CASE("Global log level cannot enable default host stdio",
	  "[allocation][syscall_server][logging]")
{
	auto result = run_allocation_helper("startup", "64", "1048576", nullptr,
					    "info");
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 100);
	REQUIRE(result.output.empty());
}

TEST_CASE("File logger is installed before syscall startup",
	  "[allocation][syscall_server][logging]")
{
	const std::string log_path = "/tmp/bpftime-syscall-startup-" +
				     std::to_string(getpid()) + ".log";
	unlink(log_path.c_str());
	auto result = run_allocation_helper("perf-mmap", "4", "128",
					    log_path.c_str());
	std::ifstream log(log_path);
	std::string contents{ std::istreambuf_iterator<char>(log), {} };
	unlink(log_path.c_str());

	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(result.output.empty());
	REQUIRE(contents.find("Starting syscall server") != std::string::npos);
	REQUIRE(contents.find("bpftime-syscall-server started") !=
		std::string::npos);
}

TEST_CASE("Syscall server preserves the console logger level name",
	  "[allocation][syscall_server][logging]")
{
	auto result = run_allocation_helper("startup", "64", "1048576",
					    "console", "stderr=off");
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 100);
	REQUIRE(result.output.empty());
}

TEST_CASE("Syscall server exits safely with debug file logging",
	  "[allocation][syscall_server][logging][cleanup]")
{
	const std::string log_path = "/tmp/bpftime-syscall-exit-" +
				     std::to_string(getpid()) + ".log";
	unlink(log_path.c_str());
	std::string shm_name;
	auto result = run_allocation_helper("startup-ok", "4", "128",
					    log_path.c_str(), "debug", false,
					    &shm_name);
	std::ifstream log(log_path);
	std::string contents{ std::istreambuf_iterator<char>(log), {} };
	unlink(log_path.c_str());
	const bool shm_was_left =
		boost::interprocess::shared_memory_object::remove(
			shm_name.c_str());

	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(result.output.empty());
	REQUIRE(contents.find("[debug]") != std::string::npos);
	REQUIRE(contents.find("bpftime-syscall-server started") !=
		std::string::npos);
	REQUIRE_FALSE(shm_was_left);
}

TEST_CASE("Agent preload keeps missing shared memory off host stdio",
	  "[allocation][agent][logging]")
{
	auto result = run_agent_without_shm();
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 100);
	REQUIRE(result.output.empty());
}

TEST_CASE("Agent resolves dependencies with dlopen without host side effects",
	  "[agent][link][logging]")
{
	auto result = run_agent_without_shm(true);
	INFO(result.output);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 100);
	REQUIRE(result.output.empty());
}

TEST_CASE("Syscall server removes owned shared memory on normal exit",
	  "[allocation][syscall_server][cleanup]")
{
	std::string shm_name;
	auto result = run_allocation_helper("startup-ok", "4", "128", nullptr,
					    nullptr, false, &shm_name);

	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE_FALSE(
		boost::interprocess::shared_memory_object::remove(
			shm_name.c_str()));
}

TEST_CASE("Syscall server preserves shared memory it only opened",
	  "[allocation][syscall_server][cleanup]")
{
	const std::string shm_name = "bpftime-shm-allocation-test-startup-ok-" +
				     std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	boost::interprocess::managed_shared_memory existing_segment(
		boost::interprocess::create_only, shm_name.c_str(), 4 << 20);

	std::string helper_shm_name;
	auto result = run_allocation_helper("startup-ok", "4", "128", nullptr,
					    nullptr, false, &helper_shm_name,
					    false);

	REQUIRE(helper_shm_name == shm_name);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(
		boost::interprocess::shared_memory_object::remove(
			shm_name.c_str()));
}

TEST_CASE("Syscall server keeps shared memory while an agent pid is alive",
	  "[allocation][syscall_server][cleanup]")
{
	const std::string shm_name =
		"bpftime-shm-allocation-test-live-agent-" +
		std::to_string(getpid());
	auto result =
		run_waiting_helper_with_live_pid(shm_name,
						 live_pid_set::alive_agent);

	INFO(result.output);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(result.output.empty());
	REQUIRE(
		boost::interprocess::shared_memory_object::remove(
			shm_name.c_str()));
}

TEST_CASE("Syscall server keeps shared memory while a peer server pid is alive",
	  "[allocation][syscall_server][cleanup]")
{
	const std::string shm_name =
		"bpftime-shm-allocation-test-live-server-" +
		std::to_string(getpid());
	auto result =
		run_waiting_helper_with_live_pid(shm_name,
						 live_pid_set::syscall_server);

	INFO(result.output);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(result.output.empty());
	REQUIRE(boost::interprocess::shared_memory_object::remove(
		shm_name.c_str()));
}

TEST_CASE("Last participant cleans up after the creating server exits",
	  "[allocation][syscall_server][cleanup]")
{
	for (auto role :
	     { live_pid_set::alive_agent, live_pid_set::syscall_server }) {
		const std::string name =
			"bpftime-last-participant-" + std::to_string(getpid());
		auto result =
			run_waiting_helper_with_live_pid(name, role, true);
		REQUIRE(WIFEXITED(result.status));
		REQUIRE(WEXITSTATUS(result.status) == 0);
		REQUIRE(result.output.empty());
		REQUIRE_FALSE(boost::interprocess::shared_memory_object::remove(
			name.c_str()));
	}
}

TEST_CASE("Startup reclaims managed shared memory after a killed participant",
	  "[allocation][syscall_server][cleanup]")
{
	const std::string name = "bpftime-shm-allocation-test-startup-ok-" +
				 std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(name.c_str());
	int ready[2];
	REQUIRE(pipe(ready) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(ready[0]);
		try {
			bpftime::bpftime_shm shm(
				name.c_str(),
				bpftime::shm_open_type::SHM_CREATE_ONLY);
			shm.enable_automatic_cleanup();
			if (!shm.add_pid_into_alive_syscall_server_set(
				    getpid()))
				_exit(125);
			const char byte = 'r';
			if (write(ready[1], &byte, 1) != 1)
				_exit(126);
			for (;;)
				pause();
		} catch (...) {
			_exit(127);
		}
	}
	close(ready[1]);
	char byte = 0;
	ssize_t count = read(ready[0], &byte, 1);
	close(ready[0]);
	REQUIRE(kill(child, SIGKILL) == 0);
	int status;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(count == 1);
	REQUIRE(WIFSIGNALED(status));
	boost::interprocess::managed_shared_memory stale(
		boost::interprocess::open_only, name.c_str());
	auto *old_state = stale.find<bpftime::shm_cleanup_state>(
		"bpftime_shm_cleanup_state_v1").first;
	REQUIRE(old_state != nullptr);
	const auto old_generation = old_state->generation;
	std::uint64_t new_generation = 0;
	auto result = run_waiting_helper_with_live_pid(
		name, live_pid_set::alive_agent, true, false, &new_generation);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(result.output.empty());
	REQUIRE(new_generation != old_generation);
	REQUIRE_FALSE(boost::interprocess::shared_memory_object::remove(
		name.c_str()));
}

TEST_CASE("Agent runtime destructor removes the last managed segment",
	  "[allocation][syscall_server][cleanup]")
{
	const std::string name = "bpftime-agent-exit-" + std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(name.c_str());
	bpftime::bpftime_shm server(name.c_str(), bpftime::shm_open_type::SHM_CREATE_ONLY);
	server.enable_automatic_cleanup();
	REQUIRE(server.add_pid_into_alive_syscall_server_set(getpid()));
	int ready[2], release[2];
	REQUIRE(pipe(ready) == 0);
	REQUIRE(pipe(release) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(ready[0]);
		close(release[1]);
		try {
			setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_OPEN_ONLY);
			if (!bpftime::shm_holder.global_shared_memory.add_pid_into_alive_agent_set(getpid()))
				_exit(125);
			char byte = 'r';
			if (write(ready[1], &byte, 1) != 1 || read(release[0], &byte, 1) != 1)
				_exit(126);
			std::exit(0);
		} catch (...) { _exit(127); }
	}
	close(ready[1]);
	close(release[0]);
	char byte;
	const auto count = read(ready[0], &byte, 1);
	close(ready[0]);
	server.leave_and_try_cleanup(true);
	const auto released = write(release[1], "r", 1);
	close(release[1]);
	int status;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(count == 1);
	REQUIRE(released == 1);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
	REQUIRE_FALSE(boost::interprocess::shared_memory_object::remove(name.c_str()));
}

TEST_CASE("Uncertain bookkeeping and replaced names preserve shared memory",
	  "[allocation][syscall_server][cleanup]")
{
	const std::string name =
		"bpftime-cleanup-conservative-" + std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(name.c_str());
	bpftime::bpftime_shm shm(name.c_str(),
				 bpftime::shm_open_type::SHM_CREATE_ONLY);
	shm.enable_automatic_cleanup();
	SECTION("Registration failure disables automatic cleanup")
	{
		// The lock-free PID table refuses PID 0, like a full table.
		REQUIRE_FALSE(shm.add_pid_into_alive_agent_set(0));
		bpftime::shm_lifecycle_lock lock(name.c_str());
		REQUIRE(lock.owns_lock());
		REQUIRE_FALSE(shm.try_remove_unused_shm());
	}
	SECTION("An older mapping cannot unlink a replacement")
	{
		REQUIRE(boost::interprocess::shared_memory_object::remove(
			name.c_str()));
		bpftime::bpftime_shm replacement(
			name.c_str(), bpftime::shm_open_type::SHM_CREATE_ONLY);
		replacement.enable_automatic_cleanup();
		bpftime::shm_lifecycle_lock lock(name.c_str());
		REQUIRE(lock.owns_lock());
		REQUIRE_FALSE(shm.try_remove_unused_shm());
	}
	SECTION("Agent exit under lifecycle lock contention preserves the segment")
	{
		bpftime::shm_lifecycle_lock lock(name.c_str());
		REQUIRE(lock.owns_lock());
		bpftime::shm_lifecycle_lock competing(
			name.c_str(),
			bpftime::shm_lifecycle_lock::mode::try_exclusive);
		REQUIRE_FALSE(competing.owns_lock());
		// Must return at once instead of waiting for the held lock.
		shm.leave_and_try_cleanup(false);
	}
	REQUIRE(boost::interprocess::shared_memory_object::remove(
		name.c_str()));
}

TEST_CASE("Syscall server synthetic files use a cached private temp "
	  "directory without leftovers",
	  "[allocation][syscall_server][cleanup]")
{
	// The helper inherits TMPDIR, so the parent watches the same root the
	// child materializes into. Snapshot the entry set instead of counting
	// entries so concurrent test processes cannot cause flaky failures.
	const char *temp_root = getenv("TMPDIR");
	if (temp_root == nullptr || temp_root[0] == '\0')
		temp_root = "/tmp";
	auto snapshot_synthetic_dirs = [&] {
		std::set<std::string> entries;
		std::error_code ec;
		for (const auto &entry :
		     std::filesystem::directory_iterator(temp_root, ec)) {
			const std::string name = entry.path().filename();
			if (name.rfind("bpftime-synthetic-fs-", 0) == 0)
				entries.insert(name);
		}
		return entries;
	};
	const auto before = snapshot_synthetic_dirs();

	auto result =
		run_allocation_helper("synthetic-fs", "4", "128", nullptr);

	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(result.output.empty());

	const auto after = snapshot_synthetic_dirs();
	for (const auto &name : after)
		REQUIRE(before.count(name) == 1);
}
TEST_CASE("Agent preload preserves host signals and gates IPC", "[agent][ipc]")
{
	env_var_guard name_guard("BPFTIME_GLOBAL_SHM_NAME");
	const auto name = "bpftime-agent-policy-" + std::to_string(getpid());
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	parent_shm_guard memory;
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	memory.initialized = true;
	for (const char *option : { "unset", "", "0", "1", "frida" }) {
		for (bool host_handler : { false, true }) {
			INFO("IPC=" << option << " host_handler=" << host_handler);
			pid_t pid = fork();
			REQUIRE(pid >= 0);
			if (pid == 0) {
				alarm(10);
				setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
				unsetenv("BPFTIME_USED");
				unsetenv("BPFTIME_TEST_HOST_SIGNAL");
				if (host_handler) setenv("BPFTIME_TEST_HOST_SIGNAL", "1", 1);
				unsetenv("BPFTIME_ENABLE_AGENT_IPC");
				unsetenv("BPFTIME_TEST_FRIDA");
				if (std::string(option) == "frida") setenv("BPFTIME_TEST_FRIDA", "1", 1);
				else if (std::string(option) != "unset") setenv("BPFTIME_ENABLE_AGENT_IPC", option, 1);
				execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
				      BPFTIME_SHM_ALLOCATION_TEST_HELPER, "agent-policy", nullptr);
				_exit(127);
			}
			int status = 0;
			REQUIRE(waitpid(pid, &status, 0) == pid);
			REQUIRE(WIFEXITED(status));
			REQUIRE(WEXITSTATUS(status) == 0);
		}
	}
}
TEST_CASE("Agent preload never blocks on missing or locked shared memory",
	  "[allocation][agent][shm]")
{
	const auto start = std::chrono::steady_clock::now();
	const auto missing = run_agent_without_shm();
	const auto missing_ms = std::chrono::duration_cast<
		std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - start)
					      .count();
	REQUIRE(WIFEXITED(missing.status));
	REQUIRE(WEXITSTATUS(missing.status) == 100);
	REQUIRE(missing_ms < 500);
	const std::string shm_name =
		"bpftime-agent-lock-held-test-" + std::to_string(getpid());
	std::string lock_path = "/tmp/bpftime-shm-" + shm_name + ".lock";
	const int lock_fd =
		open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
	REQUIRE(lock_fd >= 0);
	REQUIRE(flock(lock_fd, LOCK_EX) == 0);
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		unsetenv("BPFTIME_LOG_OUTPUT");
		unsetenv("SPDLOG_LEVEL");
		setenv("HOME", "/proc/bpftime-unwritable-home", 1);
		setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1);
		setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER, "check-sigusr1",
		      nullptr);
		_exit(127);
	}
	const auto locked_start = std::chrono::steady_clock::now();
	int status = 0;
	pid_t reaped = 0;
	for (int i = 0; i < 50 && reaped == 0; i++) {
		reaped = waitpid(pid, &status, WNOHANG);
		if (reaped == 0)
			usleep(10000);
	}
	const auto locked_ms = std::chrono::duration_cast<
		std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - locked_start)
					      .count();
	if (reaped == 0) {
		kill(pid, SIGKILL);
		waitpid(pid, &status, 0);
	}
	flock(lock_fd, LOCK_UN);
	close(lock_fd);
	unlink(lock_path.c_str());
	REQUIRE(reaped == pid);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 100);
	REQUIRE(locked_ms < 500);
}

TEST_CASE("Client SHM_OPEN_ONLY and agent preload bypass wedged Boost segment_manager mutex",
	  "[allocation][agent][shm]")
{
	const std::string shm_name =
		"bpftime-find-no-lock-test-" + std::to_string(getpid());
	env_var_guard name_guard("BPFTIME_GLOBAL_SHM_NAME");
	env_var_guard mb_guard("BPFTIME_SHM_MEMORY_MB");
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	REQUIRE(setenv("BPFTIME_SHM_MEMORY_MB", "4", 1) == 0);

	parent_shm_guard memory;
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	memory.initialized = true;
	const uint64_t expected_epoch =
		bpftime::shm_holder.global_shared_memory.begin_new_session();
	REQUIRE(expected_epoch > 0);
	bpftime::runtime_config console_cfg{};
	console_cfg.set_logger_output_path("console");
	bpftime_set_runtime_config(std::move(console_cfg));

	// Fork a child that permanently wedges Boost's non-robust
	// segment_manager mutex via SIGKILL inside atomic_func().
	int ready_pipe[2]{ -1, -1 };
	REQUIRE(pipe(ready_pipe) == 0);
	pid_t killer = fork();
	REQUIRE(killer >= 0);
	if (killer == 0) {
		close(ready_pipe[0]);
		boost::interprocess::managed_shared_memory raw_seg(
			boost::interprocess::open_only, shm_name.c_str());
		auto wedge = [&]() {
			char ok = 1;
			(void)write(ready_pipe[1], &ok, 1);
			close(ready_pipe[1]);
			raise(SIGKILL);
		};
		raw_seg.get_segment_manager()->atomic_func(wedge);
		_exit(99);
	}
	close(ready_pipe[1]);
	char ok = 0;
	REQUIRE(read(ready_pipe[0], &ok, 1) == 1);
	close(ready_pipe[0]);
	int killer_status = 0;
	REQUIRE(waitpid(killer, &killer_status, 0) == killer);
	REQUIRE(WIFSIGNALED(killer_status));

	// Both SHM_OPEN_ONLY and LD_PRELOAD agent attach must succeed without
	// touching segment.find() / Boost's wedged segment_manager lock.
	int stdio_pipe[2]{ -1, -1 };
	REQUIRE(pipe(stdio_pipe) == 0);
	pid_t client = fork();
	REQUIRE(client >= 0);
	if (client == 0) {
		alarm(5);
		close(stdio_pipe[0]);
		bpftime::bpftime_shm attached(
			shm_name.c_str(), bpftime::shm_open_type::SHM_OPEN_ONLY);
		if (attached.get_manager() == nullptr ||
		    attached.read_stable_epoch_seq() != expected_epoch ||
		    !attached.add_pid_into_alive_agent_set(getpid()))
			_exit(20);
		attached.remove_pid_from_alive_agent_set(getpid());
		if (dup2(stdio_pipe[1], STDOUT_FILENO) == -1 ||
		    dup2(stdio_pipe[1], STDERR_FILENO) == -1)
			_exit(21);
		close(stdio_pipe[1]);
		unsetenv("BPFTIME_LOG_OUTPUT");
		unsetenv("SPDLOG_LEVEL");
		setenv("HOME", "/proc/bpftime-unwritable-home", 1);
		setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1);
		setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER, "check-sigusr1",
		      nullptr);
		_exit(127);
	}
	close(stdio_pipe[1]);
	std::string client_stdio;
	char sbuf[512];
	for (;;) {
		ssize_t n = read(stdio_pipe[0], sbuf, sizeof(sbuf));
		if (n > 0)
			client_stdio.append(sbuf, static_cast<size_t>(n));
		else if (n == 0 || errno != EINTR)
			break;
	}
	close(stdio_pipe[0]);
	int client_status = 0;
	REQUIRE(waitpid(client, &client_status, 0) == client);
	REQUIRE(WIFEXITED(client_status));
	REQUIRE(WEXITSTATUS(client_status) == 100);
	REQUIRE(client_stdio.empty());

	memory.cleanup();
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
}

TEST_CASE("SHM exhaustion fails creation with ENOMEM and attached peers "
	  "keep working",
	  "[allocation][shm]")
{
	const std::string shm_name =
		"bpftime-shm-exhaustion-test-" + std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	env_var_guard mb_guard("BPFTIME_SHM_MEMORY_MB");
	env_var_guard fd_guard("BPFTIME_MAX_FD_COUNT");
	REQUIRE(setenv("BPFTIME_SHM_MEMORY_MB", "4", 1) == 0);
	REQUIRE(setenv("BPFTIME_MAX_FD_COUNT", "128", 1) == 0);

	bpftime::bpftime_shm shm(
		shm_name.c_str(),
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	const int good_fd = 5;
	REQUIRE(shm.add_bpf_map(good_fd, "exhaustion_good",
				bpftime::bpf_map_attr{
					.type = static_cast<int>(
						bpftime::bpf_map_type::BPF_MAP_TYPE_ARRAY),
					.key_size = 4,
					.value_size = 4,
					.max_ents = 10 }) == good_fd);
	uint32_t key = 0;
	uint32_t value = 42;
	REQUIRE(shm.bpf_map_update_elem(good_fd, &key, &value, 0, true) == 0);

	// 4096 entries x 4096 bytes = 16 MiB in a 4 MiB segment: the Boost
	// allocation fails. It must surface as -ENOMEM (never an escaping
	// bad_alloc), and the failed fd must not keep a handler slot.
	const int big_fd = 6;
	REQUIRE(shm.add_bpf_map(big_fd, "exhaustion_big",
				bpftime::bpf_map_attr{
					.type = static_cast<int>(
						bpftime::bpf_map_type::BPF_MAP_TYPE_ARRAY),
					.key_size = 4,
					.value_size = 4096,
					.max_ents = 4096 }) == -ENOMEM);
	REQUIRE_FALSE(shm.is_exist_fake_fd(big_fd));
	REQUIRE_FALSE(shm.is_map_fd(big_fd));

	// A construction-time allocation failure targeting an already-allocated
	// fd must return -ENOMEM without clearing or disturbing the existing
	// handler at good_fd.
	std::vector<ebpf_inst> huge_insns(600000);
	REQUIRE(shm.add_bpf_prog(good_fd, huge_insns.data(), huge_insns.size(),
				 "exhaustion_prog", 0) == -ENOMEM);
	REQUIRE(shm.is_exist_fake_fd(good_fd));
	REQUIRE(shm.is_map_fd(good_fd));

	const void *got = shm.bpf_map_lookup_elem(good_fd, &key, true);
	REQUIRE(got != nullptr);
	REQUIRE(*static_cast<const uint32_t *>(got) == 42);

	// A second process attached to the same segment still reads the
	// existing map: exhaustion must not grow or remap the segment
	// underneath attached peers.
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		alarm(10);
		bpftime::bpftime_shm attached(
			shm_name.c_str(), bpftime::shm_open_type::SHM_OPEN_ONLY);
		uint32_t child_key = 0;
		const void *child_got =
			attached.bpf_map_lookup_elem(good_fd, &child_key, true);
		_exit(child_got != nullptr &&
			      *static_cast<const uint32_t *>(child_got) == 42
			      ? 0
			      : 20);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);

	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
}

TEST_CASE("Preloaded syscall-server preserves live ringbuf and resets SIGKILL-stale shm",
	  "[shm][ringbuf]")
{
	const std::string tag = std::to_string(getpid());
	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");

	SECTION("Live session: exec'd preloaded child preserves ringbuf and cursor")
	{
		const std::string shm =
			"bpftime-shm-allocation-test-startup-ok-" + tag;
		boost::interprocess::shared_memory_object::remove(shm.c_str());
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm.c_str(), 1) == 0);
		parent_shm_guard guard;
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		guard.initialized = true;
		REQUIRE(bpftime::shm_holder.global_shared_memory
				.add_pid_into_alive_syscall_server_set(
					getpid()));
		guard.added_as_syscall_server = true;
		guard.pid_added = true;

		const int rb = bpftime_maps_create(
			100, "live_ring",
			{ .type = BPF_MAP_TYPE_RINGBUF, .max_ents = 4096 });
		REQUIRE(rb >= 0);

		struct drain_state {
			uint64_t next_seq = 0;
			int bad = 0;
		} st;
		auto cb = +[](void *ctx, void *data, size_t len) -> int {
			auto *s = static_cast<drain_state *>(ctx);
			uint64_t v = 0;
			if (len != sizeof(v)) {
				s->bad++;
				return 0;
			}
			std::memcpy(&v, data, sizeof(v));
			if (v != s->next_seq++)
				s->bad++;
			return 0;
		};
		auto emit = [&](uint64_t seq) {
			bpftime::shm_write_window_guard w;
			void *p = bpftime_ringbuf_reserve(rb, sizeof(seq));
			REQUIRE(p != nullptr);
			std::memcpy(p, &seq, sizeof(seq));
			bpftime_ringbuf_submit(rb, p, 0);
		};
		for (uint64_t i = 0; i < 3; ++i)
			emit(i);
		REQUIRE(bpftime_poll_from_ringbuf(rb, &st, cb) == 3);
		REQUIRE(st.bad == 0);

		const auto child = run_allocation_helper(
			"startup-ok", "4", "128", nullptr, nullptr, false,
			nullptr, false);
		REQUIRE(WIFEXITED(child.status));
		REQUIRE(WEXITSTATUS(child.status) == 0);

		REQUIRE(bpftime_is_ringbuf_map(rb));
		REQUIRE(bpftime_poll_from_ringbuf(rb, &st, cb) == 0);
		emit(3);
		REQUIRE(bpftime_poll_from_ringbuf(rb, &st, cb) == 1);
		REQUIRE(st.next_seq == 4);
		REQUIRE(st.bad == 0);

		guard.cleanup();
		try {
			boost::interprocess::shared_memory_object::remove(
				shm.c_str());
		} catch (...) {
		}
	}

	SECTION("Crashed server: SIGKILL-stale shm is reclaimed and reset")
	{
		const std::string shm = "bpftime_ringbuf_stale_" + tag;
		auto spawn = [&](const std::string &rdy,
				 const std::string &rel) -> pid_t {
			unlink(rdy.c_str());
			unlink(rel.c_str());
			pid_t pid = fork();
			REQUIRE(pid >= 0);
			if (pid == 0) {
				setenv("BPFTIME_GLOBAL_SHM_NAME", shm.c_str(), 1);
				setenv("BPFTIME_SHM_MEMORY_MB", "4", 1);
				setenv("BPFTIME_MAX_FD_COUNT", "128", 1);
				setenv("BPFTIME_HELPER_READY_FILE", rdy.c_str(), 1);
				setenv("BPFTIME_HELPER_RELEASE_FILE", rel.c_str(), 1);
				setenv("LD_PRELOAD", BPFTIME_SYSCALL_SERVER_LIBRARY, 1);
				execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
				      BPFTIME_SHM_ALLOCATION_TEST_HELPER,
				      "startup-wait", nullptr);
				_exit(127);
			}
			return pid;
		};
		const std::string ra = "/tmp/bpftime-sa-r-" + tag;
		const std::string xa = "/tmp/bpftime-sa-x-" + tag;
		const std::string rb = "/tmp/bpftime-sb-r-" + tag;
		const std::string xb = "/tmp/bpftime-sb-x-" + tag;
		boost::interprocess::shared_memory_object::remove(shm.c_str());

		pid_t srv_a = spawn(ra, xa);
		REQUIRE(wait_for_file(ra));
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm.c_str(), 1) == 0);
		parent_shm_guard guard;
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_OPEN_ONLY);
		guard.initialized = true;
		const int stale_rb = bpftime_maps_create(
			100, "stale_ring",
			{ .type = BPF_MAP_TYPE_RINGBUF, .max_ents = 4096 });
		REQUIRE(stale_rb >= 0);
		guard.cleanup();

		REQUIRE(kill(srv_a, SIGKILL) == 0);
		int st = 0;
		while (waitpid(srv_a, &st, 0) == -1)
			REQUIRE(errno == EINTR);

		pid_t srv_b = spawn(rb, xb);
		REQUIRE(wait_for_file(rb));
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_OPEN_ONLY);
		guard.initialized = true;
		REQUIRE_FALSE(bpftime_is_ringbuf_map(stale_rb));
		guard.cleanup();

		std::ofstream(xb).flush();
		while (waitpid(srv_b, &st, 0) == -1)
			REQUIRE(errno == EINTR);
		REQUIRE(WIFEXITED(st));
		REQUIRE(WEXITSTATUS(st) == 0);
		for (const auto *p : { ra.c_str(), xa.c_str(), rb.c_str(), xb.c_str() })
			unlink(p);
		try {
			boost::interprocess::shared_memory_object::remove(
				shm.c_str());
		} catch (...) {
		}
	}
}
#endif
