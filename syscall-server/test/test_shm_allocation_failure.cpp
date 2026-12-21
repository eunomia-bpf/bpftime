#include <ebpf-vm.h>
/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_shm.h"
#include "program.hpp"
#include "common_def.hpp"
#include "catch2/catch_test_macros.hpp"

#if defined(__linux__)
#include "shm_allocation_test_paths.hpp"

#include <chrono>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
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
				bpftime_rs_pid_update(bpftime_pid_slots(true),1024,getpid(),false);
			} else {
				bpftime_rs_pid_update(bpftime_pid_slots(false),1024,getpid(),false);
			}
			pid_added = false;
		}
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			shm_open_type::SHM_NO_CREATE);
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

void child_env(const char *key, const char *value)
{
	if (value ? setenv(key, value, 1) : unsetenv(key))
		_exit(126);
}

// Capture both host streams for the preload logging checks.
struct capture {
	int pipefd[2];
	pid_t pid;

	capture(const std::string &shm, const char *library)
	{
		REQUIRE(pipe(pipefd) == 0);
		pid = fork();
		REQUIRE(pid >= 0);
		if (pid) {
			close(pipefd[1]);
			return;
		}
		close(pipefd[0]);
		if (dup2(pipefd[1], STDOUT_FILENO) < 0 ||
		    dup2(pipefd[1], STDERR_FILENO) < 0)
			_exit(125);
		close(pipefd[1]);
		child_env("BPFTIME_LOG_OUTPUT", nullptr);
		child_env("SPDLOG_LEVEL", nullptr);
		child_env("BPFTIME_GLOBAL_SHM_NAME", shm.c_str());
		child_env("LD_PRELOAD", library);
	}

	helper_result finish()
	{
		helper_result result{};
		char buf[4096];
		for (;;) {
			auto n = read(pipefd[0], buf, sizeof(buf));
			if (n > 0)
				result.output.append(buf, n);
			else if (!n)
				break;
			else
				REQUIRE(errno == EINTR);
		}
		close(pipefd[0]);
		while (waitpid(pid, &result.status, 0) < 0)
			REQUIRE(errno == EINTR);
		return result;
	}
};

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
		bpftime_rs_shm_remove(shm_name.c_str());
	}
	capture child(shm_name, BPFTIME_SYSCALL_SERVER_LIBRARY);
	if (!child.pid) {
		child_env("BPFTIME_SHM_MEMORY_MB", memory_mb);
		child_env("BPFTIME_MAX_FD_COUNT", max_fd_count);
		child_env("BPFTIME_LOG_OUTPUT", log_output);
		child_env("SPDLOG_LEVEL", log_level);
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER, mode, nullptr);
		_exit(127);
	}

	auto result = child.finish();
	if (cleanup_shm) {
		bpftime_rs_shm_remove(shm_name.c_str());
	}
	return result;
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
					       live_pid_set set_name)
{
	const std::string ready_file =
		"/tmp/bpftime-shm-allocation-ready-" + std::to_string(getpid());
	const std::string release_file =
		"/tmp/bpftime-shm-allocation-release-" +
		std::to_string(getpid());
	unlink(ready_file.c_str());
	unlink(release_file.c_str());
	bpftime_rs_shm_remove(shm_name.c_str());

	capture child(shm_name, BPFTIME_SYSCALL_SERVER_LIBRARY);
	if (!child.pid) {
		child_env("BPFTIME_SHM_MEMORY_MB", "4");
		child_env("BPFTIME_MAX_FD_COUNT", "128");
		child_env("BPFTIME_HELPER_READY_FILE", ready_file.c_str());
		child_env("BPFTIME_HELPER_RELEASE_FILE", release_file.c_str());
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER, "startup-wait",
		      nullptr);
		_exit(127);
	}

	REQUIRE(wait_for_file(ready_file));

	env_var_guard shm_name_guard("BPFTIME_GLOBAL_SHM_NAME");
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	parent_shm_guard parent_shm;
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
	parent_shm.initialized = true;
	if (set_name == live_pid_set::syscall_server) {
		bpftime_rs_pid_update(bpftime_pid_slots(true),1024,getpid(),true);
		parent_shm.added_as_syscall_server = true;
	} else {
		bpftime_rs_pid_update(bpftime_pid_slots(false),1024,getpid(),true);
	}
	parent_shm.pid_added = true;

	{
		std::ofstream release(release_file);
		REQUIRE(release.good());
	}

	auto result = child.finish();
	parent_shm.cleanup();
	unlink(ready_file.c_str());
	unlink(release_file.c_str());
	return result;
}

helper_result run_agent_without_shm(bool load_with_dlopen = false)
{
	const std::string shm_name = "bpftime-agent-missing-shm-test-" +
				     std::to_string(getpid());
	bpftime_rs_shm_remove(shm_name.c_str());
	capture child(shm_name, load_with_dlopen ? nullptr : BPFTIME_AGENT_LIBRARY);
	if (!child.pid) {
		child_env("BPFTIME_TEST_AGENT_LIBRARY", BPFTIME_AGENT_LIBRARY);
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      load_with_dlopen ? "agent-dlopen" : "check-sigusr1",
		      nullptr);
		_exit(127);
	}

	auto result = child.finish();
	bpftime_rs_shm_remove(shm_name.c_str());
	return result;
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

void check_default_output(const helper_result &result, const char *message)
{
	if (strcmp(DEFAULT_LOGGER_OUTPUT_PATH, "console") == 0)
		REQUIRE(count_occurrences(result.output, message) == 1);
	else
		REQUIRE(result.output.empty());
}
} // namespace

TEST_CASE("Intercepted map syscalls preserve descriptor and error semantics",
	  "[map_syscall]")
{
	for (const char *mode : {
		     "array-mmap", "first-updates", "socket-owner", "perf-set-bpf",
		     "null-attr", "lookup-errno", "lookup-and-delete", "queue-pop",
		     "map-held-by-prog", "inner-map-held-by-prog", "batch",
		     "map-flags-all", "map-in-map-dup-close",
#ifdef ENABLE_EBPF_VERIFIER
		     "kprobe-verifier",
#endif
	     }) {
		const std::string name = "bpftime-map-" + std::to_string(getpid()) + "-" + mode;
		auto run = [&](bool seccomp) {
			CAPTURE(mode, seccomp);
			bpftime_rs_shm_remove(name.c_str());
			capture child(name, BPFTIME_SYSCALL_SERVER_LIBRARY);
			if (!child.pid) {
				child_env("BPFTIME_SHM_MEMORY_MB", "16");
				child_env("BPFTIME_LOG_OUTPUT", "/dev/null");
				child_env("BPFTIME_GO_SECCOMP", seccomp ? "1" : nullptr);
				if (!strcmp(mode, "kprobe-verifier"))
					child_env("BPFTIME_VERIFIER_LEVEL", "STRICT");
				execl(BPFTIME_MAP_SYSCALL_TEST_HELPER,
				      BPFTIME_MAP_SYSCALL_TEST_HELPER, mode, nullptr);
				_exit(127);
			}
			auto result = child.finish();
			bpftime_rs_shm_remove(name.c_str());
			INFO(result.output);
			REQUIRE(result.status == 0);
		};
		run(false);
		if (!strcmp(mode, "null-attr") || !strcmp(mode, "map-in-map-dup-close"))
			run(true);
	}
}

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

TEST_CASE("Syscall server passes unsupported software perf configs to kernel",
	  "[allocation][syscall_server]")
{
	auto result = run_allocation_helper("perf-dummy", "4", "128", "console");
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
}

TEST_CASE("Syscall server respects the default output and silences failed sinks",
	  "[allocation][syscall_server][logging]")
{
	env_var_guard guard("HOME");
	char home[] = "/tmp/bpftime-home-XXXXXX";
	REQUIRE(mkdtemp(home));
	REQUIRE(setenv("HOME", home, 1) == 0);
	auto check = [](const char *target, const char *level = nullptr) {
		CAPTURE(target, level);
		auto result = run_allocation_helper("startup", "64", "1048576",
						    target, level);
		REQUIRE(WIFEXITED(result.status));
		REQUIRE(WEXITSTATUS(result.status) == 100);
		if (!target || !*target)
			check_default_output(result, "Starting syscall server");
		else
			REQUIRE(result.output.empty());
	};
	check(nullptr);
	check(nullptr, "info");
	check("", "info");
	check("/dev/full");
	check("console", "stderr=off");
	REQUIRE(rmdir(home) == 0);
}

TEST_CASE("Startup diagnostics honor the first nonempty log level",
	  "[syscall_server][logging]")
{
	env_var_guard level("BPFTIME_LOG_LEVEL");
	auto check = [](const char *spd, const char *fallback, bool silent) {
		CAPTURE(spd, fallback);
		REQUIRE((fallback ? setenv("BPFTIME_LOG_LEVEL", fallback, 1) :
				   unsetenv("BPFTIME_LOG_LEVEL")) == 0);
		auto result = run_allocation_helper("startup-ok", "4", "128",
						    "console", spd);
		REQUIRE(WIFEXITED(result.status));
		REQUIRE(WEXITSTATUS(result.status) == 0);
		if (silent)
			CHECK(result.output.empty());
		else
			CHECK(count_occurrences(result.output,
						"Starting syscall server") ==
			      1);
	};
	check("Off", nullptr, true);
	check(nullptr, "off", true);
	check("warn", "INFO", true);
	check("info", "off", false);
	check("off", "debug", true);
	check("", "stderr=off", true);
	check("invalid", "off", false);
	check("", "", false);
}

TEST_CASE("File logger rotates before syscall startup and exits safely",
	  "[allocation][syscall_server][logging][cleanup]")
{
	namespace fs = std::filesystem;
	char dir[] = "/tmp/bpftime-log-XXXXXX";
	REQUIRE(mkdtemp(dir));
	const auto path = std::string(dir) + "/runtime.log";
	constexpr auto cap = 5 << 20;
	std::string shm;
	for (auto mode : { "perf-mmap", "startup-ok", "startup-ok" }) {
		std::ofstream(path).close();
		fs::resize_file(path, cap);
		auto result = run_allocation_helper(mode, "4", "128", path.c_str(),
						    "debug", false, &shm);
		auto leaked =
			bpftime_rs_shm_remove(shm.c_str());
		std::ifstream log(path);
		std::string text{ std::istreambuf_iterator<char>(log), {} };
		REQUIRE(WIFEXITED(result.status));
		REQUIRE(WEXITSTATUS(result.status) == 0);
		REQUIRE(result.output.empty());
		REQUIRE(text.find("Starting syscall server") != std::string::npos);
		REQUIRE(text.find("bpftime-syscall-server started") != std::string::npos);
		REQUIRE(text.find("[debug]") != std::string::npos);
		REQUIRE_FALSE(leaked);
	}
	REQUIRE(fs::file_size(path + ".1") == cap);
	REQUIRE(fs::file_size(path + ".2") == cap);
	REQUIRE_FALSE(fs::exists(path + ".3"));
	fs::remove_all(dir);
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
	REQUIRE_FALSE(bpftime_rs_shm_remove(shm_name.c_str()));
}

TEST_CASE("Openers preserve unpublished or incompatible shared memory", "[allocation][shm]")
{
	using namespace bpftime;
	test_shm_name name("bpftime-unsized");
	shm_remove cleanup(name);
	int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
	REQUIRE(fd >= 0);
	SECTION("zero length")
	{
	}
	SECTION("creator died before publishing magic")
	{
		REQUIRE(ftruncate(fd, 4096) == 0);
	}
	SECTION("incompatible header")
	{
		REQUIRE(ftruncate(fd, 4096) == 0);
		REQUIRE(pwrite(fd, "legacy", 6, 0) == 6);
	}
	env_var_guard guard("BPFTIME_GLOBAL_SHM_NAME");guard.set(name);
    for(auto mode:{shm_open_type::SHM_OPEN_ONLY,shm_open_type::SHM_CREATE_OR_OPEN}){
        bpftime_destroy_global_shm();
        bpftime_initialize_global_shm(mode);
        REQUIRE_FALSE(bpftime_global_shm_is_initialized());
        REQUIRE(bpftime_rs_shm_exists(name));
    }
    close(fd);
    REQUIRE(bpftime_rs_shm_remove(name));
    bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);
    REQUIRE(bpftime_created());
    bpftime_destroy_global_shm();
    bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_OR_OPEN);
    REQUIRE_FALSE(bpftime_created());
    REQUIRE(bpftime_capacity()>0);
    bpftime_destroy_global_shm();
}

TEST_CASE("Syscall server preserves shared memory it only opened",
	  "[allocation][syscall_server][cleanup]")
{
	const std::string shm_name = "bpftime-shm-allocation-test-startup-ok-" +
				     std::to_string(getpid());
	bpftime_rs_shm_remove(shm_name.c_str());
	env_var_guard guard("BPFTIME_GLOBAL_SHM_NAME");guard.set(shm_name);
    bpftime_destroy_global_shm();
    bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);
    REQUIRE(bpftime_created());
    bpftime_destroy_global_shm();
    std::string helper_shm_name;
	auto result = run_allocation_helper("startup-ok", "4", "128", nullptr,
					    nullptr, false, &helper_shm_name,
					    false);

	REQUIRE(helper_shm_name == shm_name);
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 0);
	REQUIRE(bpftime_rs_shm_remove(shm_name.c_str()));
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
	check_default_output(result, "bpftime-syscall-server started");
	REQUIRE(bpftime_rs_shm_remove(shm_name.c_str()));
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
	check_default_output(result, "bpftime-syscall-server started");
	REQUIRE(bpftime_rs_shm_remove(shm_name.c_str()));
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
	check_default_output(result, "bpftime-syscall-server started");

	const auto after = snapshot_synthetic_dirs();
	for (const auto &name : after)
		REQUIRE(before.count(name) == 1);
}
TEST_CASE("Agent preload preserves host signals and gates IPC", "[agent][ipc]")
{
	test_global_shm session("bpftime-agent-policy");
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

TEST_CASE("Client SHM_OPEN_ONLY and agent preload bypass a dead allocator owner",
	  "[allocation][agent][shm]")
{
	env_var_guard mb_guard("BPFTIME_SHM_MEMORY_MB");
	mb_guard.set("4");
	test_global_shm session("bpftime-find-no-lock-test");
	const auto &shm_name = session.remover.filename;
	const uint64_t expected_epoch =
		bpftime_epoch(true);
	REQUIRE(expected_epoch > 0);
	*bpftime_config() = bpftime_rs_config_defaults(DEFAULT_VM_NAME, "console");

	// A dead allocator owner cannot block client lookup or future setup.
	auto *lock=bpftime_segment_lock();
	pid_t killer = fork();
	REQUIRE(killer >= 0);
	if (!killer) {
		if (!bpftime_shm_lock_try_acquire(lock))
			_exit(99);
		raise(SIGKILL);
	}
	int status = 0;
	REQUIRE(waitpid(killer, &status, 0) == killer);
	REQUIRE(WIFSIGNALED(status));
	capture client(shm_name, BPFTIME_AGENT_LIBRARY);
	if (!client.pid) {
		alarm(5);
		bpftime_destroy_global_shm();bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		if (!bpftime_capacity() ||
		    bpftime_epoch(false) != expected_epoch ||
		    !bpftime_agent_pid(getpid(),true))
			_exit(20);
		bpftime_agent_pid(getpid(),false);
		child_env("HOME", "/proc/bpftime-unwritable-home");
		execl(BPFTIME_SHM_ALLOCATION_TEST_HELPER,
		      BPFTIME_SHM_ALLOCATION_TEST_HELPER, "check-sigusr1",
		      nullptr);
		_exit(127);
	}
	auto result = client.finish();
	REQUIRE(WIFEXITED(result.status));
	REQUIRE(WEXITSTATUS(result.status) == 100);
	REQUIRE(result.output.empty());
	REQUIRE(bpftime_maps_create(7,"post-recovery",{.type=2,.key_size=4,.value_size=8,.max_ents=8})==7);bpftime_close(7);
}

TEST_CASE("SHM exhaustion fails creation with ENOMEM and attached peers "
	  "keep working",
	  "[allocation][shm]")
{
	const std::string shm_name =
		"bpftime-shm-exhaustion-test-" + std::to_string(getpid());
	bpftime_rs_shm_remove(shm_name.c_str());
	env_var_guard mb_guard("BPFTIME_SHM_MEMORY_MB");
	env_var_guard fd_guard("BPFTIME_MAX_FD_COUNT");
	REQUIRE(setenv("BPFTIME_SHM_MEMORY_MB", "4", 1) == 0);
	REQUIRE(setenv("BPFTIME_MAX_FD_COUNT", "128", 1) == 0);

	test_global_shm fixture("bpftime-shm-exhaustion-test");
	const int good_fd = 5;
	REQUIRE(bpftime_maps_create(good_fd, "exhaustion_good",
				bpf_map_attr{
					.type = static_cast<int>(
						bpf_map_type::BPF_MAP_TYPE_ARRAY),
					.key_size = 4,
					.value_size = 4,
					.max_ents = 10 }) == good_fd);
	uint32_t key = 0;
	uint32_t value = 42;
	REQUIRE(bpftime_map_update_elem_with_origin(good_fd, &key, &value, 0, true) == 0);

	// 4096 entries x 4096 bytes = 16 MiB in a 4 MiB segment: the segment
	// allocation fails. It must surface as -ENOMEM (never an escaping
	// bad_alloc), and the failed fd must not keep a handler slot.
	const int big_fd = 6;
	REQUIRE(bpftime_maps_create(big_fd, "exhaustion_big",
				bpf_map_attr{
					.type = static_cast<int>(
						bpf_map_type::BPF_MAP_TYPE_ARRAY),
					.key_size = 4,
					.value_size = 4096,
					.max_ents = 4096 }) == -ENOMEM);
	REQUIRE_FALSE(bpftime_is_map_fd(big_fd));
	REQUIRE_FALSE(bpftime_is_map_fd(big_fd));

	// A construction-time allocation failure targeting an already-allocated
	// fd must return -ENOMEM without clearing or disturbing the existing
	// handler at good_fd.
	std::vector<ebpf_inst> huge_insns(600000);
	REQUIRE(bpftime_progs_create(good_fd, huge_insns.data(), huge_insns.size(),
				 "exhaustion_prog", 0) == -ENOMEM);
	REQUIRE(bpftime_is_map_fd(good_fd));
	REQUIRE(bpftime_is_map_fd(good_fd));

	const void *got = bpftime_map_lookup_elem_with_origin(good_fd, &key, true);
	REQUIRE(got != nullptr);
	REQUIRE(*static_cast<const uint32_t *>(got) == 42);

	// A second process attached to the same segment still reads the
	// existing map: exhaustion must not grow or remap the segment
	// underneath attached peers.
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		alarm(10);
		bpftime_destroy_global_shm();bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		uint32_t child_key = 0;
		const void *child_got =
			bpftime_map_lookup_elem_with_origin(good_fd, &child_key, true);
		_exit(child_got != nullptr &&
			      *static_cast<const uint32_t *>(child_got) == 42
			      ? 0
			      : 20);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);

	bpftime_rs_shm_remove(shm_name.c_str());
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
		bpftime_rs_shm_remove(shm.c_str());
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm.c_str(), 1) == 0);
		parent_shm_guard guard;
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			shm_open_type::SHM_REMOVE_AND_CREATE);
		guard.initialized = true;
		REQUIRE(bpftime_rs_pid_update(bpftime_pid_slots(true),1024,getpid(),true));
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
		bpftime_rs_shm_remove(shm.c_str());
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
		bpftime_rs_shm_remove(shm.c_str());

		pid_t srv_a = spawn(ra, xa);
		REQUIRE(wait_for_file(ra));
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm.c_str(), 1) == 0);
		parent_shm_guard guard;
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			shm_open_type::SHM_OPEN_ONLY);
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
			shm_open_type::SHM_OPEN_ONLY);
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
		bpftime_rs_shm_remove(shm.c_str());
	}
}
#endif
