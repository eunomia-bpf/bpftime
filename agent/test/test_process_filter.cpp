#include <catch2/catch_test_macros.hpp>
#include <string>
#if defined(__linux__)
#include "shm_allocation_test_paths.hpp"
#include "unit-test/common_def.hpp"
#include <cerrno>
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

TEST_CASE("filtered process skips agent init under real LD_PRELOAD",
	  "[agent][process_filter]")
{
	test_global_shm session("bpftime-process-filter-test");
	auto drain = [] {
		LogRecord records[64];
		return bpftime_shm_log_ring_drain(records, std::size(records));
	};
	drain(); // Only count records from the child.
	auto run_shell = [&](const char *var, const char *val,
			     const std::string &log) {
		int pipefd[2];
		REQUIRE(pipe(pipefd) == 0);
		pid_t pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			close(pipefd[0]);
			dup2(pipefd[1], STDOUT_FILENO);
			dup2(pipefd[1], STDERR_FILENO);
			close(pipefd[1]);
			setenv("HOME", "/proc/bpftime-unwritable-home", 1);
			setenv("BPFTIME_LOG_OUTPUT", log.c_str(), 1);
			setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
			unsetenv("BPFTIME_AGENT_DENY_PROCESS");
			unsetenv("BPFTIME_AGENT_ALLOW_PROCESS");
			if (var)
				setenv(var, val, 1);
			execl("/bin/sh", "/bin/sh", "-c",
			      "echo process-filter-e2e-ok", nullptr);
			_exit(127);
		}
		close(pipefd[1]);
		std::string output;
		char buf[4096];
		for (;;) {
			ssize_t n = read(pipefd[0], buf, sizeof(buf));
			if (n > 0)
				output.append(buf, n);
			else if (n < 0 && errno == EINTR)
				continue;
			else
				break;
		}
		close(pipefd[0]);
		int status = 0;
		waitpid(pid, &status, 0);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
		REQUIRE(output == "process-filter-e2e-ok\n");
		REQUIRE(access(log.c_str(), F_OK) != 0);
		return drain() > 0;
	};
	const std::string base =
		"/tmp/bpftime-process-filter-" + std::to_string(getpid());
	REQUIRE(run_shell(nullptr, nullptr, base + "-control.log"));
	REQUIRE_FALSE(run_shell("BPFTIME_AGENT_DENY_PROCESS", "sh",
				base + "-deny.log"));
	REQUIRE_FALSE(run_shell("BPFTIME_AGENT_ALLOW_PROCESS",
				"definitely-not-a-shell", base + "-allow.log"));
}

TEST_CASE("syscall trace setup keeps the original hook when admission skips",
	  "[agent][process_filter]")
{
	using hooker_fn =
		int64_t (*)(int64_t, int64_t, int64_t, int64_t, int64_t,
			    int64_t, int64_t, int64_t, int64_t, int64_t);
	env_var_guard deny("BPFTIME_AGENT_DENY_PROCESS"),
		allow("BPFTIME_AGENT_ALLOW_PROCESS");
	deny.set(program_invocation_short_name);
	unsetenv(allow.name);
	void *handle = dlopen(BPFTIME_AGENT_LIBRARY, RTLD_NOW | RTLD_LOCAL);
	REQUIRE(handle != nullptr);
	auto setup = reinterpret_cast<void (*)(hooker_fn *)>(
		dlsym(handle, "_bpftime__setup_syscall_trace_callback"));
	REQUIRE(setup != nullptr);
	hooker_fn original = [](int64_t, auto...) -> int64_t { return 0; };
	hooker_fn hooker = original;
	setup(&hooker);
	REQUIRE(hooker == original);
	dlclose(handle);
}
#endif
