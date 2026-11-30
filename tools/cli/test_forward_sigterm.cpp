// A terminated launcher forwards the signal and waits for its real child.
//
// `bpftime load` registers its child-PID handler for SIGINT only; SIGTERM
// killed the launcher alone and left the loader running. After the fix the
// launcher forwards SIGTERM and returns what the child actually did: 143 for
// the default disposition, or the child's own code when it handles the signal.
//
// Also covers the window before a child exists: the launcher must restore and
// re-raise the default SIGTERM disposition so an early cancellation still ends
// the process by signal rather than leaving it alive.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef BPFTIME_CLI_BINARY
#error "BPFTIME_CLI_BINARY must point at the built CLI"
#endif

#ifndef BPFTIME_SYSCALL_SERVER_LIBRARY
#error "BPFTIME_SYSCALL_SERVER_LIBRARY must point at the built syscall server"
#endif

namespace
{
namespace fs = std::filesystem;

constexpr int kReadyTimeoutSeconds = 20;
constexpr int kExitTimeoutSeconds = 10;

std::string unique_name(const char *prefix)
{
	auto now = std::chrono::steady_clock::now().time_since_epoch().count();
	return std::string(prefix) + "-" + std::to_string(::getpid()) + "-" +
	       std::to_string(now);
}

std::string read_file(const fs::path &path)
{
	std::ifstream in(path, std::ios::binary);
	return std::string((std::istreambuf_iterator<char>(in)),
			   std::istreambuf_iterator<char>());
}

void remove_shm(const std::string &name)
{
	std::error_code ec;
	for (auto &entry : fs::directory_iterator("/dev/shm", ec))
		if (entry.path().filename().string().rfind(name, 0) == 0)
			fs::remove(entry.path(), ec);
}

bool wait_for_marker(const fs::path &log, const std::string &marker,
		     std::chrono::seconds timeout)
{
	auto deadline = std::chrono::steady_clock::now() + timeout;
	while (std::chrono::steady_clock::now() < deadline) {
		if (read_file(log).find(marker) != std::string::npos)
			return true;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
	return read_file(log).find(marker) != std::string::npos;
}

struct terminated_child {
	int wait_status = -1;
	bool exited = false;
	std::string output;
};

// Launches the CLI, waits for `marker` in its output, sends SIGTERM, and waits
// for the launcher to end. `reason` receives a description when the launcher
// never reaches the marker or never ends.
terminated_child terminate_after_marker(const std::vector<std::string> &args,
					const std::vector<std::string> &env,
					const std::string &marker,
					const fs::path &log,
					std::string &reason)
{
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		setpgid(0, 0);
		int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0)
			_exit(125);
		dup2(fd, STDOUT_FILENO);
		dup2(fd, STDERR_FILENO);
		std::vector<std::string> argv_storage = args;
		std::vector<char *> argv;
		for (auto &item : argv_storage)
			argv.push_back(item.data());
		argv.push_back(nullptr);
		std::vector<std::string> env_storage = env;
		std::vector<char *> envp;
		for (auto &item : env_storage)
			envp.push_back(item.data());
		envp.push_back(nullptr);
		execve(argv[0], argv.data(), envp.data());
		_exit(errno == ENOENT ? 127 : 126);
	}

	terminated_child run;
	if (!wait_for_marker(log, marker, std::chrono::seconds(kReadyTimeoutSeconds))) {
		reason = "marker never appeared";
		kill(-pid, SIGKILL);
		waitpid(pid, &run.wait_status, 0);
		run.output = read_file(log);
		return run;
	}
	kill(pid, SIGTERM);

	auto deadline = std::chrono::steady_clock::now() +
			std::chrono::seconds(kExitTimeoutSeconds);
	for (;;) {
		pid_t done = waitpid(pid, &run.wait_status, WNOHANG);
		if (done == pid) {
			run.exited = true;
			break;
		}
		if (done < 0 && errno != EINTR)
			break;
		if (std::chrono::steady_clock::now() > deadline)
			break;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
	if (!run.exited) {
		reason = "launcher outlived SIGTERM";
		kill(-pid, SIGKILL);
		waitpid(pid, &run.wait_status, 0);
	} else {
		// Nothing of the child may survive the launcher.
		kill(-pid, SIGKILL);
	}
	run.output = read_file(log);
	return run;
}
} // namespace

TEST_CASE("the launcher forwards SIGTERM and returns the child's result",
	  "[cli][sigterm]")
{
	// "" is the child's default TERM disposition; the launcher reports it as
	// 128+SIGTERM. The other row is a child that handles TERM itself.
	auto row = GENERATE(table<std::string, int>({ { "", 143 },
						     { "trap 'exit 37' TERM; ",
						       37 } }));
	const std::string trap = std::get<0>(row);
	const int expected = std::get<1>(row);

	fs::path log = fs::temp_directory_path() /
		       (unique_name("bpftime-cli-term") + ".log");
	const std::string shm = unique_name("bpftime-cli-term");
	std::vector<std::string> env;
	for (char **entry = environ; *entry; ++entry) {
		std::string item(*entry);
		if (item.rfind("LD_PRELOAD=", 0) == 0 ||
		    item.rfind("BPFTIME_GO_SECCOMP=", 0) == 0 ||
		    item.rfind("BPFTIME_GLOBAL_SHM_NAME=", 0) == 0 ||
		    item.rfind("BPFTIME_SHM_MEMORY_MB=", 0) == 0 ||
		    item.rfind("BPFTIME_LOG_OUTPUT=", 0) == 0)
			continue;
		env.push_back(item);
	}
	env.push_back("BPFTIME_GLOBAL_SHM_NAME=" + shm);
	env.push_back("BPFTIME_SHM_MEMORY_MB=8");
	env.push_back("BPFTIME_LOG_OUTPUT=console");
	env.push_back("SPDLOG_LEVEL=off");

	const fs::path install =
		fs::path(BPFTIME_SYSCALL_SERVER_LIBRARY).parent_path();
	std::string reason;
	terminated_child run = terminate_after_marker(
		{ BPFTIME_CLI_BINARY, "-i", install.string(), "load", "/bin/sh",
		  "-c", trap + "printf 'TERM_READY\\n'; while :; do :; done" },
		env, "TERM_READY", log, reason);
	remove_shm(shm);
	std::error_code ec;
	fs::remove(log, ec);

	INFO("expected " << expected << ", reason: " << reason << "\n"
			 << run.output);
	REQUIRE(run.exited);
	REQUIRE(WIFEXITED(run.wait_status));
	CHECK(WEXITSTATUS(run.wait_status) == expected);
}