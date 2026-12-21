// Tests for the bpftime CLI tool.
//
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
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <signal.h>
#include <sys/prctl.h>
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

// Fork argv/envp into a new process group, redirecting both streams to log.
// Drop to an unprivileged UID when requested so the static-loader path runs
// without root regardless of the invoking user. Returns the child PID.
pid_t spawn_captured(const std::vector<std::string> &args,
		     const std::vector<std::string> &env, const fs::path &log,
		     bool drop_privileges)
{
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		setpgid(0, 0);
		int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0 ||
		    dup2(fd, STDERR_FILENO) < 0)
			_exit(125);
		close(fd);
		if (drop_privileges && geteuid() == 0 &&
		    (setgroups(0, nullptr) != 0 || setgid(1001) != 0 ||
		     setuid(1001) != 0))
			_exit(125);
		std::vector<char *> argv, envp;
		for (const auto &a : args)
			argv.push_back(const_cast<char *>(a.c_str()));
		argv.push_back(nullptr);
		for (const auto &e : env)
			envp.push_back(const_cast<char *>(e.c_str()));
		envp.push_back(nullptr);
		execve(argv[0], argv.data(), envp.data());
		_exit(errno == ENOENT ? 127 : 126);
	}
	return pid;
}

// Poll waitpid(WNOHANG) until the child exits or the timeout elapses.
bool wait_within(pid_t pid, int &status, std::chrono::seconds timeout)
{
	const auto deadline = std::chrono::steady_clock::now() + timeout;
	for (;;) {
		pid_t done = waitpid(pid, &status, WNOHANG);
		if (done == pid)
			return true;
		if (done < 0 && errno != EINTR)
			return false;
		if (std::chrono::steady_clock::now() > deadline)
			return false;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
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
	pid_t pid = spawn_captured(args, env, log, false);

	terminated_child run;
	if (!wait_for_marker(log, marker, std::chrono::seconds(kReadyTimeoutSeconds))) {
		reason = "marker never appeared";
		kill(-pid, SIGKILL);
		waitpid(pid, &run.wait_status, 0);
		run.output = read_file(log);
		return run;
	}
	kill(pid, SIGTERM);

	run.exited = wait_within(pid, run.wait_status,
				 std::chrono::seconds(kExitTimeoutSeconds));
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
std::vector<std::string> base_env(const std::string &shm, bool console_log)
{
	std::vector<std::string> env;
	for (char **e = environ; *e; ++e) {
		std::string s(*e);
		if (s.rfind("LD_PRELOAD=", 0) == 0 ||
		    s.rfind("BPFTIME_GO_SECCOMP=", 0) == 0 ||
		    s.rfind("BPFTIME_GLOBAL_SHM_NAME=", 0) == 0 ||
		    s.rfind("BPFTIME_SHM_MEMORY_MB=", 0) == 0 ||
		    s.rfind("BPFTIME_LOG_OUTPUT=", 0) == 0)
			continue;
		env.push_back(std::move(s));
	}
	env.push_back("BPFTIME_GLOBAL_SHM_NAME=" + shm);
	env.push_back("BPFTIME_SHM_MEMORY_MB=8");
	if (console_log)
		env.push_back("BPFTIME_LOG_OUTPUT=console");
	return env;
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
	auto env = base_env(shm, true);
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

TEST_CASE("load forwards runtime options into child env", "[cli][env]")
{
	const std::string name = unique_name("cli-env");
	const fs::path log = fs::temp_directory_path() / name;
	// base_env() seeds BPFTIME_SHM_MEMORY_MB=8; the flag overrides it.
	auto env = base_env(name, true);
	const auto dir = fs::path(BPFTIME_SYSCALL_SERVER_LIBRARY).parent_path();
	const pid_t pid = spawn_captured(
		{ BPFTIME_CLI_BINARY, "-i", dir.string(), "load", "--no-jit",
		  "--memory-size", "64", "/usr/bin/env" },
		env, log, false);
	int status = 0;
	REQUIRE(wait_within(pid, status, std::chrono::seconds(30)));
	const std::string output = read_file(log);
	remove_shm(name); std::error_code ec;
	fs::remove(log, ec);
	REQUIRE((WIFEXITED(status) && WEXITSTATUS(status) == 0));
	CHECK(output.find("BPFTIME_DISABLE_JIT=true") != std::string::npos);
	CHECK(output.find("BPFTIME_SHM_MEMORY_MB=64") != std::string::npos);
}

// Library discovery after a privilege drop that leaves an ancestor of the CLI
// untraversable, so std::filesystem::exists reports EACCES. Automatic
// discovery must skip those candidates and run the command; an inaccessible
// explicit -i location must take the normal "Library not found" exit.

TEST_CASE("library discovery tolerates an inaccessible ancestor",
	  "[cli][library-discovery]")
{
	// true: a valid -i; false: -i inside the inaccessible directory.
	const bool valid_install = GENERATE(true, false);
	const std::string name = "bpftime-library-discovery-" +
				 std::to_string(getpid()) +
				 (valid_install ? "-valid" : "-hidden");
	const fs::path root = fs::temp_directory_path() / name;
	const fs::path hidden = root / "private";
	// Discovery walks up to six ancestors of the executable, so two levels
	// below `hidden` reach it.
	const fs::path leaf = hidden / "installed" / "installed";
	fs::create_directories(leaf);
	fs::permissions(hidden, fs::perms::owner_all, fs::perm_options::replace);
	fs::copy_file(BPFTIME_CLI_BINARY, leaf / "bpftime");
	const fs::path install =
		valid_install ?
			fs::path(BPFTIME_SYSCALL_SERVER_LIBRARY).parent_path() :
			hidden;
	const fs::path log = root / "run.log";
	// Root traverses any directory, so it drops to the build tree's owner,
	// or to nobody when root owns the tree.
	struct stat lib {};
	uid_t uid = 65534;
	gid_t gid = 65534;
	if (stat(BPFTIME_SYSCALL_SERVER_LIBRARY, &lib) == 0 && lib.st_uid != 0) {
		uid = lib.st_uid;
		gid = lib.st_gid;
	}

	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0 ||
		    dup2(fd, STDERR_FILENO) < 0 || chdir(leaf.c_str()) != 0)
			_exit(125);
		// Another user removes its own search permission instead.
		if (geteuid() == 0) {
			if (setgroups(0, nullptr) != 0 || setgid(gid) != 0 ||
			    setuid(uid) != 0)
				_exit(125);
		} else if (chmod(hidden.c_str(), 0) != 0) {
			_exit(125);
		}
		unsetenv("LD_PRELOAD");
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		setenv("BPFTIME_SHM_MEMORY_MB", "8", 1);
		setenv("BPFTIME_LOG_OUTPUT", "console", 1);
		// Relative to the cwd: an absolute path would traverse `hidden`.
		execl("./bpftime", "./bpftime", "-i", install.c_str(), "load",
		      "/bin/sh", "-c", "printf LIBRARY_DISCOVERY_PASS; exit 37",
		      (char *)nullptr);
		_exit(127);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	chmod(hidden.c_str(), 0700);
	std::ifstream in(log);
	const std::string output((std::istreambuf_iterator<char>(in)),
				 std::istreambuf_iterator<char>());
	std::error_code ec;
	fs::remove_all(root, ec);
	fs::remove(fs::path("/dev/shm") / name, ec);

	INFO("wait status " << status << "\n" << output);
	REQUIRE(WIFEXITED(status));
	if (valid_install) {
		CHECK(WEXITSTATUS(status) == 37);
		CHECK(output.find("LIBRARY_DISCOVERY_PASS") !=
		      std::string::npos);
	} else {
		CHECK(WEXITSTATUS(status) == 1);
		CHECK(output.find("Library not found") != std::string::npos);
	}
}

#if defined(BPFTIME_ENABLE_FRIDA) && defined(BPFTIME_AGENT_LIBRARY)
TEST_CASE("attach runs the agent entry in a running child", "[cli][attach]")
{
	const fs::path log = fs::temp_directory_path() /
			     (unique_name("bpftime-cli-attach") + ".log");
	const std::string shm = unique_name("bpftime-cli-attach");
	const auto collector = log.string() + ".collector";
	auto env = base_env(shm, true);
	env.push_back("LD_PRELOAD=" BPFTIME_SYSCALL_SERVER_LIBRARY);
	auto server = spawn_captured(
		{ "/bin/sh", "-c",
		  "exec 3</dev/null; unset LD_PRELOAD; sleep 10" },
		env, collector, false);
	REQUIRE(wait_for_marker(collector, "bpftime-syscall-server started",
				std::chrono::seconds(5)));
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		setpgid(0, 0);
		int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0 || dup2(fd, 1) < 0 || dup2(fd, 2) < 0)
			_exit(125);
		unsetenv("LD_PRELOAD");
		setenv("BPFTIME_LOG_OUTPUT", "console", 1);
		setenv("BPFTIME_GLOBAL_SHM_NAME", shm.c_str(), 1);
		// The target is a child of the attaching CLI, which ptrace_scope 1
		// allows without CAP_SYS_PTRACE.
		execl("/bin/sh", "/bin/sh", "-c",
		      "sleep 3 & exec \"$0\" -i \"$1\" attach \"$!\"",
		      BPFTIME_CLI_BINARY,
		      fs::path(BPFTIME_AGENT_LIBRARY).parent_path().c_str(),
		      (char *)nullptr);
		_exit(127);
	}
	// Only the collector can report the target's successful entry.
	const bool ran = wait_for_marker(collector, "Attach successfully",
					 std::chrono::seconds(5));
	kill(-server, SIGKILL);
	waitpid(server, nullptr, 0);
	fs::remove(collector);
	int status = -1;
	pid_t done = 0;
	for (int i = 0; done == 0 && i < kExitTimeoutSeconds * 50; i++) {
		done = waitpid(pid, &status, WNOHANG);
		if (done == 0)
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
	kill(-pid, SIGKILL); // a stalled CLI and the target
	if (done != pid)
		waitpid(pid, &status, 0);
	const std::string output = read_file(log);
	remove_shm(shm);
	std::error_code ec;
	fs::remove(log, ec);
	INFO("wait status " << status << "\n" << output);
	REQUIRE(done == pid);
	REQUIRE((WIFEXITED(status) && WEXITSTATUS(status) == 0));
	CHECK(output.find("Successfully injected") != std::string::npos);
	CHECK(ran);
}

// #860: attach picks a sleeping worker instead of deadlocking on malloc().
TEST_CASE("attach completes while main thread churns malloc", "[cli][attach]")
{
	const auto root = fs::temp_directory_path() / unique_name("attach-860");
	fs::create_directories(root);
	fs::copy_file(BPFTIME_CLI_BINARY, root / "bpftime");
	std::ofstream(root / "libbpftime-agent.so").close();
	pid_t target = -1, cli = -1;
	REQUIRE((target = fork()) >= 0);
	if (target == 0) {
		prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
		std::thread([] { sleep(30); }).detach();
		for (;;) {
			void *volatile p = std::malloc(64);
			std::free(p);
		}
	}
	std::this_thread::sleep_for(std::chrono::milliseconds(200));
	REQUIRE((cli = fork()) >= 0);
	if (cli == 0) {
		alarm(kExitTimeoutSeconds);
		execl((root / "bpftime").c_str(), "bpftime", "-i", root.c_str(),
		      "attach", std::to_string(target).c_str(), (char *)nullptr);
		_exit(127);
	}
	int st = 0;
	REQUIRE(waitpid(cli, &st, 0) == cli);
	bool alive = kill(target, SIGKILL) == 0;
	waitpid(target, nullptr, 0);
	std::error_code ec;
	fs::remove_all(root, ec);
	CHECK(WIFEXITED(st));
	CHECK(alive);
}

#endif

#if defined(BPFTIME_STATIC_LOADER_CLIENT) && defined(BPFTIME_STATIC_LOADER_FAULT)
TEST_CASE("static loader launch and fault recovery", "[cli][static-loader]")
{
	const fs::path root =
		fs::temp_directory_path() / unique_name("bpftime-static-loader");
	const fs::path malformed = root / "malformed", special = root / "special";
	fs::path installed = root;
	for (int i = 0; i < 7; ++i)
		installed /= "installed";
	fs::create_directories(malformed);
	fs::create_directories(special);
	fs::create_directories(installed);
	{ std::ofstream(malformed / "libbpftime-syscall-server.so") << "invalid ELF\n"; }
	REQUIRE(mkfifo((special / "libbpftime-syscall-server.so").c_str(), 0644) == 0);
	const fs::path launcher = installed / "bpftime";
	fs::copy_file(BPFTIME_CLI_BINARY, launcher);
	chmod(root.c_str(), 0755);
	for (auto &e : fs::recursive_directory_iterator(root))
		if (e.is_directory() || e.path() == launcher)
			chmod(e.path().c_str(), 0755);
		else
			chmod(e.path().c_str(), 0644);
	const fs::path srv = fs::path(BPFTIME_SYSCALL_SERVER_LIBRARY).parent_path();
	const fs::path fault = fs::path(BPFTIME_STATIC_LOADER_FAULT).parent_path();
	struct spec {
		const char *name;
		fs::path install;
		std::vector<std::string> cmd;
		int code;
		const char *marker, *diag;
		bool console, sigint;
	};
	const std::vector<spec> cases = {
		{ "static-bpf", srv, { BPFTIME_STATIC_LOADER_CLIENT, "map" }, 37, "STATIC_CLIENT_PASS", nullptr, true, false },
		{ "entry-fault", fault, { BPFTIME_STATIC_LOADER_CLIENT, "plain" }, 37, "STATIC_CLIENT_PASS", "static loader entry did not return normally", true, false },
		{ "malformed-library", malformed, { BPFTIME_STATIC_LOADER_CLIENT, "plain" }, 37, "STATIC_CLIENT_PASS", "using ordinary startup", true, false },
		{ "special-library", special, { BPFTIME_STATIC_LOADER_CLIENT, "plain" }, 37, "STATIC_CLIENT_PASS", "using ordinary startup", true, false },
		{ "default-silence", srv, { BPFTIME_STATIC_LOADER_CLIENT, "plain" }, 37, "STATIC_CLIENT_PASS", nullptr, false, false },
		{ "target-signal", srv, { BPFTIME_STATIC_LOADER_CLIENT, "term" }, 143, "STATIC_CLIENT_PASS", nullptr, true, false },
		{ "forward-interrupt", srv, { BPFTIME_STATIC_LOADER_CLIENT, "wait" }, 130, "STATIC_CLIENT_PASS", nullptr, true, true },
		{ "dynamic", srv, { "/bin/sh", "-c", "printf DYNAMIC_CLIENT_PASS; exit 37" }, 37, "DYNAMIC_CLIENT_PASS", nullptr, true, false },
	};
	for (const auto &c : cases) {
		const std::string shm = unique_name(c.name);
		const fs::path log = root / (std::string(c.name) + ".log");
		auto env = base_env(shm, c.console);
		std::vector<std::string> args = { launcher.string(), "-i", c.install.string(), "load" };
		args.insert(args.end(), c.cmd.begin(), c.cmd.end());
		const pid_t pid = spawn_captured(args, env, log, true);
		if (c.sigint && wait_for_marker(log, c.marker, std::chrono::seconds(10)))
			kill(pid, SIGINT);
		int status = 0;
		const bool exited = wait_within(pid, status, std::chrono::seconds(30));
		kill(-pid, SIGKILL);
		if (!exited)
			waitpid(pid, &status, 0);
		const std::string output = read_file(log);
		remove_shm(shm);
		INFO("case=" << c.name << "\n" << output);
		REQUIRE(exited);
		REQUIRE(WIFEXITED(status));
		CHECK(WEXITSTATUS(status) == c.code);
		CHECK(output.find(c.marker) != std::string::npos);
		if (c.diag) CHECK(output.find(c.diag) != std::string::npos);
		if (!c.console) CHECK(output == std::string(c.marker) + "\n");
	}
	std::error_code ec;
	fs::remove_all(root, ec);
}
#endif
