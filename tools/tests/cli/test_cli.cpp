#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <chrono>
#include <cstdlib>
#include <cstring>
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

namespace
{
namespace fs = std::filesystem;
using namespace std::chrono;
using std::string;

constexpr auto cli = BPFTIME_CLI_BINARY;
const auto srv = fs::path(BPFTIME_SYSCALL_SERVER_LIBRARY).parent_path();

string unique(const char *prefix)
{
	return prefix + std::to_string(getpid()) + "-" +
	       std::to_string(steady_clock::now().time_since_epoch().count());
}

string read_file(const fs::path &path)
{
	std::ifstream in(path);
	return { std::istreambuf_iterator<char>(in), {} };
}

struct Run {
	string name;
	fs::path log = fs::temp_directory_path() / name;

	~Run()
	{
		std::error_code ec;
		fs::remove(log, ec);
		for (auto &e : fs::directory_iterator("/dev/shm", ec))
			if (e.path().filename().string().starts_with(name))
				fs::remove(e.path(), ec);
	}
};

bool within(seconds timeout, auto done)
{
	auto deadline = steady_clock::now() + timeout;
	while (steady_clock::now() < deadline) {
		if (done())
			return true;
		std::this_thread::sleep_for(20ms);
	}
	return done();
}

pid_t spawn(const std::vector<string> &args, const Run &run,
		     auto setup)
{
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		setpgid(0, 0);
		int fd = open(run.log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0 ||
		    dup2(fd, STDERR_FILENO) < 0)
			_exit(125);
		close(fd);
		unsetenv("LD_PRELOAD");
		unsetenv("BPFTIME_GO_SECCOMP");
		setenv("BPFTIME_GLOBAL_SHM_NAME", run.name.c_str(), 1);
		setenv("BPFTIME_SHM_MEMORY_MB", "8", 1);
		setenv("BPFTIME_LOG_OUTPUT", "console", 1);
		setup();
		std::vector<char *> argv;
		for (const auto &a : args)
			argv.push_back(const_cast<char *>(a.c_str()));
		argv.push_back(nullptr);
		execv(argv[0], argv.data());
		_exit(errno == ENOENT ? 127 : 126);
	}
	return pid;
}

bool marked(const Run &run, const char *marker, seconds timeout)
{
	return within(timeout, [&] { return read_file(run.log).find(marker) != string::npos; });
}

int finish(pid_t pid, const Run &run, seconds timeout = 30s)
{
	int status = 0;
	bool done = within(timeout, [&] { return waitpid(pid, &status, WNOHANG) == pid; });
	if (!done) {
		kill(-pid, SIGKILL);
		waitpid(pid, nullptr, 0);
	}
	INFO(read_file(run.log));
	REQUIRE(done);
	REQUIRE(WIFEXITED(status));
	return WEXITSTATUS(status);
}

} // namespace

TEST_CASE("the launcher forwards SIGTERM and returns the child's result",
	  "[cli][sigterm]")
{
	const bool handles_term = GENERATE(false, true);
	const string trap = handles_term ? "trap 'exit 37' TERM; " : "";
	const Run run{ unique("bpftime-cli-term") };
	const auto pid = spawn(
		{ cli, "-i", srv, "load", "/bin/sh",
		  "-c", trap + "printf 'TERM_READY\\n'; while :; do :; done" },
		run, [] { setenv("SPDLOG_LEVEL", "off", 1); });
	const bool ready = marked(run, "TERM_READY", 20s);
	if (ready)
		kill(pid, SIGTERM);
	const int code = finish(pid, run, ready ? 10s : 0s);
	REQUIRE(ready);
	CHECK(code == (handles_term ? 37 : 128 + SIGTERM));
}

TEST_CASE("load silences launcher and server despite an inherited log level",
	  "[cli][logging]")
{
	const Run run{ unique("cli-log") };
	const auto pid = spawn(
		{ cli, "-i", srv, "load", "--spdlog-level", "off", "/bin/true" },
		run, [] {
			unsetenv("SPDLOG_LEVEL");
			setenv("BPFTIME_LOG_LEVEL", "debug", 1);
		});
	REQUIRE(finish(pid, run) == 0);
	CHECK(read_file(run.log).empty());
}

TEST_CASE("load forwards runtime options into child env", "[cli][env]")
{
	const Run run{ unique("cli-env") };
	const auto pid = spawn(
		{ cli, "-i", srv, "load", "--no-jit",
		  "--memory-size", "64", "/usr/bin/env" },
		run, [] {});
	const int code = finish(pid, run);
	REQUIRE(code == 0);
	const auto output = read_file(run.log);
	CHECK(output.find("BPFTIME_DISABLE_JIT=true") != string::npos);
	CHECK(output.find("BPFTIME_SHM_MEMORY_MB=64") != string::npos);
}

TEST_CASE("library discovery tolerates an inaccessible ancestor",
	  "[cli][library-discovery]")
{
	const bool valid = GENERATE(true, false);
	const auto name = unique("cli-discovery");
	const auto root = fs::temp_directory_path() / name;
	const auto hidden = root / "private";
	const auto leaf = hidden / "cli" / "bin";
	fs::create_directories(leaf);
	REQUIRE(chmod(hidden.c_str(), 0700) == 0);
	fs::copy_file(cli, leaf / "bpftime");
	const auto install = valid ? srv : hidden;
	const Run run{ name, root / "run.log" };
	// Enter before dropping search permission.
	const auto pid = spawn(
		{ "./bpftime", "-i", install, "load", "/bin/sh", "-c",
		  "printf LIBRARY_DISCOVERY_PASS; exit 37" },
		run, [&] {
			if (chdir(leaf.c_str()))
				_exit(125);
			if (geteuid()) {
				if (chmod(hidden.c_str(), 0))
					_exit(125);
				return;
			}
			struct stat lib {};
			stat(BPFTIME_SYSCALL_SERVER_LIBRARY, &lib);
			if (setgroups(0, nullptr) ||
			    setgid(lib.st_uid ? lib.st_gid : 65534) ||
			    setuid(lib.st_uid ? lib.st_uid : 65534))
				_exit(125);
		});
	const int code = finish(pid, run);
	chmod(hidden.c_str(), 0700);
	const auto output = read_file(run.log);
	fs::remove_all(root);
	CHECK(code == (valid ? 37 : 1));
	const auto expected = valid ? "LIBRARY_DISCOVERY_PASS" : "Library not found";
	CHECK(output.find(expected) != string::npos);
}

#if defined(BPFTIME_ENABLE_FRIDA) && defined(BPFTIME_AGENT_LIBRARY)
TEST_CASE("attach runs the agent entry in a running child", "[cli][attach]")
{
	const Run run{ unique("bpftime-cli-attach") };
	const auto log = run.log.string() + ".out";
	// Start the collector first so it can drain until both writers close.
	auto server = spawn(
		{ "/bin/bash", "-c",
		  "set -o pipefail; exec 3</dev/null; unset LD_PRELOAD; "
		  "(sleep 3 & exec \"$0\" -i \"$1\" attach \"$!\") 2>&1 | cat > \"$2\"",
		  cli,
		  fs::path(BPFTIME_AGENT_LIBRARY).parent_path(),
		  log },
		run, [] { setenv("LD_PRELOAD", BPFTIME_SYSCALL_SERVER_LIBRARY, 1); });
	const bool ran = marked(run, "Attach successfully", 5s);
	const int code = finish(server, run, ran ? 10s : 0s);
	const auto output = read_file(log);
	fs::remove(log);
	CHECK(read_file(run.log).find("bpftime-syscall-server started") != string::npos);
	CHECK(code == 0);
	CHECK(output.find("Successfully injected") != string::npos);
	CHECK(ran);
}

// #860: attach picks a sleeping worker instead of deadlocking on malloc().
TEST_CASE("attach completes while main thread churns malloc", "[cli][attach]")
{
	const auto name = unique("attach-860");
	const auto root = fs::temp_directory_path() / name;
	const Run run{ name, root / "log" };
	fs::create_directories(root);
	fs::copy_file(cli, root / "bpftime");
	std::ofstream(root / "libbpftime-agent.so").close();
	const auto target = fork();
	REQUIRE(target >= 0);
	if (target == 0) {
		prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
		std::thread([] { sleep(30); }).detach();
		for (;;) {
			void *volatile p = std::malloc(64);
			std::free(p);
		}
	}
	std::this_thread::sleep_for(200ms);
	const auto launcher = spawn({ root / "bpftime", "-i", root, "attach",
				      std::to_string(target) }, run, [] { alarm(10); });
	int st = 0;
	REQUIRE(waitpid(launcher, &st, 0) == launcher);
	bool alive = kill(target, SIGKILL) == 0;
	waitpid(target, nullptr, 0);
	fs::remove_all(root);
	CHECK(WIFEXITED(st));
	CHECK(alive);
}

#endif

#if defined(BPFTIME_STATIC_LOADER_CLIENT) && defined(BPFTIME_STATIC_LOADER_FAULT)
TEST_CASE("static loader launch and fault recovery", "[cli][static-loader]")
{
	const auto root = fs::temp_directory_path() / unique("static-loader");
	const auto malformed = root / "malformed", special = root / "special";
	fs::path installed = root;
	for (int i = 0; i < 7; ++i)
		installed /= "installed";
	fs::create_directories(malformed);
	fs::create_directories(special);
	fs::create_directories(installed);
	{ std::ofstream(malformed / "libbpftime-syscall-server.so") << "invalid ELF\n"; }
	REQUIRE(mkfifo((special / "libbpftime-syscall-server.so").c_str(), 0644) == 0);
	const auto launcher = installed / "bpftime";
	fs::copy_file(cli, launcher);
	chmod(root.c_str(), 0755);
	for (auto &e : fs::recursive_directory_iterator(root))
		chmod(e.path().c_str(), e.is_directory() || e.path() == launcher ? 0755 : 0644);
	const auto fault = fs::path(BPFTIME_STATIC_LOADER_FAULT).parent_path();
	struct spec {
		const char *name;
		fs::path install;
		const char *mode;
		int code = 37;
		const char *diag = nullptr;
		bool console = true;
	};
	const char *fallback = "using ordinary startup";
	const spec cases[] = {
		{ "static-bpf", srv, "map" },
		{ "entry-fault", fault, "plain", 37,
		  "static loader entry did not return normally" },
		{ "malformed-library", malformed, "plain", 37, fallback },
		{ "special-library", special, "plain", 37, fallback },
		{ "default-silence", srv, "plain", 37, nullptr, false },
		{ "target-signal", srv, "term", 143 },
		{ "forward-interrupt", srv, "wait", 130 },
		{ "dynamic", srv, nullptr },
	};
	for (const auto &c : cases) {
		const Run run{ unique(c.name), root / c.name };
		const char *marker = c.mode ? "STATIC_CLIENT_PASS" : "DYNAMIC_CLIENT_PASS";
		std::vector<string> args = {
			launcher, "-i", c.install, "load"
		};
		if (c.mode)
			args.insert(args.end(), { BPFTIME_STATIC_LOADER_CLIENT, c.mode });
		else
			args.insert(args.end(), { "/bin/sh", "-c", "printf DYNAMIC_CLIENT_PASS; exit 37" });
		const auto pid = spawn(args, run, [&] {
			if (!c.console)
				unsetenv("BPFTIME_LOG_OUTPUT");
			if (!geteuid() && (setgroups(0, nullptr) ||
					   setgid(1001) || setuid(1001)))
				_exit(125);
		});
		if (c.mode && !strcmp(c.mode, "wait") && marked(run, marker, 10s))
			kill(pid, SIGINT);
		CAPTURE(c.name);
		const int code = finish(pid, run);
		CHECK(code == c.code);
		const auto output = read_file(run.log);
		CHECK(output.find(marker) != string::npos);
		if (c.diag)
			CHECK(output.find(c.diag) != string::npos);
		if (!c.console)
			CHECK(output == string(marker) + "\n");
	}
	fs::remove_all(root);
}
#endif
